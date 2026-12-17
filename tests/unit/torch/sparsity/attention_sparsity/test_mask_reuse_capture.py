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

"""Tests for the strict ModelOpt mask-reuse capture contract."""

import json
from dataclasses import asdict, replace
from hashlib import sha256

import pytest

from modelopt.torch.sparsity.attention_sparsity.plugins.mask_reuse_capture import (
    CaptureContractError,
    PromptSpec,
    build_capture_invocation,
    canonical_json_sha256,
    load_prompt_specs,
    merge_rank_captures,
    merge_rank_topology_discovery_captures,
    parse_prompt_specs_jsonl,
    source_capture_sha256,
    validate_begin_acks,
    validate_capture_statuses,
)

_CHECKPOINT = sha256(b"checkpoint-manifest").hexdigest()
_GROUP = sha256(b"source-group-0").hexdigest()


def _fit():
    return {
        "formula": "a * exp(b * target_sparsity)",
        "prefill": {
            "a": 1.0,
            "b": 1.0,
            "min_observed_sparsity": 0.4,
            "max_observed_sparsity": 0.8,
        },
    }


def _prompt(split="calibration", prompt_id="p0"):
    partition = "development" if split == "calibration" else "outer_test"
    return PromptSpec(
        split=split,
        partition=partition,
        inner_fold=0 if partition == "development" else None,
        prompt_id=prompt_id,
        source="ruler/niah",
        source_group_sha256=_GROUP,
        prompt="prompt",
        min_kv_tokens=8192,
        max_kv_tokens=16384,
    )


def _invocation(*, prompt=None, tokens=range(8448), target=0.7):
    return build_capture_invocation(
        model="test-model",
        checkpoint_manifest_sha256=_CHECKPOINT,
        prompt=prompt or _prompt(),
        prompt_token_ids=list(tokens),
        target_sparsity=target,
        threshold_scale_factor=_fit(),
    )


def _rank_payload(invocation, rank, *, discovery=False):
    start = rank * 2
    layers = [0, 1, 2, 3] if discovery else [0, 1, 4, 5]

    def edge(offset):
        return {
            "consumer_head_start": start,
            "dropped_mass": [
                [0.01 * (offset + head + donor) for donor in range(4)]
                for head in (start, start + 1)
            ],
        }

    payload = {
        "capture_schema_version": 2,
        "rank": rank,
        "world_size": 2,
        "invocation": invocation,
        "invocation_sha256": canonical_json_sha256(invocation),
        "geometry": invocation["expected_geometry"],
        "global_num_heads": 4,
        "eligible_tiles": 131,
        "anchor_stats_by_layer": {
            str(layer): {
                "retained_tiles": [10 + layer] * 4,
                "dropped_mass": [0.01 * (layer + 1)] * 4,
            }
            for layer in (layers if discovery else [0, 4])
        },
        "attention_call_counts": {"prefill": 8, "decode": 0},
        "tp_head_order_evidence": {
            "sentinel_device_type": "cuda",
            "gather_dim": 0,
            "local_rank": rank,
            "local_num_heads": 2,
            "gathered_rank_local_head": [[0, 0], [0, 1], [1, 0], [1, 1]],
        },
        "dense_shadow_evidence": {
            "enabled": True,
            "atol_hex": (0.0).hex(),
            "rtol_hex": (0.0).hex(),
            "validated_layer_indices": layers,
        },
    }

    if discovery:
        payload.update(
            capture_mode="topology_discovery",
            attention_layers=layers,
            max_reuse_span=2,
            consumer_candidates_by_layer={
                str(c): {str(a): edge(a + c + 1) for a in range(max(0, c - 2), c)}
                for c in layers[1:]
            },
        )
    else:
        payload["consumer_layers"] = {
            str(a + 1): {"anchor_layer": a, **edge(index)}
            for index, a in enumerate((0, 4), start=1)
        }
    return payload


def test_backend_schema_v2_invocation_golden_sha_is_byte_exact():
    invocation = build_capture_invocation(
        model="toy",
        checkpoint_manifest_sha256=_CHECKPOINT,
        prompt=replace(
            _prompt(),
            prompt_id="p",
            source="s",
            prompt="unused",
            min_kv_tokens=1,
            max_kv_tokens=None,
        ),
        prompt_token_ids=list(range(33_024)),
        target_sparsity=0.7,
        threshold_scale_factor={
            "formula": "a * exp(b * target_sparsity)",
            "prefill": {
                "a": 14.47,
                "b": 10.91,
                "min_observed_sparsity": 0.0,
                "max_observed_sparsity": 1.0,
            },
        },
    )

    assert canonical_json_sha256(invocation) == (
        "d1bb38b0611b7a424f70e4567f50380ad8fef9f77ebf05df97643fea08367056"
    )


def test_source_fingerprint_matches_binary_oracle_across_block_boundary():
    tokens = [0, 2**64 - 1, *range(4095)]
    payload = b"modelopt-mask-reuse-token-ids-v1\0" + len(tokens).to_bytes(8, "little")
    payload += b"".join(token.to_bytes(8, "little") for token in tokens)
    expected = sha256(payload).hexdigest()
    assert source_capture_sha256(tokens) == expected
    assert source_capture_sha256(tuple(tokens)) == expected
    assert source_capture_sha256(tokens[:-1]) != expected

    class Token(int):
        pass

    tokens[4095] = Token(tokens[4095])
    assert source_capture_sha256(tokens) == expected


def _row(split="calibration"):
    row = asdict(_prompt(split, split))
    del row["prompt_token_ids"], row["prompt_token_ids_sha256"]
    row["source_group_sha256"] = sha256(split.encode()).hexdigest()
    return row


@pytest.mark.parametrize(
    "override",
    [
        {"prompt_token_ids_sha256": "0" * 64},
        {"prompt_token_ids_sha256": None},
        {"prompt_token_ids": []},
        {"prompt_token_ids": [True]},
        {"min_kv_tokens": 300},
    ],
)
def test_exact_prompt_tokens_fail_closed_before_collection(override):
    tokens = list(range(256))
    row = _row()
    row.update(
        min_kv_tokens=129,
        max_kv_tokens=512,
        prompt_token_ids=tokens,
        prompt_token_ids_sha256=source_capture_sha256(tokens),
    )
    PromptSpec.from_mapping(row)
    row.update(override)
    if row["prompt_token_ids_sha256"] is None:
        del row["prompt_token_ids_sha256"]
    with pytest.raises(CaptureContractError):
        PromptSpec.from_mapping(row)


def test_capture_cannot_replace_exact_prompt_tokens():
    tokens = tuple(range(8448))
    prompt = replace(
        _prompt(), prompt_token_ids=tokens, prompt_token_ids_sha256=source_capture_sha256(tokens)
    )
    with pytest.raises(CaptureContractError, match="differ from the frozen"):
        _invocation(prompt=prompt, tokens=reversed(tokens))


def test_prompt_plan_requires_unique_ids_within_each_split(tmp_path):
    path = tmp_path / "prompts.jsonl"
    rows = [_row(), {**_row(), "prompt": "different text"}, _row("heldout")]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(CaptureContractError, match="unique within"):
        load_prompt_specs(path)


@pytest.mark.parametrize("payload", [b"\xff", b'{"split": "calibration", "split": "calibration"}'])
def test_jsonl_rejects_invalid_bytes_and_duplicate_keys(payload):
    with pytest.raises(CaptureContractError, match=r"UTF-8|duplicate"):
        parse_prompt_specs_jsonl(payload)


def test_build_invocation_rejects_unqualified_final_chunk_and_extrapolated_target():
    with pytest.raises(CaptureContractError, match="at least 129"):
        _invocation(tokens=range(8200))
    with pytest.raises(CaptureContractError, match="outside the observed"):
        _invocation(target=0.9)


def test_status_and_begin_require_every_rank_and_exact_invocation():
    ranks = [{"capture_schema_version": 2, "rank": rank, "world_size": 2} for rank in range(2)]
    statuses = [{**rank, "available": True, "reason": None} for rank in ranks]
    assert validate_capture_statuses(statuses) == 2
    invocation = _invocation()
    digest = canonical_json_sha256(invocation)
    acknowledgements = [{**rank, "armed": True, "invocation_sha256": digest} for rank in ranks]
    assert validate_begin_acks(acknowledgements, invocation) == 2

    statuses[1]["available"] = False
    statuses[1]["reason"] = "sink disabled"
    with pytest.raises(CaptureContractError, match="sink disabled"):
        validate_capture_statuses(statuses)
    with pytest.raises(CaptureContractError, match="exactly cover ranks"):
        validate_begin_acks(acknowledgements[:1], invocation)


@pytest.mark.parametrize("discovery", [False, True])
def test_merge_shards_in_head_order_and_enforce_call_count(discovery):
    invocation = _invocation()
    ranks = [_rank_payload(invocation, rank, discovery=discovery) for rank in (1, 0)]
    merge = merge_rank_topology_discovery_captures if discovery else merge_rank_captures
    legacy = merge(ranks, invocation)
    manifest = legacy.manifest
    assert manifest["world_size"] == 2 and manifest["global_num_heads"] == 4
    assert [r["global_head_start"] for r in manifest["tp_head_order_evidence"]] == [0, 2]
    if discovery:
        assert manifest["candidate_edge_count"] == 5
        edges = legacy.capture["consumer_candidates_by_layer"]["3"]
        assert set(edges) == {"1", "2"}
        assert edges["1"]["dropped_mass"][2][3] == pytest.approx(0.1)
    else:
        assert manifest["dense_shadow_evidence"]["validated_layer_indices"] == [0, 1, 4, 5]
        consumer = legacy.capture["consumer_layers"]["1"]
        assert consumer["anchor_layer"] == 0
        assert consumer["dropped_mass"][2][3] == pytest.approx(0.06)
    assert manifest["candidate_cell_count"] == (5 if discovery else 2) * 4 * 4
    for rank in ranks:
        rank["attention_call_counts"]["prefill"] = 4
    with pytest.raises(CaptureContractError, match="attention call count"):
        merge(ranks, invocation)
    streamed = merge(ranks, invocation, streamed_chunk=True)
    assert streamed.capture == legacy.capture
    assert streamed.manifest["attention_call_counts"] == {"prefill": 4, "decode": 0}
    ranks[0]["attention_call_counts"]["prefill"] = 3
    with pytest.raises(CaptureContractError, match="attention call counts"):
        merge(ranks, invocation, streamed_chunk=True)


@pytest.mark.parametrize(
    "corruption",
    [
        "wrong_invocation",
        "anchor_disagreement",
        "head_gap",
        "rank_permutation",
        "decode_call",
        "prefill_count",
        "missing_dense_shadow",
    ],
)
def test_merge_rank_captures_fails_closed_on_incomplete_or_disagreed_evidence(corruption):
    invocation = _invocation()
    rank0 = _rank_payload(invocation, 0)
    rank1 = _rank_payload(invocation, 1)
    if corruption == "wrong_invocation":
        rank1["invocation"] = dict(invocation, prompt_id="other")
    elif corruption == "anchor_disagreement":
        rank1["anchor_stats_by_layer"]["0"]["retained_tiles"][0] = 9
    elif corruption == "head_gap":
        rank1["consumer_layers"]["1"]["consumer_head_start"] = 3
    elif corruption == "rank_permutation":
        rank1["tp_head_order_evidence"]["gathered_rank_local_head"] = [
            [1, 0],
            [1, 1],
            [0, 0],
            [0, 1],
        ]
    elif corruption == "decode_call":
        rank0["attention_call_counts"]["decode"] = 1
        rank1["attention_call_counts"]["decode"] = 1
    elif corruption == "prefill_count":
        rank0["attention_call_counts"]["prefill"] = 7
        rank1["attention_call_counts"]["prefill"] = 7
    else:
        rank0["dense_shadow_evidence"]["validated_layer_indices"] = [0, 1, 4]
        rank1["dense_shadow_evidence"]["validated_layer_indices"] = [0, 1, 4]

    with pytest.raises(CaptureContractError):
        merge_rank_captures([rank0, rank1], invocation)
