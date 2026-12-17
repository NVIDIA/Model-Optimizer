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

"""Focused launch/RPC test for the vLLM mask-reuse collection driver."""

import importlib.util
import json
import os
import runpy
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from modelopt.torch.sparsity.attention_sparsity.calibration import source_manifest
from modelopt.torch.sparsity.attention_sparsity.calibration.checkpoint_manifest import (
    create_checkpoint_manifest,
)
from modelopt.torch.sparsity.attention_sparsity.plugins.mask_reuse_capture import (
    _eligible_tiles,
    canonical_json_sha256,
    source_capture_sha256,
)

_SCRIPT_PATH = Path(__file__).parents[5] / "examples/vllm_serve/collect_mask_reuse.py"
_SPEC = importlib.util.spec_from_file_location("collect_mask_reuse_cli", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
collect_mask_reuse_cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(collect_mask_reuse_cli)
collector = collect_mask_reuse_cli

_FA4_COMMIT = "a" * 40
_FA4_TREE = "b" * 40
_FA4_ARCHIVE_SHA256 = "c" * 64


def _write_source_witness(source: Path, destination: Path, *, provider="fa4") -> str:
    snapshot = source_manifest._source_tree_snapshot(source)
    raw = {
        "source_manifest_schema_version": 1,
        "source_kind": "mask-reuse-reference" if provider == "reference" else "flash-attention-4",
        "git_commit": _FA4_COMMIT,
        "git_tree": _FA4_TREE,
        "git_archive_sha256": _FA4_ARCHIVE_SHA256,
        "archive_scope": "src/attention_backend" if provider == "reference" else "flash_attn",
        "directories": list(snapshot.directories),
        "files": list(snapshot.files),
    }
    payload = (
        json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode()
    destination.write_bytes(payload)
    return sha256(payload).hexdigest()


class _Tokenizer:
    def encode(self, prompt, *, add_special_tokens):
        assert add_special_tokens is True
        offset = ord(prompt[0])
        return [offset + index for index in range(256)]


class _LLM:
    instances = []
    observed_page = 16

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.invocation = None
        self.events = []
        self.__class__.instances.append(self)

    def collective_rpc(self, method, args=()):
        self.events.append(method)
        base = {"capture_schema_version": 2, "rank": 0, "world_size": 1}
        if method == "mask_reuse_capture_runtime_geometry":
            return [{"kv_page_tokens": self.observed_page}]
        if method == "mask_reuse_capture_status":
            return [{**base, "available": True, "reason": None}]
        if method == "mask_reuse_capture_begin":
            self.invocation = args[0]
            return [
                {**base, "armed": True, "invocation_sha256": canonical_json_sha256(self.invocation)}
            ]
        assert method == "mask_reuse_capture_drain"
        invocation = self.invocation
        shadow = os.environ.get(collector.DENSE_SHADOW_ENV) == "1"
        return [
            {
                **base,
                "invocation": invocation,
                "invocation_sha256": canonical_json_sha256(invocation),
                "geometry": invocation["expected_geometry"],
                "global_num_heads": 2,
                "eligible_tiles": 3,
                "anchor_stats_by_layer": {
                    "0": {"retained_tiles": [2, 3], "dropped_mass": [0.01, 0.02]}
                },
                "consumer_layers": {
                    "1": {
                        "anchor_layer": 0,
                        "consumer_head_start": 0,
                        "dropped_mass": [[0.01, 0.02], [0.03, 0.04]],
                    }
                },
                "attention_call_counts": {"prefill": 2, "decode": 0},
                "tp_head_order_evidence": {
                    "sentinel_device_type": "cuda",
                    "gather_dim": 0,
                    "local_rank": 0,
                    "local_num_heads": 2,
                    "gathered_rank_local_head": [[0, 0], [0, 1]],
                },
                "dense_shadow_evidence": {
                    "enabled": shadow,
                    "atol_hex": (0.0).hex(),
                    "rtol_hex": (0.0).hex(),
                    "validated_layer_indices": [0, 1] if shadow else [],
                },
            }
        ]

    def generate(self, prompt, sampling, *, use_tqdm):
        assert set(prompt) == {"prompt_token_ids"}
        assert len(prompt["prompt_token_ids"]) == 256
        assert vars(sampling) == {"temperature": 0.0, "max_tokens": 1, "ignore_eos": True}
        assert use_tqdm is False
        self.events.append("generate")
        return []


def _provider_tree(root, provider):
    files = (
        ("flash_attn/cute/interface.py", "flash_attn/cute/block_sparsity.py")
        if provider == "fa4"
        else (
            "src/attention_backend/src/mask_reuse_vllm/reference/capture.py",
            "src/attention_backend/src/mask_reuse_vllm/reference/vendor/triton_fa.py",
        )
    )
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# pinned\n")
    witness = root.with_suffix(".json")
    return witness, _write_source_witness(root, witness, provider=provider)


def _prompts(path, *, frozen=True, lengths=(256,), maximum=512):
    rows = []
    for index, split in enumerate(("calibration", "heldout")):
        for length in lengths:
            row = {
                "split": split,
                "partition": "development" if index == 0 else "outer_test",
                "inner_fold": 0 if index == 0 else None,
                "prompt_id": split if len(lengths) == 1 else f"{split}-{length}",
                "source": split,
                "source_group_sha256": sha256(split.encode()).hexdigest(),
                "prompt": split,
                "min_kv_tokens": 129,
                "max_kv_tokens": maximum,
            }
            if frozen:
                tokens = list(range(index, index + length))
                row.update(
                    prompt_token_ids=tokens, prompt_token_ids_sha256=source_capture_sha256(tokens)
                )
            rows.append(json.dumps(row))
    path.write_text("\n".join(rows) + "\n")


def _capture_argv(tmp_path, monkeypatch, *, provider="fa4", frozen=True, quantized=False):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    config = {"num_hidden_layers": 2, "num_attention_heads": 2}
    if quantized:
        config["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
        }
    (checkpoint / "config.json").write_text(json.dumps(config))
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    manifest = tmp_path / "checkpoint-external.json" if quantized else None
    witness = create_checkpoint_manifest(checkpoint, model="toy", manifest_path=manifest)
    source = tmp_path / "source"
    source_manifest, source_sha = _provider_tree(source, provider)
    prompts, fit = tmp_path / "prompts.jsonl", tmp_path / "fit.json"
    _prompts(prompts, frozen=frozen)
    fit.write_text(
        json.dumps(
            {
                "prefill": {
                    "a": 1.0,
                    "b": 1.0,
                    "min_observed_sparsity": 0.5,
                    "max_observed_sparsity": 0.8,
                }
            }
        )
    )
    _LLM.instances.clear()
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=_LLM, SamplingParams=SimpleNamespace)
    )
    monkeypatch.setattr(
        collector.importlib.metadata,
        "entry_points",
        lambda **kwargs: [
            SimpleNamespace(name="mask_reuse_fa4", value="mask_reuse_vllm.plugin:register")
        ],
    )
    prefix = "--fa4" if provider == "fa4" else "--provider"
    return [
        str(checkpoint),
        "--model-id=toy",
        "--plan=test_stride2",
        "--capture-scope=final-chunk",
        f"--capture-provider={provider}",
        f"--checkpoint-manifest-sha256={witness.sha256}",
        *([f"--checkpoint-manifest={manifest}"] if manifest else []),
        f"{prefix}-source={source}",
        f"{prefix}-source-manifest={source_manifest}",
        f"{prefix}-source-manifest-sha256={source_sha}",
        f"{prefix}-commit={_FA4_COMMIT}",
        f"--prompts-jsonl={prompts}",
        f"--vanilla-config={fit}",
        "--max-model-len=512",
        "--target-sparsities",
        "0.6",
        "0.7",
        f"--output={tmp_path / 'first/captures.jsonl'}",
    ]


@pytest.mark.parametrize(
    ("provider", "page", "frozen", "quantized", "version"),
    [
        ("fa4", 16, False, False, 4),
        ("fa4", 16, True, True, 4),
        ("reference", 16, True, False, 6),
        ("reference", 2096, False, True, 8),
    ],
)
def test_collect_pinned_inputs(tmp_path, monkeypatch, provider, page, frozen, quantized, version):
    argv = _capture_argv(
        tmp_path, monkeypatch, provider=provider, frozen=frozen, quantized=quantized
    )

    def tokenizer(*args, **kwargs):
        if frozen:
            pytest.fail("exact tokens must not be retokenized")
        return _Tokenizer()

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", tokenizer)
    monkeypatch.setattr(_LLM, "observed_page", page)
    monkeypatch.setenv("MASK_REUSE_FA4_POLICY", "stale.json")
    monkeypatch.setenv("MASK_REUSE_FA4_POLICY_SHA256", "stale")
    if provider == "fa4":
        argv.append("--validate-dense-output")
    config = tmp_path / "model/config.json"
    original = config.read_bytes()
    manifest = tmp_path / "manifest.json"
    assert collector.main([*argv, f"--output-manifest={manifest}"]) == 0
    assert config.read_bytes() == original
    engine = _LLM.instances[0]
    assert engine.kwargs["attention_backend"] == ("CUSTOM" if provider == "fa4" else "FLASH_ATTN")
    assert engine.kwargs["dtype"] == engine.kwargs["kv_cache_dtype"] == "bfloat16"
    assert "quantization" not in engine.kwargs
    assert (
        "MASK_REUSE_FA4_POLICY" not in os.environ
        and "MASK_REUSE_FA4_POLICY_SHA256" not in os.environ
    )
    report = json.loads(manifest.read_bytes())
    assert report["capture_count"] == 4
    assert report["capture_manifest_schema_version"] == version
    assert report.get("observed_kv_page_tokens", 16) == page
    assert report["dense_shadow_validation_requested"] is (provider == "fa4")
    if quantized:
        assert not (tmp_path / "model/checkpoint_manifest.json").exists()
    if provider == "reference":
        assert report["evidence_level"] == "accuracy-reference-only"
        assert not any(key.startswith("fa4_source") for key in report)
        assert os.environ["VLLM_PLUGINS"] == ""


def test_publish_no_clobber_rolls_back_capture_and_manifest_on_fsync_failure(tmp_path, monkeypatch):
    def fail_fsync(path):
        raise OSError("injected fsync failure")

    monkeypatch.setattr(collect_mask_reuse_cli, "_fsync_directory", fail_fsync)

    temporary, destination = tmp_path / ".tmp", tmp_path / "capture.jsonl"
    temporary.write_text("complete", encoding="utf-8")
    with pytest.raises(OSError, match="injected fsync failure"):
        collector._publish_no_clobber(temporary, destination)
    assert not destination.exists() and not temporary.exists()


@pytest.mark.parametrize("cache_dtype", ["auto", "fp8", "bfloat16"])
def test_engine_kwargs_cannot_override_pinned_kv_cache_precision(cache_dtype):
    args = SimpleNamespace(engine_kwargs=json.dumps({"kv_cache_dtype": cache_dtype}))
    with pytest.raises(collector.CaptureContractError, match="unsupported keys"):
        collector._engine_kwargs(args)


def test_rejects_extra_provider_file(resume_case, tmp_path):
    (tmp_path / "source/flash_attn/cute/local_override.py").touch()
    with pytest.raises(collector.CaptureContractError):
        collector.run(resume_case)
    assert not _LLM.instances


@pytest.fixture
def resume_case(tmp_path, monkeypatch):
    return collector._parser().parse_args(_capture_argv(tmp_path, monkeypatch))


@pytest.mark.parametrize("torn_tail", [False, True])
def test_partial_resume_matches_uninterrupted_capture_and_manifest_bytes(
    resume_case, tmp_path, torn_tail
):
    args = resume_case
    args.max_wall_seconds = 1e-12
    assert collector.run(args) is None
    prior = Path(args.output).parent
    receipt = json.loads((prior / "capture.partial.json").read_bytes())
    assert receipt["completed_capture_count"] == 1
    assert receipt["eligible_as_capture_manifest"] is False
    assert not Path(args.output).exists()
    assert not Path(args.output + ".manifest.json").exists()
    if torn_tail:
        (prior / "capture.partial.json").unlink()
        with (prior / "capture.progress.jsonl").open("ab") as handle:
            handle.write(b'{"uncommitted":')
    before = (prior / "capture.progress.jsonl").read_bytes()
    args.resume_from = prior
    args.max_wall_seconds = None
    args.output = str(tmp_path / "resumed/captures.jsonl")
    resumed, resumed_manifest = collector.run(args)
    assert _LLM.instances[-1].events.count("generate") == 3
    assert (prior / "capture.progress.jsonl").read_bytes() == before
    args.resume_from = None
    args.output = str(tmp_path / "uninterrupted/captures.jsonl")
    complete, complete_manifest = collector.run(args)
    assert _LLM.instances[-1].events.count("generate") == 4
    assert resumed.read_bytes() == complete.read_bytes()
    assert resumed_manifest.read_bytes() == complete_manifest.read_bytes()


@pytest.mark.parametrize(
    "corruption",
    ["partial_line", "missing", "reorder", "tamper", "duplicate_key", "engine", "controller"],
)
def test_resume_rejects_changed_identity_or_corrupted_prefix_before_engine(
    resume_case, tmp_path, monkeypatch, corruption
):
    args = resume_case
    collector.run(args)
    prior = Path(args.output).parent
    journal = prior / "capture.progress.jsonl"
    payload = journal.read_bytes()
    lines = payload.splitlines(keepends=True)
    if corruption == "partial_line":
        journal.write_bytes(payload + b'{"incomplete":')
    elif corruption == "missing":
        journal.write_bytes(b"".join(lines[:-1]))
    elif corruption == "reorder":
        journal.write_bytes(b"".join([lines[1], lines[0], *lines[2:]]))
    elif corruption in ("tamper", "duplicate_key"):
        original = b'"eligible_tiles":3'
        altered = b'"eligible_tiles":4' if corruption == "tamper" else original + b"," + original
        journal.write_bytes(payload.replace(original, altered, 1))
    elif corruption == "engine":
        args.max_model_len = 1024
    else:
        monkeypatch.setattr(
            collect_mask_reuse_cli, "_controller_identity", lambda: {"changed": True}
        )
    args.resume_from = prior
    args.output = str(tmp_path / "rejected/captures.jsonl")
    with pytest.raises((ValueError, KeyError)):
        collector.run(args)
    assert len(_LLM.instances) == 1
    assert not Path(args.output).exists()
    assert not (Path(args.output).parent / "capture.request.json").exists()


def test_known_identity_failure_is_sticky_after_checkpoint_restore(
    resume_case, tmp_path, monkeypatch
):
    args = resume_case
    config = Path(args.model) / "config.json"
    original = config.read_bytes()

    class MutatingEngine(_LLM):
        def generate(self, *a, **kw):
            result = super().generate(*a, **kw)
            config.write_bytes(b'{"changed": true}\n')
            return result

    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=MutatingEngine, SamplingParams=SimpleNamespace)
    )
    with pytest.raises(ValueError):
        collector.run(args)
    prior = Path(args.output).parent
    failure = json.loads((prior / "capture.failure.json").read_bytes())
    assert failure["completed_capture_count"] == 4
    assert failure["identity_verification"] == "failed"
    assert failure["resumable_prefix"] is False
    config.write_bytes(original)
    args.resume_from = prior
    args.output = str(tmp_path / "restored/captures.jsonl")
    with pytest.raises(ValueError, match="invalidated"):
        collector.run(args)
    assert len(_LLM.instances) == 1
    assert not Path(args.output).exists()


class _StreamLLM(_LLM):
    discovery = False
    fail_after_chunk = None
    tamper_completion = False
    wrong_output_tokens = False
    malformed_completion = False

    def collective_rpc(self, method, args=()):
        if method == "mask_reuse_capture_stream_begin":
            self.request, spool, self.completed = args
            self.spool = Path(spool)
            self.events.append((method, self.completed))
            self.ack = {
                "stream_schema_version": 1,
                "rank": 0,
                "world_size": 1,
                "request_sha256": canonical_json_sha256(self.request),
            }
            return [{**self.ack, "armed": True}]
        if method == "mask_reuse_capture_stream_drain":
            if self.malformed_completion:
                return [{"complete": True}]
            chunks = self.request["chunks"]
            return [
                {
                    **self.ack,
                    "complete": True,
                    "captured_chunk_indices": [
                        chunk["chunk_index"]
                        for chunk in chunks[self.completed :]
                        if chunk["invocation"] is not None
                    ],
                    "spool_sha256": "0" * 64
                    if self.tamper_completion
                    else sha256((self.spool / "rank-0.jsonl").read_bytes()).hexdigest(),
                    "completed_chunk_count": len(chunks),
                    "observed_chunk_count": len(chunks),
                    "native_dense_chunk_indices": [
                        chunk["chunk_index"] for chunk in chunks if chunk["invocation"] is None
                    ],
                }
            ]
        return super().collective_rpc(method, args)

    def generate(self, prompt, sampling, *, use_tqdm):
        assert len(prompt["prompt_token_ids"]) == self.request["parent_invocation"]["sample_length"]
        self.events.append("generate")
        with (self.spool / "rank-0.jsonl").open("xb") as handle:
            for chunk in self.request["chunks"][self.completed :]:
                self.invocation = chunk["invocation"]
                payload = None
                if self.invocation is not None:
                    payload = super().collective_rpc("mask_reuse_capture_drain")[0]
                    eligible = _eligible_tiles(chunk["geometry"])
                    payload["eligible_tiles"] = eligible
                    payload["anchor_stats_by_layer"]["0"]["retained_tiles"] = [
                        eligible - 1,
                        eligible,
                    ]
                    if self.discovery:
                        consumer = payload.pop("consumer_layers")["1"]
                        consumer.pop("anchor_layer")
                        payload.update(
                            capture_mode="topology_discovery",
                            attention_layers=[0, 1],
                            max_reuse_span=1,
                            consumer_candidates_by_layer={"1": {"0": consumer}},
                        )
                        payload["anchor_stats_by_layer"]["1"] = dict(
                            payload["anchor_stats_by_layer"]["0"]
                        )

                handle.write(
                    collector._canonical_capture_line(
                        {
                            "stream_schema_version": 1,
                            "request_sha256": canonical_json_sha256(self.request),
                            "chunk_index": chunk["chunk_index"],
                            "payload": payload,
                        }
                    )
                )
                handle.flush()
                os.fsync(handle.fileno())
                if chunk["chunk_index"] == self.fail_after_chunk:
                    raise RuntimeError("interrupted chunk stream")
        return [
            SimpleNamespace(
                prompt_token_ids=[] if self.wrong_output_tokens else prompt["prompt_token_ids"]
            )
        ]


@pytest.fixture
def whole_resume_case(resume_case, tmp_path, monkeypatch):
    args = resume_case

    source = tmp_path / "reference-source"
    witness, digest = _provider_tree(source, "reference")
    args.capture_provider = "reference"
    args.capture_scope = "whole-prefill"
    args.provider_source = str(source)
    args.provider_source_manifest = str(witness)
    args.provider_source_manifest_sha256 = digest
    args.provider_commit = _FA4_COMMIT
    for field in ("source", "source_manifest", "source_manifest_sha256", "commit"):
        setattr(args, f"fa4_{field}", None)
    _prompts(Path(args.prompts_jsonl), lengths=(16400,), maximum=65536)

    args.max_model_len = 20000
    args.max_wall_seconds = 3600
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=_StreamLLM, SamplingParams=SimpleNamespace)
    )
    return args


@pytest.mark.parametrize("discovery", [False, True])
def test_whole_prefill_collector_output_runs_through_refit(
    whole_resume_case, tmp_path, monkeypatch, discovery
):
    args = whole_resume_case
    monkeypatch.setattr(_StreamLLM, "discovery", discovery)
    if discovery:
        args.plan = "test_topology_discovery"
        args.max_reuse_span = 1
    fit = json.loads(Path(args.vanilla_config).read_text())
    fit["prefill"].update(a=82.07903190934026, b=8.239507888257323)
    Path(args.vanilla_config).write_text(json.dumps(fit))
    args.target_sparsities = [0.5, 0.6, 0.7]

    args.max_model_len = 40961
    # The two lengths share early chunks, but each full prompt is distinct.
    _prompts(Path(args.prompts_jsonl), lengths=(40960, 32768), maximum=65536)

    capture, manifest = collector.run(args)
    evidence = json.loads(manifest.read_text())
    assert evidence["capture_count"] == 54
    assert evidence["whole_prefill"]["analytical_dense_capture_count"] == 16
    # Old whole-prefill manifests could silently omit all-dense prefixes.
    from modelopt.torch.sparsity.attention_sparsity.plugins.mask_reuse_stream import (
        validate_whole_prefill_evidence,
    )

    omitted = json.loads(manifest.read_text())
    omitted["whole_prefill"]["analytical_dense_capture_count"] = 0
    omitted["capture_count"] -= 16
    with pytest.raises(collector.CaptureContractError):
        validate_whole_prefill_evidence(omitted)

    topology = tmp_path / "topology.json"
    common = [
        f"--checkpoint={args.model}",
        f"--capture-manifest={manifest}",
        f"--vanilla-config={args.vanilla_config}",
        "--reuse-dropped-mass-report-threshold=0.02",
        "--target-bmm1-skip-ratio",
        "1e-8",
    ]
    if discovery:
        discover = runpy.run_path(str(_SCRIPT_PATH.with_name("calibrate_mask_reuse_topology.py")))
        discovery_args = [
            *common,
            f"--captures={capture}",
            f"--prompt-plan={args.prompts_jsonl}",
            "--output",
            str(topology),
        ]

        # Consistent totals alone cannot prove the declared matrix geometry.
        original = manifest.read_bytes()
        evidence["captures"][0]["candidate_cell_count"] += 1
        evidence["candidate_cell_count"] += 1
        manifest.write_text(json.dumps(evidence))
        with pytest.raises(SystemExit) as exc:
            discover["main"](discovery_args)
        assert exc.value.code == 2 and not topology.exists()
        manifest.write_bytes(original)
        assert discover["main"](discovery_args) == 0
        assert json.loads(topology.read_bytes())["provenance"]["selection_result"]["status"] in {
            "within_tolerance",
            "feasible",
        }
        weights = Path(args.model) / "model.safetensors"
        original_weights = weights.read_bytes()
        changed = tmp_path / "changed.json"

        def change_checkpoint(*args, **kwargs):
            weights.write_bytes(b"changed")
            return json.loads(topology.read_bytes())

        with monkeypatch.context() as patch, pytest.raises(SystemExit) as exc:
            patch.setitem(
                discover["main"].__globals__, "calibrate_mask_reuse_topology", change_checkpoint
            )
            discover["main"]([*discovery_args[:-1], str(changed)])
        assert exc.value.code == 2 and not changed.exists()
        weights.write_bytes(original_weights)

        for name, target, budget, expected in (
            ("unmet", "1", "60", 2),
            ("unresolved", "1e-8", "1e-9", 3),
        ):
            attempt = list(discovery_args)
            attempt[attempt.index("--target-bmm1-skip-ratio") + 1] = target
            output = tmp_path / (name + ".json")
            attempt[attempt.index("--output") + 1] = str(output)
            attempt += ["--solver-time-limit-seconds", budget]
            if expected == 2:
                with pytest.raises(SystemExit) as exc:
                    discover["main"](attempt)
                assert exc.value.code == 2
            else:
                assert discover["main"](attempt) == expected
            assert not output.exists()
            diagnostic = json.loads(Path(str(output) + ".report.json").read_bytes())
            if expected == 3:
                assert diagnostic["selection_status"] == "unresolved"
    else:
        topology.write_text('{"anchors":[0],"nearest":{"0":0,"1":0}}')
    policy, report = tmp_path / "policy.json", tmp_path / "report.json"
    cli = runpy.run_path(str(_SCRIPT_PATH.with_name("calibrate_mask_reuse.py")))

    refit_args = [
        *common,
        f"--compact-captures={capture}",
        f"--topology={topology}",
        "--output-policy",
        str(policy),
        "--output-report",
        str(report),
    ]

    assert cli["main"](refit_args) == 0
    result = json.loads(policy.read_bytes())
    assert result["provenance"]["input_capture_count"] == 54
    for row in result["calibration_report"]["by_bucket"]:
        assert row["selection_result"]["status"] in {"within_tolerance", "feasible"}
        assert row["bmm1_skip_objective"]["skipped_tiles"] > 0
    assert (
        json.loads(report.read_bytes())["candidate_policy_sha256"]
        == sha256(policy.read_bytes()).hexdigest()
    )
    next_policy = tmp_path / "retried.json"
    refit_args[refit_args.index("--output-policy") + 1] = str(next_policy)
    refit_args[refit_args.index("--output-report") + 1] = str(tmp_path / "retried-report.json")
    assert cli["main"]([*refit_args, "--previous-candidate", str(policy)]) == 0
    assert json.loads(next_policy.read_bytes())["context_policies"] == result["context_policies"]


@pytest.mark.parametrize("hard_kill", [False, True])
def test_whole_stream_resume_recovers_durable_chunks_and_matches_complete(
    whole_resume_case, tmp_path, monkeypatch, hard_kill
):
    args = whole_resume_case
    monkeypatch.setattr(_StreamLLM, "fail_after_chunk", 0)
    with pytest.raises(RuntimeError, match="interrupted chunk"):
        collector.run(args)
    prior = Path(args.output).parent
    assert len((prior / "capture.progress.jsonl").read_bytes().splitlines()) == 1
    if hard_kill:
        # SIGKILL can leave fsynced rank chunks but no controller journal/receipt.
        (prior / "capture.progress.jsonl").write_bytes(b"")
        (prior / "capture.failure.json").unlink()
        spool = next((prior / "capture-spools").glob("*/rank-0.jsonl"))
        with spool.open("ab") as handle:
            handle.write(b'{"killed_mid_write":')
    before = {path: path.read_bytes() for path in prior.rglob("*") if path.is_file()}
    monkeypatch.setattr(_StreamLLM, "fail_after_chunk", None)
    args.resume_from = prior
    args.output = str(tmp_path / "resumed/captures.jsonl")
    resumed, resumed_manifest = collector.run(args)
    assert ("mask_reuse_capture_stream_begin", 1) in _LLM.instances[-1].events
    assert all(path.read_bytes() == payload for path, payload in before.items())
    if hard_kill:
        evidence = json.loads((resumed.parent / "capture.complete.json").read_bytes())
        assert evidence["uncommitted_spool_suffix_preserved"] is True
        assert (
            evidence["recovered_rank_spools"][0]["sha256"] == sha256(spool.read_bytes()).hexdigest()
        )
    assert len(resumed.read_bytes().splitlines()) == 8
    manifest = json.loads(resumed_manifest.read_bytes())
    assert manifest["whole_prefill"]["dense_exclusion_count"] == 4
    assert manifest["whole_prefill"]["measured_capture_count"] == 8
    args.resume_from = None
    args.output = str(tmp_path / "complete/captures.jsonl")
    complete, complete_manifest = collector.run(args)
    assert resumed.read_bytes() == complete.read_bytes()
    assert resumed_manifest.read_bytes() == complete_manifest.read_bytes()


@pytest.mark.parametrize(
    "corruption", ["tamper_completion", "malformed_completion", "wrong_output_tokens"]
)
def test_whole_stream_invalid_completion_cannot_be_recovered_from_spools(
    whole_resume_case, tmp_path, monkeypatch, corruption
):
    args = whole_resume_case
    monkeypatch.setattr(_StreamLLM, corruption, True)
    with pytest.raises(ValueError, match=r"completion|exact input token IDs"):
        collector.run(args)
    prior = Path(args.output).parent
    assert json.loads((prior / "capture.failure.json").read_bytes())["resumable_prefix"] is False
    args.resume_from = prior
    args.output = str(tmp_path / "rejected/captures.jsonl")
    with pytest.raises(ValueError, match="invalidated"):
        collector.run(args)
