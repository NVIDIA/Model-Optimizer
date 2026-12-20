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

import json
import struct
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "agentic_concurrency.py"

# Hybrid model: 16 of 64 layers use full attention (4 KV heads x 256 dim).
HYBRID_CONFIG = {
    "num_hidden_layers": 64,
    "hidden_size": 5120,
    "num_attention_heads": 24,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "full_attention_interval": 4,
    "vocab_size": 248320,
}
GB300_TP1 = ["--gpu", "GB300", "--tp", "1", "--dp", "4"]


def _run(*args, check=True):
    out = subprocess.run(
        [sys.executable, SCRIPT, *args, "--json"], capture_output=True, text=True, check=check
    )
    return json.loads(out.stdout) if check else out


def _checkpoint(tmp_path, weights_gb, extra_files=(), tensors=None, config=HYBRID_CONFIG):
    """A config.json plus safetensors files with real headers and sparse data (GB per tensor)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(json.dumps(config))
    header, offset = {}, 0
    for name, gb in (tensors or {"model.layers.0.self_attn.q_proj.weight": weights_gb}).items():
        size = int(gb * 1e9)
        header[name] = {"dtype": "U8", "shape": [size], "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    for name in ("model.safetensors", *extra_files):
        with open(tmp_path / name, "wb") as f:
            f.write(struct.pack("<Q", len(blob)) + blob)
            f.truncate(8 + len(blob) + offset)
    return str(tmp_path)


def test_plan_is_sized_at_the_deployed_density(tmp_path):
    model = _checkpoint(tmp_path, 52)
    args = ["estimate", "--model", model, *GB300_TP1, "--max-running-per-engine", "100"]
    capacity = _run(*args)
    plan = _run(*args, "--total-concurrency", "100")

    assert capacity["kv_kib_per_token_per_engine"] == 64.0  # 16 layers x 2 x 4 x 256 x 2 B
    assert capacity["limited_by"] == "latency (--max-trial-slowdown)"
    assert capacity["est_trial_slowdown"] <= 1.3
    assert plan["cluster_shards"] * plan["per_shard_concurrency"] >= 100
    assert plan["per_shard_concurrency"] < plan["max_per_shard_concurrency"]
    assert plan["est_trial_slowdown"] < capacity["est_trial_slowdown"]
    assert plan["vllm_max_num_seqs"] * 4 >= plan["per_shard_concurrency"]


def test_mtp_raises_capacity_up_to_the_calibrated_cap(tmp_path):
    model = _checkpoint(tmp_path, 52)
    args = ["estimate", "--model", model, *GB300_TP1]
    plain = _run(*args, "--max-running-per-engine", "100")
    mtp = _run(*args, "--max-running-per-engine", "100", "--tokens-per-step", "2.5")
    capped = _run(*args, "--tokens-per-step", "2.5")

    assert mtp["max_sessions_per_engine"] > plain["max_sessions_per_engine"]
    assert capped["limited_by"].startswith("calibrated range")
    assert capped["est_running_per_engine"] <= 6


def test_kv_heads_replicate_when_tp_exceeds_them(tmp_path):
    model = _checkpoint(tmp_path, 52)
    out = _run("estimate", "--model", model, "--gpu", "H200", "--tp", "8", "--dp", "1")

    assert out["kv_kib_per_token_per_engine"] == 128.0  # 4 KV heads on 8 ranks: each holds 1


def test_memory_bound_plan_and_impossible_limits(tmp_path):
    model = _checkpoint(tmp_path, 52)
    h100 = [
        "estimate",
        "--model",
        model,
        "--gpu",
        "H100",
        "--hbm-gb",
        "80",
        "--tp",
        "1",
        "--dp",
        "8",
    ]
    small = _run(*h100)
    lower = _run(*h100, "--gpu-memory-utilization", "0.8")
    fp8 = _run(*h100, "--kv-dtype", "fp8_e4m3")  # a vLLM --kv-cache-dtype spelling
    impossible = _run("estimate", "--model", model, *GB300_TP1, "--max-itl-ms", "1", check=False)

    assert small["limited_by"] == "memory"
    assert small["max_sessions_per_engine"] == small["memory_limit_sessions_per_engine"]
    assert lower["memory_limit_sessions_per_engine"] < small["memory_limit_sessions_per_engine"]
    assert fp8["kv_kib_per_token_per_engine"] == small["kv_kib_per_token_per_engine"] / 2
    assert impossible.returncode != 0
    assert "no concurrency meets the limits" in impossible.stderr


def test_moe_streams_touched_experts_not_embeddings(tmp_path):
    moe = HYBRID_CONFIG | {"num_experts": 256, "num_experts_per_tok": 8}
    layers = {
        "model.layers.0.mlp.experts.0.w": 64,
        "model.layers.0.self_attn.q_proj.weight": 3.6,
        "lm_head.weight": 1,  # untied, so embed_tokens is only a lookup table
    }
    args = [*GB300_TP1, "--max-running-per-engine", "100"]
    base = _run(
        "estimate", "--model", _checkpoint(tmp_path / "a", 0, tensors=layers, config=moe), *args
    )
    big = tmp_path / "b"
    embed = _checkpoint(big, 0, tensors=layers | {"model.embed_tokens.weight": 42}, config=moe)
    with_embed = _run("estimate", "--model", embed, *args)
    mtp = _run("estimate", "--model", embed, *args, "--speculative-tokens", "3")

    # An embedding table costs memory but is not streamed every step.
    assert with_embed["memory_limit_sessions_per_engine"] < base["memory_limit_sessions_per_engine"]
    assert with_embed["light_load_ms_per_token"] == base["light_load_ms_per_token"]
    # Verifying 4 positions per request touches more experts, so fewer sessions fit the slowdown.
    assert mtp["max_sessions_per_engine"] < with_embed["max_sessions_per_engine"]


def test_weights_come_from_the_index_not_every_file(tmp_path):
    model = _checkpoint(tmp_path, 52, extra_files=("consolidated.safetensors",))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model.safetensors", "b": "model.safetensors"}})
    )

    assert _run("estimate", "--model", model, *GB300_TP1)["weights_gb"] == 52.0


def _scrape(**metrics):  # a value for each of 4 engines, or a 4-tuple with None for unreported
    rows = {m: v if isinstance(v, tuple) else (v,) * 4 for m, v in metrics.items()}
    text = "\n".join(
        f'vllm:{m}{{engine="{e}"}} {x}'
        for m, v in rows.items()
        for e, x in enumerate(v)
        if x is not None
    )
    return json.dumps({"text": text})


def _shard(run_dir, name, *scrapes):
    (run_dir / name).mkdir(parents=True)
    (run_dir / name / "model_engine_metrics.jsonl").write_text("\n".join(scrapes))


def test_check_counts_across_a_restart_and_flags_unknown_coverage(tmp_path):
    busy = {"num_requests_running": 2, "num_requests_waiting": 0, "kv_cache_usage_perc": 0.1}
    # The server restarts before the last scrape: preemptions go 5 -> 5 -> 2 and accepted tokens
    # drop while drafts still rise, so both spec-decode counters must restart together.
    _shard(
        tmp_path,
        "shard_0",
        *(
            _scrape(
                **busy,
                num_preemptions_total=p,
                spec_decode_num_drafts_total=d,
                spec_decode_num_accepted_tokens_total=a,
            )
            for p, d, a in ((5, 50, 100), (5, 100, 200), (2, 110, 165))
        ),
    )
    # Loaded DP scrapes report the waiting gauge for engine 0 only, so queueing on the other
    # engines is unobserved.
    idle = _scrape(**(busy | {"num_requests_running": 0}), num_preemptions_total=0)
    partial = {"num_requests_waiting": (0, None, None, None)}
    loaded = _scrape(**(busy | partial), num_preemptions_total=0)
    _shard(tmp_path, "shard_1", idle, loaded, loaded)
    # Queueing in 10 of 199 samples is above 5% even though it rounds to 0.050.
    calm, queued = (
        _scrape(**(busy | {"num_requests_waiting": w}), num_preemptions_total=0) for w in (0, 1)
    )
    _shard(tmp_path, "shard_3", *[calm] * 189, *[queued] * 10)
    (tmp_path / "full_config.yaml").write_text("cluster:\n  shards: 4\n")

    out = _run("check", str(tmp_path))
    s0 = out["shards"]["shard_0"]

    assert s0["verdict"].startswith("saturated")
    assert s0["preemptions"] == 28  # 7 on each engine
    assert s0["tokens_per_step"] == 2.74  # 1 + (200 + 165) / (100 + 110)
    assert out["shards"]["shard_1"]["verdict"] == "unknown: missing vllm:num_requests_waiting"
    assert out["shards"]["shard_2"]["verdict"] == "unknown: no metrics"
    assert out["shards"]["shard_3"]["verdict"].startswith("saturated")
    assert out["verdict"] == "saturated: shard_0, shard_3"  # saturation outranks missing shards

    # A resume no counter reveals, (100, 150) -> (110, 220): both spec-decode counters lose the
    # first lifetime alike, so the ratio is the latest server's own, 1 + 220 / 110. Engines run
    # unevenly here, so the busiest engine (6) is above the mean (3).
    _shard(
        tmp_path / "solo",
        "shard_0",
        *(
            _scrape(
                **(busy | {"num_requests_running": (1, 2, 3, 6)}),
                num_preemptions_total=0,
                spec_decode_num_drafts_total=d,
                spec_decode_num_accepted_tokens_total=a,
            )
            for d, a in ((100, 150), (110, 220))
        ),
    )
    solo = _run("check", str(tmp_path / "solo"))
    assert solo["shards"]["shard_0"]["tokens_per_step"] == 3.0
    assert solo["shards"]["shard_0"]["running_per_engine_p95"] == 3
    assert solo["shards"]["shard_0"]["running_busiest_engine_p99"] == 6
    # Without full_config.yaml or --expected-shards, one healthy shard is not full coverage.
    assert "shard count unknown" in solo["verdict"]
