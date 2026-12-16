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


def _checkpoint(tmp_path, weights_gb, extra_files=()):
    (tmp_path / "config.json").write_text(json.dumps(HYBRID_CONFIG))
    for name in ("model.safetensors", *extra_files):
        with open(tmp_path / name, "wb") as f:
            f.truncate(int(weights_gb * 1e9))  # sparse: only the size matters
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
    small = _run(
        "estimate", "--model", model, "--gpu", "H100", "--hbm-gb", "80", "--tp", "1", "--dp", "8"
    )
    impossible = _run("estimate", "--model", model, *GB300_TP1, "--max-itl-ms", "1", check=False)

    assert small["limited_by"] == "memory"
    assert small["max_sessions_per_engine"] == small["memory_limit_sessions_per_engine"]
    assert impossible.returncode != 0
    assert "no concurrency meets the limits" in impossible.stderr


def test_weights_come_from_the_index_not_every_file(tmp_path):
    model = _checkpoint(tmp_path, 52, extra_files=("consolidated.safetensors",))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model.safetensors", "b": "model.safetensors"}})
    )

    assert _run("estimate", "--model", model, *GB300_TP1)["weights_gb"] == 52.0


def test_check_catches_preemptions_across_a_restart_and_reports_missing_shards(tmp_path):
    def scrape(preemptions, drafts):
        text = "\n".join(
            f'vllm:num_requests_running{{engine="{e}"}} 2\n'
            f'vllm:num_requests_waiting{{engine="{e}"}} 0\n'
            f'vllm:kv_cache_usage_perc{{engine="{e}"}} 0.1\n'
            f'vllm:num_preemptions_total{{engine="{e}"}} {preemptions if e == 0 else 0}\n'
            f'vllm:spec_decode_num_drafts_total{{engine="{e}"}} {drafts}\n'
            f'vllm:spec_decode_num_accepted_tokens_total{{engine="{e}"}} {1.5 * drafts}'
            for e in range(4)
        )
        return json.dumps({"text": text})

    (tmp_path / "full_config.yaml").write_text("cluster:\n  shards: 2\n")
    shard = tmp_path / "shard_0"
    shard.mkdir()
    # Engine 0 preempts 5 times, the server restarts, then it preempts twice more (5 -> 5 -> 2).
    scrapes = [scrape(5, 100), scrape(5, 200), scrape(2, 100)]
    (shard / "model_engine_metrics.jsonl").write_text("\n".join(scrapes))

    out = _run("check", str(tmp_path))

    assert out["shards"]["shard_0"]["verdict"].startswith("saturated")
    assert out["shards"]["shard_0"]["tokens_per_step"] == 2.5
    assert out["shards"]["shard_1"]["verdict"] == "unknown: no metrics"
    assert out["verdict"].startswith("incomplete")
