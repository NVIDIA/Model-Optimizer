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


def _run(*args):
    out = subprocess.run(
        [sys.executable, SCRIPT, *args, "--json"], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


def _checkpoint(tmp_path, weights_gb):
    (tmp_path / "config.json").write_text(json.dumps(HYBRID_CONFIG))
    with open(tmp_path / "model.safetensors", "wb") as f:
        f.truncate(int(weights_gb * 1e9))  # sparse: only the size matters
    return str(tmp_path)


def test_estimate_counts_only_full_attention_kv_and_fits_concurrency(tmp_path):
    out = _run(
        "estimate",
        "--model",
        _checkpoint(tmp_path, 52),
        "--gpu",
        "GB300",
        "--total-concurrency",
        "100",
        "--max-running-per-gpu",
        "100",
    )

    assert out["kv_kib_per_token"] == 64.0  # 16 layers x 2 x 4 x 256 x 2 bytes
    assert out["limited_by"] == "latency"
    assert out["est_trial_slowdown"] <= 1.3
    assert out["cluster_shards"] * out["per_shard_concurrency"] >= 100
    assert out["per_shard_concurrency"] <= out["max_per_shard_concurrency"]
    assert out["vllm_max_num_seqs"] >= out["max_sessions_per_engine"]


def test_mtp_raises_capacity_up_to_the_calibrated_cap(tmp_path):
    model = _checkpoint(tmp_path, 52)
    plain = _run("estimate", "--model", model, "--max-running-per-gpu", "100")
    mtp = _run(
        "estimate", "--model", model, "--max-running-per-gpu", "100", "--tokens-per-step", "2.5"
    )
    capped = _run("estimate", "--model", model, "--tokens-per-step", "2.5")

    assert mtp["max_sessions_per_engine"] > plain["max_sessions_per_engine"]
    assert capped["limited_by"].startswith("calibrated range")
    assert capped["est_running_per_gpu"] <= 6


def test_estimate_is_memory_bound_on_a_small_gpu(tmp_path):
    out = _run("estimate", "--model", _checkpoint(tmp_path, 52), "--gpu", "H100", "--hbm-gb", "80")

    assert out["limited_by"] == "memory"
    assert out["max_sessions_per_engine"] == out["memory_limit_sessions_per_engine"]


def test_check_flags_saturation_and_reports_mtp_tokens_per_step(tmp_path):
    def sample(i):
        text = "\n".join(
            f'vllm:num_requests_running{{engine="{e}"}} 16\n'
            f'vllm:num_requests_waiting{{engine="{e}"}} 3\n'
            f'vllm:kv_cache_usage_perc{{engine="{e}"}} 0.5\n'
            f'vllm:spec_decode_num_drafts_total{{engine="{e}"}} {100 * i}\n'
            f'vllm:spec_decode_num_accepted_tokens_total{{engine="{e}"}} {150 * i}'
            for e in range(4)
        )
        return json.dumps({"text": text})

    shard = tmp_path / "shard_0"
    shard.mkdir()
    (shard / "model_engine_metrics.jsonl").write_text("\n".join(sample(i) for i in range(20)))

    out = _run("check", str(tmp_path))["shards"]["shard_0"]

    assert out["verdict"].startswith("saturated")
    assert out["tokens_per_step"] == 2.5  # 1 verified + 1.5 accepted draft tokens per step
