#!/usr/bin/env python3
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
"""Per-shard concurrency for GPU-efficient agentic evals (nel-next harbor runs).

An agent session calls the model only between sandbox commands, so one GPU node can serve more
concurrent trials than the recipe default. More concurrent trials raise per-token latency, so
every trial runs longer.

    agentic_concurrency.py estimate --model <ckpt_dir> --gpu GB300 [--tp 1] [--total-concurrency 100]
    agentic_concurrency.py check <run_dir>

``estimate`` sizes from config.json, the weight size and the GPU; ``check`` reads a run's
``shard_*/model_engine_metrics.jsonl`` to confirm a shard is not saturated.
"""

import argparse
import glob
import itertools
import json
import math
import os
import re
import sys
from dataclasses import dataclass

# HBM GB per GPU, HBM TB/s per GPU, GPUs per node
GPUS = {
    "H100": (80, 3.35, 8),
    "H200": (141, 4.8, 8),
    "B200": (180, 8.0, 8),
    "GB200": (186, 8.0, 4),
    "GB300": (288, 8.0, 4),
}


@dataclass
class Arch:
    """KV and MoE layout needed for the capacity estimate."""

    full_kv_bytes: float  # per token, all full-attention layers
    sliding_kv_bytes: float  # per token, all sliding-window layers
    window: int
    expert_fraction: float  # share of weight bytes in routed experts
    experts: int
    active_experts: int


def main():
    """Parse the CLI and print the estimate or check report."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate", help="size per-shard concurrency from the checkpoint")
    e.add_argument(
        "--model", required=True, help="checkpoint dir with config.json (+ *.safetensors)"
    )
    e.add_argument(
        "--weights-gb", type=float, help="weight size on GPU; default: sum of *.safetensors"
    )
    e.add_argument("--gpu", choices=sorted(GPUS), default="GB300")
    e.add_argument("--hbm-gb", type=float, help="override HBM per GPU")
    e.add_argument("--bw-tbs", type=float, help="override HBM bandwidth per GPU")
    e.add_argument("--gpus-per-node", type=int, help="override GPUs per node")
    e.add_argument("--tp", type=int, default=1, help="tensor parallel size of one vLLM engine")
    e.add_argument("--kv-dtype", choices=["auto", "bf16", "fp8"], default="auto")
    e.add_argument("--total-concurrency", type=int, help="trials in flight across all shards")
    e.add_argument("--max-trial-slowdown", type=float, default=1.3, help="trial time vs light load")
    e.add_argument("--max-itl-ms", type=float, help="optional absolute per-token latency cap")
    # Workload defaults: Terminal-Bench 2.1 with terminus-2 (mean per model call).
    e.add_argument(
        "--context-tokens", type=float, default=80e3, help="mean live context per session"
    )
    e.add_argument("--output-tokens-per-call", type=float, default=1300)
    e.add_argument(
        "--tokens-per-step", type=float, default=1.0, help="tokens per decode step; >1 with MTP"
    )
    e.add_argument("--sandbox-seconds-per-call", type=float, default=20)
    # vLLM constants measured on GB300 (vLLM 0.29); recalibrate with `check` on a real run.
    e.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    e.add_argument("--step-floor-ms", type=float, default=5.0, help="per-step latency floor")
    e.add_argument(
        "--per-request-ms", type=float, default=1.0, help="min latency added per running request"
    )
    e.add_argument("--bw-efficiency", type=float, default=0.7)
    e.add_argument(
        "--max-running-per-gpu", type=float, default=6, help="calibrated range of the model"
    )
    e.add_argument("--json", action="store_true")
    c = sub.add_parser("check", help="summarize a run's vLLM load per shard")
    c.add_argument("run_dir")
    c.add_argument("--json", action="store_true")
    args = p.parse_args()
    out = estimate(args) if args.cmd == "estimate" else check(args.run_dir)
    print(json.dumps(out, indent=2) if args.json else format_report(out))


def estimate(args):
    """Return the densest per-shard concurrency within the latency and memory limits."""
    cfg = json.load(open(os.path.join(args.model, "config.json")))
    kv_bytes = {"bf16": 2, "fp8": 1}.get(args.kv_dtype) or kv_dtype_bytes(args.model, cfg)
    arch = read_arch(cfg, kv_bytes)
    weights = args.weights_gb * 1e9 if args.weights_gb else safetensors_bytes(args.model)
    hbm, bw_tbs, gpus_per_node = GPUS[args.gpu]
    hbm, bw_tbs = args.hbm_gb or hbm, args.bw_tbs or bw_tbs
    gpus_per_node = args.gpus_per_node or gpus_per_node
    if gpus_per_node % args.tp:
        sys.exit(f"--tp {args.tp} must divide {gpus_per_node} GPUs per node")
    engines = gpus_per_node // args.tp

    bw = args.tp * bw_tbs * 1e12 * args.bw_efficiency  # bytes/s per engine
    ctx = args.context_tokens
    session_kv = ctx * arch.full_kv_bytes + min(ctx, arch.window or ctx) * arch.sliding_kv_bytes
    # Keep every live session's context cached; 5% of HBM for activations and CUDA graphs.
    free = args.tp * hbm * 1e9 * (args.gpu_memory_utilization - 0.05) - weights
    if free <= 0:
        sys.exit(f"weights ({weights / 1e9:.0f} GB) do not fit {args.tp} x {args.gpu}; raise --tp")
    mem_limit = int(free // session_kv)
    if mem_limit < 1:
        sys.exit("KV cache cannot hold one session's context; raise --tp or use an FP8 KV cache")

    def itl_ms(running):
        touched = (
            1 - (1 - arch.active_experts / arch.experts) ** max(running, 1) if arch.experts else 1
        )
        weights_read = weights * (1 - arch.expert_fraction + arch.expert_fraction * touched)
        return max(args.step_floor_ms, weights_read / bw * 1e3) + running * max(
            session_kv / bw * 1e3, args.per_request_ms
        )

    def call_seconds(running):
        decode_s = args.output_tokens_per_call / args.tokens_per_step * itl_ms(running) / 1e3
        return decode_s + args.sandbox_seconds_per_call

    def running_at(sessions):  # sessions per engine -> running requests (fixed point)
        running = sessions * 0.3
        for _ in range(100):
            running = (
                sessions
                * (call_seconds(running) - args.sandbox_seconds_per_call)
                / call_seconds(running)
            )
        return running

    light = call_seconds(1)
    options = []
    for sessions in range(1, max(mem_limit, 1) + 1):
        running = running_at(sessions)
        options.append(
            {
                "sessions_per_engine": sessions,
                "running_per_gpu": running / args.tp,
                "itl_ms": itl_ms(running),
                "trial_slowdown": call_seconds(running) / light,
            }
        )
    ok = [
        o
        for o in options
        if o["trial_slowdown"] <= args.max_trial_slowdown
        and o["running_per_gpu"] <= args.max_running_per_gpu
        and (not args.max_itl_ms or o["itl_ms"] <= args.max_itl_ms)
    ]
    pick = ok[-1] if ok else options[0]
    nxt = options[options.index(pick) + 1] if pick is not options[-1] else None
    if nxt is None:
        limited_by = "memory"
    elif nxt["running_per_gpu"] > args.max_running_per_gpu:
        limited_by = "calibrated range (--max-running-per-gpu)"
    else:
        limited_by = "latency"
    per_shard = pick["sessions_per_engine"] * engines
    out = {
        "model": args.model,
        "gpu": f"{args.gpu} x{gpus_per_node}/node, TP{args.tp} ({engines} engines/node)",
        "weights_gb": round(weights / 1e9, 1),
        "kv_kib_per_token": round((arch.full_kv_bytes + arch.sliding_kv_bytes) / 1024, 1),
        "memory_limit_sessions_per_engine": mem_limit,
        "light_load_itl_ms": round(itl_ms(1), 1),
        "max_sessions_per_engine": pick["sessions_per_engine"],
        "max_per_shard_concurrency": per_shard,
        "vllm_max_num_seqs": math.ceil(pick["sessions_per_engine"] / 8) * 8,
        "est_running_per_gpu": round(pick["running_per_gpu"], 1),
        "est_itl_ms": round(pick["itl_ms"], 1),
        "est_trial_slowdown": round(pick["trial_slowdown"], 2),
        "limited_by": limited_by,
    }
    if args.total_concurrency:
        shards = math.ceil(args.total_concurrency / per_shard)
        out["cluster_shards"] = shards
        # Spread the total evenly rather than filling all but the last shard.
        out["per_shard_concurrency"] = math.ceil(args.total_concurrency / shards)
    return out


def read_arch(cfg, kv_bytes):
    """Per-token KV bytes and MoE layout from a Hugging Face config.json."""
    t = cfg.get("text_config", cfg)
    layers = t["num_hidden_layers"]
    kinds = t.get("layer_types") or []
    if kinds:
        full = sum(k in ("full_attention", "attention") for k in kinds)
        sliding = sum(k == "sliding_attention" for k in kinds)
    elif t.get("full_attention_interval"):  # hybrid linear-attention models
        full, sliding = layers // t["full_attention_interval"], 0
    elif t.get("hybrid_override_pattern"):  # Mamba hybrids: "*" marks attention layers
        full, sliding = t["hybrid_override_pattern"].count("*"), 0
    else:
        full, sliding = layers, 0
    if not t.get("sliding_window"):
        full, sliding = full + sliding, 0
    if t.get("kv_lora_rank"):  # MLA caches one compressed latent per token
        per_layer = (t["kv_lora_rank"] + t.get("qk_rope_head_dim", 0)) * kv_bytes
    else:
        head_dim = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
        per_layer = 2 * t.get("num_key_value_heads", t["num_attention_heads"]) * head_dim * kv_bytes

    experts = t.get("num_experts") or t.get("n_routed_experts") or t.get("num_local_experts") or 0
    active = t.get("num_experts_per_tok") or t.get("num_experts_per_token") or 0
    expert_fraction = 0.0
    if experts and active:
        h = t["hidden_size"]
        inter = t.get("moe_intermediate_size") or t["intermediate_size"]
        expert_params = (layers - t.get("first_k_dense_replace", 0)) * experts * 3 * h * inter
        other_params = layers * 4 * h * h + 2 * t["vocab_size"] * h
        expert_fraction = expert_params / (expert_params + other_params)
    return Arch(
        full * per_layer,
        sliding * per_layer,
        t.get("sliding_window") or 0,
        expert_fraction,
        experts,
        active,
    )


def kv_dtype_bytes(model_dir, cfg):
    """Bytes per KV element: 1 for an FP8 KV cache, else 2."""
    hf_quant = os.path.join(model_dir, "hf_quant_config.json")
    algo = (
        json.load(open(hf_quant)).get("quantization", {}).get("kv_cache_quant_algo")
        if os.path.exists(hf_quant)
        else None
    )
    algo = algo or (cfg.get("quantization_config") or {}).get("kv_cache_quant_algo")
    return 1 if algo and "FP8" in str(algo).upper() else 2


def safetensors_bytes(model_dir):
    """Total size of the checkpoint's safetensors files."""
    files = glob.glob(os.path.join(model_dir, "*.safetensors"))
    if not files:
        sys.exit(f"no *.safetensors in {model_dir}; pass --weights-gb")
    return sum(os.path.getsize(f) for f in files)


METRIC = re.compile(r"^(vllm:[a-z_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.MULTILINE)


def check(run_dir):
    """Per-shard vLLM load from model_engine_metrics.jsonl (busy samples only)."""
    shards = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "shard_*", "model_engine_metrics.jsonl"))):
        samples = []
        for line in open(path):
            try:
                text = json.loads(line).get("text") or ""
            except json.JSONDecodeError:
                continue
            vals = {}
            for name, v in METRIC.findall(text):
                vals.setdefault(name, []).append(float(v))
            if "vllm:num_requests_running" in vals:
                samples.append(vals)
        busy = [s for s in samples if sum(s["vllm:num_requests_running"]) > 0]
        if not busy:
            continue
        per_engine = sorted(
            sum(s["vllm:num_requests_running"]) / len(s["vllm:num_requests_running"]) for s in busy
        )
        kv = sorted(max(s.get("vllm:kv_cache_usage_perc", [0])) for s in busy)
        waiting = sum(sum(s.get("vllm:num_requests_waiting", [0])) > 0 for s in busy) / len(busy)
        drafts = counter_increase(busy, "vllm:spec_decode_num_drafts_total")
        accepted = counter_increase(busy, "vllm:spec_decode_num_accepted_tokens_total")
        itl_s = counter_increase(busy, "vllm:inter_token_latency_seconds_sum")
        itl_n = counter_increase(busy, "vllm:inter_token_latency_seconds_count")
        stats = {
            "running_per_engine_mean": round(sum(per_engine) / len(per_engine), 2),
            "running_per_engine_p95": round(per_engine[int(0.95 * (len(per_engine) - 1))], 2),
            "waiting_share": round(waiting, 3),
            "kv_usage_p95": round(kv[int(0.95 * (len(kv) - 1))], 3),
            "preemptions": counter_increase(samples, "vllm:num_preemptions_total"),
            "itl_ms": round(1e3 * itl_s / itl_n, 1) if itl_n else None,
            # pass as `estimate --tokens-per-step` when speculative decoding (MTP) is on
            "tokens_per_step": round(1 + accepted / drafts, 2) if drafts else 1.0,
        }
        if stats["waiting_share"] > 0.05 or stats["preemptions"] > 0 or stats["kv_usage_p95"] > 0.8:
            stats["verdict"] = "saturated: lower per-shard concurrency"
        elif stats["running_per_engine_p95"] < 2 and stats["kv_usage_p95"] < 0.3:
            stats["verdict"] = "headroom: per-shard concurrency can go up"
        else:
            stats["verdict"] = "ok"
        shards[os.path.basename(os.path.dirname(path))] = stats
    if not shards:
        sys.exit(f"no shard_*/model_engine_metrics.jsonl with load in {run_dir}")
    return {"run_dir": run_dir, "shards": shards}


def counter_increase(samples, name):
    """Total increase of a Prometheus counter; counters restart when a shard resumes."""
    values = [sum(s.get(name, [0])) for s in samples]
    return sum(max(0.0, b - a) for a, b in itertools.pairwise(values))


def format_report(out):
    """Render a result dict as `key: value` lines."""
    return "\n".join(
        f"{k}: {json.dumps(v)}" if isinstance(v, (dict, list)) else f"{k}: {v}"
        for k, v in out.items()
    )


if __name__ == "__main__":
    main()
