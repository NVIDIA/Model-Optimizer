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

    agentic_concurrency.py estimate --model <ckpt_dir> --gpu <gpu> --tp <TP> --dp <DP>
    agentic_concurrency.py check <run_dir>

``estimate`` sizes from config.json, the weight size, the GPU and the service's TP x DP layout;
``check`` reads a run's ``shard_*/model_engine_metrics.jsonl`` to confirm no shard is saturated.
Not modeled: expert parallelism across DP replicas (treated as independent replicas) and
services spanning more than one node.
"""

import argparse
import glob
import json
import math
import os
import re
import struct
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
    kv_heads: int  # 0 for MLA, whose latent every TP rank caches in full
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
        "--weights-gb",
        type=float,
        help="weight size on GPU, all read every step; default: per tensor from the index",
    )
    e.add_argument("--gpu", choices=sorted(GPUS), required=True)
    e.add_argument("--hbm-gb", type=float, help="override HBM per GPU")
    e.add_argument("--bw-tbs", type=float, help="override HBM bandwidth per GPU")
    e.add_argument("--gpus-per-node", type=int, help="override GPUs per node")
    e.add_argument("--tp", type=int, required=True, help="service tensor_parallel_size")
    e.add_argument("--dp", type=int, required=True, help="service data_parallel_size")
    e.add_argument(
        "--kv-dtype",
        choices=["auto", "bf16", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2"],
        default="auto",
        help="the service's --kv-cache-dtype; auto: the model dtype",
    )
    e.add_argument("--total-concurrency", type=int, help="trials in flight across all shards")
    e.add_argument("--max-trial-slowdown", type=float, default=1.3, help="trial time vs light load")
    e.add_argument("--max-itl-ms", type=float, help="optional per-token latency cap")
    # Workload defaults: Terminal-Bench 2.1 with terminus-2 (mean per model call).
    e.add_argument(
        "--context-tokens", type=float, default=80e3, help="mean live context per session"
    )
    e.add_argument("--output-tokens-per-call", type=float, default=1300)
    e.add_argument(
        "--tokens-per-step", type=float, default=1.0, help="tokens per decode step; >1 with MTP"
    )
    e.add_argument(
        "--speculative-tokens", type=int, default=0, help="the service's num_speculative_tokens"
    )
    e.add_argument("--sandbox-seconds-per-call", type=float, default=20)
    # vLLM constants measured on GB300 TP1 engines (vLLM 0.29); recalibrate with `check`.
    e.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    e.add_argument("--step-floor-ms", type=float, default=5.0, help="per-step latency floor")
    e.add_argument(
        "--per-request-ms", type=float, default=1.0, help="min latency added per running request"
    )
    e.add_argument("--bw-efficiency", type=float, default=0.7)
    e.add_argument(
        "--max-running-per-engine",
        type=float,
        default=6,
        help="calibrated range; raise only to an ok `check` run's running_busiest_engine_p99",
    )
    e.add_argument("--json", action="store_true")
    c = sub.add_parser("check", help="summarize a run's vLLM load per shard")
    c.add_argument("run_dir")
    c.add_argument("--expected-shards", type=int, help="default: cluster.shards of the run")
    c.add_argument("--json", action="store_true")
    args = p.parse_args()
    out = estimate(args) if args.cmd == "estimate" else check(args.run_dir, args.expected_shards)
    print(json.dumps(out, indent=2) if args.json else format_report(out))


def estimate(args):
    """Return per-shard capacity and the deployment plan within the latency and memory limits."""
    cfg = json.load(open(os.path.join(args.model, "config.json")))
    kv_bytes = 1 if args.kv_dtype.startswith("fp8") else 2  # auto: the model's 16-bit dtype
    arch = read_arch(cfg, kv_bytes)
    if args.weights_gb:  # no per-tensor sizes: assume every weight is read each step
        weights, routed, lookup = args.weights_gb * 1e9, 0.0, 0.0
    else:
        weights, routed, lookup = weight_bytes(args.model)
    streamed = weights - routed - lookup  # read in full every decode step
    hbm, bw_tbs, gpus_per_node = GPUS[args.gpu]
    hbm, bw_tbs = args.hbm_gb or hbm, args.bw_tbs or bw_tbs
    gpus_per_node = args.gpus_per_node or gpus_per_node
    if args.tp * args.dp > gpus_per_node:
        sys.exit(f"TP{args.tp} x DP{args.dp} needs more than {gpus_per_node} GPUs per node")

    # Each TP rank caches its own KV heads; heads are replicated once TP exceeds them (all of
    # the MLA latent). Budget the engine as TP ranks that each hold that per-rank share.
    replication = args.tp if not arch.kv_heads else max(args.tp, arch.kv_heads) / arch.kv_heads
    ctx = args.context_tokens
    window = min(ctx, arch.window or ctx)
    session_kv = (ctx * arch.full_kv_bytes + window * arch.sliding_kv_bytes) * replication
    bw = args.tp * bw_tbs * 1e12 * args.bw_efficiency  # bytes/s per engine
    # Keep every live session's context cached; 5% of HBM for activations and CUDA graphs.
    free = args.tp * hbm * 1e9 * (args.gpu_memory_utilization - 0.05) - weights
    if free <= 0:
        sys.exit(f"weights ({weights / 1e9:.0f} GB) do not fit TP{args.tp} x {args.gpu}")
    mem_limit = int(free // session_kv)
    if mem_limit < 1:
        sys.exit("KV cache cannot hold one session's context; raise --tp or use an FP8 KV cache")

    def step_ms(running):
        # Each request verifies 1 + speculative tokens per step; each token routes on its own.
        tokens = max(running * (1 + args.speculative_tokens), 1)
        touched = 1 - (1 - arch.active_experts / arch.experts) ** tokens if arch.experts else 1
        weights_read = streamed + routed * touched
        return max(args.step_floor_ms, weights_read / bw * 1e3) + running * max(
            session_kv / bw * 1e3, args.per_request_ms
        )

    def call_seconds(running):
        decode_s = args.output_tokens_per_call / args.tokens_per_step * step_ms(running) / 1e3
        return decode_s + args.sandbox_seconds_per_call

    def plan_at(sessions):  # sessions per engine -> load (fixed point for running requests)
        running = sessions * 0.3
        for _ in range(100):
            running = (
                sessions
                * (call_seconds(running) - args.sandbox_seconds_per_call)
                / call_seconds(running)
            )
        return {
            "sessions_per_engine": sessions,
            "running_per_engine": running,
            "ms_per_token": step_ms(running) / args.tokens_per_step,
            "trial_slowdown": call_seconds(running) / call_seconds(1),
        }

    def violations(o):
        out = []
        if o["trial_slowdown"] > args.max_trial_slowdown:
            out.append("latency (--max-trial-slowdown)")
        if args.max_itl_ms and o["ms_per_token"] > args.max_itl_ms:
            out.append("latency (--max-itl-ms)")
        if o["running_per_engine"] > args.max_running_per_engine:
            out.append("calibrated range (--max-running-per-engine)")
        return out

    options = [plan_at(s) for s in range(1, mem_limit + 1)]
    ok = [o for o in options if not violations(o)]
    if not ok:
        sys.exit(
            f"no concurrency meets the limits; even 1 session per engine hits {violations(options[0])}"
        )
    cap = ok[-1]
    nxt = options[cap["sessions_per_engine"]] if cap is not options[-1] else None
    capacity = cap["sessions_per_engine"] * args.dp

    per_shard, shards = capacity, None
    if args.total_concurrency:
        shards = math.ceil(args.total_concurrency / capacity)
        per_shard = math.ceil(args.total_concurrency / shards)  # spread evenly across shards
    plan = options[math.ceil(per_shard / args.dp) - 1]
    out = {
        "model": args.model,
        "layout": f"{args.gpu}, TP{args.tp} x DP{args.dp} per node ({gpus_per_node} GPUs/node)",
        "weights_gb": round(weights / 1e9, 1),
        "kv_kib_per_token_per_engine": round(session_kv / ctx / 1024, 1),
        "memory_limit_sessions_per_engine": mem_limit,
        "light_load_ms_per_token": round(options[0]["ms_per_token"], 1),
        "max_sessions_per_engine": cap["sessions_per_engine"],
        "max_per_shard_concurrency": capacity,
        "limited_by": ", ".join(violations(nxt)) if nxt else "memory",
    }
    if shards:
        out["cluster_shards"] = shards
    out |= {
        "per_shard_concurrency": per_shard,
        "vllm_max_num_seqs": math.ceil(plan["sessions_per_engine"] / 8) * 8,
        "est_running_per_engine": round(plan["running_per_engine"], 1),
        "est_ms_per_token": round(plan["ms_per_token"], 1),
        "est_trial_slowdown": round(plan["trial_slowdown"], 2),
    }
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
    kv_heads = 0
    if t.get("kv_lora_rank"):  # MLA caches one compressed latent per token
        per_layer = (t["kv_lora_rank"] + t.get("qk_rope_head_dim", 0)) * kv_bytes
    else:
        head_dim = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
        kv_heads = t.get("num_key_value_heads", t["num_attention_heads"])
        per_layer = 2 * kv_heads * head_dim * kv_bytes

    experts = t.get("num_experts") or t.get("n_routed_experts") or t.get("num_local_experts") or 0
    active = t.get("num_experts_per_tok") or t.get("num_experts_per_token") or 0
    return Arch(
        full * per_layer,
        sliding * per_layer,
        t.get("sliding_window") or 0,
        kv_heads,
        experts,
        active,
    )


def weight_bytes(model_dir):
    """Weight bytes the server loads, from the safetensors headers: (total, routed experts, lookup).

    Lookup tensors (embedding tables, vision/audio towers) are not streamed every decode step;
    ``embed_tokens`` is when the checkpoint has no separate ``lm_head`` (tied embeddings).
    """
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        files = sorted(set(json.load(open(index))["weight_map"].values()))
        files = [os.path.join(model_dir, f) for f in files]
    else:
        files = glob.glob(os.path.join(model_dir, "*.safetensors"))
        if len(files) > 1:  # e.g. sharded and consolidated copies side by side
            sys.exit(f"several *.safetensors and no index in {model_dir}; pass --weights-gb")
    if not files:
        sys.exit(f"no *.safetensors in {model_dir}; pass --weights-gb")
    total = routed = lookup = embed_tokens = 0
    has_lm_head = False
    for path in files:
        with open(path, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            size = meta["data_offsets"][1] - meta["data_offsets"][0]
            total += size
            has_lm_head |= "lm_head" in name
            if ".experts." in name:  # routed; shared experts are named shared_expert(s)
                routed += size
            elif "embed_tokens" in name:
                embed_tokens += size
            elif any(k in name for k in ("embed", "visual", "vision", "audio")):
                lookup += size
    return total, routed, lookup + (embed_tokens if has_lm_head else 0)


METRIC = re.compile(r"^(vllm:[a-z_]+)(\{[^}]*\})?\s+([0-9.eE+-]+)", re.MULTILINE)
SATURATION_SERIES = (
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions_total",
)
COUNTERS = (
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:inter_token_latency_seconds_sum",
    "vllm:inter_token_latency_seconds_count",
    "vllm:num_preemptions_total",
)


def check(run_dir, expected_shards=None):
    """Per-shard vLLM load from model_engine_metrics.jsonl; unknown shards are reported as such."""
    expected_shards = expected_shards or configured_shards(run_dir)
    found = {
        os.path.basename(os.path.dirname(p)): p
        for p in glob.glob(os.path.join(run_dir, "shard_*", "model_engine_metrics.jsonl"))
    }
    names = sorted(set(found) | {f"shard_{i}" for i in range(expected_shards or 0)})
    if not names:
        sys.exit(f"no shard_*/model_engine_metrics.jsonl in {run_dir}")
    shards = {
        n: shard_load(found[n]) if n in found else {"verdict": "unknown: no metrics"} for n in names
    }
    saturated = [n for n, v in shards.items() if v["verdict"].startswith("saturated")]
    unknown = sum(v["verdict"].startswith("unknown") for v in shards.values())
    gaps = [f"{unknown} shard(s) unknown"] if unknown else []
    if not expected_shards:
        gaps.append("shard count unknown, pass --expected-shards")
    if saturated:  # actionable whatever the coverage
        verdict = f"saturated: {', '.join(saturated)}"
    else:
        verdict = f"incomplete: {'; '.join(gaps)}" if gaps else "complete"
    return {
        "run_dir": run_dir,
        "expected_shards": expected_shards,
        "verdict": verdict,
        "shards": shards,
    }


def shard_load(path):
    """Load statistics and a verdict for one shard's metrics file."""
    samples = []  # one {metric: {labels: value}} per scrape, in time order
    for line in open(path):
        try:
            text = json.loads(line).get("text") or ""
        except json.JSONDecodeError:
            continue
        scrape = {}
        for name, labels, v in METRIC.findall(text):
            scrape.setdefault(name, {})[labels] = float(v)
        if "vllm:num_requests_running" in scrape:
            samples.append(scrape)
    load = [
        s
        for s in samples
        if sum(s["vllm:num_requests_running"].values())
        + sum(s.get("vllm:num_requests_waiting", {}).values())
        > 0
    ]
    if not load:
        return {"verdict": "unknown: no load observed"}
    running = sorted(
        sum(s["vllm:num_requests_running"].values()) / len(s["vllm:num_requests_running"])
        for s in load
    )
    # Queue and KV stats cover only the scrapes that report them; unobserved is None, not 0.
    kv_m, wait_m = "vllm:kv_cache_usage_perc", "vllm:num_requests_waiting"
    kv = sorted(max(s[kv_m].values()) for s in load if kv_m in s)
    waiting = [sum(s[wait_m].values()) > 0 for s in load if wait_m in s]
    # Busiest engine per scrape: the load this setup has been seen to serve (calibrated range).
    busiest = sorted(max(s["vllm:num_requests_running"].values()) for s in load)
    # Thresholds apply to these unrounded values; the stats below are rounded for display.
    run_p95 = running[int(0.95 * (len(running) - 1))]
    wait_share = sum(waiting) / len(waiting) if waiting else None
    kv_p95 = kv[int(0.95 * (len(kv) - 1))] if kv else None
    c = counter_increases(samples, COUNTERS)
    drafts = c["vllm:spec_decode_num_drafts_total"]
    accepted = c["vllm:spec_decode_num_accepted_tokens_total"]
    itl_n = c["vllm:inter_token_latency_seconds_count"]
    stats = {
        "running_per_engine_mean": round(sum(running) / len(running), 2),
        "running_per_engine_p95": round(run_p95, 2),
        "running_busiest_engine_p99": busiest[int(0.99 * (len(busiest) - 1))],
        "waiting_share": None if wait_share is None else round(wait_share, 3),
        "kv_usage_p95": None if kv_p95 is None else round(kv_p95, 3),
        "preemptions": c["vllm:num_preemptions_total"],
        "itl_ms": round(1e3 * c["vllm:inter_token_latency_seconds_sum"] / itl_n, 1)
        if itl_n
        else None,
        # pass as `estimate --tokens-per-step` when speculative decoding (MTP) is on
        "tokens_per_step": round(1 + accepted / drafts, 2) if drafts else 1.0,
    }
    # Each loaded scrape must report every saturation series for every engine it reports
    # running for; a gap would otherwise pass as zero load, i.e. false headroom.
    missing = [
        m
        for m in SATURATION_SERIES
        if any(s["vllm:num_requests_running"].keys() - s.get(m, {}).keys() for s in load)
    ]
    if (wait_share or 0) > 0.05 or stats["preemptions"] > 0 or (kv_p95 or 0) > 0.8:
        stats["verdict"] = "saturated: lower per-shard concurrency"
    elif missing:
        stats["verdict"] = f"unknown: missing {', '.join(missing)}"
    elif run_p95 < 2 and kv_p95 < 0.3:
        stats["verdict"] = "headroom: rerun estimate before going denser"
    else:
        stats["verdict"] = "ok"
    return stats


def counter_increases(samples, names):
    """Increase of each counter since the server started, summed over its series.

    A drop in any counter series marks a server restart (auto-resume). Every counter then
    restarts from zero, so ratios such as accepted/drafts compare the same window.
    """
    totals, last = dict.fromkeys(names, 0.0), {}
    for s in samples:
        cur = {
            (name, labels): v
            for name, series in s.items()
            if name.endswith(("_total", "_sum", "_count"))
            for labels, v in series.items()
        }
        if any(v < last.get(k, v) for k, v in cur.items()):
            last = {}
        for (name, labels), v in cur.items():
            if name in totals:
                totals[name] += v - last.get((name, labels), 0.0)
        last |= cur
    return totals


def configured_shards(run_dir):
    """cluster.shards from the run's full_config.yaml, if present."""
    path = os.path.join(run_dir, "full_config.yaml")
    if not os.path.exists(path):
        return None
    m = re.search(r"^  shards:\s*(\d+)", open(path).read(), re.MULTILINE)
    return int(m.group(1)) if m else None


def format_report(out):
    """Render a result dict as `key: value` lines."""
    return "\n".join(
        f"{k}: {json.dumps(v)}" if isinstance(v, (dict, list)) else f"{k}: {v}"
        for k, v in out.items()
    )


if __name__ == "__main__":
    main()
