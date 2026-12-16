# GPU-efficient mode for agentic evals (nel-next)

**Use only when the user asks** to cut GPU nodes or GPU-hours for an agentic run
(Terminal-Bench 2.x, SWE-bench). Otherwise keep the recipe's concurrency and shards.

An agent session calls the model only between sandbox commands, so at recipe concurrency
each GPU runs a few requests and idles, worst in each shard's tail. This mode puts more
trials on each shard and lowers `cluster.shards`, so fewer nodes serve the same trials.

**It increases latency.** More concurrent requests per GPU raise per-token latency, so
every trial runs longer: more sandbox time, a later finish, and more trials near the agent
time limit, which can change scores. Tell the user the estimated slowdown before applying.

## Steps

1. Estimate (stdlib only; run where the checkpoint is readable):

   ```bash
   python3 "$SKILL_DIR/scripts/agentic_concurrency.py" estimate --model <ckpt_dir> --gpu GB300 \
     --total-concurrency <trials in flight across all shards> [--tp <TP>]
   ```

   It reads `config.json` (attention layout, KV heads, MLA, MoE) and the weight size,
   keeps every live session's context cached, and picks the densest load whose trial time
   stays within `--max-trial-slowdown` (default 1.3x) of light load, capped at
   `--max-running-per-gpu` (default 6, the calibrated range). With speculative decoding
   (MTP), pass `--tokens-per-step` from the canary's `check` output; without it the
   estimate is conservative. Workload defaults are Terminal-Bench 2.1 / terminus-2 means;
   for another benchmark or an unusually terse or verbose model, set `--context-tokens`,
   `--output-tokens-per-call` and `--sandbox-seconds-per-call`.
2. Apply: `cluster.shards` = `cluster_shards`; `max_concurrent` = `sandbox.concurrency`
   = `per_shard_concurrency`; add `--max-num-seqs=<vllm_max_num_seqs>` to the service
   `extra_args`. Check `shards x per_shard_concurrency` against the Fargate quota.
3. Verify about 30 min into the full run: `agentic_concurrency.py check <run_dir>`.
   `saturated` (requests waiting in >5% of samples, preemptions, or KV p95 >80%): stop and
   relaunch with lower per-shard concurrency. `headroom`: the next run can go higher.
   Judge load from the first ~30 min: with no backlog of trials, load drains as trials finish.
4. Comparisons: use the same shards and per-shard concurrency for the baseline and every
   candidate, and record them with the scores; trial speed changes timeout rates.
