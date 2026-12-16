# GPU-efficient mode for agentic evals (nel-next)

Opt in only on request. Before launch, tell the user the estimated slowdown and that longer
trials can hit timeouts and change scores.

1. Estimate where the checkpoint is readable (stdlib only), with values from the resolved
   service and node pool; add `--kv-dtype` if the service sets `--kv-cache-dtype`:

   ```bash
   python3 "$SKILL_DIR/scripts/agentic_concurrency.py" estimate --model <ckpt_dir> \
     --gpu <target_gpu> --gpus-per-node <N> --tp <TP> --dp <DP> \
     --gpu-memory-utilization <U> --total-concurrency <trials in flight, all shards>
   ```

   It keeps every live session's context cached and picks the densest load within
   `--max-trial-slowdown` (default 1.3x) and `--max-running-per-engine` (default 6, the
   calibrated range), or exits if none fits. With MTP, pass the canary's `check`
   `tokens_per_step` as `--tokens-per-step`; without it the estimate is conservative. Defaults
   are Terminal-Bench 2.1 / terminus-2; for other workloads set `--context-tokens`,
   `--output-tokens-per-call` and `--sandbox-seconds-per-call`. Not modeled: multi-node
   services, and expert parallelism across DP replicas (sized as independent replicas).
2. Apply only if `cluster_shards` is below the config's `cluster.shards`: `cluster.shards` =
   `cluster_shards`; `max_concurrent` = `sandbox.concurrency` = `per_shard_concurrency`;
   replace any `--max-num-seqs` in the service `extra_args` with `vllm_max_num_seqs`. Check
   `shards x per_shard_concurrency` against the Fargate quota.
3. Check about 30 min into the full run, while load is at its peak:
   `python3 "$SKILL_DIR/scripts/agentic_concurrency.py" check <run_dir>`, where the metrics
   are readable. `saturated` (waiting in >5% of samples, preemptions, or KV p95 >80%): stop and
   relaunch with lower per-shard concurrency. `headroom`: before going denser, rerun step 1
   (with `check`'s `tokens_per_step` if MTP is on) and stay within its
   `max_per_shard_concurrency`. `incomplete`: a shard has no metrics or load yet, or the shard
   count is unknown (pass `--expected-shards`); check again.
4. Comparisons: use the same shards and per-shard concurrency for the baseline and every
   candidate, and record them with the scores; trial speed changes timeout rates.
