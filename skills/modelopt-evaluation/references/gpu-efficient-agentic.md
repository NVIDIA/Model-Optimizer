# GPU-efficient mode for agentic evals (nel-next)

Puts more trials on each shard and lowers `cluster.shards`, so fewer GPU nodes serve the same
trials. Opt in only on request. Before launch, tell the user the estimated slowdown and that
longer trials can hit timeouts and change scores.

## Steps

1. Estimate (stdlib only; run where the checkpoint is readable), with `--tp`/`--dp` from the
   service's `tensor_parallel_size`/`data_parallel_size` and the run's GPU:

   ```bash
   python3 "$SKILL_DIR/scripts/agentic_concurrency.py" estimate --model <ckpt_dir> \
     --gpu <target_gpu> --tp <TP> --dp <DP> --total-concurrency <trials in flight, all shards>
   ```

   It reads `config.json` (attention layout, KV heads, MLA, MoE) and the indexed weights,
   keeps every live session's context cached, and picks the densest load whose trial time
   stays within `--max-trial-slowdown` (default 1.3x) of light load, capped at
   `--max-running-per-engine` (default 6, the calibrated range); it exits if no density
   meets the limits. With speculative decoding (MTP), pass `--tokens-per-step` from the
   canary's `check` output; without it the estimate is conservative. Workload defaults are
   Terminal-Bench 2.1 / terminus-2 means; for another benchmark or an unusually terse or
   verbose model, set `--context-tokens`, `--output-tokens-per-call` and
   `--sandbox-seconds-per-call`. Not modeled: services spanning several nodes, and expert
   parallelism across DP replicas (sized as independent replicas).
2. Apply only if `cluster_shards` is below the config's current `cluster.shards`:
   `cluster.shards` = `cluster_shards`; `max_concurrent` = `sandbox.concurrency` =
   `per_shard_concurrency`; replace any `--max-num-seqs` in the service `extra_args` with
   `vllm_max_num_seqs`. Check `shards x per_shard_concurrency` against the Fargate quota.
3. Verify about 30 min into the full run:
   `python3 "$SKILL_DIR/scripts/agentic_concurrency.py" check <run_dir>`, where the run's
   metrics are readable. `saturated` (requests waiting in >5% of samples, preemptions, or
   KV p95 >80%): stop and relaunch with lower per-shard concurrency. `headroom`: the next
   run can go higher. `incomplete` means a shard has no metrics or load yet: check again.
   Judge load from the first ~30 min: with no backlog of trials, load drains as trials finish.
4. Comparisons: use the same shards and per-shard concurrency for the baseline and every
   candidate, and record them with the scores; trial speed changes timeout rates.
