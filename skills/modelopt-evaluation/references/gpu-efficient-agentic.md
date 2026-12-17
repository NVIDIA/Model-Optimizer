# GPU-efficient mode for agentic evals (nel-next)

Opt in only on request. Before launch, tell the user the estimated slowdown and that longer
trials can hit timeouts and change scores.

1. Turn on MTP unless the user opts out: if `config.json` sets `mtp_num_hidden_layers` or
   `num_nextn_predict_layers`, add `--speculative-config.method=mtp` and
   `--speculative-config.num_speculative_tokens=3` to the service `extra_args`. It speeds
   decoding without changing the sampling distribution. If the canary cannot load the MTP
   weights (some quantized exports drop them), remove both flags.
2. Start each shard's hardest tasks first. Stage the hook once, read-only, in a directory you own
   named by its hash, so the baseline, candidates and auto-resumes run one copy:

   ```bash
   F="$SKILL_DIR/scripts/nel_next_task_order/sitecustomize.py"; H=$(sha256sum "$F" | cut -c1-12)
   D=<lustre>/<user>/nel_next_task_order/$H; echo "$D"   # a parent only you can write
   ssh <login> mkdir -p "$D" && rsync --ignore-existing --chmod=F444 "$F" "<login>:$D/" && ssh <login> chmod 555 "$D"
   ```

   Python imports the staged bytes, not the skill's copy: before each submit or `eval resume`,
   check that `ssh <login> sha256sum "$D/sitecustomize.py"` starts with `$H`. Add the printed
   absolute path as `<D>:/opt/modelopt/nel_next_task_order:ro` to `cluster.container_mounts` and
   `PYTHONPATH: /opt/modelopt/nel_next_task_order`, `MODELOPT_NEL_TASK_ORDER: hardest_first` to
   `cluster.container_env`.
3. Estimate where the checkpoint is readable (stdlib only), with values from the resolved
   service and node pool; add `--kv-dtype` if the service sets `--kv-cache-dtype`:

   ```bash
   python3 "$SKILL_DIR/scripts/agentic_concurrency.py" estimate --model <ckpt_dir> \
     --gpu <target_gpu> --gpus-per-node <N> --tp <TP> --dp <DP> \
     --gpu-memory-utilization <U> --total-concurrency <trials in flight, all shards>
   ```

   It keeps every live session's context cached and picks the densest load within
   `--max-trial-slowdown` (default 1.3x) and `--max-running-per-engine` (default 6, the
   calibrated range), or exits if none fits. Raise that cap only up to the
   `running_busiest_engine_p99` of an `ok` `check` on the same GPU, vLLM version and model
   family. With MTP on, pass `--speculative-tokens 3`, and after the canary rerun it with
   `check`'s `tokens_per_step` as `--tokens-per-step`; until then the estimate is
   conservative. Defaults are Terminal-Bench 2.1 / terminus-2; for other workloads set
   `--context-tokens`, `--output-tokens-per-call` and `--sandbox-seconds-per-call`. Not
   modeled: multi-node services, and expert parallelism across DP replicas (sized as
   independent replicas).
4. Apply only if `cluster_shards` is below the config's `cluster.shards`: `cluster.shards` =
   `cluster_shards`; `max_concurrent` = `sandbox.concurrency` = `per_shard_concurrency`;
   replace any `--max-num-seqs` in the service `extra_args` with `vllm_max_num_seqs`. Check
   `shards x per_shard_concurrency` against the Fargate quota.
5. Check about 30 min into the full run, while load is at its peak:
   `python3 "$SKILL_DIR/scripts/agentic_concurrency.py" check <run_dir>`, where the metrics
   are readable. `saturated` (waiting in >5% of samples, preemptions, or KV p95 >80%): stop and
   relaunch with lower per-shard concurrency. `headroom`: before going denser, rerun step 3
   (with `check`'s `tokens_per_step` if MTP is on) and stay within its
   `max_per_shard_concurrency`. `incomplete`: a shard has no metrics or load yet (check
   again), reports `unknown: missing <metric>` (the server must export it), or the shard count
   is unknown (pass `--expected-shards`).
6. Comparisons: use the same shards, per-shard concurrency, MTP and task-order settings for
   the baseline and every candidate, and record them with the scores; trial speed changes
   timeout rates. A full run used hardest-first only if, in every shard, each attempt that ran
   trials logged `[modelopt task order] hardest first: …` (canaries never do); compare only runs
   that used the same order.
