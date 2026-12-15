# Stage 2 — Review experiment logs

Analyze output logs from a pipeline run launched via `launch.py` or `slurm.py`, and
produce a pass/fail summary across all tasks. For a deep dive into one failing task,
go to `triage.md` instead.

## Step 0 — Find the experiment

Use the experiment ID from the launch output. Without it, list recent experiments on the
machine that ran `launch.py`, under `<home>`: `NEMORUN_HOME`, else the directory it ran
from (usually `tools/launcher`).

```bash
ls -td <home>/experiments/cicd/cicd_* | head -10
```

If there are none, ask the user for the ID. Each task logs to `<exp_dir>/<task>/`, and some
tasks write their own logs (such as `vllm_serve*.log`) to `/scratchspace`:

- **Slurm:** `<exp_dir>` is `<job_dir>/cicd/<exp_id>` on the launch's `SLURM_HOST`
  (`localhost` is the launching machine), and is also `/scratchspace`. `<job_dir>` is the
  launch's `job_dir=`, else `SLURM_JOB_DIR`, else `~/experiments` as expanded on the
  launching machine. If the host or path is unknown, ask the user. Each array task writes
  `sbatch_*.out` and `log-*.out`, and each requeue another `log-*.out`. The experiment's
  copy under `<home>` holds no logs.
- **Local Docker:** `<exp_dir>` is `<home>/experiments/cicd/<exp_id>`, with `log_*.out`.
  `/scratchspace` is `local_experiments/cicd/<exp_id>` in the directory `launch.py` ran from.

## Step 1 — Read all task logs

Tail each log and scan the whole file for Step 2's patterns, in one call on the logs'
host: directly if you are on it, else through `remote_run` (`common/remote-execution.md`).
For local Docker, add the `/scratchspace` directory to `find`:

```bash
find <exp_dir> -maxdepth 2 -type f \( -name 'sbatch_*.out' -o -name 'log[-_]*.out' -o -name '*.log' \) |
  sort | while read -r f; do echo "=== $f ==="; tail -200 "$f"; echo; done
```

## Step 2 — Analyze

For each task log, check:

- **Exit / cancellation**: `DUE TO TIME LIMIT`, `FAILED`, signal (e.g. `signal 15`)
- **Python exceptions / tracebacks**: the last exception is usually the root cause
- **CUDA errors**: OOM, NCCL timeout
- **Slurm state**: COMPLETED, FAILED, TIMEOUT, OUT_OF_MEMORY
- **Success indicators**: see *Success markers* in `../algorithms/<algorithm>.md` —
  each task has a specific log line that proves it worked

## Step 3 — Produce report

Output a structured markdown report:

### Summary

- Overall status: PASSED / FAILED / MIXED / PARTIAL
- Task breakdown: e.g. task_0 TIMEOUT, task_1 FAIL, task_2 skipped, task_3 skipped

### Task Results

For each task:

**Task N — \<name\>: PASS / FAIL / TIMEOUT**

- Key output: (e.g. "3277/3295 samples generated" or "Script not found")
- Error (if failed): quoted error message, max 10 lines
- Root cause: one-line diagnosis
- Suggested fix: actionable step

### Warnings

Non-fatal issues worth noting (near-OOM, tokenizer warnings, slow throughput).

## Step 4 — Suggest next steps

- If a task failed due to a known issue, suggest the fix and how to re-run from that
  task:

  ```bash
  uv run launch.py --yaml examples/<Org>/<Model>/<config>.yaml \
      pipeline.task_0.skip=true \
      --yes
  ```

- If the failure pattern looks new, suggest capturing it in the team's internal
  triage tracker, and use `triage.md` for a deeper diagnosis.
- If all tasks passed, move to `validate.md` to confirm the quality gate.

## Known benign patterns (do NOT mark as failures)

| Pattern | Explanation |
| --- | --- |
| vLLM server exit code 143 | SIGTERM — server was killed after queries completed. Expected. |
| `CANCELLED AT ... DUE TO TASK FAILURE` after `exit code: 0` | Slurm cleanup of worker nodes after the main task succeeded. |
| `destroy_process_group() was not called` | Benign PyTorch shutdown warning. |
| `tokenizer class ... not equal to the registered tokenizer class` | Harmless tokenizer mismatch warning. |
