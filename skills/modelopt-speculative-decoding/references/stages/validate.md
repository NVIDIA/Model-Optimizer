# Stage 4 — Validate a completed run

Verify that a pipeline run completed successfully end-to-end and meets its quality
gate.

## Step 0 — Identify the experiment

Find the experiment and its logs as in `review-logs.md` Step 0.

## Step 1 — Check task outcomes

Every task in the YAML must have run, succeeded and left its output. Decide from the
scheduler's final state (on Slurm, `sacct`: only `COMPLETED` with exit `0:0` passes;
locally, `nemo experiment status <id>`), not from the log; the log, read as in
`review-logs.md`, explains a failure. A task still `PENDING` with reason
`DependencyNeverSatisfied` never ran because an earlier task failed: do not wait for it.

A clean exit is not always a pass, and a failed task's own result says why:

- `common/specdec/vllm_smoke_test.sh` writes `pass` and `stage` to `SMOKE_JSON` when set
  (otherwise read its log). Before concluding vLLM cannot serve the target, rule out a
  `SERVER_TIMEOUT` too short for its size, serve flags it needs that the training example
  sets (`SERVE_EXTRA_ARGS` such as `--trust-remote-code`, `SERVE_MAX_MODEL_LEN`,
  `SERVE_BLOCK_SIZE`; the script takes the same `SERVE_*` variables) and, with
  `DRAFT_MODEL` set, a missing export.
- `common/vllm/query.sh` exits 0 even when `query.py` fails: its data is complete only
  when every shard has its `.jsonl` and `.done` marker, and the shard count and the markers'
  `rows` total match what the task was set to produce. `query.py` lowers the shard count for
  small datasets, so count from the output, not the arguments. Report the markers' `saved`,
  `no_response` and `length_limited` totals; over 10% `length_limited` fails (raise
  `--max-tokens` and rerun into a new `--save` directory). With
  `--thinking-switch template`, check that every saved row's `chat_template_kwargs` holds
  the intended `enable_thinking`.

Check each task's expected output (*Success markers* in `../algorithms/<algorithm>.md`)
on the filesystem, not in the log: a missing or empty artifact fails validation whatever
the log says. If the cluster is unreachable, fall back to log evidence and say so in the
report.

If any task failed, go to `triage.md` instead.

## Step 2 — Check training

In the training log, the loss should fall and never be NaN, and the run should reach its
planned number of steps. Where the run has a regression gate (`check_regression.py`),
confirm its `=== Regression Check (` block is in the log, since it runs with
`|| true`. Never report the training pipeline's own acceptance rate for Domino or DSpark:
it runs the backbone without their head.

For a streaming run, also check `EAGLE_CAPTURE_IDS`: a wrong id caps acceptance length
without any error. It must equal the recipe's layer ids (`target_layer_ids`, or EAGLE3's
`eagle_aux_hidden_state_layer_ids`; if unset, the defaults from `build_target_layer_ids`
in `modeling_dflash.py` or `default_eagle_aux_layer_ids` in `hf_eagle.py`), each plus 1,
then the target's `num_hidden_layers`. That last id may be omitted only when
`data.final_aux_is_base_hidden` is `true` and the run trains on hard targets: the last
plane is also the distillation teacher, so self-logit distillation needs the final layer.

## Step 3 — Check acceptance length

Read *Quality gate* in `../algorithms/<algorithm>.md` first: it names the metric and
threshold, if any. Benchmark tasks exit 0 whatever the acceptance length: read it from
the output and compare it with the threshold yourself. A DSpark drafter's acceptance
length comes from serving the export on vLLM. From `tools/launcher`, run
`HF_MODEL_CKPT=<target> common/specdec_bench/quick_check.sh --engine VLLM
--speculative_algorithm DSPARK --draft_model_dir <export> --block_size <the drafter's>`,
plus a dataset flag (`--mtbench`, `--random_isl` or `--specbench`).
Domino has no acceptance evaluation yet, so its gate is Step 2's regression check.

Compare the target layers the engine captures with each drafter's trained layers. For
offline training, those are the dump's, not the recipe's: from a vLLM dump, the ids its
log prints after `Extracting hidden states from layers`, less the last (the final
output), in vLLM's numbering; from an HF or TensorRT-LLM dump, its `--aux-layers` as
`resolve_aux_layers` in `collect_hidden_states/common.py` resolves it. Otherwise they are
the recipe's layer ids from Step 2 (not `EAGLE_CAPTURE_IDS`) or, for a drafter trained
elsewhere, those in its config. Compare them in one numbering; vLLM numbers layers one
higher than ModelOpt. Engines capture layers in layer order, so a DFlash-family drafter
trained online, which reads them in its ids' order, also needs ascending ids. Read the
engine's layers from its serving log (vLLM:
`Using Eagle3 auxiliary layers from config: (…)`, or `from model: (…)` when it used its
default) or from the setting that fixes them (TensorRT-LLM: `eagle3_layers_to_capture`).
If either side cannot be established, report the check `unverified`. For EAGLE3, vLLM and
TensorRT-LLM ignore the nested `eagle_config.eagle_aux_hidden_state_layer_ids` that
ModelOpt exports, so on a mismatch set the trained layers explicitly and re-run:

- **vLLM:** copy the export, add a top-level `eagle_aux_hidden_state_layer_ids` in vLLM's
  numbering to the copy's `config.json`, and pass the copy as `--draft_model_dir`.
- **TensorRT-LLM:** set `engine_args.eagle3_layers_to_capture`, in ModelOpt's numbering,
  in the `--runtime_params` YAML.

When comparing two drafters, their acceptance lengths are comparable only if their
benchmark tasks differ in no setting but the drafter: path, algorithm and its block size
or draft length, and output directory. Diff the benchmark tasks only (`job_name` and the
quantization task may differ), with `<<global_vars.*>>` and CLI overrides resolved, since
the target model often comes from `global_vars`. Quote the `diff` in the report; any other
setting difference voids the comparison, so fix it and re-run.

Report each drafter's training thinking mode (`on`, `off`, `mixed` or `unknown`) and its
source: the card, or its training rows' `chat_template_kwargs`. Never infer it from the
benchmark's default. A mismatch does not void the comparison but may lower that drafter's
acceptance length, and any target set from it. Also report each drafter's total output
tokens; greedy outputs can differ between drafters.

## Step 4 — Produce validation report

```markdown
## Speculative Decoding Pipeline Validation Report

**Experiment:** <exp_dir>
**Model:** <model_name>
**Algorithm:** <algorithm>
**Date:** <date>
**Pipeline config:** <yaml_path>

### Task Status
| Task | Name | Status | Evidence |
|------|------|--------|----------|
| <n> | <task name> | PASS/FAIL/TIMEOUT | <artifact checked on disk, or log only> |

### Training
- Final loss: X.XX; steps: N of N planned
- Regression check: PASS/FAIL/not set
- Capture ids: match/mismatch (streaming)

### Acceptance Length
- <benchmark>: X.XX (threshold: <threshold>) — PASS/FAIL
- Captured layers, per drafter: <used, and where read> vs <trained> —
  match/mismatch/unverified
- Matched settings: <diff> (when comparing two drafters)
- Per drafter (when comparing): output tokens; training thinking mode and its source vs
  the benchmark's

### Overall: PASS / FAIL
<one-line summary>
```

Add one row per task the config ran.

## Step 5 — Suggest next steps

**If PASS:**

- Record the verified result (and checkpoint path) in the team's internal triage
  tracker
- This model is now a candidate to add as a launcher example in a dedicated PR

**If FAIL:** for a failed training or acceptance-length check, diagnose the run-specific
cause (loss curve, data volume and quality, capture ids, draft capacity,
hyperparameters) and suggest a fix for it, not a generic checklist.
