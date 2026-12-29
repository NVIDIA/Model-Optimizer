---
name: modelopt-compare-results
description: Establish baseline-vs-candidate evaluation plans, delegate missing evaluations, compare validated results, and decide quantization feasibility. Use when the user asks to compare baseline vs quantized runs, explain an accuracy drop/regression, verify whether a quantized checkpoint is acceptable, or compare evaluation outputs (from result files or MLflow). Do NOT use for generic single-model evaluation without comparison intent (use the evaluation tool's own skills), live evaluation status/debugging (use the tool's own skills), or generic MLflow browsing without a comparison goal (use modelopt-accessing-mlflow).
license: Apache-2.0
---

# Compare Results

Use this to plan and complete a baseline-vs-candidate comparison. The baseline
is the reference checkpoint, and the candidate is the checkpoint whose accuracy
change is being measured, typically a further quantized version of the baseline.

## Workflow

1. Establish the candidate checkpoint/run and the matching baseline. Infer the
   baseline from the PTQ source model/checkpoint in the workspace or config used
   to create the candidate. If it cannot be inferred, ask the user for the
   baseline checkpoint or an existing baseline invocation/run path.
2. If a required baseline or candidate evaluation is missing, delegate it through
   the evaluation skills of the same tool as the run you have (its reference under
   `references/tools/` names them), to create, run, and verify it. The companion evaluation
   config should match benchmark versions, task configs, serving args, token
   limits, dataset setup, credentials, cluster, and container as closely as
   possible; change only the model/checkpoint and checkpoint-specific serving or
   quantization flags. The two precisions' model cards may publish different sampling:
   use one setting for both sides and record it.
3. Fetch the baseline and candidate task list, configs, score artifacts, and
   logs. If the user provides MLflow runs or invocation IDs, fetch
   configs and artifacts, and the metrics and tags to use, as the tool's reference in
   `references/tools/` says.
4. Confirm each run passed the tool's own validity step (its reference under
   `references/tools/` says where) before comparing scores. If a run has no verdict
   yet, run that step; if it does not pass, report the run as incomplete or invalid
   and compute no delta.
5. For each task, use the score field the evaluation tool defines for the benchmark:
   the tool's reference under `references/tools/` says where it is.
6. Use the tool's baseline check (its reference under `references/tools/` says where) to
   perform the **External Baseline Sanity Check**. Record each source URL, protocol
   difference, and task status before applying the candidate-delta gate. A
   failed baseline blocks a success verdict; correct and rerun it first. If no
   credible comparable reference exists, label the baseline externally
   unverified rather than claiming the check passed, then continue using the
   validated measured baseline.
7. Follow [Assess results](references/assess-results.md) to compute deltas and
   uncertainty; mark unavailable uncertainty explicitly.
8. Report comparability, external baseline sanity, and quantized-feasibility
   verdicts before interpreting the delta as model quality. For Day 0 and recipe search, apply the
   [checkpoint assessment](#checkpoint-assessment). For standalone comparisons
   without a supplied threshold, report feasibility as inconclusive.

## Checkpoint assessment

For Day 0 and recipe search, check both metrics per benchmark. Unless overridden:

- **Accuracy** — allow a 1 percentage point drop from BF16/FP16. Use the
  [delta confidence interval](references/assess-results.md). **Within margin**
  passes, **Substantial regression** fails, and other outcomes are inconclusive.
- **Verbosity** — allow up to ±5% change in mean completion tokens on complete
  runs with matched reasoning effort. Missing or incompatible data or a zero
  baseline make this check inconclusive.

Accept only if every benchmark passes both checks. Reject on any confirmed
failure. Otherwise report inconclusive.

## Comparability Checklist

Before treating a baseline-vs-quantized delta as a model quality result, verify
the validated runs are comparable:

1. Prompt text, system prompt, chat template, and rendered messages match.
2. Task name, benchmark version, dataset split, container, harness, and task
   fragment match.
3. Generation settings match, including temperature, top_p, top_k, max tokens,
   stop strings, repetition detection, chat-template kwargs, reasoning
   mode/budget, and task-specific overrides.
4. Reasoning traces are enabled, disabled, parsed, stripped, or ignored
   consistently between runs.
5. The number of evaluated and scored samples/repeats matches for each task and
   split.
6. Judge-backed or simulator-backed tasks use the same judge/user model,
   endpoint class, prompt, and scoring config.
7. The same accuracy metric and score field is used for both runs.
8. Timeout policies, effective limits, and failure scoring/exclusions match.
   Apply the tool's **Timeout and Output-Limit Accounting** (its reference says where) to
   both runs; matching limits alone cannot
   rule out serving-speed effects on scores.
9. **Baseline precision matches the gate.** A `<1pp vs BF16` gate requires a true
   full-precision (BF16) baseline. Many models ship *natively quantized* (e.g.
   INT4 `W4A16` or block-wise FP8) with no BF16 release — a quant-to-quant
   comparison against the released precision (e.g. INT4 vs NVFP4, as for
   Kimi-K2.6) is still a valid result. **State which precision the baseline is**
   and apply only an acceptance criterion explicitly defined for that precision.
   If the requested gate is relative to BF16 and no BF16 baseline is available,
   report that gate as inconclusive; do not reinterpret it as an FP8/INT4 gate.

For SciCode, require **at least 8 independent scores per side** and compare the two
means; the tool's reference under `references/tools/` says what one score is. Fewer
than 8 valid scores on a side is `INDETERMINATE`, not a delta.

If any item differs, either rerun with matched settings or label the result as
not an apples-to-apples quantization comparison.

These checks compare the baseline and candidate to each other. The tool's external
baseline check separately tests whether the baseline's absolute score is credible; both guards
must be reported.

## Report Format

For Day 0 and recipe search, the evaluator writes `comparison.json` and a
matching `comparison.md` table in the candidate workspace under a directory
unique to the compared runs. Pass both paths through the parent to recipe
search when applicable. Record checkpoint and run IDs, baseline precision,
thresholds, overall verdict and reasons. Key the `benchmarks` object by task.
Include one row per required task, even when
evidence is missing (JSON `null` with reason).

Show each side's mean accuracy ± **2SE** (twice the retry-level SE) and mean
completion tokens. Include signed accuracy change in pp, its 95% CI, signed
verbosity change in %, both assessments and reasons. Assess accuracy using the delta CI.

All comparisons include baseline and candidate identifiers and the following.

- Per-task metric path, baseline and candidate scores with SEs, signed loss
  (`Candidate - Baseline` for accuracy; negative is worse), confidence intervals
  and method, sample/run counts, and an Assessment column.
  Mark unavailable uncertainty explicitly; keep the assessment concise, not a
  statistics tutorial.
- Per-task external reference score, source URL, known protocol differences,
  percentage-point difference, and sanity status (`verified`, `failed`, or
  `externally unverified`).
- Comparability status for prompt/template, generation settings, sample counts,
  reasoning handling, judge/simulator setup, and score field.
- Per-task timeout and output-limit counts/rates for both runs, explicit
  denominators, telemetry coverage, effective limits, and unresolved effects on
  the score. Unknown accounting or unresolved infrastructure effects prevent an
  `acceptable` quantization-feasibility verdict.
- Comparability verdict: comparable, not comparable, or inconclusive.
- Quantization feasibility verdict: acceptable, not acceptable, or inconclusive.
  Never report `acceptable` when external baseline sanity failed. An externally
  unverified baseline does not block `acceptable`; apply the candidate-delta
  gate and report the missing external corroboration.
