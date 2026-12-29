# Comparing NEL runs

- **Evaluation skills:** `modelopt-evaluation` and `modelopt-launching-evals` create, run and verify a missing run.
- **Fetching runs from MLflow:** the `modelopt-accessing-mlflow` skill (NEL conventions) fetches configs and
  artifacts for NEL runs.
- **Run validity:** also apply evaluation Step 9, "Verify completed evaluation run", and the NEL policy in
  `modelopt-evaluation/references/run-validation.md`, before comparing scores.
- **Baseline check and timeout accounting:** the **External Baseline Sanity Check** and the timeout and
  output-limit accounting in `modelopt-evaluation/references/run-validation.md`.
- **Score field:** the matching task recipe's **Score Extraction** section
  (`modelopt-evaluation/recipes/tasks/<task>.md`).
- **SciCode:** one score is one submission with `num_repeats: 1`, as the NEL recipe
  `modelopt-evaluation/recipes/tasks/aa/scicode.md` runs it; run at least 8 per side.

## Day 0 and recipe search verbosity

Before computing verbosity, write `thresholds.verbosity_fraction` and every
required task to `comparison.json`. Use the NEL task name as the key.
Each `benchmarks.<task>.validated_runs` maps `baseline` and `candidate` to
the exact invocation IDs and absolute NEL job directories used for accuracy.
Use `nel info <invocation_id>` to match jobs to tasks. When copying indexed
jobs, include `artifacts/run_config.yml` for the job-specific `config.type`.

```json
{
  "baseline": {"b123": "/runs/b123.0"},
  "candidate": {"c456": "/runs/2026-12-29_120000-c456/simple_evals.gpqa"}
}
```

Run the [verbosity gate](../../../modelopt-day0-release/scripts/gate_verbosity.py)
from the repository root for the full suite:

```bash
python skills/modelopt-day0-release/scripts/gate_verbosity.py --report "$comparison_json"
```

Exit codes follow the other gates: `0` pass, `1` the gate failed or evidence was
incomplete, `2` it could not read its input.
For `2`, pass `--report` alone and check `comparison.json` for valid JSON,
`benchmarks` and `thresholds.verbosity_fraction`. For `1`, inspect `per_task`.
For `not_comparable`, check job paths, task names and sample counts.
Under `<invocation_id>/` or `<timestamp>-<invocation_id>/`, `ns_gpqa.0` identifies
`ns_gpqa`. A copied `<invocation_id>.<job_index>` needs `run_config.yml` or
a single task in `metadata.yaml` or `config.yml`. A suite-wide task list cannot
identify the job. Resolve conflicting names before comparing.

Read `response_stats.avg_completion_tokens` from each task's
`artifacts/eval_factory_metrics.json`. Do **not** use the `reasoning.*` fields:
`reasoning.*_tokens` are always `0` (only the reasoning/content split is missing)
and the `*_words` siblings are a proxy that can disagree with the gate — one task
read +6.10% FAIL in words and +1.32% PASS in tokens.

The gate is two-sided; a large drop in output length is also a change.

Two filters are mandatory: same reasoning effort and complete runs only.
Select matched reasoning effort when validating the invocations for the report.
All validated runs must be within 1% of the largest `successful_count` that
**both** sides can match (exact equality would make one dropped sample
unmeasurable). If matching would discard any validated run, report mode marks
the task `not_comparable` instead of computing a delta on a truncated subset.

Tasks sharing no sample count are `not_comparable`, not a delta. Means under
~1000 tokens carry a `short_output_warning` — read absolute counts there.

Merge `per_task` results into both reports and convert fractional deltas to
percentages. Report missing or truncated measurements as inconclusive and
include any confirmed failures on other tasks.
