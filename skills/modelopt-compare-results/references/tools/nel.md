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
- **Day 0 and recipe search verbosity:** before computing verbosity, write
  `thresholds.verbosity_fraction` and every required task to `comparison.json`.
  Use the NEL task name as the key. Each `benchmarks.<task>.validated_runs` maps `baseline` and `candidate` to
  the exact invocation IDs and absolute NEL job directories used for accuracy,
  with matching reasoning effort. For example:

  ```json
  {
    "baseline": {"b123": "/runs/b123.0"},
    "candidate": {"c456": "/runs/c456/simple_evals.gpqa"}
  }
  ```

  Run [gate_verbosity.py](../../../modelopt-day0-release/scripts/gate_verbosity.py)
  with `--report <comparison.json>` only. It reads `response_stats.avg_completion_tokens`
  from each job's `artifacts/eval_factory_metrics.json`. Never substitute reasoning
  tokens, word counts or other invocations.
- Merge `per_task` results into the report. Missing metrics or a comparison that
  would discard validated runs (1% `successful_count` matching tolerance) are
  inconclusive. Report the reason and any confirmed failures on other tasks.
  Flag short outputs and convert fractional deltas to percentages.
- **SciCode:** one score is one submission with `num_repeats: 1`, as the NEL recipe
  `modelopt-evaluation/recipes/tasks/aa/scicode.md` runs it; run at least 8 per side.
