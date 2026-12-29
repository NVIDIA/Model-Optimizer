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
- **Day 0 and recipe search verbosity:** run the [verbosity gate](../../../modelopt-day0-release/scripts/gate_verbosity.py)
  with `--baseline <root> --candidate <root> --glob 'eval_*' --threshold <fraction>`
  and `--exclude` for mismatched reasoning tiers. Read `response_stats.avg_completion_tokens`
  from `artifacts/eval_factory_metrics.json`. Check per-task coverage and harvest diagnostics
  even on exit 0. Flag short outputs and truncated comparisons. Never substitute reasoning
  tokens or word counts.
- **SciCode:** one score is one submission with `num_repeats: 1`, as the NEL recipe
  `modelopt-evaluation/recipes/tasks/aa/scicode.md` runs it; run at least 8 per side.
