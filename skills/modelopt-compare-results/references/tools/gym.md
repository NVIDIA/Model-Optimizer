# Comparing NeMo Gym runs

- **Evaluation skills:** Gym's own skills with `modelopt-eval-guidance` create, run and verify a missing run.
- **Score field:** the run summary score (the run's MLflow `<agent>/mean/reward`, on a 0 to 1 scale), except for a
  benchmark whose headline is another metric (IFBench, SciCode, AA-Omniscience; see `modelopt-eval-guidance`,
  `references/interpreting-results.md`, "Which metric is the headline"): use that metric on both sides.
- **Run validity:** take the tool's own verdict (see `modelopt-eval-guidance`, `references/run-validity.md`, then
  `references/interpreting-results.md`, which also lists the metrics to read from MLflow).
- **Baseline check and timeout accounting:** `modelopt-eval-guidance`, `references/external-baseline-check.md` and the
  "Timeout and output-limit accounting" section of `references/run-validity.md`.
- **Real difference or noise, and a baseline that misses its published score:** the `nemo-gym-analyzing-results`
  skill (`nemo-gym-score-triage` in older Gym checkouts).
- **Day 0 and recipe search verbosity:** read MLflow `<agent>/mean/output_tokens`
  for the same validated, `FINISHED` runs used for accuracy. Check `coverage/scored`
  against `coverage/expected` (for re-exports, `health/metric_coverage/trials`
  against `health/metric_coverage/expected`). Require complete, matching coverage
  and reasoning effort on both sides. Average equal-repeat run means as in
  `modelopt-eval-guidance/references/run-validity.md`. Missing metrics, partial
  coverage or unmatched repeats leave the task inconclusive.
- **SciCode:** one score is one submission's aggregate, however many repeats it holds; at least 8 per side need 8
  submissions. A single eight-repeat submission gives a point estimate with its uncertainty unavailable.
