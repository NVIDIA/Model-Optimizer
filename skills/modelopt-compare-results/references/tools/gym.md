# Comparing NeMo Gym runs

- **Score field:** the run summary score (the run's MLflow `<agent>/mean/reward`, on a 0 to 1 scale), except for a
  benchmark whose headline is another metric (IFBench, SciCode, AA-Omniscience; see `modelopt-eval-guidance`,
  `references/tools/gym.md`, "Which metric is the headline"): use that metric on both sides.
- **Run validity:** take the tool's own verdict (see `modelopt-eval-guidance`, `references/tools/gym.md` and
  `references/run-validity.md`, which also lists the metrics and tags to read from MLflow).
- **Baseline check and timeout accounting:** `modelopt-eval-guidance`, `references/external-baseline-check.md` and the
  "Timeout and output-limit accounting" section of `references/run-validity.md`.
- **Real difference or noise, and a baseline that misses its published score:** the `nemo-gym-analyzing-results`
  skill (`nemo-gym-score-triage` in older Gym checkouts).
- **SciCode:** one score is one submission's aggregate, however many repeats it holds; at least 8 per side need 8
  submissions. A single eight-repeat submission gives a point estimate with its uncertainty unavailable.
