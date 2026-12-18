# Interpreting NeMo Gym Results

Read this after [run-validity.md](run-validity.md): only an accepted run's scores are read and compared.

## Per-side counts for the comparison

Take them from the inspect's `gate_task`: response failures (`truncated`, `empty`, `malformed`), trial failures by
cause (`timeout` among them), `repetition_stops` (the model's own loops, scored) and `trial_counts` (`unobserved`
trials are unknown, not healthy).

## Which metric is the headline

A run's headline in the tool's summary is `<agent>/mean/reward`, but for some benchmarks that is not the metric the
vendor or NEL report. Report the metric below, on its own scale, and say which one you used:

| Benchmark | `mean/reward` is | The vendor and NEL headline | Gym metric to use for it |
|---|---|---|---|
| IFBench | the strict share of each prompt's instructions followed (Gym's default `grading_mode: fraction`) | prompt-level loose | `<agent>/mean/follow_all_instructions_loose` |
| SciCode | whole-problem accuracy | subtask accuracy | `<agent>/subtask_accuracy`, pooled over every subtask of every repeat (Gym's own headline); `mean/subtask_accuracy` weights each problem attempt equally and reads about 1 point lower, so never mix the two |
| AA-Omniscience | the share of correct answers | the signed Omniscience index (−100 to 100) | `<agent>/pass@1[avg-of-<k>]/judge_omni_index`, kept signed; do not rescale it to 0–100 |
| AA-LCR | the judged accuracy of the config that ran | depends on the config: `bench.yaml` uses the same Qwen 235B judge and dataset as NEL; the v1.1 files use a corrected dataset and a different judge | the config you ran; do not compare v1.1 with NEL's score |

Use the same metric, aggregated the same way, on both sides of a comparison and for the published-score check: a
different metric gives a different delta on the same runs. Name the judge and user-simulator models with the score,
since two configs of one benchmark can set them differently.

To compare with a NEL score, some benchmarks need a particular config:

| Benchmark | Comparable with NEL | Not comparable |
|---|---|---|
| LiveCodeBench v6 | `benchmarks/livecodebench/v6_2408_2505/config.yaml` with NEL's repeats (8) | `cascade.yaml`: a different prompt, for vendor numbers that used it |
| Tau2-Bench Telecom | NEL's user simulator, Qwen3-235B-A22B-Instruct | the config's default GPT simulator |
| HLE | the same external judge model on both sides | the plain config, which judges with the policy model |
| MMMU-Pro | none: Gym runs the screenshot and image-plus-text formats 3 times each (10,380 attempts), NEL the screenshot format once (1,730) | compare only with a Gym run or a vendor number from the same protocol |
| SWE-bench Pro | none: each recipe under Gym's `benchmarks/swebench/pro/` runs its own agent (`opencode.yaml` OpenCode), NEL's playbook OpenHands | compare only with a Gym run of the same recipe file at the same Gym commit, or a published number from the same agent |

## Reading results from MLflow

- The run summary score is the metric `<agent>/mean/reward` on a 0 to 1 scale (multiply by 100; on every checked run
  it equalled the run summary score). For a benchmark listed under "Which metric is the headline", report the metric
  named there instead. Token averages are `<agent>/mean/output_tokens`; sample counts are
  `coverage/expected` and `coverage/scored` (a re-export of saved rollouts writes `health/metric_coverage/expected`
  and `.../trials` instead); evaluation health is under `health/*` and `coverage/*`.
- Combine runs and take the task status as "Reading results from MLflow" in
  [run-validity.md](run-validity.md) says.
