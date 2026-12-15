# NeMo Gym

The Gym skills run the evaluation; this file says which one covers each duty and holds the Gym facts this guidance
needs that the Gym skills do not give. Names in brackets are the ones older Gym checkouts use.

## Which Gym skill covers what

| Duty | Gym skill |
|---|---|
| The model config: model card, sampling, parsers, context length; the output budget, repeats and score definition (the benchmark's); a quantized variant (the baseline's config plus the export's quantization fields, and the pairing tags `precision` and `pair_id`) | `nemo-gym-run-and-babysit-eval`, its reference `add-model-eval-config`, section 9 for a quantized variant (`add-model-eval-config`) |
| Submit, babysit, inspect and recover; the health verdict and what counts as an evaluation fault; what may change in an evaluation; the MLflow delivery check | `nemo-gym-run-and-babysit-eval` (`run-and-babysit-eval`) |
| Whether a difference is real or noise, whether two runs or a run and a published number are comparable, and why tasks fail | `nemo-gym-analyzing-results` (`nemo-gym-score-triage`) |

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

## Doom loops

**To turn the detection on**, put the detector in the policy model's `sampling_overrides` (not `extra_body`, which
only supplies defaults that a request can replace):

```yaml
policy_model.responses_api_models.vllm_model.sampling_overrides:
  repetition_detection: {max_pattern_size: 256, min_pattern_size: 32, min_count: 3}
```

Larger sizes cut more escaped loops at more scheduler CPU. AA-LCR loops restate paragraphs up to about 4K tokens; for
AA-LCR alone use `max_pattern_size: 1024`, which stops loops of up to 1024 tokens and lets longer ones run to the output
limit. Raise it further only if the user accepts the CPU cost (about 1 ms per request per decode step at 4096).
Under the benchmark's `run` block of the submit document this key is the literal dotted mapping key. It is forced onto
every outbound request after the request body is merged; a stopped loop ends with finish reason `stop`, its native stop
reason `repetition_detected` is recorded, and the stops are counted. The saved model-call capture records the request
before the override, so to see the engine-bound body set `NEMO_GYM_VLLM_TRANSPORT_LOG` to a mounted path before
submitting.

## MLflow

- Runs carry the tags the submission sets in `mlflow_run_tags`; for a baseline and candidate pair Gym's
  `add-model-eval-config` reference sets `precision` and a shared `pair_id`.
- The run summary score is the metric `<agent>/mean/reward` on a 0 to 1 scale (multiply by 100; on every checked run
  it equalled the run summary score). For a benchmark listed under "Which metric is the headline", report the metric
  named there instead. Token averages are `<agent>/mean/output_tokens`; sample counts are
  `coverage/expected` and `coverage/scored` (a re-export of saved rollouts writes `health/metric_coverage/expected`
  and `.../trials` instead); evaluation health is under `health/*` and `coverage/*`.
- Combine runs and take the task status as "Reading results from MLflow" in
  [run-validity.md](../run-validity.md) says.

## Publishing a run's eval config

The user-facing agent asks the user before the first run whether to publish the eval config as a recipe for the model,
and gives a delegated evaluator the answer up front. A delegated evaluator does not ask or publish: it sets up the
mounts and returns the resolved configs to its parent. If the answer is yes:

- In the run, mount working directories at neutral container paths (such as `/trial`); otherwise the container side of
  each mount keeps the host path and the leak check fails.
- After the accepted full runs, turn each benchmark's `resolved-config.yaml` (at the Gym job root), BF16 and quantized
  alike, into a public recipe with an installed redaction skill: one that turns a resolved Gym config into a public
  recipe and checks it for leaks. Do not redact by hand. If no such skill is installed, say so and do not publish.
- Put the output under `modelopt_recipes/models/<org>/<model_id>/eval/` as `<benchmark>-<precision>.yaml`, with one
  `FILL_IN.md`, only after the skill's leak check passes.
