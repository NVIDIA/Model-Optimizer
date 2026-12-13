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

A run's headline in the tool's summary is `<agent>/mean/reward`, but for some benchmarks that is not the metric the vendor or NEL report. Compare like with like, on the metric's own scale (a signed index stays signed; do not rescale it), and say which metric you used:

| Benchmark | `mean/reward` is | The vendor and NEL headline | Gym metric to use for it |
|---|---|---|---|
| IFBench | the strict share of each prompt's instructions followed (Gym's default `grading_mode: fraction`), neither prompt-level number | prompt-level loose | `<agent>/mean/follow_all_instructions_loose` (a full run: `mean/reward` 74.7, prompt-level strict 71.1, loose 78.9; NEL 78.7 to 80.1, vendor 79.5) |
| SciCode | whole-problem accuracy | subtask accuracy | `<agent>/mean/subtask_accuracy` (a full run: problem 12.7 to 14.0, subtask 44.1 to 46.6, NEL subtask 44 to 49) |
| AA-LCR | the judged accuracy of the config that ran | depends on the config: `bench.yaml` uses the same Qwen 235B judge and dataset as NEL; the v1.1 files use a corrected dataset and a different judge and give a different number | the config you ran; do not compare v1.1 with NEL's score |

A baseline and its candidate always use the same metric, so a delta is unaffected; the choice matters when a score is compared with a vendor number or with another tool. So do the judge and user-simulator models, which two configs of the same benchmark can set differently: name them with the score.

## Doom loops

**To turn the detection on**, put the detector in the policy model's `sampling_overrides` (not `extra_body`, which
only supplies defaults that a request can replace):

```yaml
policy_model.responses_api_models.vllm_model.sampling_overrides:
  repetition_detection: {max_pattern_size: 256, min_pattern_size: 32, min_count: 3}
```

Larger sizes cut more escaped loops at more scheduler CPU; AA-LCR loops restate paragraphs up to about 4K tokens, so for AA-LCR alone use `max_pattern_size: 1024`.
Under the benchmark's `run` block of the submit document this key is the literal dotted mapping key. It is forced onto
every outbound request after the request body is merged. A forced-loop canary (vLLM 0.26) confirmed it end to end:
the engine stopped every request with `repetition_detected`, Gym recorded the native stop reason, normalized the
finish reason to `stop` (so no client remap is needed, unlike a client that rejects `repetition`), and counted
the stops. The saved model-call capture records the request before the override, so to see the engine-bound body
set `NEMO_GYM_VLLM_TRANSPORT_LOG` to a mounted path before submitting.

## MLflow

- Runs carry the tags the submission sets in `mlflow_run_tags`; for a baseline and candidate pair Gym's
  `add-model-eval-config` reference sets `precision` and a shared `pair_id`.
- The run summary score is the metric `<agent>/mean/reward` on a 0 to 1 scale (multiply by 100; on every checked run
  it equalled the run summary score). For a benchmark listed under "Which metric is the headline", report the metric
  named there instead. Token averages are `<agent>/mean/output_tokens`; sample counts are
  `coverage/expected` and `coverage/scored` (a re-export of saved rollouts writes `health/metric_coverage/expected`
  and `.../trials` instead); evaluation health is under `health/*` and `coverage/*`.
- One run is one benchmark of one submission, so a combined score averages equal-repeat runs, and the task status
  comes from the tool's verdict (a benchmark's run can be `FINISHED` while its submission failed overall).

## Publishing a run's eval config

Before the first run, ask the user whether they want the eval config published as a recipe for the model. If they do:

- In the run, mount working directories at neutral container paths (such as `/trial`); otherwise the container side of
  each mount keeps the host path and the leak check fails.
- After the accepted full runs, turn each benchmark's `resolved-config.yaml` (at the Gym job root), BF16 and quantized
  alike, into a public recipe with an installed redaction skill: one that turns a resolved Gym config into a public
  recipe and checks it for leaks. Do not redact by hand. If no such skill is installed, say so and do not publish.
- Put the output under `modelopt_recipes/models/<org>/<model_id>/eval/` as `<benchmark>-<precision>.yaml`, with one
  `FILL_IN.md`, only after the skill's leak check passes.
