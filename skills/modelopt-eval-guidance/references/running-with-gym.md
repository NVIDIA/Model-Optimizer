# Running an Evaluation with NeMo Gym

Read this before the first run. The Gym skills run the evaluation; this file says where they come from, which one
covers each duty, and what ModelOpt adds to the run. Names in brackets are the ones older Gym checkouts use.

## Getting the Gym skills

The Gym skills are not in this repository. They come from the NVIDIA-NeMo/Gym repository
(<https://github.com/NVIDIA-NeMo/Gym>): its `skills/` directory holds the evaluation skills below (older checkouts keep
them in `.agents/skills`). Copy or link those skill directories into the agent's skills directory, from the Gym
commit the evaluation runs. If they are missing, install them or ask the user to; if they cannot be installed, say so
instead of improvising a run.

## Which Gym skill covers what

| Duty | Gym skill |
|---|---|
| The model config: model card, sampling, parsers, context length; the output budget, repeats and score definition (the benchmark's); a quantized variant (the baseline's config plus the export's quantization fields, and the pairing tags `precision` and `pair_id`) | `nemo-gym-run-and-babysit-eval`, its reference `add-model-eval-config`, section 9 for a quantized variant (`add-model-eval-config`) |
| Submit, babysit, inspect and recover; the health verdict and what counts as an evaluation fault; what may change in an evaluation; the MLflow delivery check | `nemo-gym-run-and-babysit-eval` (`run-and-babysit-eval`) |
| Whether a difference is real or noise, whether two runs or a run and a published number are comparable, and why tasks fail | `nemo-gym-analyzing-results` (`nemo-gym-score-triage`) |

## The serving record of a new model or a quantized checkpoint is ours

Gym's `add-model-eval-config` takes the parsers, chat template and sampling from the model card, but the serving image
comes from the site and Gym does not check the serve flags against it. So before the first run, load
`modelopt-deployment`, write the serving record (step 5c: the vendor serving recipe, an image whose framework supports
the model, parallelism, parsers, chat template and the frontend check) and hand it to Gym for:

- **a model with no Gym eval config yet** (a new or Day 0 model, BF16 included): the record from the vendor recipe;
- **a checkpoint ModelOpt quantized:** its baseline's record plus an image that supports the format and the
  quantization and KV-cache flags from the checkpoint's `hf_quant_config.json`. ModelOpt produced the export, so its
  serving recipe is ours.

For a BF16 model that already has a Gym eval config, Gym's config stands; the record only cross-checks its resolved
settings.

## Tool-managed deployments

Evaluate through Gym's managed deployments. Evaluate an external or retained model-under-test endpoint only when the
user explicitly asks; a retained PTQ smoke server is not authorization to evaluate it.

## Doom-loop detection

Whether to turn it on is decided in [doom-loops.md](doom-loops.md). **To turn it on**, put the detector in the policy
model's `sampling_overrides` (not `extra_body`, which only supplies defaults that a request can replace):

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
- Put the run id of Gym's export of the results to MLflow, and its delivery state, in the handoff. Reading the results
  back is in [interpreting-results.md](interpreting-results.md).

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
