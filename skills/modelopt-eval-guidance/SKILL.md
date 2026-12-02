---
name: modelopt-eval-guidance
description: Start here for any accuracy evaluation of a model, BF16 or quantized - it says which tool runs it and where that tool's skills come from, then what ModelOpt adds when NeMo Gym evaluates a checkpoint - the required check of a score against its published one, the run-validity and limit counts, the doom-loop decision, and for a quantized checkpoint which quantization-sensitive benchmarks to run, the serving recipe of the export and what the baseline-versus-candidate comparison needs from each run. Use it next to the Gym evaluation skills whenever a model, baseline or candidate is evaluated through Gym; Gym composes the config, runs the evaluation and judges its health.
license: Apache-2.0
---

# Evaluation Guidance

NeMo Gym's own skills run the evaluation: the config (model card, sampling, output budget, repeats, and a quantized
variant's config), submit, babysit, recover, the health verdict, the MLflow export and the analysis of a score. Follow
them for all of that. This skill holds only what Gym does not carry: what ModelOpt adds to the evaluation of a BF16 or
quantized checkpoint and to a baseline-versus-candidate comparison.

## Start here: the tool and its skills

1. **The tool** is the one the user or task names; when none is named, take the default in
   [references/tools/index.md](references/tools/index.md). When the index says that tool does not use this guidance,
   load the skills it names there and stop reading here: they are self-contained.
2. **For NeMo Gym, check that Gym's evaluation skills are installed.** The index names them and where they come from.
   If they are missing, install them or ask the user to; do not improvise a run without them.
3. **For a checkpoint that ModelOpt quantized,** the serving record comes before the first run (see the rules below).

## What to read, in order

0. **First, the Gym reference file** ([references/tools/gym.md](references/tools/gym.md); the index is
   [references/tools/index.md](references/tools/index.md)). Do not guess its name. It names the Gym skill that covers
   each duty and the Gym facts the files below need.
1. **When choosing benchmarks for a quantized checkpoint:**
   [quantization-benchmarks.md](references/quantization-benchmarks.md). A BF16 run takes the benchmarks the task names.
2. **When a model repeats itself until the token limit:** [doom-loops.md](references/doom-loops.md).
3. **After each run finishes, before any score is reported or compared:** [run-validity.md](references/run-validity.md)
   (take Gym's verdict; report the limit counts).
4. **Before accepting a BF16 score, or a baseline for a baseline-versus-candidate comparison:**
   [external-baseline-check.md](references/external-baseline-check.md); for a comparison, then
   `modelopt-compare-results`.

## Rules for every Gym evaluation

- **The serving record of a quantized checkpoint is ours.** Gym serves a quantized export with its baseline's config
  plus the quantization fields from the export's serving recipe, which the export's producer owns. ModelOpt produced
  the export, so before its first run load `modelopt-deployment`, write the serving record (step 5c: an image that
  supports the format, and the quantization and KV-cache flags from the checkpoint's `hf_quant_config.json`) and hand
  it to Gym. For a BF16 baseline, Gym's own deployment stands.
- **Tool-managed deployments.** Evaluate through Gym's managed deployments. Evaluate an external or retained
  model-under-test endpoint only when the user explicitly asks; a retained PTQ smoke server is not authorization to
  evaluate it.
- **Never report scores from an incomplete or invalid run.** When Gym's verdict is not an accept, label the result
  incomplete or invalid, apply no delta gate, and return the findings (see [run-validity.md](references/run-validity.md)).
- **MLflow.** Put the run id of Gym's export of the results to MLflow, and its delivery state, in the handoff.
- **Report timeout and output-limit counts** for every run, and for both sides of a comparison as
  `modelopt-compare-results` asks.
