---
name: modelopt-eval-guidance
description: NeMo Gym evaluations of a BF16 or quantized model - what ModelOpt adds before a run (getting Gym's skills, the serving record, benchmark choice, doom-loop detection) and how to judge its results (run validity, the headline metric, the published-score check, comparison rules). Use when a Gym evaluation is about to run and when Gym results are being judged.
license: Apache-2.0
---

# Evaluation Guidance for NeMo Gym

NeMo Gym's own skills configure, run, judge, export and analyze the evaluation; follow them for all of that. This skill
adds ModelOpt's layer: what the evaluation of a BF16 or quantized checkpoint needs before a run, and how to interpret
and verify its results. Where a file below says "the tool's reference", read
[running-with-gym.md](references/running-with-gym.md) for the run and the Gym skill that covers a duty, and
[interpreting-results.md](references/interpreting-results.md) for counts, metrics and MLflow names.

## What to read, and when

1. **Before the first run:** [running-with-gym.md](references/running-with-gym.md). Do not guess its name. It says
   where Gym's skills come from (do not improvise a run without them), which one covers each duty, the serving record
   ModelOpt writes, managed deployments, MLflow and publishing the eval config.
2. **When choosing benchmarks for a quantized checkpoint:**
   [quantization-benchmarks.md](references/quantization-benchmarks.md). A BF16 run takes the benchmarks the task names.
3. **When a model repeats itself until the token limit:** [doom-loops.md](references/doom-loops.md).
4. **After each run finishes, before any score is reported or compared:** [run-validity.md](references/run-validity.md),
   then [interpreting-results.md](references/interpreting-results.md). Take Gym's verdict: when it is not an accept,
   label the result incomplete or invalid, apply no delta gate, and return the findings;
   never report scores from an incomplete or invalid run. Report the timeout and output-limit counts for every run, and
   for both sides of a comparison as `modelopt-compare-results` asks.
5. **Before accepting a BF16 score, or a baseline for a baseline-versus-candidate comparison:**
   [external-baseline-check.md](references/external-baseline-check.md); for a comparison, then
   `modelopt-compare-results`.
