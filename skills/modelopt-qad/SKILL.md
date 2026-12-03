---
name: modelopt-qad
description: >-
  Run explicitly requested ModelOpt Quantization-Aware Distillation (QAD) through
  Megatron Bridge (recommended) or Hugging Face Transformers to
  recover a measured BF16-to-PTQ accuracy gap.
  Use only when the user explicitly asks for QAD, including its topology, data
  preparation, launch, resume, checkpoint export, or recovery decisions.
---

# ModelOpt Quantization-Aware Distillation

QAD is expensive. Run it only when the user explicitly authorizes QAD for the
target model or run, with a loop or GPU-hour budget; ask for the budget when it
is missing. A Day-0, PTQ, evaluation, comparison, or recipe-search request
alone is not authorization to start QAD.
The authorization covers new recipes from a recipe search only when the user
says so.

## Confirm the gap

For both frameworks, reuse only validated, comparable BF16/PTQ results and
the exact benchmark configuration from preceding evaluation or recipe
search; run missing, invalid, or non-comparable baselines. Confirm the target
benchmarks and their context-length needs. Stop if the PTQ gap to BF16 is
already below 1%.

## Follow the supported workflow

Read `docs/source/guides/quantization_aware_training_and_distillation.rst`
for QAD background and framework selection.
Recommend Megatron Bridge for scalable training and its model-specific tutorials.
Choose the applicable tutorial from `examples/megatron_bridge/tutorials/README.md`.
Honor an explicit HF choice.

Use the common skill's `environment-setup.md` and `workspace-management.md`;
for Slurm, also read `slurm-setup.md` and, when remote, `remote-execution.md`.

Treat the example README and `--help` output as authoritative for mutable flags,
commands, containers, and checkpoint formats. Both frameworks can run on local
GPUs or Slurm; use the user's requested environment.

## Megatron Bridge execution and training policy

For Megatron Bridge, before constructing commands, read:

- `examples/megatron_bridge/README.md`, especially PTQ, data preparation, QAD,
  export, and Slurm usage
- `examples/megatron_bridge/{quantize.py,distill.py}` via `--help`

### Execute in this order

1. **Reproduce PTQ and verify compatibility.** In the target runtime, require
   `AutoBridge.can_handle()` for the target model and PTQ through `quantize.py`
   to succeed while preserving the exact preceding PTQ config or recipe:
   format, layer selection, calibration data/count, sequence length, and seed.
   A changed quantization setting is a new PTQ candidate and must be evaluated
   before QAD. In the master-rank `.quant_summary.txt`, require finite positive
   `amax` for enabled static quantizers; accept `dynamic`/format-defined `None`
   only when the recipe intends it. Treat the summary as rank-local under model
   parallelism.
2. **Choose topology explicitly.** Derive the smallest fitting node count and
   TP/PP/CP/EP from student and teacher architecture, the chosen sequence length,
   and available GPU memory. Prefer CP before TP for small long-context models;
   keep EP=1 for dense models and ETP=1 because the current `distill.py`
   workflow does not support expert tensor parallelism. For MoE require:

   - `DP = world_size / (TP * PP * CP)`
   - `EDP = world_size / (EP * PP)`
   - integral DP/EDP, `num_experts % EP == 0`, and
     `GBS % (MBS * DP) == 0`

   Static-block NVFP4 recipes require TP=1; use PP for memory. Where the bridge
   has no PP (Gemma-4 dense), use TP with dynamic NVFP4 block scales. Keep a
   multi-node job inside one NVL72 rack (`--segment`): cross-rack expert
   all-to-all can hang. With PP, balance
   stages with `--num_layers_in_{first,last}_pipeline_stage` (the first and last
   stages also hold the embedding and output layer) and recompute only where
   memory needs it (`--recompute_num_layers_per_stage`). In the first job's
   allocation, time a few iterations of each candidate layout with short
   launches before the run starts, and keep the fastest. Give each timing
   launch a scratch `--output_dir`: `distill.py` resumes from
   `<output_dir>/checkpoints`, so a timing checkpoint there would become the
   run's starting point.

3. **Prepare the full capped dataset once.** Use suitable user-provided data, or
   copy `examples/megatron_bridge/data/nemotron-cascade-2-blend.yaml` as the
   default. Set the target tokenizer and workspace path, then materialize the
   randomly sampled subset before training. Pack the chosen sequence length;
   Megatron's `99,1,0` split creates the 1% validation holdout from the same
   data. Keep every source mixed across training, never ordered as a
   curriculum, so early stops see the whole blend. The pre-tokenized blend
   distills every token; for the generated-token mask knob, feed the same
   conversations as chat `.jsonl` through `--sft --sft_hf_dataset` with
   `--sft_loss_mode assistant`.
4. **Check the training path before the first update.** Each item below has
   silently broken a QAD run:
   - dropout is 0 in student and teacher;
   - teacher-vs-teacher KD is about 0 in the real launch (student set to the
     teacher), since a bridge can copy student config onto the teacher;
   - a rendered training sample matches the served chat template, including the
     thinking block and end-of-turn token;
   - with packing, packed and per-sequence forwards match for both models (linear
     attention needs FLA >= 0.5.2);
   - a KL-by-role breakdown shows where the loss sits.
5. **Run and monitor QAD.** Run one training job at a time per QAD run;
   separate runs may train in parallel. Fold startup validation into the first
   job; do not submit separate GPU preflight jobs or split at recovery
   iterations. Let training continue while evaluating saved
   checkpoints, and cancel it when a stop condition below is met.

### Default training policy

| Setting | Default |
| --- | --- |
| Sequence length | 16384 packed; longer only when the target needs it |
| Peak / minimum LR | `1e-5` / `1e-6` |
| LR schedule | cosine |
| LR horizon (`train_iters`) | 200 iterations, 5 warmup |
| Global batch size | about 0.25-1M tokens per update (16-64 packed 16K sequences) |
| Dataset | `nvidia/Nemotron-Cascade-2-SFT-Data` by default |
| Materialized token budget | cover `train_iters` at the chosen length |
| Training validation | every 25 iterations; the same >= 32 holdout sequences each time, KL split by role |
| Checkpoint interval | 25 iterations; `--checkpoint_keep_last -1` (the default rotates) |
| Loss logging | every 10 iterations |
| Recovery benchmark | the last checkpoint (end of the LR decay), plus the knee if earlier |
| Slurm duration exit | 220 minutes for a 4-hour allocation |

### Run policy

- `train_iters` sets the cosine LR horizon, and `distill.py` stops training
  there. Leave `exit_interval` unset. A longer horizon or more tokens did not
  improve results on any model in `references/qad-evidence.md`.
- On Slurm, use initial step timing to chain only the jobs needed to reach
  `train_iters`.
- On Slurm, give all training jobs the same run-specific job name and
  `--dependency=singleton`; record job IDs and, on any stop, cancel pending jobs
  before the active job.
- Cancel on non-finite loss, repeated skipped iterations, or a sustained spike.
  A small PTQ gap can make validation rise up to ~50% right after warmup; flag a
  run still at or above its start at iteration 75, and stop one that rises at two
  consecutive evaluations after iteration 50.
- At each recovery checkpoint, first evaluate the one to three benchmarks with
  the largest PTQ drops or that failed in earlier loops. Run the remaining
  original PTQ suite at that checkpoint once the targeted benchmarks are within
  run noise of 1%, or after recovery beyond run noise.
- Evaluate the last checkpoint, plus the knee of the validation curve (the
  first point improving by under 2%, from iteration 50 on) when it is earlier.
  KD loss does not rank checkpoints: for W4A4, implementation noise is
  0.6-0.8x of the quantization KL, and knees can land in a transient where
  long-context length runs away. Judge by benchmarks alone; between near ties,
  the benchmark most sensitive to quantization decides.
- Run noise is 2x the standard error of a benchmark's gap to BF16: paired per
  question when both sides score the same questions, otherwise from both
  sides' per-sample standard errors, and pooled across runs once repeats
  exist. Repeat a benchmark only when its gap is within run noise of 1%, up to
  8 runs per side; the compare-results run floors still apply before a Pass.
- Export each checkpoint to evaluate and pass the ptq skill's
  `references/checkpoint-validation.md` gate on it before evaluation. Run the
  serving canary on the run's first export only; later exports change only
  weights, so on those the gate passes without the canary: record its
  serving-canary row as `skipped; first export <path> passed`.
- At each evaluated checkpoint, decide:
  - **Pass:** every benchmark of the full original PTQ suite is within 1% of
    BF16, each at its compare-results run floor (such as SciCode's 8 runs per
    side), and its mean reasoning length, paired per question, is within +10%
    of BF16 (+20% on long-context benchmarks such as AA-LCR). Keep the
    checkpoint and stop the run. QAD can add 20-100% length at flat accuracy,
    so keep a long-context benchmark in the suite.
  - **Miss:** the last checkpoint does not beat its own PTQ beyond run noise on
    a failing benchmark, or adds length past the gate. Go to the
    [recipe loop](#recipe-loop).
  - **Otherwise** evaluate the remaining planned checkpoint, then decide.
- After a duration exit, resume the latest QAD checkpoint in the same output
  directory with unchanged prepared data paths/cache, seed, topology, optimizer,
  scheduler, iteration, and consumed-sample state; do not restart from PTQ.
- Report, per loop, the PTQ recipe and calibration, data sample, QAD settings,
  training topology, loss/state, checkpoints, and comparable BF16/PTQ/QAD
  results.

### Recipe loop

Each run trains one PTQ recipe and differs from that recipe's control in one
QAD knob. Start from the best PTQ recipe of the preceding PTQ evaluation or
recipe search; its control uses the default policy. When GPUs allow, start
one-knob variants as separate runs alongside the control instead of waiting
for its miss. This loop chooses the QAD settings; the quant-recipe-search
skill chooses the next recipe from its outcome. Stop when the QAD budget is
spent and report the best result so far.

1. **On a miss, prefer a layout change.** Moving the failing module group to
   block FP8 through the quant-recipe-search skill usually costs less than more
   QAD, which shortened a verbose layout on only one of three models tried. Otherwise
   change one knob, in order: loss mask (all tokens vs generated tokens; which
   one wins is model-dependent), freezing the group that moved most or every
   unquantized module (`--trainable_parameter_patterns`), then a data blend
   matched to the failing benchmark. Do not raise the peak LR (3e-5 and 1e-4
   broke accuracy and length everywhere tried); longer `train_iters`, larger
   batches, and teacher-generated data brought no gain. Evidence:
   `references/qad-evidence.md`.
2. **Compare a knob with its control at the same checkpoints**, on benchmark
   scores and lengths pooled over fresh runs. A rejection holds only for that
   PTQ recipe: rerun the control when the recipe changes.
3. **End the loop on a recipe** with a pass, or with a clear miss once every
   knob has missed or as soon as QAD stays flat against PTQ or far from
   passing. Return the outcome, the best checkpoint, and its scores.

## Hugging Face execution and training policy

Before constructing commands, read `examples/llm_qat/README.md`, its
`ARGUMENTS.md`, selected training/dataset/Accelerate configs, and
`{quantize.py,train.py,export.py} --help`.
Follow its quantize → distill → export flow: the PTQ checkpoint is the student;
the original unquantized model is the teacher. Adapt the QAD training and
Accelerate configs to the model and budget.
Resolve tutorial-relative commands and config paths from `examples/llm_qat/`.
Use the HF tutorial's evaluation and checkpoint resume guidance.

Reuse the Bridge procedure's PTQ-recipe preservation and one-training-job-at-a-time
guidance. Apply the [Run policy](#run-policy)'s loss-stability and
benchmark-recovery stop conditions and report the same fields.
Use HF evaluation/checkpoint intervals; Bridge-specific topology, data defaults,
iteration thresholds, and Slurm job chaining are not HF requirements.
