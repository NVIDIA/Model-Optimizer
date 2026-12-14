---
name: modelopt-qad
description: >-
  Run explicitly requested ModelOpt Quantization-Aware Distillation (QAD) through
  Megatron Bridge (recommended) or Hugging Face Transformers to
  recover a measured BF16-to-PTQ accuracy or reasoning-length gap of a given
  quantized checkpoint, or give up and report a miss.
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

Scope: one PTQ recipe and its quantized checkpoint, fixed by the caller (the
user or the quant-recipe-search skill). Recover it with the default run and a
few knobs, then return a pass or a clear miss; changing the recipe is the
caller's job. The training agent only trains, exports, and validates
checkpoints. Dispatch benchmark runs (`modelopt-evaluation`,
`modelopt-launching-evals`) and comparisons (`modelopt-compare-results`) to
their own sub-agents; the decisions below use their results.

## Confirm the gap

For both frameworks, reuse only validated, comparable BF16/PTQ results and
the exact benchmark configuration from preceding evaluation or recipe search;
run missing, invalid, or non-comparable baselines once, and reuse them for
every QAD run and knob. Confirm the target benchmarks and their context-length
needs. Stop if the PTQ already passes (the [Pass](#run-policy) rule below).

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

   Recipes with static NVFP4 block scales (stored by MSE, GPTQ, or learned
   scales) require TP=1; use PP for memory. If the model's bridge has no PP,
   use TP with dynamic NVFP4 block scales. With PP, balance stages to maximize
   iteration speed with `--num_layers_in_{first,last}_pipeline_stage` (the
   first and last stages also hold the embedding and output layer) and
   recompute only where memory needs it (`--recompute_num_layers_per_stage`).
   In the first job's allocation, time a few iterations of each candidate
   layout with short launches before the run starts, and keep the fastest. Give each timing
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
4. **Check the training path before the first update:**
   - dropout is 0 in student and teacher;
   - teacher-vs-teacher KD is about 0 in the real launch (student set to the
     teacher);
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
| Sequence length | 16384 packed; longer only when long-context benchmarks fail by several points |
| Peak / minimum LR | `1e-5` / `1e-6` |
| LR schedule | cosine |
| LR horizon (`train_iters`) | 200 iterations, 5 warmup |
| Global batch size | about 0.25-1M tokens per update (16-64 packed 16K sequences) |
| Dataset | `nvidia/Nemotron-Cascade-2-SFT-Data` by default |
| Materialized token budget | cover `train_iters` at the chosen length |
| Training validation | every 25 iterations on a fixed holdout of at least 32 packed sequences; log KL separately for prompt and generated tokens |
| Checkpoint interval | 50 iterations (saves at 50, 100, 150, 200); `--checkpoint_keep_last 2`, exporting the knee before it rotates out |
| Loss logging | every 10 iterations |
| Recovery benchmark | the knee first; the end of the LR decay if the knee fails |
| Slurm duration exit | 220 minutes for a 4-hour allocation |

### Run policy

- `train_iters` sets the cosine LR horizon, and `distill.py` stops training
  there. Leave `exit_interval` unset.
- On Slurm, use initial step timing to chain only the jobs needed to reach
  `train_iters`.
- On Slurm, give all training jobs the same run-specific job name and
  `--dependency=singleton`; record job IDs and, on any stop, cancel pending jobs
  before the active job.
- Cancel on non-finite loss, repeated skipped iterations, or a sustained spike.
  Validation can rise right after warmup when the PTQ gap is small; flag a run
  still at or above its start at iteration 75, and stop one that rises at two
  consecutive evaluations after iteration 50.
- At each recovery checkpoint, first evaluate the one to three benchmarks with
  the largest PTQ drops or that failed in earlier loops. Run the remaining
  original PTQ suite at that checkpoint once the targeted benchmarks are within
  run noise of 1%, or after recovery beyond run noise.
- Evaluate the knee first: the first saved iteration, from 50 on, whose
  validation improves on the previous save's by under 2%; export it as soon as
  it is known. If the knee fails, evaluate the last checkpoint (end of the LR
  decay). KD loss does not rank checkpoints; judge by benchmarks alone. Between
  near ties, the benchmark most sensitive to quantization decides.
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
    of BF16 on every benchmark, long-context ones included (aim for +5%); keep
    a long-context benchmark in the suite. Keep the checkpoint, cancel
    training, and stop.
  - **Close:** a failing benchmark is within run noise of the gate. Add
    repeats to resolve it, let training continue, and evaluate the next save;
    cancel training once a save drifts away in accuracy or length beyond run
    noise.
  - **Knee fails clearly:** evaluate the end of the LR decay, then decide.
  - **Miss:** the end of the LR decay fails too. Go to
    [Knobs and when to give up](#knobs-and-when-to-give-up).
- After a duration exit, resume the latest QAD checkpoint in the same output
  directory with unchanged prepared data paths/cache, seed, topology, optimizer,
  scheduler, iteration, and consumed-sample state; do not restart from PTQ.
- Report, per loop, the PTQ recipe and calibration, data sample, QAD settings,
  training topology, loss/state, checkpoints, and comparable BF16/PTQ/QAD
  results.

### Knobs and when to give up

Start with the default policy as the control. On a miss, pick the next knob
and run it from the same PTQ checkpoint. On a near miss, try small changes
first: a little more training, a slightly different LR, or a blend targeting
the failing benchmark.

- **Loss mask:** all tokens (pre-tokenized blend) or generated tokens only
  (chat `.jsonl`, `--sft_loss_mode assistant`).
- **Freezing** (`--trainable_parameter_patterns`): one module group, or every
  unquantized module.
- **Data:** a blend matched to the failing benchmark, or teacher-generated
  answers.
- **Learning rate:** a small change of the peak LR, at most 2x (`5e-6` to
  `2e-5`).

Run at most three knob rounds, then one variant combining the knobs that each
helped. Compare each variant with the control at the same checkpoints, on
benchmark scores and lengths pooled over fresh runs. If the knobs do not move
accuracy or length, find out whether something specific causes the drop or
the verbosity, or whether the recipe is simply compressed too much.

Give up when the control, the knob rounds, and the combination all miss, or
when the QAD budget is spent.
Return the clear miss with the best checkpoint, its scores and lengths against
BF16 and PTQ, the failing benchmarks, and that finding, so the caller can
change the recipe.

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
