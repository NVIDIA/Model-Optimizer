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

Scope: recover the caller's fixed PTQ checkpoint, choosing the knobs below,
and return a pass or a miss; the caller changes the recipe. Benchmarks and
comparisons (`modelopt-evaluation`, `modelopt-launching-evals`,
`modelopt-compare-results`) run in their own sub-agents.

## Confirm the gap

Reuse validated, comparable BF16/PTQ results and the exact benchmark
configuration from preceding evaluation or recipe search; run missing,
invalid, or non-comparable baselines once and reuse them for every QAD run and
knob. Use the caller's benchmark suite; if it has no long-context benchmark,
recommend one instead of adding it. Stop if the PTQ already passes
([Pass](#run-policy)).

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
   scales) require TP=1; use PP for memory. If TP=1 does not fit and the
   model's bridge has no PP, report the checkpoint as infeasible for QAD on
   this topology; a dynamic-scale variant is a new PTQ candidate for the
   caller. With PP, balance stages to maximize iteration speed with
   `--num_layers_in_{first,last}_pipeline_stage` (the first and last stages
   also hold the embedding and output layer) and recompute only where memory
   needs it (`--recompute_num_layers_per_stage`). In the first job's
   allocation, time a few iterations of each candidate layout with short
   launches before the run starts, and keep the fastest. Give each timing
   launch a scratch `--output_dir`: `distill.py` resumes from
   `<output_dir>/checkpoints`, so a timing checkpoint there would become the
   run's starting point.

3. **Prepare the full capped dataset once.** Use suitable user-provided data, or
   copy `examples/megatron_bridge/data/nemotron-cascade-2-blend.yaml` as the
   default. Set the target tokenizer, workspace path, and `target_tokens` to
   `train_iters x GBS x sequence length` plus headroom for the holdout and
   packing, then materialize the randomly sampled subset before training. Pack
   the chosen sequence length; Megatron's `99,1,0` split creates the 1%
   validation holdout from the same data. Keep every source mixed across
   training, never ordered as a curriculum, so early stops see the whole blend.

   The pre-tokenized blend distills every token. The loss-mask options (all
   tokens, assistant tokens only, last turn) need the same conversations as
   chat data (`examples/dataset/MEGATRON_DATA_PREP.md`); compare them on the
   same chat data and packing.
4. **Check the training path before the first update:**
   - dropout is 0 in student and teacher;
   - teacher-vs-teacher KD is about 0 in the real launch (student set to the
     teacher);
   - a rendered training sample matches the served chat template, including the
     thinking block and end-of-turn token;
   - with packing, packed and per-sequence forwards match for both models (linear
     attention needs FLA >= 0.5.2);
   - with chat data, KL split by prompt and generated tokens shows where the
     loss sits.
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
| Global batch size | 128-256 packed 16K sequences (about 2-4M tokens per update) |
| Dataset | `nvidia/Nemotron-Cascade-2-SFT-Data` by default |
| Training validation | every 25 iterations on a fixed holdout of at least 32 packed sequences |
| Checkpoint interval | 50 iterations (saves at 50, 100, 150, 200); `--checkpoint_keep_last 2`; export each checkpoint to evaluate before it rotates out |
| Loss logging | every 10 iterations |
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
- Evaluate the knee first: the first save, from 50 on, whose validation
  improves on the previous save's by under 2%; export it as soon as it is
  known. Without a knee (validation still improving, or `--eval_iters 0`),
  evaluate the final save. KD loss does not rank checkpoints; judge by
  benchmarks alone. Between near ties, the benchmark most sensitive to
  quantization decides.
- At each evaluated checkpoint, first run the one to three benchmarks with the
  largest PTQ accuracy drops or length growth, or that failed in earlier
  loops. Run the rest of the suite once those are within run noise of their
  limits.
- Run noise is 2x the standard error of a benchmark's gap to BF16. For
  accuracy, pair per question when both sides score the same questions,
  otherwise use both sides' per-sample standard errors; for length, use the
  spread of per-run mean output lengths. Pool across runs once repeats exist.
  Repeat a benchmark only when its accuracy gap or length increase is within
  run noise of its limit, up to 8 runs per side; the compare-results run floors
  still apply before a Pass.
- Export each checkpoint to evaluate and pass the ptq skill's
  `references/checkpoint-validation.md` gate on it before evaluation. Run the
  serving canary on the run's first export only; later exports change only
  weights, so on those the gate passes without the canary: record its
  serving-canary row as `skipped; first export <path> passed`.
- At each evaluated checkpoint, decide:
  - **Pass:** every benchmark of the caller's suite is within the caller's
    accuracy threshold of BF16 (default 1 pp), each at its compare-results run
    floor (such as SciCode's 8 runs per side), and its mean output length
    (`response_stats.avg_completion_tokens` in NEL's
    `eval_factory_metrics.json`) is at most 10% above BF16's; shorter output is
    fine, and a larger increase does not pass. Missing length evidence is
    inconclusive, not a pass. Keep the checkpoint, cancel training, and stop.
  - **Close:** a failing benchmark is within run noise of its limit. Add
    repeats to resolve it, let training continue, and evaluate the next save;
    cancel training once a save drifts away in accuracy or length beyond run
    noise. Close at the final save is a near miss (see Knobs).
  - **Knee fails clearly:** evaluate the final save, then decide.
  - **Miss:** the final save fails too. Go to
    [Knobs and when to give up](#knobs-and-when-to-give-up).
- After a duration exit, resume the latest QAD checkpoint in the same output
  directory with unchanged prepared data paths/cache, seed, topology, optimizer,
  scheduler, iteration, and consumed-sample state; do not restart from PTQ.
- Report, per loop, the PTQ recipe and calibration, data sample, QAD settings,
  training topology, loss/state, checkpoints, and comparable BF16/PTQ/QAD
  results.

### Knobs and when to give up

Start with the default policy as the control. On a miss, first find out
whether a specific module causes the accuracy drop or the length growth, then
pick the next knob aimed at it and run it from the same PTQ checkpoint. On a
near miss, try small changes first: a little more training, a slightly
different LR, or a blend targeting the failing benchmark.

- **Loss mask:** all tokens or assistant tokens only; try both (step 3).
- **Freezing:** one module group, or every unquantized module.
  `--trainable_parameter_patterns` lists what trains. Under PP, `distill.py`
  requires each pattern to match on every pipeline stage, so select only
  modules inside every layer, not the embedding, the output layer, or a layer
  type that some stage lacks.
- **Data:** a blend matched to the failing benchmark, or teacher-generated
  answers.
- **Learning rate:** a small change of the peak LR, at most 2x (`5e-6` to
  `2e-5`).

Run at most three knob rounds, then one variant combining the knobs that each
helped. Compare each variant with the control at the final save, on scores
and lengths pooled over fresh runs. If no knob fixes it, decide whether that
module is too sensitive for its quantization or the recipe is compressed too
much overall.

Give up when the control, the knob rounds, and the combination all miss, or
when the QAD budget is spent.
Return the clear miss with the best checkpoint, its scores and lengths against
BF16 and PTQ, the failing benchmarks, and the sensitive module or the finding
that the recipe is compressed too much, so the caller can change the recipe.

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
