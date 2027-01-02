# Nemotron 3.5 Super QAOPD

This recipe distills
[NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)
using a frozen BF16 teacher, a quantized trainable student and real
mixed-precision vLLM rollout.

[qaopd.yaml](qaopd.yaml) inherits the [common QAOPD settings](../../qaopd.yaml).
[sources.lock.json](sources.lock.json) contains the model revision, OpenMDW 1.1
license and pinned public dataset sources. These select this recipe's example
inputs; other models and prepared datasets can use the shared QAOPD entrypoint.

## Setup

Follow the shared [container setup](../../README.md#setup), then activate its
environment and select this recipe:

```bash
source /opt/qaopd/env.sh
cd "$NEMO_RL_HOME"
export QAOPD_RECIPE="$QAOPD_EXAMPLE_DIR/recipes/nemotron_super_3_5"
export QAOPD_CONFIG="$QAOPD_RECIPE/qaopd.yaml"
export QAOPD_NODES=4
export GPUS_PER_NODE=4
export NCCL_PXN_DISABLE=1
```

Validate the recipe before downloading weights or allocating GPUs:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" --validate-only
```

## Prepare the model and data

Download the model at the revision recorded beside this guide:

```bash
model_id=$(jq -r '.model.id' "$QAOPD_RECIPE/sources.lock.json")
revision=$(jq -r '.model.revision' "$QAOPD_RECIPE/sources.lock.json")
uv run --locked --no-sync hf download "$model_id" \
  --revision "$revision" --local-dir "$QAOPD_MODEL"
python "$QAOPD_EXAMPLE_DIR/prepare_data.py" \
  --sources "$QAOPD_RECIPE/sources.lock.json" --output-dir "$QAOPD_DATA_DIR"
```

The prompt blend covers math, science, code, chat and structured outputs.
Its source weights and licenses are recorded in this recipe's manifest.
The shared helper removes the final reference answer, preserves earlier context
and creates disjoint training/held-out splits with prompt-only calibration data.

## Prepare PTQ and train

Use the shared [Megatron PTQ workflow](../../README.md#generate-the-ptq-student-checkpoint)
with [quantization.yaml](quantization.yaml). Its unquantized native source must
encode the intended model settings and PTQ parallel layout. The QAOPD recipe uses
TP=2, EP=8 and no MTP layers; keep the checkpoint architecture and quantizers
compatible with those settings.

The development integration tested below requires the shared PTQ work in
[PR #3871](https://github.com/NVIDIA/Model-Optimizer/pull/3871) and
[PR #3872](https://github.com/NVIDIA/Model-Optimizer/pull/3872), plus draft support
for native model overrides and text calibration through Super's inner language
model. Native HF import also disables unused gradient-accumulation fusion in
environments without APEX. These shared/native changes remain unmerged;
released-container qualification is pending.

After PTQ completes, on a compatible Ray cluster run:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG"
```

For Slurm, use the [common launcher](../../README.md#slurm) after generating
PTQ. Forward `NCCL_PXN_DISABLE` into every NeMo RL node container.

The defaults run one update. To exercise rollout after an optimizer update and
save a checkpoint after two consecutive updates:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" \
  distillation.max_num_steps=2 distillation.max_num_epochs=2
```

For a longer run, raise `distillation.max_num_steps` and
`distillation.max_num_epochs`. When continuing an existing checkpoint, follow
the [native resume instructions](../../README.md#resume) to retain its scheduler
settings.

## Model settings

The shared precision map is in [quantization.yaml](quantization.yaml): NVFP4 experts, FP8
projections/head and protected BF16 modules.

Native real export does not carry internal attention BMM quantizers. The YAML
comments describe the QDQ-only alternative. Teacher/student use TP=2 and EP=8;
four TP=4 rollout replicas time-share the 4-node × 4-GPU allocation through native
offload. This layout is not a measured hardware minimum.

## Functional verification

A development integration completed shared native PTQ, one real-NVFP4 QAOPD
update, then a fresh-process native resume to step 2 with PTQ skipped.
The initial PTQ and step-1 checkpoint files remained unchanged during resume.

| Setting or result | Value |
| --- | --- |
| Hardware | 16 GB300 GPUs across 4 nodes |
| Total context / maximum generated tokens | 2,048 / 128 |
| Prompts per update | 8 |
| Distillation loss, initial / resumed update | 0.0214 / 0.0190 |
| Update time, initial / resumed update | 512 s / 467 s, including native checkpoint saving |
| Optimizer / scheduler progress | Adam step 1 → 2; scheduler samples 8 → 16 |
| Dataloader progress | 8 → 16 consumed prompts; no overlap between updates |
| Checkpoints | Native steps 1 and 2; optimizer, scheduler, ModelOpt, RNG and dataloader state verified |
| Checkpoint storage for this layout | About 1.45 TB per checkpoint, including optimizer state |

Runtime logs selected real NVFP4 W4A4 expert kernels and recorded CUDA graph
capture. Nsight profiling was disabled, so graph replay was not independently
verified. Inputs were text-only. These are functional smoke results, not an
accuracy benchmark, a hardware minimum or a long-run memory test.

The PTQ producer used native Megatron-LM
`5a423b6aa3d113d94b8e2134d2a43ad8b98a11a9`, including Python 3.13 checkpoint
metadata support, with the draft HF-import change described above. The shared
PTQ stack was tested at `21077d60cdfec6d2eb2f577b44d6539ab3075f06` with the
draft Super calibration/model-override additions.

The tested setup used the containing ModelOpt checkout, NeMo RL
`e8558b9b6fac78c2479b8b423be991eabc18f1f9`, Megatron Bridge
`0.9.0+c9451327`, Megatron Core `0.22.0+d6679f488`, vLLM `0.35.0`, Ray `2.58.0`
and Python `3.13.14`. PyTorch was `2.13.0+cu130` for the teacher/student workers
and `2.14.0+cu130` for the driver/rollout workers. These record the tested setup;
the installer does not enforce these source revisions.
