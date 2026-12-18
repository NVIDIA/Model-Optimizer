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

Run the shared [PTQ command](../../README.md#generate-the-ptq-student-checkpoint)
across this recipe's 4-node × 4-GPU allocation. It saves the trainable student
under `$QAOPD_PTQ_CHECKPOINT/iter_0000000`. Calibration uses the inner language
model; the full checkpoint retains protected BF16 vision/audio modules.
The PTQ and training stages use the same mixed-precision map from this recipe.

After PTQ completes, on a compatible Ray cluster run:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG"
```

For Slurm, the [common launcher](../../README.md#slurm) runs PTQ followed by
QAOPD in one allocation using this recipe's allocation variables.
Add `NCCL_PXN_DISABLE` to `--container-env` for both
stages so its explicit value reaches every node container.

The defaults run one update. To exercise rollout after an optimizer update and
save a checkpoint after two consecutive updates:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" \
  distillation.max_num_steps=2 distillation.max_num_epochs=2
```

For a longer run, raise
`distillation.max_num_steps` and `distillation.max_num_epochs` while
preserving the same model, data, precision, topology and output directory.

## Model settings

The full precision map is in [qaopd.yaml](qaopd.yaml): NVFP4 experts, FP8
projections/head and protected BF16 modules.

Native real export does not carry internal attention BMM quantizers. The YAML
comments describe the QDQ-only alternative. Teacher/student use TP=2 and EP=8;
four TP=4 rollout replicas time-share the 4-node × 4-GPU allocation through native
offload. This layout is not a measured hardware minimum.

## Smoke-test result

Fresh PTQ checkpoint generation followed by QAOPD completed two consecutive
updates in the prebuilt container, with no runtime package installation.
The two-update command above exercises rollout after the first optimizer update.

| Setting or result | Value |
| --- | --- |
| Hardware | 16 GB300 GPUs across 4 nodes |
| Total context / maximum generated tokens | 2,048 / 128 |
| Prompts per update | 8 |
| Distillation loss, updates 1 / 2 | 0.0190 / 0.0141 |
| Update time, updates 1 / 2 | 500 s / 391 s, including native checkpoint saving |
| Total allocation time, including PTQ and startup | 40 min 47 s |
| Checkpoints | Native steps 1 and 2; optimizer, ModelOpt, RNG and dataloader state present |

The baked image also completed the default one-update recipe, including fresh
PTQ, in 34 min 58 s with distillation loss 0.0203.

Runtime logs selected real NVFP4 W4A4 expert kernels and recorded CUDA graph
capture. Nsight profiling was disabled, so graph replay was not independently
verified. Checkpoint resume was not exercised. These are functional smoke
results, not an accuracy benchmark, a hardware minimum or a long-run memory test.

The tested setup used the containing ModelOpt checkout, NeMo RL
`e8558b9b6fac78c2479b8b423be991eabc18f1f9`, Megatron Bridge
`0.9.0+c9451327`, Megatron Core `0.22.0+d6679f488`, vLLM `0.35.0`, Ray `2.58.0`
and Python `3.13.14`. PyTorch was `2.13.0+cu130` for the teacher/student workers
and `2.14.0+cu130` for the driver/rollout workers. These record the tested setup;
the installer does not enforce these source revisions.
