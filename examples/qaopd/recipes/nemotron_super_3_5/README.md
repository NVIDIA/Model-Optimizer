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

The commands below opt into text-only calibration. This requires the companion
native NeMo RL feature described under [Text-only calibration](#text-only-calibration).
Validate that support before downloading weights or allocating GPUs:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" --text-only-calibration --validate-only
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

## Train

On a compatible Ray cluster, run:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" --text-only-calibration
```

For Slurm, use the [common launcher](../../README.md#slurm) with this recipe's
allocation variables. Include `--text-only-calibration` in `COMMAND` and
add `NCCL_PXN_DISABLE` to `--container-env` so its explicit value reaches
every node container.

The defaults run one update. To exercise rollout after an optimizer update and
save a checkpoint after two consecutive updates:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" --text-only-calibration \
  distillation.max_num_steps=2 distillation.max_num_epochs=2 checkpointing.save_period=2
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

A functional smoke completed two consecutive updates with the settings above:

| Setting or result | Value |
| --- | --- |
| Hardware | 16 GB300 GPUs across 4 nodes |
| Total context / maximum generated tokens | 2,048 / 128 |
| Prompts per update | 8 |
| Distillation loss, updates 1 / 2 | 0.0223 / 0.0178 |
| Update time, updates 1 / 2 | 326 s / 442 s, including checkpoint saving in update 2 |
| Total allocation time, including startup | 39 min 10 s |
| Checkpoint | Native step 2; optimizer, ModelOpt and dataloader state present |

The recipe keeps student optimizer state on GPU during refit and teacher scoring.
This increases GPU residency and avoids those optimizer transfers to host RAM.
Host-memory use remained high: approximately 797 GiB was observed in the visible
cgroup, against an approximately 808 GiB limit. This smoke is not a hardware
minimum, an accuracy benchmark, or evidence of long-run memory stability.
Checkpoint resume was not exercised. CUDA graphs remained enabled; Nsight was
disabled, so this result does not independently verify kernel selection or graph replay.

The tested setup used the containing ModelOpt checkout, NeMo RL
`200dc86e48e6688fec3456ed964e4d2bc46c4915` with the text-only calibration feature
below, Megatron Bridge `c9451327102e19cffb8f7702425160e37e78c9d5`, and Megatron Core
`d6679f488a4091ed5fd2622cc3aadf08bb402569`. Installed packages were vLLM `0.33.0`,
PyTorch `2.14.0+cu130`, Ray `2.58.0`, and Python `3.13.14`. These record the tested
setup; the installer does not enforce these source revisions.

## Text-only calibration

`--text-only-calibration` explicitly opts into ModelOpt's no-media mask
for VLM text inputs. It preserves text IDs that the model may otherwise interpret
as media markers. Combining the option with image inputs raises an error.

This option requires the companion native NeMo RL source change exposing
`policy.megatron_cfg.quant_calib_text_only`; NeMo RL's current public main does not yet
contain that API. For development, mount a writable NeMo RL clone containing
the source fix, initialize its submodules, and pass
`-e NEMO_RL_HOME=/workspace/nemo-rl` to the existing-container
setup. The Dockerfile's NeMo RL checkout must include the feature before using
this option. Unsupported opt-ins are rejected before training.

The option is false by default. Omit it from the validation and training commands
to use the runtime's default calibration behavior.
