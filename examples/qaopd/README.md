# Quantization-Aware On-Policy Distillation (QAOPD)

QAOPD trains a quantized student on its own generated responses, scored by a
frozen BF16 teacher. This example combines ModelOpt quantization with NeMo RL's
native on-policy distillation loop and vLLM rollout workers. The learner uses
fake quantization for gradients; rollout uses real packed quantized weights.
First prepare a native PTQ student checkpoint with the shared Megatron PTQ
example, then start QAOPD from that checkpoint. Users with a compatible PTQ
checkpoint can skip its generation.

Shared settings live in [qaopd.yaml](qaopd.yaml). [Model recipes](#model-recipes) inherit those
settings and define architecture options, quantization and parallelism.

## Prerequisites

Use Linux and a compatible CUDA development container. Model conversion,
quantization and rollout must all support the selected model and precision.
Teacher and student tokenizers and vocabularies must be compatible.

Both setup options reuse a compatible prebuilt NeMo RL runtime, including its
Megatron and vLLM environments. They preserve the image's compiled dependencies;
no NeMo RL clone, dependency resync or CUDA package source build is performed.
Model guides record the versions tested for each recipe.

Both setup options build ModelOpt from the checkout containing this example and
install the same wheel in the driver, teacher, student and rollout environments.
There is no separate ModelOpt version pin. Select a base image built for the
target GPU architecture. Recipe-specific requirements are listed in the model
recipe guides.

## Setup

Set `BASE_IMAGE` to a compatible prebuilt NeMo RL image. It must include NeMo RL
source at `/opt/nemo-rl`, the driver environment at `/opt/nemo_rl_venv`, and the
native Megatron, MegatronQuant and VllmQuant worker environments under
`/opt/ray_venvs`. Its runtime must support the selected recipe, including native
real-quant export and pretrained Megatron Bridge checkpoints.

The public `nvcr.io/nvidia/nemo-rl:v0.8.0` release lacks the API used by the
current Super recipe. If a compatible prebuilt image is unavailable, build the
base once with the [upstream Docker instructions](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/docker.md).
That initial base build can take hours; both setup options below reuse it.

### Install inside an existing container

From the ModelOpt repository root:

```bash
: "${BASE_IMAGE:?Set BASE_IMAGE to a compatible prebuilt NeMo RL image}"
MODELOPT_BUILD_VERSION=$(uvx --from setuptools-scm python -m setuptools_scm)
mkdir -p examples/qaopd/workspace
docker run --rm -it --user 0:0 --runtime=runc --shm-size=16g \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
  -e QAOPD_UID="$(id -u)" -e QAOPD_GID="$(id -g)" \
  -e QAOPD_MODELOPT_SOURCE=/opt/modelopt-source \
  -e SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_MODELOPT="$MODELOPT_BUILD_VERSION" \
  --mount type=bind,src="$PWD",dst=/opt/modelopt-source,readonly \
  --mount type=bind,src="$PWD/examples/qaopd",dst=/opt/qaopd,readonly \
  --mount type=bind,src="$PWD/examples/qaopd/workspace",dst=/workspace \
  "$BASE_IMAGE" bash
```

Inside the container, install this checkout into the packaged environments and
enter the workspace user's shell:

```bash
export QAOPD_WORKSPACE=/workspace
export NEMO_RL_HOME=/opt/nemo-rl
export UV_PROJECT_ENVIRONMENT=/opt/nemo_rl_venv
export NEMO_RL_VENV_DIR=/opt/ray_venvs
bash /opt/qaopd/install.sh
su --login --group "$(getent group "$QAOPD_GID" | cut -d: -f1)" \
  --whitelist-environment=QAOPD_WORKSPACE,NEMO_RL_HOME,UV_PROJECT_ENVIRONMENT,NEMO_RL_VENV_DIR,CUDA_VISIBLE_DEVICES,NVIDIA_VISIBLE_DEVICES \
  "$(getent passwd "$QAOPD_UID" | cut -d: -f1)"
```

The installer updates the running container; it does not download models or data.
The setup shell exposes no GPUs; use it for data preparation and CPU validation.
For training, save the prepared container as an image/SQSH before removing it and
launch it with your site's GPU runtime, or use the Dockerfile below to produce
that image directly.

### Build a container

The [Dockerfile](Dockerfile) installs the same ModelOpt checkout in a new image,
reusing the base's compiled CUDA dependencies. From the repository root:

```bash
: "${BASE_IMAGE:?Set BASE_IMAGE to a compatible prebuilt NeMo RL image}"
MODELOPT_BUILD_VERSION=$(uvx --from setuptools-scm python -m setuptools_scm)
mkdir -p examples/qaopd/workspace
docker build -f examples/qaopd/Dockerfile \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --build-arg MODELOPT_BUILD_VERSION="$MODELOPT_BUILD_VERSION" \
  --build-arg QAOPD_UID="$(id -u)" \
  --build-arg QAOPD_GID="$(id -g)" \
  -t modelopt-qaopd .
docker run --rm -it --runtime=runc \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
  --mount type=bind,src="$PWD/examples/qaopd/workspace",dst=/workspace \
  modelopt-qaopd bash
```

The image keeps the base's source and worker environments and uses `/workspace`
for model/data/checkpoint storage. It installs this checkout's ModelOpt wheel and
missing ModelOpt dependencies as binary wheels. It does not clone NeMo RL,
resync its backend dependencies or recreate worker environments. Its default
command opens Bash; validation and training are explicit steps.

The checked-in [env.sh](env.sh) uses `QAOPD_WORKSPACE` and `NEMO_RL_HOME`;
it does not generate or remember machine-specific paths. Keep those variables
set when opening another shell. The Dockerfile supplies its installed paths.

After either setup, activate the environment:

```bash
source /opt/qaopd/env.sh
cd "$NEMO_RL_HOME"
```

Keep `--locked --no-sync` on subsequent `uv run` commands. If native worker
environments are resynced, rerun the installer or rebuild the image to restore
ModelOpt from this checkout.

## Prepare data

The shared CPU helper prepares a small public text-prompt blend:

```bash
python "$QAOPD_EXAMPLE_DIR/prepare_data.py" \
  --sources "$QAOPD_RECIPE/sources.lock.json" --output-dir "$QAOPD_DATA_DIR"
```

Dataset revisions, source weights and licenses are in the selected recipe's
`sources.lock.json`. This manifest is optional when using your own prepared data.
Defaults select 32 training and 8 disjoint held-out prompts from bounded source
prefixes using seed 42. This is not uniform full-corpus sampling. The helper
deduplicates prompts, preserves attribution and writes a manifest with hashes.

The final assistant reference and reasoning fields are removed; earlier
conversation context is retained. Calibration uses training prompts only.
The character filter does not replace the native processor's token limit.

For your own data, provide `train.jsonl` records with a `messages` list
ending in a user turn, and a `calibration.jsonl` with prompt-only `text`
records. Point `QAOPD_DATA_DIR` at that directory.

## Validate

Validate the selected recipe on CPU before allocating GPUs:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" --validate-only
# Optional fake-quant/QDQ rollout:
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" --validate-only policy.generation.real_quant=false
```

## Generate the PTQ student checkpoint

Use the shared [Megatron PTQ entrypoint](../megatron/README.md), which owns model
loading, calibration and native checkpoint saving. Until merged, this requires
[PR #3871](https://github.com/NVIDIA/Model-Optimizer/pull/3871) and
[PR #3872](https://github.com/NVIDIA/Model-Optimizer/pull/3872).
Run it in its documented native Megatron-LM training/Bridge environment. This can
be separate from the NeMo RL training image; its native Bridge conversion API
is different from external Megatron-Bridge.

From the ModelOpt repository root, inside that PTQ environment, launch once on
each allocated node. Set `NODE_RANK` to its zero-based rank and `MASTER_ADDR`
to the rank-zero node's reachable hostname:

```bash
torchrun --nnodes="$QAOPD_NODES" --nproc-per-node="$GPUS_PER_NODE" \
  --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" \
  --master_port="${MASTER_PORT:-29500}" \
  examples/megatron/quantize.py \
  --megatron_checkpoint "$QAOPD_NATIVE_CHECKPOINT" \
  --recipe "$QAOPD_RECIPE/quantization.yaml" \
  --calib_dataset_name "$QAOPD_DATA_DIR/calibration.jsonl" \
  --calib_num_samples 16 --calib_batch_size 1 --seq_length 512 \
  --export_megatron_path "$QAOPD_PTQ_CHECKPOINT"
```

`QAOPD_NATIVE_CHECKPOINT` must be an unquantized native checkpoint with a
builder-backed `run_config.yaml`. Its model configuration determines PTQ's
parallel layout; allocate the matching workers. The shared example also
documents importing supported HF models
with `--hf_model_name_or_path` and `--hf_import_path`.

The resulting iteration-zero checkpoint contains trainable weights, tokenizer
assets, native metadata and `modelopt_state`. Keep QDQ weight export disabled.
QAOPD loads it through `policy.pretrained_checkpoint` with format `megatron_lm`
and training-time calibration disabled. PTQ and QAOPD consume the same
`quantization.yaml`; the training launcher snapshots it into its output directory.

Use a fresh output path when changing the model, precision map or calibration
data. Model-specific calibration requirements and qualification status are in
the selected model guide.

## Train

Run on a compatible Ray cluster sized for the selected recipe:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG"
```

The student loads `policy.pretrained_checkpoint`, with fresh calibration disabled.
To use an existing native PTQ checkpoint, set `QAOPD_PTQ_CHECKPOINT` to its root
directory, or override `policy.pretrained_checkpoint.path` to its iteration directory.
Keep its architecture, expert layout and quantization map compatible with the recipe.
NeMo RL owns checkpoint validation and restoration. Keep initialization paths
available when resuming, and skip the PTQ command itself.

The teacher defaults to the original model checkpoint in BF16. To select a
separate compatible teacher, override `teacher.model_name=/path/to/teacher`.
Native distillation uses reverse KL and the teacher's top 64 logits; reference
answers are not learning targets. The prompt carrier's reward is not an accuracy
metric.

Real rollout is the default. For QDQ rollout, set
`policy.generation.real_quant=false`; the entrypoint supplies the same
quantization map. Keep CUDA graphs enabled; eager overrides are rejected.

## Slurm

Use NeMo RL's native `ray.sub` bootstrap. Set `QAOPD_NODES` and
`GPUS_PER_NODE` from the model guide, and use identical absolute
source/interpreter and storage paths inside every container. The example below
uses a prepared image/SQSH and a shared copy of this example. Set
`NEMO_RL_BOOTSTRAP` to an unmodified copy of `/opt/nemo-rl/ray.sub` from that
image, available on the submission host. Set the site mounts, account and
partition before submitting.

```bash
export QAOPD_WORKSPACE=/path/to/qaopd-runtime
export NEMO_RL_HOME=/opt/nemo-rl
export UV_PROJECT_ENVIRONMENT=/opt/nemo_rl_venv
export NEMO_RL_VENV_DIR=/opt/ray_venvs
export NEMO_RL_BOOTSTRAP=/path/to/ray.sub
source /path/to/Model-Optimizer/examples/qaopd/env.sh
export BASH_ENV="$QAOPD_EXAMPLE_DIR/env.sh"
export SETUP_COMMAND='python -c "import nemo_rl"'
export CONTAINER=/path/to/runtime.sqsh
export MOUNTS="$QAOPD_WORKSPACE:$QAOPD_WORKSPACE,$QAOPD_EXAMPLE_DIR:$QAOPD_EXAMPLE_DIR:ro"
```

Once PTQ is complete, submit native QAOPD training:

```bash
sbatch --exclusive --nodes="$QAOPD_NODES" --ntasks-per-node=1 \
  --gpus-per-node="$GPUS_PER_NODE" --account=YOUR_ACCOUNT \
  --partition=YOUR_PARTITION --time=02:00:00 <<'SLURM'
#!/usr/bin/env bash
set -euo pipefail
source "$BASH_ENV"
export COMMAND='source "$BASH_ENV"; cd "$NEMO_RL_HOME"; uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" --config "$QAOPD_CONFIG"'
export CPUS_PER_WORKER="$SLURM_CPUS_ON_NODE"
srun() {
  command srun --cpu-bind=none --container-env=BASH_ENV,QAOPD_WORKSPACE,NEMO_RL_HOME,UV_PROJECT_ENVIRONMENT,NEMO_RL_VENV_DIR,PATH,LD_LIBRARY_PATH,PIP_CONSTRAINT,TORCH_CUDA_ARCH_LIST,CUDA_HOME "$@"
}
export -f srun
exec bash "$NEMO_RL_BOOTSTRAP"
SLURM
```

PTQ and training can share one allocation: run the shared PTQ command in a
blocking `srun` using its compatible PTQ image before this bootstrap. PTQ must
exit successfully and release its GPU memory first. On native training resume,
omit that PTQ step and keep the existing QAOPD output directory.

For a baked image, source `/opt/qaopd/env.sh` in each
container and share its `/workspace` storage. The time limit is an
allocation cap, not a runtime estimate. Set any recipe-specific environment
variables before starting Ray and forward them through the container launcher.

## Resume

Keep the model, data, precision, topology and output directory unchanged.
NeMo RL discovers complete native checkpoints and restores
model/quantizer, optimizer, scheduler, RNG, dataloader and training state.
Generated configurations under `$QAOPD_OUTPUT_DIR/config` are immutable.
Do not regenerate PTQ when resuming; native training checkpoints take precedence
over the initial PTQ weights.

When extending a short run's step limit, retain the checkpoint's learning-rate
and weight-decay schedules with the native scheduler option:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" \
  distillation.max_num_steps=2 distillation.max_num_epochs=2 \
  ++policy.megatron_cfg.scheduler.use_checkpoint_opt_param_scheduler=true
```

This restores the saved schedule parameters and progress. Without this option,
Megatron checks that the newly inferred schedule horizons match the checkpoint.

Use a fresh output directory when changing the model, data, precision or topology.
This synchronous training path has no asynchronous replay queue.

## Model recipes

| Model guide | Student precision | Configuration |
| --- | --- | --- |
| [Nemotron 3.5 Super](recipes/nemotron_super_3_5/README.md) | NVFP4 experts, FP8 projections/head | [YAML](recipes/nemotron_super_3_5/qaopd.yaml) |

Select a model directory and follow its guide to stage checkpoints and set the
allocation variables:

```bash
export QAOPD_RECIPE="$QAOPD_EXAMPLE_DIR/recipes/nemotron_super_3_5"
export QAOPD_CONFIG="$QAOPD_RECIPE/qaopd.yaml"
```

Each directory contains a `README.md`, a `qaopd.yaml` inheriting
`../../qaopd.yaml`, a shared `quantization.yaml`, and a `sources.lock.json`
pinning its model and datasets.
Keep model-specific benchmark tables, plots and other assets in that directory.
Software versions tested with a recipe belong in its guide; they are not
mandatory setup requirements for other models.

To add another model, copy this layout and define its quantization map, cluster
layout and model-specific Megatron/vLLM options. Keep common behavior in the
root `qaopd.yaml`; each recipe must provide `cluster` and `policy.quant_cfg`.
