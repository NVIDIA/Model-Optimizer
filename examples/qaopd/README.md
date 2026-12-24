# Quantization-Aware On-Policy Distillation (QAOPD)

QAOPD trains a quantized student on its own generated responses, scored by a
frozen BF16 teacher. This example combines ModelOpt quantization with NeMo RL's
native on-policy distillation loop and vLLM rollout workers. The learner uses
fake quantization for gradients; rollout uses real packed quantized weights.
First prepare a native PTQ student checkpoint, then start QAOPD from that
checkpoint. Users with a compatible PTQ checkpoint can skip its generation.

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

PTQ uses the same YAML quantization map as training, public calibration prompts,
and ModelOpt's existing Megatron Bridge loading, calibration and checkpoint APIs.
It saves uncompressed trainable weights with ModelOpt state; real low-bit packing
is performed later for rollout. A vLLM/HuggingFace inference export is not a
replacement for this native training checkpoint.

Set `QAOPD_NODES` and `GPUS_PER_NODE` from the model guide. Launch the following
once on each allocated node, setting `NODE_RANK` to its zero-based rank and
`MASTER_ADDR` to the rank-zero node's reachable hostname. For a one-node recipe,
use `NODE_RANK=0` and `MASTER_ADDR=localhost`.

```bash
PTQ_PYTHON="$NEMO_RL_VENV_DIR/nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker.MegatronQuantPolicyWorker/bin/python"
# CPU schema check, including the ModelOpt quantization recipe:
"$PTQ_PYTHON" "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" --prepare-ptq --validate-only
"$PTQ_PYTHON" -m torch.distributed.run \
  --nnodes="$QAOPD_NODES" --nproc_per_node="$GPUS_PER_NODE" \
  --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" \
  --master_port="${MASTER_PORT:-29500}" \
  "$QAOPD_EXAMPLE_DIR/run_qaopd.py" --config "$QAOPD_CONFIG" --prepare-ptq
```

The result is `$QAOPD_PTQ_CHECKPOINT/iter_0000000`, including `run_config.yaml`,
weights and `modelopt_state`. The command refuses to overwrite an existing PTQ
output directory. Choose a fresh `QAOPD_PTQ_CHECKPOINT` when changing the model,
quantization map or calibration data. The `ptq` YAML section controls calibration
size, sequence length and model settings.

For a VLM with text inputs, PTQ calibrates its inner language model and saves
the full model, keeping protected vision/audio modules in BF16.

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

Run PTQ and QAOPD sequentially in one allocation. The blocking PTQ `srun` must
succeed before the native Ray bootstrap starts training:

```bash
sbatch --exclusive --nodes="$QAOPD_NODES" --ntasks-per-node=1 \
  --gpus-per-node="$GPUS_PER_NODE" --account=YOUR_ACCOUNT \
  --partition=YOUR_PARTITION --time=02:00:00 <<'SLURM'
#!/usr/bin/env bash
set -euo pipefail
source "$BASH_ENV"
# Use the actual Slurm rank zero; hostname-list ordering can differ.
export MASTER_ADDR=$(srun --cpu-bind=none --nodes="$SLURM_NNODES" \
  --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
  bash -c 'if [[ "$SLURM_NODEID" == 0 ]]; then hostname; fi')
export MASTER_PORT=29500
env -u SLURM_GPUS_PER_NODE -u SLURM_GPUS -u SLURM_GPUS_PER_TASK -u SLURM_TRES_PER_TASK \
  srun --cpu-bind=none --gres="gpu:$GPUS_PER_NODE" \
  --container-image="$CONTAINER" --container-mounts="$MOUNTS" \
  --container-env=BASH_ENV,QAOPD_WORKSPACE,NEMO_RL_HOME,UV_PROJECT_ENVIRONMENT,NEMO_RL_VENV_DIR,MASTER_ADDR,MASTER_PORT bash -c '
    source "$BASH_ENV"
    exec "$NEMO_RL_VENV_DIR/nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker.MegatronQuantPolicyWorker/bin/python" \
      -m torch.distributed.run --nnodes="$SLURM_NNODES" \
      --nproc_per_node="$GPUS_PER_NODE" --node_rank="$SLURM_NODEID" \
      --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
      "$QAOPD_EXAMPLE_DIR/run_qaopd.py" --config "$QAOPD_CONFIG" --prepare-ptq
  '
unset MASTER_ADDR MASTER_PORT
export COMMAND='source "$BASH_ENV"; cd "$NEMO_RL_HOME"; uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" --config "$QAOPD_CONFIG"'
export CPUS_PER_WORKER="$SLURM_CPUS_ON_NODE"
srun() {
  command srun --cpu-bind=none --container-env=BASH_ENV,QAOPD_WORKSPACE,NEMO_RL_HOME,UV_PROJECT_ENVIRONMENT,NEMO_RL_VENV_DIR,PATH,LD_LIBRARY_PATH,PIP_CONSTRAINT,TORCH_CUDA_ARCH_LIST,CUDA_HOME "$@"
}
export -f srun
exec bash "$NEMO_RL_BOOTSTRAP"
SLURM
```

This is one batch job with sequential Slurm steps; `ray.sub` manages the Ray
head, workers and driver. PTQ processes exit and release GPU memory before
training starts. For an existing PTQ checkpoint or a training resume, omit the
PTQ `srun` block.

For a baked image, source `/opt/qaopd/env.sh` in each
container and share its `/workspace` storage. The time limit is an
allocation cap, not a runtime estimate. Set any recipe-specific environment
variables before starting Ray and forward them through the container launcher.

## Resume

Keep the model, data, precision, topology and output directory unchanged.
Increase `distillation.max_num_steps` and `distillation.max_num_epochs`
as needed. NeMo RL discovers complete native checkpoints and restores
model/quantizer, optimizer, scheduler, RNG, dataloader and training state.
Generated configurations under `$QAOPD_OUTPUT_DIR/config` are immutable.
Do not regenerate PTQ when resuming; native training checkpoints take precedence
over the initial PTQ weights.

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
`../../qaopd.yaml`, and a `sources.lock.json` pinning its model and datasets.
Keep model-specific benchmark tables, plots and other assets in that directory.
Software versions tested with a recipe belong in its guide; they are not
mandatory setup requirements for other models.

To add another model, copy this layout and define its quantization map, cluster
layout and model-specific Megatron/vLLM options. Keep common behavior in the
root `qaopd.yaml`; each recipe must provide `cluster` and `quantization_recipe`.
