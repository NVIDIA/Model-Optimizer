# Quantization-Aware On-Policy Distillation (QAOPD)

QAOPD trains a quantized student on its own generated responses, scored by a
frozen BF16 teacher. This example combines ModelOpt quantization with NeMo RL's
native on-policy distillation loop and vLLM rollout workers. The learner uses
fake quantization for gradients; rollout uses real packed quantized weights.

Shared settings live in [qaopd.yaml](qaopd.yaml). [Model recipes](#model-recipes) inherit those
settings and define architecture options, quantization and parallelism.

## Prerequisites

Use Linux and a compatible CUDA development container. Model conversion,
quantization and rollout must all support the selected model and precision.
Teacher and student tokenizers and vocabularies must be compatible.

Setup defaults to NeMo RL's current `main` and its own dependency definitions,
including its Megatron and vLLM versions. Initial setup resolves those dependencies
and updates NeMo RL's lockfile; subsequent commands use that result. This example
does not require particular source commits. Model guides record the versions tested for each recipe.

Both setup options build ModelOpt from the checkout containing this example and
install the same wheel in the driver, teacher, student and rollout environments.
There is no separate ModelOpt version pin. Build for the target GPU architecture;
cold dependency builds can take hours. Recipe-specific requirements are listed
in the model recipe guides.

## Setup

### Install inside an existing container

Start from the released NVIDIA PyTorch image
`nvcr.io/nvidia/pytorch:26.05-py3`; `install.sh` adds the QAOPD dependencies
inside that container. You can select another compatible CUDA development image.

From the ModelOpt repository root:

```bash
mkdir -p examples/qaopd/workspace
BASE_IMAGE=nvcr.io/nvidia/pytorch:26.05-py3
docker run --rm -it --runtime=runc --shm-size=16g \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
  -e QAOPD_UID="$(id -u)" -e QAOPD_GID="$(id -g)" \
  -e QAOPD_MODELOPT_SOURCE=/opt/modelopt-source \
  --mount type=bind,src="$PWD",dst=/opt/modelopt-source,readonly \
  --mount type=bind,src="$PWD/examples/qaopd",dst=/opt/qaopd,readonly \
  --mount type=bind,src="$PWD/examples/qaopd/workspace",dst=/workspace \
  "$BASE_IMAGE" bash
```

Inside the container, install dependencies and enter the workspace user's shell:

```bash
export QAOPD_WORKSPACE=/workspace
export NEMO_RL_HOME="$QAOPD_WORKSPACE/nemo-rl"
bash /opt/qaopd/install.sh
su --login --group "$(getent group "$QAOPD_GID" | cut -d: -f1)" \
  --whitelist-environment=QAOPD_WORKSPACE,NEMO_RL_HOME,CUDA_VISIBLE_DEVICES,NVIDIA_VISIBLE_DEVICES \
  "$(getent passwd "$QAOPD_UID" | cut -d: -f1)"
```

The installer prepares native environments without downloading models or data.
An existing NeMo RL checkout is used as-is; initialize its submodules first and
set `NEMO_RL_HOME` to its mounted path. For a new clone, optionally
set `QAOPD_NEMO_RL_REF` to a branch, tag or commit; the default is `main`.
The Dockerfile accepts the same optional ref as a build argument.

The ModelOpt mount must include readable Git metadata. If a worktree's metadata
is outside the mount, derive its version on the host with
`uvx --from setuptools-scm python -m setuptools_scm` and pass it through
`SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_MODELOPT` using `docker run -e`.

### Build a container

The [Dockerfile](Dockerfile) is an independent setup option. From the repository root:

```bash
MODELOPT_BUILD_VERSION=$(uvx --from setuptools-scm python -m setuptools_scm)
docker build -f examples/qaopd/Dockerfile \
  --build-arg MODELOPT_BUILD_VERSION="$MODELOPT_BUILD_VERSION" \
  --build-arg QAOPD_UID="$(id -u)" \
  --build-arg QAOPD_GID="$(id -g)" \
  -t modelopt-qaopd .
docker run --rm -it --runtime=runc \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
  --mount type=bind,src="$PWD/examples/qaopd/workspace",dst=/workspace \
  modelopt-qaopd bash
```

The image keeps its installed runtime under `/opt/qaopd-runtime` and uses
`/workspace` for model/data/checkpoint storage. Its default command opens Bash;
validation and training are explicit steps. A full Dockerfile build remains
unverified.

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

## Validate and train

Validate the selected recipe on CPU before allocating GPUs:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" --validate-only
# Optional fake-quant/QDQ rollout:
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG" --validate-only policy.generation.real_quant=false
```

Run on a compatible Ray cluster sized for the selected recipe:

```bash
uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" \
  --config "$QAOPD_CONFIG"
```

The teacher defaults to the student's model checkpoint in BF16. To select a
separate compatible teacher, override `teacher.model_name=/path/to/teacher`.
Native distillation uses reverse KL and the teacher's top 64 logits; reference
answers are not learning targets. The prompt carrier's reward is not an accuracy
metric.

Real rollout is the default. For QDQ rollout, set
`policy.generation.real_quant=false`; the entrypoint supplies the same
quantization map. Keep CUDA graphs enabled; eager overrides are rejected.

### Slurm

Use NeMo RL's native `ray.sub` bootstrap. Set `QAOPD_NODES` and
`GPUS_PER_NODE` from the model guide, and use identical absolute
source/interpreter and storage paths inside every container. The example below
uses a shared existing-container installation; set the site image, mounts,
account and partition before submitting.

```bash
export QAOPD_WORKSPACE=/path/to/qaopd-runtime
export NEMO_RL_HOME="$QAOPD_WORKSPACE/nemo-rl"
source /path/to/Model-Optimizer/examples/qaopd/env.sh
export BASH_ENV="$QAOPD_EXAMPLE_DIR/env.sh"
export SETUP_COMMAND='python -c "import nemo_rl"'
export CONTAINER=/path/to/runtime.sqsh
export MOUNTS="$QAOPD_WORKSPACE:$QAOPD_WORKSPACE,$NEMO_RL_HOME:$NEMO_RL_HOME,$QAOPD_EXAMPLE_DIR:$QAOPD_EXAMPLE_DIR:ro"
export COMMAND='source "$BASH_ENV"; cd "$NEMO_RL_HOME"; uv run --locked --no-sync python "$QAOPD_EXAMPLE_DIR/run_qaopd.py" --config "$QAOPD_CONFIG"'
sbatch --exclusive --nodes="$QAOPD_NODES" --ntasks-per-node=1 \
  --gpus-per-node="$GPUS_PER_NODE" --account=YOUR_ACCOUNT \
  --partition=YOUR_PARTITION --time=01:00:00 <<'SLURM'
#!/usr/bin/env bash
set -euo pipefail
source "$BASH_ENV"
export CPUS_PER_WORKER="$SLURM_CPUS_ON_NODE"
srun() {
  command srun --cpu-bind=none --container-env=BASH_ENV,PATH,LD_LIBRARY_PATH,PIP_CONSTRAINT,TORCH_CUDA_ARCH_LIST,CUDA_HOME "$@"
}
export -f srun
exec bash "$NEMO_RL_HOME/ray.sub"
SLURM
```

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
