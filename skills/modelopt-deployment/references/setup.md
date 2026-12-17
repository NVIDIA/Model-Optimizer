# Deployment Environment Setup

## Framework Installation

### vLLM

```bash
pip install vllm
```

Minimum version: 0.10.1

### SGLang

```bash
pip install "sglang[all]"
```

Minimum version: 0.4.10

### TRT-LLM

TRT-LLM is best installed via NVIDIA container:

```bash
docker pull nvcr.io/nvidia/tensorrt-llm/release:<version>
```

Or via pip (requires CUDA toolkit):

```bash
pip install tensorrt-llm
```

Minimum version: 0.17.0

## SLURM Deployment

For SLURM clusters, deploy inside a container. Container flags MUST be on the `srun` line:

```bash
#!/bin/bash
#SBATCH --job-name=deploy
#SBATCH --account=<account>
#SBATCH --partition=<partition>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=<num_gpus>
#SBATCH --time=04:00:00
#SBATCH --output=deploy_%j.log

srun \
    --container-image="<path/to/container.sqsh>" \
    --container-mounts="<data_root>:<data_root>" \
    --container-workdir="<workdir>" \
    --no-container-mount-home \
    bash -c "python -m vllm.entrypoints.openai.api_server \
        --model <checkpoint_path> \
        --quantization modelopt \
        --tensor-parallel-size <num_gpus> \
        --host 0.0.0.0 --port 8000"
```

To access the server from outside the SLURM node, note the allocated hostname:

```bash
squeue -u $USER -o "%j %N %S"  # Get the node name
# Then SSH tunnel or use the node's hostname directly
```

## Docker Deployment

### Official Images (recommended)

| Framework | Image | Source |
|-----------|-------|--------|
| vLLM | `vllm/vllm-openai:vX.Y.Z` (see below) | <https://hub.docker.com/r/vllm/vllm-openai> |
| SGLang | `lmsysorg/sglang:latest` | <https://hub.docker.com/r/lmsysorg/sglang> |
| TRT-LLM | `nvcr.io/nvidia/tensorrt-llm/release:latest` | <https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/> |

**vLLM tag:** Fetch `https://recipes.vllm.ai/<org>/<model>.md?hardware=<gpu>&variant=<variant>` for the exact model; its `Requires vLLM >= X` line is the minimum (no page → take X from the model card). Use the first that applies:

1. The checkpoint's smoke test already pinned an image → reuse it for baseline and candidate (if they pinned different images, ask the user).
2. X isn't released and the page names a model-specific image (e.g. `:amazon-fmr-ergo`) → that image.
3. X is released → the latest vLLM release (`gh release list -R vllm-project/vllm`).
4. Otherwise → today's nightly, if the page's install uses the nightly wheel; else ask the user.

Pin a model-specific or nightly image by digest: `vllm/vllm-openai:<tag>@sha256:<digest>`, digest from `https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/<tag>`. Never `:latest` or bare `:nightly`: they move between runs and don't record which vLLM ran. Reuse the resolved image for baseline, candidate, every shard and retry.

Example with the official vLLM image:

```bash
docker run --gpus all -p 8000:8000 \
    -v /path/to/checkpoint:/model \
    vllm/vllm-openai:vX.Y.Z \
    --model /model \
    --quantization modelopt \
    --host 0.0.0.0 --port 8000
```

### Custom Image (optional)

A Dockerfile is also available at `examples/vllm_serve/Dockerfile` if you need a custom build:

```bash
docker build -f examples/vllm_serve/Dockerfile -t vllm-modelopt .

docker run --gpus all -p 8000:8000 \
    -v /path/to/checkpoint:/model \
    vllm-modelopt \
    python -m vllm.entrypoints.openai.api_server \
        --model /model \
        --quantization modelopt \
        --host 0.0.0.0 --port 8000
```
