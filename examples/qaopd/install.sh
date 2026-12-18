#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'HELP'
Usage: bash install.sh

Prepare NeMo RL and this ModelOpt checkout inside a compatible CUDA container.
Run as root with QAOPD_UID and QAOPD_GID set to the non-root workspace user's IDs.
Non-root installation requires the system build tools and uv.

Set QAOPD_WORKSPACE to a writable runtime directory.
QAOPD_MODELOPT_SOURCE defaults to the repository containing this example.
Set NEMO_RL_HOME to the NeMo RL checkout location. Existing checkouts are used
as-is; otherwise clone main, or the optional QAOPD_NEMO_RL_REF.

MAX_JOBS and NVCC_THREADS default to 2 and 1; upstream FlashAttention uses four
jobs. QAOPD_BUILD_ARCHS and QAOPD_NVTE_BUILD_ARCHS override build architectures.
On success, source this example's env.sh as the workspace user.
No model/data downloads or GPU training are started.
HELP
    exit 0
fi
[[ $# == 0 ]] || { echo "Unknown argument: $1" >&2; exit 2; }

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export QAOPD_MODELOPT_SOURCE=${QAOPD_MODELOPT_SOURCE:-$(cd -- "$script_dir/../.." && pwd)}
[[ $QAOPD_MODELOPT_SOURCE == /* && -f $QAOPD_MODELOPT_SOURCE/pyproject.toml && -d $QAOPD_MODELOPT_SOURCE/modelopt ]] || {
    echo "Set QAOPD_MODELOPT_SOURCE to the ModelOpt checkout containing this example" >&2
    exit 1
}
: "${QAOPD_WORKSPACE:?Set QAOPD_WORKSPACE to a writable runtime directory}"
: "${NEMO_RL_HOME:?Set NEMO_RL_HOME to the NeMo RL checkout location}"
export QAOPD_WORKSPACE NEMO_RL_HOME
[[ $QAOPD_WORKSPACE == /* ]] || { echo "QAOPD_WORKSPACE must be absolute" >&2; exit 1; }

if [[ $EUID == 0 ]]; then
    [[ ${QAOPD_UID:-} =~ ^[1-9][0-9]*$ && ${QAOPD_GID:-} =~ ^(0|[1-9][0-9]*)$ ]] || {
        echo "Pass your non-root host QAOPD_UID and QAOPD_GID when starting the container" >&2
        exit 1
    }
    export PIP_CONSTRAINT=""
    apt-get update
    apt-get install -y --no-install-recommends build-essential git jq protobuf-compiler libibverbs-dev
    python3 -m pip install --no-cache-dir --only-binary=:all: uv
    getent group "$QAOPD_GID" >/dev/null || groupadd --gid "$QAOPD_GID" "qaopd-$QAOPD_GID"
    getent passwd "$QAOPD_UID" >/dev/null || useradd --no-log-init \
        --uid "$QAOPD_UID" --gid "$QAOPD_GID" --home-dir "$QAOPD_WORKSPACE" \
        --shell /bin/bash "qaopd-$QAOPD_UID"
    install_user=$(getent passwd "$QAOPD_UID" | cut -d: -f1)
    install_group=$(getent group "$QAOPD_GID" | cut -d: -f1)
    printf -v install_command 'bash %q' "$script_dir/install.sh"
    exec su --login --group "$install_group" \
        --whitelist-environment=NEMO_RL_HOME,QAOPD_NEMO_RL_REF,CUDA_HOME,QAOPD_MODELOPT_SOURCE,SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_MODELOPT,QAOPD_WORKSPACE,CUDA_VISIBLE_DEVICES,NVIDIA_VISIBLE_DEVICES,QAOPD_BUILD_ARCHS,QAOPD_NVTE_BUILD_ARCHS,MAX_JOBS,NVCC_THREADS,NVTE_BUILD_MAX_JOBS,NVTE_BUILD_THREADS_PER_JOB \
        "$install_user" --command "$install_command"
fi

# Keep this checkout's version override out of NeMo RL's dependency builds.
modelopt_version=${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_MODELOPT:-}
unset SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_MODELOPT
export PATH="$QAOPD_WORKSPACE/.local/bin:$PATH"
for tool in jq git gcc g++ make protoc uv; do
    command -v "$tool" >/dev/null || { echo "Missing $tool; run the root installation first" >&2; exit 1; }
done
mkdir -p "$QAOPD_WORKSPACE"
[[ -w $QAOPD_WORKSPACE ]] || { echo "Workspace is not writable by $(id -un)" >&2; exit 1; }
mkdir -p "$QAOPD_WORKSPACE/.local/bin"
if [[ $(command -v uv) != "$QAOPD_WORKSPACE/.local/bin/uv" ]]; then
    install -m 755 "$(command -v uv)" "$QAOPD_WORKSPACE/.local/bin/uv"
fi
export UV_PYTHON_INSTALL_DIR="$QAOPD_WORKSPACE/.local/share/uv/python"
export UV_TOOL_DIR="$QAOPD_WORKSPACE/.local/share/uv/tools"
export UV_TOOL_BIN_DIR="$QAOPD_WORKSPACE/.local/bin"
uv tool install cmake
nemo_rl_home=$NEMO_RL_HOME
[[ $nemo_rl_home == /* ]] || { echo "NEMO_RL_HOME must be absolute" >&2; exit 1; }
if [[ -e $nemo_rl_home ]]; then
    git -C "$nemo_rl_home" rev-parse --is-inside-work-tree >/dev/null
else
    git clone https://github.com/NVIDIA-NeMo/RL.git "$nemo_rl_home"
    git -C "$nemo_rl_home" checkout "${QAOPD_NEMO_RL_REF:-main}"
    git -C "$nemo_rl_home" submodule update --init --recursive
fi

# The base PyTorch image exports a broader architecture list than NeMo RL uses.
build_archs=${QAOPD_BUILD_ARCHS:-"9.0 10.0"}
nvte_archs=${QAOPD_NVTE_BUILD_ARCHS:-"90;100"}
# Runtime extensions detect visible GPUs; dependency builds use explicit targets.
export UV_PROJECT_ENVIRONMENT="$nemo_rl_home/.venv" NEMO_RL_VENV_DIR="$nemo_rl_home/venvs"
source "$script_dir/env.sh"
export CUDA_VISIBLE_DEVICES="" TORCH_CUDA_ARCH_LIST="$build_archs" NVTE_CUDA_ARCHS="$nvte_archs"
# DeepEP links the CUDA driver API even when building without exposed GPUs.
# Supply the toolkit's link stubs to the compiler, never to the runtime loader.
export LIBRARY_PATH="$CUDA_HOME/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
cd "$NEMO_RL_HOME"
# The driver imports ModelOpt too; install its dependencies before replacing the wheel.
env -u UV_LOCKED uv sync --extra modelopt
uv run --locked --no-sync python -m nemo_rl.utils.prefetch_venvs \
    .MegatronPolicyWorker .MegatronQuantPolicyWorker .VllmQuantGenerationWorker
# Build this checkout once and install the same wheel in each native worker.
modelopt_build=$(mktemp -d "$QAOPD_WORKSPACE/.modelopt-build.XXXXXX")
trap 'rm -rf -- "$modelopt_build"' EXIT
if [[ -z $modelopt_version ]]; then
    modelopt_version=$(
        cd "$QAOPD_MODELOPT_SOURCE"
        env -u UV_LOCKED -u PYTHONPATH uv tool run --python "$nemo_rl_home/.venv/bin/python" \
            --from setuptools-scm python -m setuptools_scm
    )
fi
# Setuptools writes metadata in its source; stage read-only checkouts first.
mkdir "$modelopt_build/source"
cp -a --no-preserve=ownership \
    "$QAOPD_MODELOPT_SOURCE"/{pyproject.toml,MANIFEST.in,LICENSE,LICENSE_HEADER,modelopt,modelopt_recipes} \
    "$modelopt_build/source/"
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_MODELOPT="$modelopt_version" \
    env -u UV_LOCKED -u PYTHONPATH uv build --python "$nemo_rl_home/.venv/bin/python" --wheel \
    --out-dir "$modelopt_build/dist" "$modelopt_build/source"
for env_dir in \
    .venv \
    venvs/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker \
    venvs/nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker.MegatronQuantPolicyWorker \
    venvs/nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantGenerationWorker; do
    # A wheel keeps Bridge imports ahead of Megatron Core's bundled Bridge copy.
    if [[ $env_dir == *Megatron* ]]; then
        env -u UV_LOCKED -u PYTHONPATH uv pip install --no-config --no-deps --reinstall \
            --python "$nemo_rl_home/$env_dir/bin/python" \
            "$nemo_rl_home/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge"
    fi
    env -u UV_LOCKED -u PYTHONPATH uv pip install --no-config --no-deps --reinstall \
        --python "$nemo_rl_home/$env_dir/bin/python" "$modelopt_build"/dist/*.whl
done
printf '\nInstalled for %s. In that user shell, run:\n  source %q\n  cd "$NEMO_RL_HOME"\n' \
    "$(id -un)" "$script_dir/env.sh"
