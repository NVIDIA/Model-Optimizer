# syntax=docker/dockerfile:1.8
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

ARG MODELOPT_BASE_IMAGE=nvcr.io/nvidia/pytorch:26.05-py3
FROM ${MODELOPT_BASE_IMAGE}

ARG TARGETARCH
ARG QAOPD_NEMO_RL_REF=main
ARG QAOPD_UID=1000
ARG QAOPD_GID=1000
ARG QAOPD_BUILD_ARCHS="9.0 10.0"
ARG QAOPD_NVTE_BUILD_ARCHS="90;100"

# Keep the installed runtime visible when /workspace is mounted for data.
ENV QAOPD_WORKSPACE=/opt/qaopd-runtime \
    NEMO_RL_HOME=/opt/qaopd-runtime/nemo-rl \
    QAOPD_DATA_DIR=/workspace/data \
    QAOPD_MODEL=/workspace/models/student \
    QAOPD_PTQ_CHECKPOINT=/workspace/models/student-ptq \
    QAOPD_OUTPUT_DIR=/workspace/output \
    NRL_MEGATRON_CHECKPOINT_DIR=/workspace/megatron

# Install system build tools before switching to the workspace user.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN <<'SYSTEM'
set -euo pipefail
export PIP_CONSTRAINT=""
apt-get update
apt-get install -y --no-install-recommends build-essential git jq protobuf-compiler libibverbs-dev
rm -rf /var/lib/apt/lists/*
python3 -m pip install --no-cache-dir --only-binary=:all: uv
getent group "$QAOPD_GID" >/dev/null || groupadd --gid "$QAOPD_GID" "qaopd-$QAOPD_GID"
getent passwd "$QAOPD_UID" >/dev/null || useradd --no-log-init \
    --uid "$QAOPD_UID" --gid "$QAOPD_GID" --home-dir "$QAOPD_WORKSPACE" \
    --shell /bin/bash "qaopd-$QAOPD_UID"
install -d -o "$QAOPD_UID" -g "$QAOPD_GID" "$QAOPD_WORKSPACE" "$QAOPD_WORKSPACE/uv-cache" /workspace
SYSTEM

COPY --chown=${QAOPD_UID}:${QAOPD_GID} examples/qaopd/env.sh /opt/qaopd/env.sh

USER ${QAOPD_UID}:${QAOPD_GID}
RUN --mount=type=cache,id=qaopd-native-uv-${TARGETARCH},target=/opt/qaopd-runtime/uv-cache,uid=${QAOPD_UID},gid=${QAOPD_GID} <<'BUILD'
set -euo pipefail
nemo_rl_home="$NEMO_RL_HOME"
export UV_PYTHON_INSTALL_DIR="$QAOPD_WORKSPACE/.local/share/uv/python"
export UV_TOOL_DIR="$QAOPD_WORKSPACE/.local/share/uv/tools"
export UV_TOOL_BIN_DIR="$QAOPD_WORKSPACE/.local/bin"
export PATH="$QAOPD_WORKSPACE/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES=""

mkdir -p "$QAOPD_WORKSPACE/.local/bin"
install -m 755 /usr/local/bin/uv "$QAOPD_WORKSPACE/.local/bin/uv"
uv tool install cmake

git clone https://github.com/NVIDIA-NeMo/RL.git "$nemo_rl_home"
git -C "$nemo_rl_home" checkout "$QAOPD_NEMO_RL_REF"
git -C "$nemo_rl_home" submodule update --init --recursive

source /opt/qaopd/env.sh
export TORCH_CUDA_ARCH_LIST="$QAOPD_BUILD_ARCHS" NVTE_CUDA_ARCHS="$QAOPD_NVTE_BUILD_ARCHS"
# Driver stubs are only a build-time linker input.
export LIBRARY_PATH="$CUDA_HOME/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
cd "$NEMO_RL_HOME"
# The driver imports ModelOpt too; install its dependencies before replacing the wheel.
env -u UV_LOCKED uv sync --extra modelopt
# Populate the three native dependency environments.
uv run --locked --no-sync python -m nemo_rl.utils.prefetch_venvs \
    .MegatronPolicyWorker .MegatronQuantPolicyWorker .VllmQuantGenerationWorker

BUILD

# Build metadata comes from the containing ModelOpt checkout.
ARG MODELOPT_BUILD_VERSION
COPY --chown=${QAOPD_UID}:${QAOPD_GID} pyproject.toml MANIFEST.in LICENSE LICENSE_HEADER /opt/modelopt-source/
COPY --chown=${QAOPD_UID}:${QAOPD_GID} modelopt /opt/modelopt-source/modelopt
COPY --chown=${QAOPD_UID}:${QAOPD_GID} modelopt_recipes /opt/modelopt-source/modelopt_recipes

RUN --mount=type=cache,id=qaopd-native-uv-${TARGETARCH},target=/opt/qaopd-runtime/uv-cache,uid=${QAOPD_UID},gid=${QAOPD_GID} <<'MODELOPT'
set -euo pipefail
source /opt/qaopd/env.sh
nemo_rl_home="$NEMO_RL_HOME"
# Build the copied ModelOpt checkout and install its wheel in each environment.
wheel_dir=$(mktemp -d "$QAOPD_WORKSPACE/.modelopt-wheel.XXXXXX")
trap 'rm -rf -- "$wheel_dir"' EXIT
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_MODELOPT="$MODELOPT_BUILD_VERSION"
env -u UV_LOCKED -u PYTHONPATH uv build --python "$nemo_rl_home/.venv/bin/python" --wheel \
    --out-dir "$wheel_dir" /opt/modelopt-source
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
        --python "$nemo_rl_home/$env_dir/bin/python" "$wheel_dir"/*.whl
done
MODELOPT

COPY examples/qaopd/README.md examples/qaopd/qaopd.yaml examples/qaopd/run_qaopd.py examples/qaopd/prepare_data.py /opt/qaopd/
COPY examples/qaopd/recipes/ /opt/qaopd/recipes/

WORKDIR /workspace
CMD ["bash"]
