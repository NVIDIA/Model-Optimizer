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

: "${QAOPD_WORKSPACE:?Set QAOPD_WORKSPACE to the writable runtime directory}"
: "${NEMO_RL_HOME:?Set NEMO_RL_HOME to the NeMo RL checkout}"
export QAOPD_WORKSPACE NEMO_RL_HOME
export QAOPD_EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export QAOPD_DATA_DIR="${QAOPD_DATA_DIR:-$QAOPD_WORKSPACE/data}"
export QAOPD_MODEL="${QAOPD_MODEL:-$QAOPD_WORKSPACE/models/student}"
export QAOPD_PTQ_CHECKPOINT="${QAOPD_PTQ_CHECKPOINT:-$QAOPD_WORKSPACE/models/student-ptq}"
export QAOPD_OUTPUT_DIR="${QAOPD_OUTPUT_DIR:-$QAOPD_WORKSPACE/output}"
export NRL_MEGATRON_CHECKPOINT_DIR="${NRL_MEGATRON_CHECKPOINT_DIR:-$QAOPD_WORKSPACE/megatron}"
export HF_HOME="$QAOPD_WORKSPACE/hf-cache" UV_CACHE_DIR="$QAOPD_WORKSPACE/uv-cache"
export XDG_CACHE_HOME="$QAOPD_WORKSPACE/.cache"
export UV_PYTHON_INSTALL_DIR="$QAOPD_WORKSPACE/.local/share/uv/python"
export UV_LINK_MODE=hardlink UV_CONCURRENT_BUILDS=1 PIP_CONSTRAINT=""
export UV_LOCKED=1
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$NEMO_RL_HOME/.venv}"
export NEMO_RL_VENV_DIR="${NEMO_RL_VENV_DIR:-$NEMO_RL_HOME/venvs}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 RAY_USAGE_STATS_ENABLED=0
export PATH="$QAOPD_WORKSPACE/.local/bin:$UV_PROJECT_ENVIRONMENT/bin:$CUDA_HOME/bin:/usr/local/bin:$PATH" CPATH="$CUDA_HOME/include/cccl"
export CUDNN_HOME="$UV_PROJECT_ENVIRONMENT/lib/python3.13/site-packages/nvidia/cudnn"
export CUDNN_PATH="$CUDNN_HOME"
export LD_LIBRARY_PATH="$UV_PROJECT_ENVIRONMENT/lib/python3.13/site-packages/z3/lib:$CUDNN_HOME/lib:/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
export MAX_JOBS=${MAX_JOBS:-2} NVCC_THREADS=${NVCC_THREADS:-1}
export NVTE_BUILD_MAX_JOBS=${NVTE_BUILD_MAX_JOBS:-2} NVTE_BUILD_THREADS_PER_JOB=${NVTE_BUILD_THREADS_PER_JOB:-1}
export TORCH_CUDA_ARCH_LIST=""
if [[ ! ${CUDA_VISIBLE_DEVICES+x} ]]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null |
        awk '{printf "%s%d", NR == 1 ? "" : ",", NR - 1}') || CUDA_VISIBLE_DEVICES=""
    export CUDA_VISIBLE_DEVICES
fi
unset VIRTUAL_ENV UV_FROZEN UV_NO_SYNC NEMO_RL_PY_EXECUTABLES_SYSTEM NRL_CONTAINER
