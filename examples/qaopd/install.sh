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

Install this ModelOpt checkout into a compatible prebuilt NeMo RL container.
Run as root with QAOPD_UID and QAOPD_GID set to the workspace user's IDs.
Set QAOPD_WORKSPACE and SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_MODELOPT
(the version derived from the containing ModelOpt checkout on the host).

QAOPD_MODELOPT_SOURCE defaults to the repository containing this example.
NEMO_RL_HOME, UV_PROJECT_ENVIRONMENT and NEMO_RL_VENV_DIR default to
/opt/nemo-rl, /opt/nemo_rl_venv and /opt/ray_venvs.

Existing NeMo RL sources and compiled dependencies are retained. This script
builds the ModelOpt wheel and installs it in the four packaged environments.
No model/data downloads or GPU training are started.
HELP
    exit 0
fi
[[ $# == 0 ]] || { echo "Unknown argument: $1" >&2; exit 2; }

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export QAOPD_MODELOPT_SOURCE=${QAOPD_MODELOPT_SOURCE:-$(cd -- "$script_dir/../.." && pwd)}
export NEMO_RL_HOME=${NEMO_RL_HOME:-/opt/nemo-rl}
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-/opt/nemo_rl_venv}
export NEMO_RL_VENV_DIR=${NEMO_RL_VENV_DIR:-/opt/ray_venvs}
: "${QAOPD_WORKSPACE:?Set QAOPD_WORKSPACE to a writable runtime directory}"
: "${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_MODELOPT:?Pass the checkout version from the host}"
[[ $EUID == 0 ]] || { echo "Run as root to update the packaged NeMo RL environments" >&2; exit 1; }
[[ ${QAOPD_UID:-} =~ ^[1-9][0-9]*$ && ${QAOPD_GID:-} =~ ^(0|[1-9][0-9]*)$ ]] || {
    echo "Pass your non-root host QAOPD_UID and QAOPD_GID when starting the container" >&2
    exit 1
}
[[ $QAOPD_WORKSPACE == /* && $QAOPD_MODELOPT_SOURCE == /* && -f $QAOPD_MODELOPT_SOURCE/pyproject.toml && -d $QAOPD_MODELOPT_SOURCE/modelopt ]] || {
    echo "Set absolute workspace and ModelOpt source paths" >&2
    exit 1
}
command -v uv >/dev/null
runtimes=(
    "$UV_PROJECT_ENVIRONMENT"
    "$NEMO_RL_VENV_DIR/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"
    "$NEMO_RL_VENV_DIR/nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker.MegatronQuantPolicyWorker"
    "$NEMO_RL_VENV_DIR/nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantGenerationWorker"
)
for runtime in "${runtimes[@]}"; do
    [[ -x $runtime/bin/python ]] || { echo "Compatible prebuilt NeMo RL environment missing: $runtime" >&2; exit 1; }
done

getent group "$QAOPD_GID" >/dev/null || groupadd --gid "$QAOPD_GID" "qaopd-$QAOPD_GID"
getent passwd "$QAOPD_UID" >/dev/null || useradd --no-log-init \
    --uid "$QAOPD_UID" --gid "$QAOPD_GID" --home-dir "$QAOPD_WORKSPACE" \
    --shell /bin/bash "qaopd-$QAOPD_UID"
install -d -o "$QAOPD_UID" -g "$QAOPD_GID" "$QAOPD_WORKSPACE"
modelopt_build=$(mktemp -d)
trap 'rm -rf -- "$modelopt_build"' EXIT
# Build from a copy so read-only source mounts remain untouched.
mkdir "$modelopt_build/source"
cp -a --no-preserve=ownership \
    "$QAOPD_MODELOPT_SOURCE"/{pyproject.toml,MANIFEST.in,LICENSE,LICENSE_HEADER,modelopt,modelopt_recipes} \
    "$modelopt_build/source/"
env -u UV_LOCKED -u PYTHONPATH uv build --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
    --wheel --out-dir "$modelopt_build/dist" "$modelopt_build/source"
for runtime in "${runtimes[@]}"; do
    # Keep the external Bridge ahead of Megatron Core's bundled namespace.
    if [[ $runtime == *Megatron* ]]; then
        env -u UV_LOCKED -u PYTHONPATH uv pip install --no-config --no-deps --reinstall \
            --python "$runtime/bin/python" \
            "$NEMO_RL_HOME/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge"
    fi
    # Preserve the base image's packages, including intentional CUDA overrides.
    uv pip list --format freeze --python "$runtime/bin/python" \
        | sed '/^nvidia-modelopt==/d' > "$modelopt_build/base-packages.txt"
    env -u UV_LOCKED -u PYTHONPATH uv pip install --no-config --only-binary=:all: \
        --overrides "$modelopt_build/base-packages.txt" \
        --reinstall-package nvidia-modelopt --python "$runtime/bin/python" "$modelopt_build"/dist/*.whl
done
printf '\nInstalled for UID %s. Source %s/env.sh as that user.\n' "$QAOPD_UID" "$script_dir"
