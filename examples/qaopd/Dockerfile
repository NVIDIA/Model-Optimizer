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

# Supply a compatible prebuilt NeMo RL image; retain its complete runtime.
ARG MODELOPT_BASE_IMAGE
FROM ${MODELOPT_BASE_IMAGE}

ARG QAOPD_UID=1000
ARG QAOPD_GID=1000
ARG MODELOPT_BUILD_VERSION

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV QAOPD_WORKSPACE=/workspace \
    NEMO_RL_HOME=/opt/nemo-rl \
    UV_PROJECT_ENVIRONMENT=/opt/nemo_rl_venv \
    NEMO_RL_VENV_DIR=/opt/ray_venvs \
    QAOPD_DATA_DIR=/workspace/data \
    QAOPD_MODEL=/workspace/models/student \
    QAOPD_PTQ_CHECKPOINT=/workspace/models/student-ptq \
    QAOPD_OUTPUT_DIR=/workspace/output \
    NRL_MEGATRON_CHECKPOINT_DIR=/workspace/megatron

RUN <<'USER_SETUP'
set -euo pipefail
getent group "$QAOPD_GID" >/dev/null || groupadd --gid "$QAOPD_GID" "qaopd-$QAOPD_GID"
getent passwd "$QAOPD_UID" >/dev/null || useradd --no-log-init \
    --uid "$QAOPD_UID" --gid "$QAOPD_GID" --home-dir "$QAOPD_WORKSPACE" \
    --shell /bin/bash "qaopd-$QAOPD_UID"
install -d -o "$QAOPD_UID" -g "$QAOPD_GID" "$QAOPD_WORKSPACE"
USER_SETUP

COPY pyproject.toml MANIFEST.in LICENSE LICENSE_HEADER /opt/modelopt-source/
COPY modelopt /opt/modelopt-source/modelopt
COPY modelopt_recipes /opt/modelopt-source/modelopt_recipes
WORKDIR /opt/modelopt-source

RUN <<'MODELOPT'
set -euo pipefail
wheel_dir=$(mktemp -d)
trap 'rm -rf -- "$wheel_dir"' EXIT
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_MODELOPT="$MODELOPT_BUILD_VERSION"
env -u UV_LOCKED -u PYTHONPATH uv build --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
    --wheel --out-dir "$wheel_dir" /opt/modelopt-source
for runtime in \
    "$UV_PROJECT_ENVIRONMENT" \
    "$NEMO_RL_VENV_DIR/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker" \
    "$NEMO_RL_VENV_DIR/nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker.MegatronQuantPolicyWorker" \
    "$NEMO_RL_VENV_DIR/nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantGenerationWorker"; do
    # Keep the external Bridge ahead of Megatron Core's bundled Bridge namespace.
    if [[ $runtime == *Megatron* ]]; then
        env -u UV_LOCKED -u PYTHONPATH uv pip install --no-config --no-deps --reinstall \
            --python "$runtime/bin/python" \
            "$NEMO_RL_HOME/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge"
    fi
    # Preserve the image's packages, including its intentional CUDA overrides.
    uv pip list --format freeze --python "$runtime/bin/python" \
        | sed '/^nvidia-modelopt==/d' > "$wheel_dir/base-packages.txt"
    env -u UV_LOCKED -u PYTHONPATH uv pip install --no-config --only-binary=:all: \
        --overrides "$wheel_dir/base-packages.txt" \
        --reinstall-package nvidia-modelopt --python "$runtime/bin/python" "$wheel_dir"/*.whl
done
MODELOPT

COPY examples/qaopd/env.sh examples/qaopd/README.md examples/qaopd/qaopd.yaml examples/qaopd/run_qaopd.py examples/qaopd/prepare_data.py /opt/qaopd/
COPY examples/qaopd/recipes/ /opt/qaopd/recipes/
USER ${QAOPD_UID}:${QAOPD_GID}
WORKDIR /workspace
CMD ["bash"]
