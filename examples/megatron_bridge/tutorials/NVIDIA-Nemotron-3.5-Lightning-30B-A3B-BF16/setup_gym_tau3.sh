#!/bin/bash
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

# Build the pinned NeMo Gym environment for tau3-bench Banking (Section 5 of the README).
# Run inside nvcr.io/nvidia/eval-factory/nemo-gym:26.05 with a shared directory mounted at /gym-pin.
# The prefetch, tau2 pin and prepare steps are adapted from the NVIDIA NeMo Gym recipe (Apache-2.0):
# https://github.com/NVIDIA-NeMo/Gym/blob/09f9a11994980b21a8d64125f72b827246cc4d97/nemotron_recipes/lightning-3.5/instruct/gym/tau3.sh
set -ex
export UV_CACHE_DIR=/gym-pin/uv-cache UV_PYTHON_INSTALL_DIR=/gym-pin/uv-python
export PATH=/root/.local/bin:$PATH
GYM_PIN=e590c4fadd36a89ab4b826497a7414b4a9de281c  # the Gym commit the recipe pins
BENCH=tau2/configs/banking_bm25_grep_artificial_analysis

# Pinned Gym checkout, installed into its own .venv (the yaml activates this environment).
cd /gym-pin
[ -d Gym/.git ] || git clone https://github.com/NVIDIA-NeMo/Gym Gym
cd Gym
git fetch origin $GYM_PIN || true
git checkout -f $GYM_PIN
[ -x .venv/bin/python ] || uv venv --python 3.13 .venv
source .venv/bin/activate
uv sync --active

# Dummy endpoints, only so the config resolves while building. Set aside an existing env.yaml
# and restore it on exit, success or failure.
[ -e env.yaml ] && mv env.yaml env.yaml.setup-orig
trap 'if [ -e env.yaml.setup-orig ]; then mv -f env.yaml.setup-orig env.yaml; else rm -f env.yaml; fi' EXIT
cat > /gym-pin/Gym/env.yaml <<YEOF
policy_base_url: http://127.0.0.1:8000/v1
policy_api_key: dummy
policy_model_name: dummy
gpt-5_4-mini-2026-03-17:
  responses_api_models:
    openai_model:
      openai_api_key: dummy
YEOF

# tau2 agent environment, then the tau2 version the recipe pins.
TAU2_VENV=/gym-pin/Gym/responses_api_agents/tau2/.venv
# A marker, not the venv directory, shows prefetch finished: a failed install leaves the directory behind.
if [ ! -e "$TAU2_VENV/.prefetch-done" ]; then
    gym env prefetch --benchmark "$BENCH" --model-type vllm_model
    touch "$TAU2_VENV/.prefetch-done"
fi
uv pip install --python "$TAU2_VENV/bin/python" --force-reinstall --no-deps \
    "tau2[knowledge] @ git+https://github.com/bxyu-nvidia/tau2-bench@60c2a0dbf974ea7533456a4706f837c3a6d14afc"
uv pip install --python "$TAU2_VENV/bin/python" rank-bm25

# Benchmark data (paths are checked relative to the Gym root).
export NEMO_GYM_TAU2_BENCH_DATA_REF=bxyu/nemo_gym_data
gym eval prepare --benchmark "$BENCH"
echo "Gym tau3 setup done"
