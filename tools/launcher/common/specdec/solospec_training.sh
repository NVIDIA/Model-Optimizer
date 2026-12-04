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

# SoloSpec drafter training for the ModelOpt Launcher, through launch_train.sh. The args go to
# main.py: --config <SoloSpec recipe> and key=value overrides. Training saves a LoRA adapter to
# training.output_dir and to its checkpoints, with no export step.
#
# Multi-node env vars (set by Slurm or user):
#   NUM_NODES       — number of nodes (default: 1)
#   HEAD_NODE_IP    — head node address (default: the job's first node)

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source ${SCRIPT_DIR}/../service_utils.sh

# SoloSpec needs transformers 5.18; requirements.txt pins an older one.
pip install -r modules/Model-Optimizer/examples/speculative_decoding/requirements-solospec.txt

###################################################################################################

trap 'error_handler $0 $LINENO' ERR
trap 'exit_handler' EXIT

MULTI_NODE_ARGS=()
if [ "${NUM_NODES:-1}" != 1 ]; then
    FIRST_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" 2>/dev/null | head -1)
    HEAD_NODE_IP=${HEAD_NODE_IP:-${FIRST_NODE:-$SLURM_LAUNCH_NODE_IPADDR}}
    MULTI_NODE_ARGS=(--num_nodes "$NUM_NODES" --head_node_ip "$HEAD_NODE_IP")
fi

# SoloSpec refuses autocast, which launch_train.sh turns on by default.
MIXED_PRECISION=no bash modules/Model-Optimizer/examples/speculative_decoding/launch_train.sh \
    "$@" "${MULTI_NODE_ARGS[@]}"
