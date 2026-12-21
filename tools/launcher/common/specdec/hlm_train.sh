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

# Cluster the LM head, train the hierarchical router, and export a vLLM draft.
# Single GPU: the router is num_clusters x hidden_size.
#
# Required environment:
#   HF_MODEL_CKPT   Checkpoint holding the draft LM head and draft weights
#   DATA_DIR        Output of hlm_dump.sh
#   OUTPUT_DIR      Receives clusters/, router/ and draft/
#   NUM_CLUSTERS    Must divide the vocabulary size
#   TOP_K           Clusters kept per draft step in the exported config
# Optional:
#   WEIGHT_PREFIX   Copy only these draft tensors (default mtp., for MTP heads
#                   stored inside the target checkpoint)
# Args are passed through to train_router.py.

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source ${SCRIPT_DIR}/../service_utils.sh
trap 'error_handler $0 $LINENO' ERR
trap 'exit_handler' EXIT
# Stop at the first failed stage, so export never packages a stale router.
set -e

: "${HF_MODEL_CKPT:?HF_MODEL_CKPT is not set}"
: "${DATA_DIR:?DATA_DIR is not set}"
: "${OUTPUT_DIR:?OUTPUT_DIR is not set}"
: "${NUM_CLUSTERS:?NUM_CLUSTERS is not set}"
: "${TOP_K:?TOP_K is not set}"

export PYTHONPATH=${PWD}/modules/Model-Optimizer:${PYTHONPATH:-}
cd modules/Model-Optimizer/examples/speculative_decoding/hlm

python3 cluster_lm_head.py \
    --model "${HF_MODEL_CKPT}" \
    --num-clusters "${NUM_CLUSTERS}" \
    --output "${OUTPUT_DIR}/clusters/token_ordering.pt"

python3 train_router.py \
    --model "${HF_MODEL_CKPT}" \
    --token-ordering "${OUTPUT_DIR}/clusters/token_ordering.pt" \
    --num-clusters "${NUM_CLUSTERS}" \
    --data "${DATA_DIR}" \
    --output-dir "${OUTPUT_DIR}/router" \
    "$@"

python3 export_draft.py \
    --router "${OUTPUT_DIR}/router" \
    --source "${HF_MODEL_CKPT}" \
    --weight-prefix "${WEIGHT_PREFIX:-mtp.}" \
    --top-k "${TOP_K}" \
    --output-dir "${OUTPUT_DIR}/draft"

report_result "PASS: hlm_train (draft at ${OUTPUT_DIR}/draft)"
