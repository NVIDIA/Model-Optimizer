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

# Record draft-head hidden states for hierarchical LM-head training, one prompt
# shard per GPU. Runs in a vLLM container; does not import modelopt.
#
# Required environment:
#   HF_MODEL_CKPT   Target checkpoint with its MTP head
#   OUTPUT_DIR      Where hidden_*.safetensors and stats_*.json go
# Args are passed through to dump_draft_hidden_states_vllm.py (e.g. --prompts).

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source ${SCRIPT_DIR}/../service_utils.sh

: "${HF_MODEL_CKPT:?HF_MODEL_CKPT is not set}"
: "${OUTPUT_DIR:?OUTPUT_DIR is not set}"
DUMP=modules/Model-Optimizer/examples/speculative_decoding/hlm/dump_draft_hidden_states_vllm.py

# A vLLM without the hierarchical head ignores the router tensors and serves the
# dense head, so a later acceptance check would silently measure the baseline.
# Set REQUIRE_HLM_SERVING=1 when this image also serves the trained draft.
if [ "${REQUIRE_HLM_SERVING:-0}" = "1" ] && \
    ! python3 -c "import vllm.model_executor.layers.hierarchical_lm_head" 2>/dev/null; then
    report_result "FAIL: vLLM $(python3 -c 'import vllm; print(vllm.__version__)') lacks the hierarchical LM head (vllm-project/vllm#67300)"
    exit 1
fi
NUM_SHARDS=${NUM_SHARDS:-${LOCAL_NUM_GPUS}}
mkdir -p "${OUTPUT_DIR}"

# Index into the GPUs this job was given, not physical ids.
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((LOCAL_NUM_GPUS - 1)))}"
if (( NUM_SHARDS > ${#GPUS[@]} )); then
    echo "NUM_SHARDS=${NUM_SHARDS} exceeds the ${#GPUS[@]} visible GPUs"
    exit 1
fi

pids=()
for ((shard = 0; shard < NUM_SHARDS; shard++)); do
    CUDA_VISIBLE_DEVICES=${GPUS[$shard]} python3 "${DUMP}" \
        --model "${HF_MODEL_CKPT}" \
        --output-dir "${OUTPUT_DIR}" \
        --num-shards "${NUM_SHARDS}" \
        --shard-index "${shard}" \
        "$@" > "${OUTPUT_DIR}/dump_s${shard}.log" 2>&1 &
    pids+=($!)
done

failed=0
for shard in "${!pids[@]}"; do
    if ! wait "${pids[$shard]}"; then
        echo "shard ${shard} failed; last lines of its log:"
        tail -30 "${OUTPUT_DIR}/dump_s${shard}.log"
        failed=1
    fi
done
cat "${OUTPUT_DIR}"/stats_s*.json 2>/dev/null

if [ ${failed} -ne 0 ]; then
    report_result "FAIL: hlm_dump"
    exit 1
fi
report_result "PASS: hlm_dump ($(ls "${OUTPUT_DIR}"/hidden_*.safetensors | wc -l) shards)"
