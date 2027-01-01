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

# Acceptance benchmark of a hierarchical draft that first proves vLLM serves it.
# A vLLM without the hierarchical head, or a draft that does not enable it, would
# serve the dense head and the benchmark would silently measure the baseline.
#
# Required environment:
#   HF_MODEL_CKPT   Target checkpoint
# Args are passed through to common/specdec_bench/run.sh and must include
# --draft_model_dir; --draft_length and --runtime_params are reused for the check.

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source ${SCRIPT_DIR}/../service_utils.sh

: "${HF_MODEL_CKPT:?HF_MODEL_CKPT is not set}"

DRAFT="" DRAFT_LENGTH=7 RUNTIME_PARAMS=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    # Launcher args may carry a flag and its value in one string.
    read -r -a words <<< "${args[$i]}"
    [ ${#words[@]} -eq 1 ] && words+=("${args[$((i + 1))]:-}")
    case "${words[0]}" in
        --draft_model_dir) DRAFT=${words[1]} ;;
        --draft_length) DRAFT_LENGTH=${words[1]} ;;
        --runtime_params) RUNTIME_PARAMS=${words[1]} ;;
    esac
done
: "${DRAFT:?--draft_model_dir is required}"

CHECK=modules/Model-Optimizer/examples/speculative_decoding/hlm/check_hlm_serving.py
if ! python3 "${CHECK}" --model "${HF_MODEL_CKPT}" --draft "${DRAFT}" \
        --num-speculative-tokens "${DRAFT_LENGTH}" \
        ${RUNTIME_PARAMS:+--engine-args "${RUNTIME_PARAMS}"}; then
    report_result "FAIL: hlm_bench: vLLM did not serve ${DRAFT} with its hierarchical head"
    exit 1
fi

exec bash "${SCRIPT_DIR}/../specdec_bench/run.sh" "$@"
