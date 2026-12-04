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

# Tree decoding tools of examples/speculative_decoding/solospec_tools for the ModelOpt Launcher, in
# one task on one node, which a few thousand prompts need no more than. The first arg is the mode:
#
#   measure <measure_acceptance.py args>: one process per GPU on its share of the prompts, then the
#       acceptance length of all shards; records tree steps with --record_topk. Pass --output_dir
#       and its directory as two args.
#   train_head <train_tree_head.py args>: trains the re-scorer head on one GPU.

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source ${SCRIPT_DIR}/../service_utils.sh

# SoloSpec needs transformers 5.18, on which DFlash-family drafters decode trees too.
pip install -r modules/Model-Optimizer/examples/speculative_decoding/requirements-solospec.txt

###################################################################################################

trap 'error_handler $0 $LINENO' ERR
trap 'exit_handler' EXIT

if [ "${SLURM_NTASKS:-1}" != 1 ]; then
    echo "ERROR: run one task: tree_decoding.sh starts a process per GPU itself" >&2
    exit 1
fi

TOOLS=modules/Model-Optimizer/examples/speculative_decoding/solospec_tools
MODE=$1
shift

case "$MODE" in
measure)
    OUTPUT_DIR=""
    PREV=""
    for ARG in "$@"; do
        [ "$PREV" = --output_dir ] && OUTPUT_DIR=$ARG
        PREV=$ARG
    done
    if [ -z "$OUTPUT_DIR" ]; then
        echo "ERROR: pass --output_dir <dir>" >&2
        exit 1
    fi
    PIDS=()
    for ((RANK = 0; RANK < LOCAL_NUM_GPUS; RANK++)); do
        CUDA_VISIBLE_DEVICES=$RANK python3 $TOOLS/measure_acceptance.py "$@" \
            --rank $RANK --world_size $LOCAL_NUM_GPUS &
        PIDS+=($!)
    done
    FAILED=0
    for PID in "${PIDS[@]}"; do
        wait $PID || FAILED=1
    done
    if [ "$FAILED" != 0 ]; then
        echo "ERROR: a measure_acceptance.py process failed" >&2
        exit 1
    fi
    python3 $TOOLS/measure_acceptance.py --summarize "$OUTPUT_DIR"
    ;;
train_head)
    CUDA_VISIBLE_DEVICES=0 python3 $TOOLS/train_tree_head.py "$@"
    ;;
*)
    echo "ERROR: the first arg is the mode, measure or train_head, not '${MODE}'" >&2
    exit 1
    ;;
esac
