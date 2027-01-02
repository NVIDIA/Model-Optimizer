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

#SBATCH --nodes=96 --ntasks-per-node=4 --gpus-per-node=4 --exclusive --time=04:00:00
#SBATCH --job-name=lightning-kd

# One job of the two-phase distillation in the README (Section 3). PHASE=1: 80B tokens at 8K from the
# pruned model. PHASE=2: 20B tokens at 32K from the phase 1 export. Each job saves and exits before its
# time limit, and the next job in the chain resumes from ${OUT}/checkpoints.
# Needs PHASE, TEACHER, WORKDIR and DATA_BLEND (the data_blend.txt from data preparation); CONTAINER_ARGS
# holds the srun options that start nvcr.io/nvidia/nemo:26.12 with this repository at /opt/Model-Optimizer.
set -euo pipefail
: "${PHASE:?}" "${TEACHER:?}" "${WORKDIR:?}" "${DATA_BLEND:?}"

case ${PHASE} in
1)
    STUDENT=${WORKDIR}/Lightning-Pruned-22B-A3B
    OUT=${WORKDIR}/distill_phase1_8k
    TRAIN_ITERS=12716 # 80B tokens / (768 x 8192)
    # A checkpoint about every 10B tokens. The lr and gbs are distill.py's defaults.
    PHASE_ARGS="--cp_size 1 --seq_length 8192 --mbs 2 --gbs 768
        --lr 1e-4 --min_lr 1e-5 --lr_warmup_iters 50 --eval_interval 1590 --save_interval 1590"
    ;;
2)
    STUDENT=${WORKDIR}/distill_phase1_8k/hf_export
    # A phase 1 job that reaches its time limit also exits 0, so afterok alone does not prove phase 1 is done.
    [ -f "${STUDENT}/model.safetensors.index.json" ] || {
        echo "phase 1 export missing" >&2
        exit 1
    }
    OUT=${WORKDIR}/distill_phase2_32k
    TRAIN_ITERS=3179 # 20B tokens / (192 x 32768)
    # Same tokens per step as phase 1; the short warmup rebuilds the optimizer state, which restarts from zero.
    # A new seed reshuffles the blend, and a checkpoint comes about every 5B tokens.
    PHASE_ARGS="--cp_size 2 --seq_length 32768 --mbs 1 --gbs 192 --seed 5678
        --lr 2e-5 --min_lr 1e-5 --lr_warmup_iters 10 --eval_interval 795 --save_interval 795"
    ;;
*)
    echo "PHASE must be 1 or 2" >&2
    exit 1
    ;;
esac

# Skip if an earlier job in the chain already finished and exported this phase.
[ "$(cat "${OUT}/checkpoints/latest_checkpointed_iteration.txt" 2>/dev/null)" = "${TRAIN_ITERS}" ] &&
    [ -f "${OUT}/hf_export/model.safetensors.index.json" ] && exit 0

DATA_PATHS=$(cat "${DATA_BLEND}")
MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
export STUDENT OUT TRAIN_ITERS PHASE_ARGS DATA_PATHS MASTER_ADDR MASTER_PORT=29500

# One task per GPU, each mapping its Slurm rank to the variables torch.distributed reads.
# PHASE_ARGS and DATA_PATHS are unquoted on purpose: they split into arguments and `weight path` pairs.
# shellcheck disable=SC2086,SC2016
srun ${CONTAINER_ARGS:-} bash -c 'export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
python -u /opt/Model-Optimizer/examples/megatron_bridge/distill.py \
    --teacher_hf_path ${TEACHER} \
    --student_hf_path ${STUDENT} \
    --trust_remote_code \
    --tp_size 1 --pp_size 1 --ep_size 4 \
    ${PHASE_ARGS} \
    --data_paths ${DATA_PATHS} \
    --data_path_to_cache ${WORKDIR}/data_cache \
    --train_iters ${TRAIN_ITERS} \
    --eval_iters 8 \
    --checkpoint_keep_last -1 \
    --exit_duration_in_mins 215 \
    --log_interval 10 \
    --output_dir ${OUT} \
    --hf_export_path ${OUT}/hf_export'
