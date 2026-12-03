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

"""Amax synchronization over NCCL, and over more ranks than the CPU pool's two.

What the sync decides is tested on gloo, in tests/unit/torch/quantization/test_dist.py. What only
NCCL shows is where a rank with no amax puts the zero it contributes: on the collective's CUDA
device. The expert input amax tests sync over gloo groups too, but need two pairs of ranks.
"""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from _test_utils.torch.distributed.utils import bounded_collectives

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.model_calib import _every_rank_calibrating, max_calibrate
from modelopt.torch.quantization.nn.modules.tensor_quantizer import TensorQuantizer
from modelopt.torch.utils.distributed import (
    DistributedProcessGroup,
    DistributionPlan,
    ParallelState,
    set_distribution_plan,
)


def _per_tensor_job(rank, size, calibrated):
    device = torch.device(f"cuda:{rank}")
    q = TensorQuantizer(QuantizerAttributeConfig(num_bits=8)).to(device)
    if calibrated and rank == 0:
        q._set_buffer("_amax", torch.tensor(7.0, device=device))
    q.sync_amax_across_distributed_group(DistributedProcessGroup(dist.group.WORLD))
    if calibrated:
        assert q.amax.item() == pytest.approx(7.0)
    else:
        assert q.amax is None, "an all-zero sync must leave the quantizer uncalibrated, not amax==0"


@pytest.mark.parametrize("calibrated", [True, False], ids=["rank_0_only", "nobody"])
def test_per_tensor_amax_survives_uneven_calibration(need_2_gpus, dist_workers, calibrated):
    """A module only some ranks' batches reached. With one GPU no rank lacks the amax."""
    dist_workers.run(_per_tensor_job, calibrated=calibrated)


_PER_CHANNEL_INPUT_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": 8, "axis": -1}},
    ],
    "algorithm": "max",
}


def _uneven_expert_input_amax_job(rank, size):
    # Experts expert-parallel over rows of two ranks and data-parallel down the columns, a dense layer
    # data-parallel over every rank: gloo groups that time out, so a rank left waiting fails.
    timeout = timedelta(seconds=10)
    rows = [dist.new_group([r, r + 1], backend="gloo", timeout=timeout) for r in range(0, size, 2)]
    columns = [
        dist.new_group(list(range(c, size, 2)), backend="gloo", timeout=timeout) for c in range(2)
    ]
    world = dist.new_group(backend="gloo", timeout=timeout)
    try:
        model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 16))
        mtq.quantize(model, _PER_CHANNEL_INPUT_CFG, forward_loop=None)
        set_distribution_plan(model, DistributionPlan(size, ep_size=2))
        dense, experts = model
        dense._parallel_state = ParallelState(data_parallel_group=world)
        experts._parallel_state = ParallelState(
            data_parallel_group=columns[rank % 2], expert_model_parallel_group=rows[rank // 2]
        )
        experts._share_input_amax_across_ep = True

        def forward_loop(model):  # routing gave rank 1's experts no tokens
            dense(torch.ones(2, 16))
            if rank != 1:
                experts(torch.ones(2, 16))

        # Every rank calibrates in step, as in the AutoQuantize search.
        with (
            bounded_collectives(seconds=60),
            pytest.raises(RuntimeError, match="unevenly-calibrated"),
            _every_rank_calibrating(),
        ):
            max_calibrate(model, forward_loop)
    finally:
        for group in (*rows, *columns, world):
            dist.destroy_process_group(group)


def test_expert_input_amax_one_row_lacks_fails_every_row(need_4_gpus, dist_workers):
    """Rank 1's experts got no tokens, so its row refuses sharing their per-channel input amax: where
    every rank calibrates in step on an expert-parallel plan, every rank raises, not just that row,
    whose peers in the other row would wait for it in calibration's next collective, the
    completeness check across the ranks holding the same experts."""
    if dist_workers.world_size % 2:
        pytest.skip("rows of two ranks need an even number of GPUs")
    dist_workers.run(_uneven_expert_input_amax_job)


def _experts_on_one_pair_job(rank, size):
    # Every calibration group within a pair of ranks, routed experts on the first pair only, and no
    # recorded plan: each pair calibrates on its own, with no collective across the pairs.
    timeout = timedelta(seconds=10)
    pairs = [dist.new_group([r, r + 1], backend="gloo", timeout=timeout) for r in range(0, size, 2)]
    pair = pairs[rank // 2]
    try:
        model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 16))
        mtq.quantize(model, _PER_CHANNEL_INPUT_CFG, forward_loop=None)
        for module in model:
            module._parallel_state = ParallelState(data_parallel_group=pair)
        if rank < 2:  # the first pair's second layer holds experts sharded over the pair
            model[1]._parallel_state = ParallelState(-1, expert_model_parallel_group=pair)
            model[1]._share_input_amax_across_ep = True
        with bounded_collectives(seconds=60):
            max_calibrate(model, lambda model: model(torch.ones(2, 16)))
        assert model[1].input_quantizer.amax is not None
    finally:
        for group in pairs:
            dist.destroy_process_group(group)


def test_expert_input_amax_shared_within_one_pair_calibrates(need_4_gpus, dist_workers):
    """Without a recorded plan, a pair of ranks shares its experts' input amax over its own group
    alone, so the pairs without experts calibrate too, joining no collective of the other pair's."""
    if dist_workers.world_size % 2:
        pytest.skip("pairs of ranks need an even number of GPUs")
    dist_workers.run(_experts_on_one_pair_job)
