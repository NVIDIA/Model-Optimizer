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

"""Checkpoint compatibility between dense and sharded master-weight AdamW."""

import copy

import pytest
import torch

from modelopt.torch.speculative.plugins.master_weight_adamw import MasterWeightAdamW
from modelopt.torch.speculative.plugins.sharded_adamw import ShardedMasterWeightAdamW


def _sharded_adamw_job(rank, size):
    weights = [torch.nn.Parameter(torch.ones(n, dtype=torch.bfloat16)) for n in (5, 3, 2)]
    dense = MasterWeightAdamW([{"params": weights[:1]}, {"params": weights[1:], "lr": 0.01}])
    for p in weights[:2]:
        p.grad = torch.ones_like(p)
    dense.step()

    params = [torch.nn.Parameter(p.detach().clone()) for p in weights]
    sharded = ShardedMasterWeightAdamW([{"params": params[:1]}, {"params": params[1:]}], size)
    sharded.load_state_dict(copy.deepcopy(dense.state_dict()))
    for i in range(2):
        for j, (p, q) in enumerate(zip(weights, params, strict=True)):
            p.grad = q.grad = torch.full_like(p, i + j + 1)
        dense.step()
        sharded.step()
        for p, q in zip(weights, params, strict=True):
            torch.testing.assert_close(q, p, rtol=0, atol=0)
        assert 0 < len(sharded.state) < len(weights)
        with pytest.raises(RuntimeError):
            sharded.state_dict()
        sharded.consolidate_state_dict()
        if rank == 0:
            torch.testing.assert_close(sharded.state_dict(), dense.state_dict(), rtol=0, atol=0)


def test_sharded_master_weights_resume(cpu_dist_workers):
    """A dense checkpoint must survive sharding and another save, including late gradients."""
    cpu_dist_workers.run(_sharded_adamw_job)
