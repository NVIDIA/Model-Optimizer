# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from functools import partial

import pytest
import torch
from _test_utils.torch.megatron.models import MegatronModel, get_mcore_gpt_model
from _test_utils.torch.megatron.utils import (
    initialize_for_megatron,
    load_distributed_checkpoint,
    save_distributed_checkpoint,
    sharded_state_dict_test_helper,
)
from _test_utils.torch.sparsity.utils import sample_subnet_with_sparsity
from megatron.core.parallel_state import (
    destroy_model_parallel,
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_rank,
)

import modelopt.torch.sparsity as mts
from modelopt.torch.opt.conversion import ModeloptStateManager, apply_mode
from modelopt.torch.opt.plugins import restore_sharded_modelopt_state, save_sharded_modelopt_state


def _test_sharded_state_dict(tmp_path, rank, size):
    initialize_for_megatron()

    model_ref = MegatronModel(size).cuda()
    input = model_ref.get_dummy_input().cuda()

    model_ref = apply_mode(model_ref, "sparse_magnitude")
    sample_subnet_with_sparsity(model_ref)

    model_test = MegatronModel(size).cuda()

    sharded_state_dict_test_helper(tmp_path, model_ref, model_test, lambda model: model(input))


def test_sharded_state_dict(dist_workers, tmp_path):
    dist_workers.run(partial(_test_sharded_state_dict, tmp_path))


def _fc1_masks(model):
    return {
        name: module._weight_mask
        for name, module in model.named_modules()
        if name.endswith("mlp.linear_fc1")
    }


def _test_swiglu_weight_mask_tp_reshard(tmp_path, legacy, rank, size):
    initialize_for_megatron(tensor_model_parallel_size=2, seed=1234)
    source = get_mcore_gpt_model(tensor_model_parallel_size=2).cuda()
    mts.sparsify(source, "sparse_magnitude")
    # Megatron's order: all gate rows, then all up rows (each rank holds its own gate and up rows).
    expected = {}
    for name, mask in _fc1_masks(source).items():
        shards = [torch.empty_like(mask) for _ in range(size)]
        torch.distributed.all_gather(shards, mask, group=get_tensor_model_parallel_group())
        expected[name] = torch.cat(
            [s.chunk(2)[0] for s in shards] + [s.chunk(2)[1] for s in shards]
        )
    if legacy:
        # Saved as before: one key for the whole mask, and no record of the SwiGLU layout.
        ModeloptStateManager(source)._last_metadata.pop("megatron_swiglu_weight_mask", None)
        for module in source.modules():
            if hasattr(module, "_swiglu_weight_mask"):
                module._swiglu_weight_mask = False
    save_distributed_checkpoint(tmp_path, source)
    save_sharded_modelopt_state([source], tmp_path)
    torch.distributed.barrier()
    del source
    destroy_model_parallel()

    # The old layout loads right at the same TP size only.
    load_tp = 2 if legacy else 1
    initialize_for_megatron(tensor_model_parallel_size=load_tp, seed=1234)
    target = get_mcore_gpt_model(tensor_model_parallel_size=load_tp).cuda()
    restore_sharded_modelopt_state([target], tmp_path)
    target = load_distributed_checkpoint(tmp_path, target)
    masks = _fc1_masks(target)
    assert masks.keys() == expected.keys()
    tp_rank = get_tensor_model_parallel_rank()
    for name, mask in masks.items():
        gate, up = expected[name].chunk(2)
        assert torch.equal(
            mask, torch.cat([gate.chunk(load_tp)[tp_rank], up.chunk(load_tp)[tp_rank]])
        )


@pytest.mark.parametrize("legacy", [False, True])
def test_swiglu_weight_mask_tp_reshard(dist_workers_size_2, tmp_path, legacy):
    """A gated linear_fc1's mask loads on its rows at another TP size; one saved before still loads."""
    dist_workers_size_2.run(partial(_test_swiglu_weight_mask_tp_reshard, tmp_path, legacy))
