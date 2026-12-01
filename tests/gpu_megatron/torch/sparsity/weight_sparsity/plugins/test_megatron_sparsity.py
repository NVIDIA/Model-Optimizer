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

import copy
from functools import partial

import pytest
import torch
from _test_utils.torch.megatron.models import MegatronModel, get_mcore_gpt_model
from _test_utils.torch.megatron.utils import (
    get_forward,
    initialize_for_megatron,
    load_distributed_checkpoint,
    save_distributed_checkpoint,
    sharded_state_dict_test_helper,
)
from _test_utils.torch.sparsity.utils import sample_subnet_with_sparsity
from megatron.core.parallel_state import destroy_model_parallel, get_tensor_model_parallel_group

import modelopt.torch.quantization as mtq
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
    # The old layout loads right at the same TP size only. Sparsity and quantization stacked at
    # TP > 1 also save the mask without its TP sharding (OMNIML-6311), so that case uses TP=1.
    save_tp = 1 if legacy else 2
    initialize_for_megatron(tensor_model_parallel_size=save_tp, seed=1234)
    source = get_mcore_gpt_model(tensor_model_parallel_size=save_tp).cuda()
    mts.sparsify(source, "sparse_magnitude")
    if legacy:
        # A later mode's replay converts the MLP again, which must keep the restored mask layout.
        mtq.quantize(source, copy.deepcopy(mtq.FP8_DEFAULT_CFG), get_forward(source))
    # Megatron's order: all gate rows, then all up rows (each rank holds its own gate and up rows).
    expected = {}
    for name, mask in _fc1_masks(source).items():
        shards = [torch.empty_like(mask) for _ in range(save_tp)]
        torch.distributed.all_gather(shards, mask, group=get_tensor_model_parallel_group())
        expected[name] = torch.cat(
            [s.chunk(2)[0] for s in shards] + [s.chunk(2)[1] for s in shards]
        )
    if legacy:
        # Saved as before: one key for the whole mask, and no record of the SwiGLU layout.
        for _, _, metadata in ModeloptStateManager(source).modes_with_states():
            metadata.pop("megatron_swiglu_weight_mask", None)
        for module in source.modules():
            if hasattr(module, "_swiglu_weight_mask"):
                module._swiglu_weight_mask = False
    save_distributed_checkpoint(tmp_path, source)
    save_sharded_modelopt_state([source], tmp_path)
    torch.distributed.barrier()
    del source
    destroy_model_parallel()

    initialize_for_megatron(tensor_model_parallel_size=1, seed=1234)
    target = get_mcore_gpt_model(tensor_model_parallel_size=1).cuda()
    restore_sharded_modelopt_state([target], tmp_path)
    target = load_distributed_checkpoint(tmp_path, target)
    masks = _fc1_masks(target)
    assert masks.keys() == expected.keys()
    for name, mask in masks.items():
        assert torch.equal(mask, expected[name])


@pytest.mark.parametrize("legacy", [False, True])
def test_swiglu_weight_mask_tp_reshard(dist_workers_size_2, tmp_path, legacy):
    """A gated linear_fc1's mask loads on its rows at another TP size; one saved before still loads."""
    dist_workers_size_2.run(partial(_test_swiglu_weight_mask_tp_reshard, tmp_path, legacy))


def _test_resparsify_after_legacy_export(rank, size):
    initialize_for_megatron(seed=1234)
    model = get_mcore_gpt_model().cuda()
    mts.sparsify(model, "sparse_magnitude")
    # As restored from a checkpoint saved before the SwiGLU mask layout.
    for module in model.modules():
        if hasattr(module, "_swiglu_weight_mask"):
            module._swiglu_weight_mask = False
    mts.export(model)
    mts.sparsify(model, "sparse_magnitude")
    layouts = [m._swiglu_weight_mask for m in model.modules() if hasattr(m, "_swiglu_weight_mask")]
    assert layouts and all(layouts)


def test_resparsify_after_legacy_export(dist_workers_size_2):
    """Sparsifying again after the final export saves masks in the layout its metadata records."""
    dist_workers_size_2.run(_test_resparsify_after_legacy_export)
