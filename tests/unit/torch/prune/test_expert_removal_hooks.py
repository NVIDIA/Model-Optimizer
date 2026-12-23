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

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from modelopt.torch.prune.importance_hooks import (
    Qwen3VLRemoveExpertsIndependentHook,
    RemoveExpertsIndependentHook,
)


class _DummyRemoveExpertsHook(RemoveExpertsIndependentHook):
    def get_router_logits_and_routed_experts(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


def _make_dummy_hook(
    num_local_experts: int, num_experts_per_tok: int = 2
) -> _DummyRemoveExpertsHook:
    moe = nn.Linear(4, 4, bias=False)
    block_config = SimpleNamespace(
        ffn=SimpleNamespace(
            moe=SimpleNamespace(
                num_local_experts=num_local_experts,
                num_experts_per_tok=num_experts_per_tok,
            )
        )
    )
    return _DummyRemoveExpertsHook(moe, {"block_config": block_config})


def test_remove_experts_to_dict_returns_per_expert_ranks():
    hook = _make_dummy_hook(num_local_experts=6)
    # Non-involution permutations so single argsort != double argsort for both metrics.
    mse = torch.tensor([0.3, 0.9, 0.7, 0.5, 0.2, 0.1], dtype=torch.float32)
    cosine = torch.tensor([-0.4, -0.5, -0.2, -0.6, -0.3, -0.1], dtype=torch.float32)
    hook.diffs["mse"] = mse.clone()
    hook.diffs["cosine"] = cosine.clone()
    hook.call_count = 2

    result = hook.to_dict()

    assert torch.allclose(result["mse_diffs"], mse / 2)
    assert torch.allclose(result["cosine_diffs"], cosine / 2)

    expected_cases = [
        ("expert_ranks_mse", "mse_diffs", torch.tensor([2, 5, 4, 3, 1, 0], dtype=torch.long)),
        ("expert_ranks_cosine", "cosine_diffs", torch.tensor([2, 1, 4, 0, 3, 5], dtype=torch.long)),
    ]
    for ranks_key, diffs_key, expected_ranks in expected_cases:
        ranks = result[ranks_key]
        diffs = result[diffs_key]
        assert ranks.device.type == "cpu"
        assert ranks.dtype == torch.long
        assert not torch.equal(expected_ranks, torch.argsort(diffs, stable=True))
        assert torch.equal(ranks, expected_ranks)
        for k in range(1, 6):
            top_by_rank = sorted(range(6), key=lambda i: ranks[i].item(), reverse=True)[:k]
            top_by_diff = sorted(range(6), key=lambda i: diffs[i].item(), reverse=True)[:k]
            assert top_by_rank == top_by_diff


def test_remove_experts_to_dict_stable_tie_breaking_128_experts():
    num_experts = 128
    hook = _make_dummy_hook(num_local_experts=num_experts)
    active_indices = [3, 17, 42, 64, 99, 125]
    unused_indices = [i for i in range(num_experts) if i not in active_indices]

    mse = torch.zeros(num_experts, dtype=torch.float32)
    mse[active_indices] = torch.tensor([0.4, 0.9, 0.2, 0.7, 0.1, 0.5], dtype=torch.float32)
    cosine = torch.zeros(num_experts, dtype=torch.float32)
    cosine[active_indices] = torch.tensor([-0.4, -0.9, -0.2, -0.7, -0.1, -0.5], dtype=torch.float32)

    hook.diffs["mse"] = mse.clone()
    hook.diffs["cosine"] = cosine.clone()
    hook.call_count = 1

    result = hook.to_dict()

    assert torch.equal(result["expert_ranks_mse"], torch.argsort(torch.argsort(mse, stable=True)))
    assert torch.equal(
        result["expert_ranks_cosine"], torch.argsort(torch.argsort(cosine, stable=True))
    )
    # Tied unused experts (0.0) must keep deterministic ascending expert-index order.
    assert torch.equal(
        result["expert_ranks_mse"][unused_indices],
        torch.arange(len(unused_indices), dtype=torch.long),
    )
    assert torch.equal(
        result["expert_ranks_cosine"][unused_indices],
        torch.arange(len(active_indices), num_experts, dtype=torch.long),
    )


def test_qwen3_vl_remove_experts_hook_ranks_match_diffs():
    pytest.importorskip("transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe")
    # Optional hf dependency, guarded above for partial torch-only unit test installs.
    from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeTextConfig
    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextModel

    torch.manual_seed(0)
    cfg = Qwen3VLMoeTextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=6,
        num_experts_per_tok=2,
    )
    model = Qwen3VLMoeTextModel(cfg).eval()
    moe = model.layers[0].mlp
    block_config = SimpleNamespace(
        ffn=SimpleNamespace(moe=SimpleNamespace(num_local_experts=6, num_experts_per_tok=2))
    )
    hook = Qwen3VLRemoveExpertsIndependentHook(moe, {"block_config": block_config})
    handle = moe.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(input_ids=torch.randint(0, 32, (2, 16)))
    finally:
        handle.remove()

    result = hook.to_dict()
    assert result["mse_diffs"].shape == (6,)
    assert (result["mse_diffs"] > 0).any()
    assert torch.equal(
        result["expert_ranks_mse"],
        torch.argsort(torch.argsort(result["mse_diffs"], stable=True)),
    )
    assert torch.equal(
        result["expert_ranks_cosine"],
        torch.argsort(torch.argsort(result["cosine_diffs"], stable=True)),
    )
