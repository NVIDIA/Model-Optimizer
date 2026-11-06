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

"""Qwen3.5-MoE specifics of SoloSpec: the draft pass's expert routing, and Qwen3.5's warning."""

from contextlib import contextmanager
from functools import cache, partial

import torch
import torch.nn.functional as F

from modelopt.torch.models.qwen3_5.modeling_solospec import warn_on_gated_deltanet_kernels
from modelopt.torch.speculative.plugins.solospec_draft import draft_valid_rows
from modelopt.torch.speculative.plugins.solospec_families import register_modeling, route_topk

# Registers on import; exports nothing.
__all__: list[str] = []


def _routers(model):
    # Imported on use, so that importing SoloSpec does not load every family's modeling code.
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter

    routers = [m for m in model.modules() if isinstance(m, Qwen3_5MoeTopKRouter)]
    if not routers:
        raise NotImplementedError("This Qwen3.5-MoE has no MoE layers to route.")
    return routers


def draft_topk(model, k: int):
    """Route each token of a draft forward to its top k experts, renormalized over them."""
    return route_topk(_routers(model), "top_k", k, "Qwen3.5-MoE")


# The SoloSpec authors' vote weights of draft rows 1, 2, ... (after Nemotron's serving rule); the
# last one holds past the end. They let the first rows, which decide
# acceptance, choose the experts.
_ROW_VOTES = (10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5) + (1.0,) * 10 + (0.5,) * 12


@cache
def _row_votes(block_len: int, device: torch.device) -> torch.Tensor:
    """[block_len] vote weights, none for the pending row 0.

    Cached: one tensor per device instead of a host-to-device copy on every router call, which a
    captured forward could not make.
    """
    rows = torch.arange(block_len - 1).clamp(max=len(_ROW_VOTES) - 1)
    return torch.cat([torch.zeros(1), torch.tensor(_ROW_VOTES)[rows]]).to(device)


def draft_shared_topk(model, k: int, block_len: int):
    """Route each draft block to the k experts of its router probabilities, pooled over its rows.

    The rows after the pending one vote with the authors' weights (``_ROW_VOTES``), ties going to
    the lower expert id. Unlike the authors' online blocks, a window can reach past its sequence:
    those rows do not vote. Every row weighs the k experts by its own probabilities, renormalized
    over them.
    """
    routers = _routers(model)
    if k > routers[0].num_experts:
        raise ValueError(
            f"solospec_draft_moe_shared_topk {k} exceeds the model's {routers[0].num_experts} "
            "experts."
        )
    return _routing(routers, partial(_shared_forward, k=k, block_len=block_len))


def _shared_forward(router, hidden_states, k, block_len):
    hidden_states = hidden_states.reshape(-1, router.hidden_dim)
    logits = F.linear(hidden_states, router.weight)
    # Read on every call: the valid rows change with every pass.
    valid_rows = draft_valid_rows()
    assert valid_rows is not None, "draft_forward sets the valid rows of a draft forward"
    valid = torch.arange(block_len, device=logits.device) < valid_rows[:, None]  # [W, bl]
    votes = _row_votes(block_len, logits.device) * valid
    probs = F.softmax(logits, dtype=torch.float, dim=-1).view(*valid.shape, -1)  # [W, bl, E]
    pooled = (probs * votes[..., None]).sum(1)  # [W, E]
    shared = pooled.argsort(dim=-1, descending=True, stable=True)[:, :k]  # [W, k]
    index = shared[:, None].expand(-1, valid.shape[1], -1)
    # An expert chosen by the voting rows can have zero full-softmax mass on the pending row.
    selected_logits = logits.view_as(probs).gather(-1, index)
    weights = F.softmax(selected_logits, dtype=torch.float, dim=-1)
    return logits, weights.reshape(-1, k).to(logits.dtype), index.reshape(-1, k)


@contextmanager
def _routing(routers, forward):
    """Give every router ``forward(router, hidden_states)``, and its own back on exit."""
    # A router can hold its own forward, as hook libraries set it.
    own = [vars(r).get("forward") for r in routers]
    for r in routers:
        r.forward = partial(forward, r)
    try:
        yield
    finally:
        for r, f in zip(routers, own):
            if f is None:
                del r.forward
            else:
                r.forward = f


for _model_type in ("qwen3_5_moe", "qwen3_5_moe_text"):
    register_modeling(
        _model_type,
        match_serving_numerics=warn_on_gated_deltanet_kernels,
        draft_topk=draft_topk,
        draft_shared_topk=draft_shared_topk,
    )
