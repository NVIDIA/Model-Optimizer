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

"""The Triton master-weight AdamW update against torch's fused one."""

import pytest
import torch

import modelopt.torch.speculative.plugins.master_weight_adamw as master_weight_adamw
from modelopt.torch.speculative.plugins.master_weight_adamw import MasterWeightAdamW

SHAPES_AND_DTYPES = [
    ((1000, 37), torch.bfloat16),
    ((4097,), torch.bfloat16),  # a partial last block
    ((3, 5, 7), torch.float32),  # no master: updated in place
]


def _params():
    gen = torch.Generator(device="cuda").manual_seed(0)
    return [
        torch.nn.Parameter(torch.randn(shape, generator=gen, device="cuda").to(dtype))
        for shape, dtype in SHAPES_AND_DTYPES
    ]


@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
@pytest.mark.parametrize("max_norm", [None, 0.5, 1e9])  # no clip, clip active, clip inert
def test_triton_update_is_bit_identical(monkeypatch, weight_decay, max_norm):
    """Parameters, masters, moments and steps, over steps with a changing learning rate."""
    params = {"torch": _params(), "triton": _params()}
    optimizers = {
        name: MasterWeightAdamW(
            [{"params": ps[:2], "weight_decay": weight_decay}, {"params": ps[2:]}],
            lr=1e-3,
            fused=True,
        )
        for name, ps in params.items()
    }
    gen = torch.Generator(device="cuda").manual_seed(1)
    for step in range(4):
        grads = [
            torch.randn(p.shape, generator=gen, device="cuda").to(p.dtype) for p in params["torch"]
        ]
        for name, optimizer in optimizers.items():
            for group in optimizer.param_groups:
                group["lr"] = 1e-3 * (step + 1)
            for p, g in zip(params[name], grads):
                p.grad = g.clone()
            with monkeypatch.context() as patch:
                if name == "torch":
                    patch.setattr(master_weight_adamw, "triton", None)
                if max_norm is not None:
                    optimizer.clip_grad_norm_(params[name], max_norm)
                optimizer.step()
        for p_ref, p in zip(params["torch"], params["triton"]):
            assert torch.equal(p, p_ref), step
            ref_state, state = optimizers["torch"].state[p_ref], optimizers["triton"].state[p]
            assert ref_state.keys() == state.keys()
            for key in ref_state:
                assert torch.equal(state[key], ref_state[key]), (step, key)
