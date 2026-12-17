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

"""FP32 prompt handoff and per-token rounding through the GDN and KDA adapters."""

import pytest
import torch

from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.linear_attention import (
    LinearAttentionConfig,
    gdn_state_qat,
    kda_state_qat,
)
from modelopt.torch.quantization.nn import TensorQuantizer


@pytest.mark.parametrize("per_key", [False, True])
@pytest.mark.parametrize("rounding", ["rne_norm", "zbsr"])
def test_fp4_state_handoff(per_key, rounding):
    # A fixed zero key leaves the incoming state unchanged except for QDQ.
    # Its first coefficient rounds to zero in a K128 row containing six.
    base = torch.zeros(2, 3, 1, 128, dtype=torch.bfloat16, device="cuda")
    q = base.clone()
    q[..., 0] = 1
    state = base.new_zeros((2, 1, 128, 128), dtype=torch.float32)
    state[:, :, 0] = 0.125
    state[:, :, 1] = 6
    state.requires_grad_()
    raw = q.new_full((2, 3, 1), -100)
    rate = state.new_zeros(1)
    policy = LinearAttentionConfig(backend="serving", state_format=f"e2m1_k128_fp32_{rounding}")
    quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=(2, 1), type="dynamic", pass_through_bwd=True, block_sizes={-1: 128}
        )
    ).cuda()
    fn = kda_state_qat if per_key else gdn_state_qat
    gates = base.float() if per_key else -torch.nn.functional.softplus(raw.float())
    out, _ = fn(
        q,
        base,
        base,
        gates,
        raw.float().sigmoid(),
        policy=policy,
        state_quantizer=quantizer,
        initial_state=state,
        scale=1.0,
        prefill_lengths=[0, 0],
        sequence_lengths=[3, 2],
        gate_inputs=None if per_key else (raw, raw, rate, rate),
    )
    assert torch.all(out[:, 0] == 0.125)
    assert not out[:, 1:].count_nonzero()
    (grad,) = torch.autograd.grad(out[:, 1].float().sum(), state)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("tokens", [2, 3])
def test_gdn_column_rates_decay_by_head(tokens):
    # Zero keys give pure decay. Even when T == H, the rates belong to heads.
    q = torch.zeros(1, tokens, 2, 128, device="cuda", dtype=torch.bfloat16)
    q[..., 0] = 1
    k = torch.zeros_like(q)
    v = torch.zeros_like(q[..., :32])
    state = q.new_ones(1, 2, 128, 32, dtype=torch.float32)
    raw = q.new_zeros(1, tokens, 2)
    rate = state.new_tensor([[1.0], [2.0]]).log()
    decay = state.new_tensor([0.5, 0.25])
    out, _ = gdn_state_qat(
        q,
        k,
        v,
        decay.log().expand_as(raw),
        raw.float().sigmoid(),
        initial_state=state,
        scale=1.0,
        policy=LinearAttentionConfig(backend="serving", state_format="e2m1_k128_fp32_rne_norm"),
        prefill_lengths=[0],
        gate_inputs=(raw, raw, rate, state.new_zeros(2)),
    )
    steps = torch.arange(1, tokens + 1, device=q.device)
    expected = decay ** steps[:, None]
    torch.testing.assert_close(out[0, :, :, 0].float(), expected, atol=0, rtol=0)
