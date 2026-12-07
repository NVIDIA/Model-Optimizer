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

"""The Triton head-statistics kernel against the ``torch.compile`` path it replaces."""

import pytest
import torch

import modelopt.torch.speculative.plugins.dflash_head_stats as head_stats
from modelopt.torch.speculative.plugins.dflash_head_stats import TERMS, HeadRequest

ROWS, HIDDEN, VOCAB = 300, 64, 5000  # VOCAB not a multiple of the kernel's tile


def _run(monkeypatch, triton_path, request, teacher_kind, dtype):
    if not triton_path:
        monkeypatch.setattr(head_stats, "triton", None)
    gen = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.randn(VOCAB, HIDDEN, generator=gen, device="cuda").to(dtype)
    hidden = torch.randn(ROWS, HIDDEN, generator=gen, device="cuda", requires_grad=True)
    teacher = (
        {"teacher_hidden": torch.randn(ROWS, HIDDEN, generator=gen, device="cuda").to(dtype)}
        if teacher_kind == "hidden"
        else {
            "teacher_logits": (3 * torch.randn(ROWS, VOCAB, generator=gen, device="cuda")).to(dtype)
        }
    )
    targets = torch.randint(0, VOCAB, (ROWS,), generator=gen, device="cuda")
    stats = head_stats.fused_head_stats(
        hidden, weight, request, targets=targets, chunk=128, **teacher
    )
    coefs = torch.randn(len(TERMS), ROWS, generator=gen, device="cuda")
    loss = sum((c * getattr(stats, t)).sum() for c, t in zip(coefs, TERMS) if t in request.grads)
    if request.grads:
        loss.backward()
    return stats, hidden.grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("teacher_kind", ["hidden", "logits"])
@pytest.mark.parametrize(
    "request_",
    [
        HeadRequest(grads=frozenset({"kd_ce"}), values=frozenset({"hard_ce"})),
        HeadRequest(grads=frozenset(TERMS)),
        HeadRequest(values=frozenset({"hard_ce", "lse"})),
    ],
)
def test_triton_kernel_matches_compiled(monkeypatch, request_, teacher_kind, dtype):
    """Statistics and argmax to fp32 rounding; the gradient up to the rounding of the logits' dtype."""
    ref, ref_grad = _run(monkeypatch, False, request_, teacher_kind, dtype)
    monkeypatch.undo()
    out, grad = _run(monkeypatch, True, request_, teacher_kind, dtype)
    for term in TERMS:
        if getattr(ref, term) is None:
            assert getattr(out, term) is None
        else:
            torch.testing.assert_close(getattr(out, term), getattr(ref, term), rtol=1e-5, atol=1e-5)
    assert torch.equal(out.top1, ref.top1)
    if ref_grad is not None:
        # A bf16 logits gradient can round one ulp apart where the two paths' exp differ.
        tol = (
            {"rtol": 1e-4, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 1e-2, "atol": 2e-2}
        )
        torch.testing.assert_close(grad, ref_grad, **tol)
