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

import pytest
import torch

from modelopt.torch.quantization.prq import PRQ_FORMATS, prq_encode, prq_fake_quant
from modelopt.torch.quantization.prq.reference import prq_encode_reference, prq_fake_quant_reference


def _weight(dtype, block_size):
    torch.manual_seed(0)
    # Heavy-tailed weights with varied row scales; 577 rows of 16 leave a partial last CTA.
    rows, cols = (577, 16) if block_size == 16 else (72, 128)
    weight = torch.distributions.StudentT(3.0).sample((rows, cols)).cuda() * 0.02
    weight *= torch.rand(rows, 1, device="cuda") * 4
    weight.view(-1)[:128] = 0  # all-zero blocks
    weight.view(-1)[128:256] *= 1e-7  # blocks whose max scale underflows E4M3
    return weight.to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("fmt", "block_size", "sign_scale"),
    [("prq1", 128, True), ("prq2", 128, True), ("prq2", 16, False), ("prq3", 16, True)],
)
def test_prq_cuda_matches_reference(dtype, fmt, block_size, sign_scale):
    weight = _weight(dtype, block_size)
    kwargs = {"block_size": block_size, "sign_scale": sign_scale}
    out = prq_fake_quant(weight, fmt, **kwargs)
    expected = prq_fake_quant_reference(weight, PRQ_FORMATS[fmt], **kwargs)

    assert out.dtype == dtype
    assert torch.equal(out, expected)
    assert not out.view(-1)[:128].any()
    tiny = slice(128, 256)
    assert out.view(-1)[tiny].abs().max() <= weight.view(-1)[tiny].abs().max()
    # The weight's own anchor, and a fusion group's anchor above it as export passes it.
    for anchor in (None, 3 * float(weight.abs().max())):
        for a, b in zip(
            prq_encode(weight, fmt, global_amax=anchor, **kwargs),
            prq_encode_reference(weight, fmt, global_amax=anchor, **kwargs),
        ):
            assert torch.equal(a, b)


def test_prq_cuda_needs_no_host_sync():
    kwargs = {"fmt": "prq2", "block_size": 128}
    weight = _weight(torch.bfloat16, kwargs["block_size"])
    prq_fake_quant(weight, **kwargs)  # the one-time codebook upload to the device syncs
    torch.cuda.set_sync_debug_mode("error")
    try:
        prq_fake_quant(weight, **kwargs)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@pytest.mark.parametrize("scale", [2.0**-100, 1.0, 2.0**100])
def test_prq_cuda_matches_reference_at_any_magnitude(scale):
    # At scale 1 the reference picks another codeword if it divides by a rounded reciprocal.
    v = [0.6785714030265808, -0.5169087052345276, 0.0034142390359193087, 0.016045110300183296]
    kwargs = {"block_size": 16, "sign_scale": False}
    x = torch.tensor([1.0] * 16 + v * 4, device="cuda") * scale
    assert torch.equal(
        prq_fake_quant(x, "prq3", **kwargs), prq_fake_quant_reference(x, "prq3", **kwargs)
    )


def test_prq_cuda_tiny_global_amax_gives_finite_scales():
    x = torch.tensor([1e-38] * 16 + [1.4e-45] * 16, device="cuda")
    out = prq_fake_quant(x, "prq3", block_size=16)
    assert out.isfinite().all()
    assert torch.equal(out, prq_fake_quant_reference(x, "prq3", block_size=16))
