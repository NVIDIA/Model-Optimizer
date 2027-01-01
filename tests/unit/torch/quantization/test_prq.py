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

from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.quantization.prq import (
    PRQ_FORMATS,
    codebook,
    decode_weight,
    encode_weight,
    pack_weight,
    packing,
    pinned_encoding,
    pinning,
    prq_fake_quant,
)
from modelopt.torch.quantization.prq.pinning import _pin_weight

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_LCG = {
    "lcg32": lambda s: (1664525 * s + 1013904223) % 2**32,
    "dual32": lambda s: (
        (1664525 * s + 1013904223) % 2**32 | ((1103515245 * s + 12345) % 2**32) << 32
    ),
}


@pytest.mark.parametrize("fmt", ["prq1", "prq2", "prq3"])
def test_codebook_reads_lcg_output_as_e2m1_nibbles(fmt):
    prq = PRQ_FORMATS[fmt]
    for seed in (0, 1, prq.num_entries - 1):
        word = _LCG[prq.generator](seed)
        nibbles = [(word >> (4 * i)) & 0xF for i in range(prq.vector_size)]
        expected = [(-1.0 if n & 8 else 1.0) * _E2M1[n & 7] for n in nibbles]
        assert codebook(fmt)[seed].tolist() == expected


def test_prq1_codebook_matches_the_dual32_kernel_codebook():
    # Row 1 of the dual-32-bit-LCG PRQ1 codebook, which the PRQ1 serving kernel decodes.
    row = [-2.0, 4.0, -0.5, 3.0, -0.0, -0.0, -2.0, 1.5, 4.0, -1.0, -4.0, 6.0, 4.0, -2.0, 0.5, 2.0]
    assert torch.equal(codebook("prq1")[1].view(torch.int32), torch.tensor(row).view(torch.int32))


def _quantizer(fmt, block_size, extra, block_type="static"):
    quantizer = TensorQuantizer()
    quantizer.set_from_attribute_config(
        {
            "num_bits": fmt,
            "block_sizes": {-1: block_size, "type": block_type},
            "backend": "prq",
            "backend_extra_args": extra,
        }
    )
    return quantizer


@pytest.mark.parametrize("block_type", ["static", "dynamic"])
@pytest.mark.parametrize(("fmt", "extra"), [("prq3", {}), ("prq2", {"sign_scale": False})])
def test_backend_fake_quantizes_padded_blocks_with_straight_through_gradient(
    fmt, extra, block_type
):
    torch.manual_seed(0)
    weight = torch.randn(3, 40, requires_grad=True)  # pads to 3 blocks of 16 per row
    out = _quantizer(fmt, 16, extra, block_type)(weight)
    out.sum().backward()

    padded = torch.nn.functional.pad(weight.detach(), (0, 8))
    expected = prq_fake_quant(padded, fmt, block_size=16, **extra)[:, :40]
    assert torch.equal(out, expected)
    assert torch.equal(weight.grad, torch.ones_like(weight))
    # Every vector is a codeword times its block's scale, up to sign.
    values = codebook(fmt)
    vectors = expected.reshape(-1, values.shape[1])
    unit = (vectors / vectors.abs().amax(1, keepdim=True)).nan_to_num()
    cb = (values / values.abs().amax(1, keepdim=True)).nan_to_num()
    assert (
        torch.cdist(unit, torch.cat([cb, -cb]), compute_mode="donot_use_mm_for_euclid_dist")
        .min(1)
        .values.max()
        < 1e-6
    )


def test_backend_rejects_unknown_options():
    with pytest.raises(ValueError):
        _quantizer("prq3", 16, {"scale_algo": "qad_rms"})(torch.randn(2, 16))
    x = torch.randn(48)
    with pytest.raises(ValueError):
        prq_fake_quant(x, "prq3", block_size=48)  # does not divide 256
    with pytest.raises(ValueError, match="finite"):
        prq_fake_quant(torch.tensor([float("inf")] * 16), "prq3", block_size=16)
    with pytest.raises(ValueError):
        prq_fake_quant(x.double(), "prq3", block_size=16)
    assert prq_fake_quant(torch.empty(0, 16), "prq3", block_size=16).shape == (0, 16)


@pytest.mark.parametrize("fmt", ["prq1", "prq3"])
def test_prq_is_invariant_to_power_of_two_scaling(fmt):
    # Unnormalized squared errors of tiny weights underflow and pick the wrong codewords.
    x = torch.randn(4, 64, generator=torch.Generator().manual_seed(0))
    expected = prq_fake_quant(x, fmt, block_size=16)
    for k in (-100, 100):
        assert torch.equal(prq_fake_quant(x * 2.0**k, fmt, block_size=16), expected * 2.0**k)


def test_prq_tiny_global_amax_gives_finite_scales():
    # A float32 two-level scale 448 * dmax / 1e-38 overflows, and 0 * inf gives NaN.
    x = torch.cat([torch.full((16,), 1e-38), torch.full((16,), 1.4e-45)])
    assert prq_fake_quant(x, "prq3", block_size=16).isfinite().all()


@pytest.mark.parametrize(("fmt", "packed_cols"), [("prq3", 24), ("prq2", 16)])
@pytest.mark.parametrize("magnitude", [1.0, 2.0**-100])
def test_packed_weight_decodes_to_fake_quant(fmt, packed_cols, magnitude):
    torch.manual_seed(0)
    # K=54, no multiple of either vector size, pads to 64 with block size 16. The decode matches
    # in bf16; float32 can be an ulp off.
    weight = (torch.randn(2, 3, 54) * magnitude).bfloat16()
    packed = encode_weight(weight, fmt, 16)

    assert packed["weight"].dtype == torch.uint8
    assert packed["weight"].shape == (2, 3, packed_cols)
    assert packed["weight_scale"].shape == (2, 3, 4)
    expected = prq_fake_quant(torch.nn.functional.pad(weight, (0, 10)), fmt, block_size=16)
    decoded = decode_weight(**packed, fmt=fmt, in_features=54)
    assert torch.equal(decoded.bfloat16(), expected[..., :54])


@pytest.mark.parametrize(
    ("weight", "global_amax", "match"),
    [
        (torch.tensor([[float("inf")] + [0.0] * 15]), None, "not finite"),
        (torch.full((1, 16), 1e-42), None, "out of float32 range"),
        (torch.ones(1, 16), 0.5, "below the weight's amax"),
    ],
    ids=["non-finite", "scale-2-underflow", "anchor-below-amax"],
)
def test_encode_weight_refuses_weights_it_cannot_store(weight, global_amax, match):
    with pytest.raises(ValueError, match=match):
        encode_weight(weight, "prq3", 16, global_amax=global_amax)


@pytest.mark.parametrize(
    "update",
    [
        {"num_bits": "prq2", "block_sizes": {-1: 128, "type": "dynamic"}},
        {"backend_extra_args": {"sign_scale": False}},
    ],
    ids=["same-size-layout", "sign-scale"],
)
def test_reconfigured_quantizer_searches_instead_of_reusing_its_pin(update):
    # prq1 in blocks of 256 and prq2 in blocks of 128 both pack [2, 128] into 64 bytes and 2 scales.
    weight = torch.randn(2, 128, generator=torch.Generator().manual_seed(0))
    quantizer = _quantizer("prq1", 256, {}, "dynamic")
    quantizer.amax = weight.abs().amax()
    _pin_weight(weight, quantizer)
    assert pinned_encoding(quantizer, weight) is not None

    quantizer.set_from_attribute_config(update)
    assert pinned_encoding(quantizer, weight) is None
    sign_scale = quantizer.backend_extra_args.get("sign_scale", True)
    fresh = encode_weight(
        weight, quantizer.num_bits, quantizer.block_sizes[-1], sign_scale=sign_scale
    )
    assert all(torch.equal(t, fresh[n]) for n, t in pack_weight(weight, quantizer).items())
    assert torch.equal(
        quantizer(weight), decode_weight(**fresh, fmt=quantizer.num_bits, in_features=128)
    )


def test_pin_misses_a_weight_of_another_width():
    # All-zero rows of 16 and 32 values hash alike and pad to whole blocks of 16 alike.
    narrow, wide = torch.zeros(2, 16), torch.zeros(2, 32)
    quantizer = _quantizer("prq3", 16, {}, "dynamic")
    quantizer.amax = torch.tensor(1.0)
    _pin_weight(narrow, quantizer)

    assert pinned_encoding(quantizer, narrow) is not None
    assert pinned_encoding(quantizer, wide) is None


def test_pin_serves_each_expert_as_vllm_folds_them_unseen_by_state_and_dropped_by_transforms():
    weight = torch.randn(3, 4, 64, generator=torch.Generator().manual_seed(0))
    quantizer = _quantizer("prq3", 16, {}, "dynamic")
    quantizer.amax = weight.abs().amax()
    state = dict(quantizer.state_dict())
    whole = _pin_weight(weight, quantizer)

    for i in range(3):
        assert torch.equal(pinned_encoding(quantizer, weight[i])["weight"], whole["weight"][i])
    assert pinned_encoding(quantizer, weight.reshape(12, 64)[2:6]) is None  # straddles two experts
    assert state.keys() == quantizer.state_dict().keys()
    assert "row_keys" not in str(quantizer.get_modelopt_state())  # nor in Megatron extra state
    quantizer.float()
    assert pinned_encoding(quantizer, weight) is None


def test_decode_and_row_keys_are_chunk_size_independent(monkeypatch):
    torch.manual_seed(0)
    weight = torch.randn(2, 9, 64, dtype=torch.bfloat16)
    packed = encode_weight(weight, "prq3", 16)
    whole = decode_weight(**packed, fmt="prq3", in_features=64).to(torch.bfloat16)
    keys = pinning._weight_keys(weight)

    monkeypatch.setattr(packing, "_DECODE_CHUNK", 100)
    monkeypatch.setattr(pinning, "_KEY_CHUNK", 100)

    assert torch.equal(
        decode_weight(**packed, fmt="prq3", in_features=64, dtype=torch.bfloat16), whole
    )
    assert torch.equal(pinning._weight_keys(weight), keys)


@pytest.mark.parametrize(
    ("config", "expected"), [({"use_constant_amax": True}, 448.0), ({"constant_amax": 2.0}, 2.0)]
)
def test_configured_prq_range_without_calibration(config, expected):
    from modelopt.torch.quantization.prq.backend import scale_anchor

    q = _quantizer("prq3", 16, {}, "dynamic")
    q.set_from_attribute_config(config)
    weight = torch.ones(2, 16)
    assert scale_anchor(q, weight).item() == expected
    assert torch.equal(
        q(weight), decode_weight(**pack_weight(weight, q), fmt="prq3", in_features=16)
    )
