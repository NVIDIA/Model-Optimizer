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

import copy
import io

import pytest
import torch
import torch.nn as nn

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.export.moe_utils import _export_fused_experts
from modelopt.torch.export.quant_utils import preprocess_linear_fusion
from modelopt.torch.quantization import prq
from modelopt.torch.quantization.nn import QuantModuleRegistry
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


def _unpinned(model):
    for module in model.modules():
        for name in [n for n, _ in module.named_buffers(recurse=False) if "_prq_pinned_" in n]:
            delattr(module, name)
    return model


@pytest.mark.parametrize("fmt", ["prq1", "prq3"])
def test_max_calibration_pins_codes_that_forwards_and_export_reuse(fmt, monkeypatch):
    def net():
        return nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).cuda().bfloat16()

    torch.manual_seed(0)
    weight_cfg = {"num_bits": fmt, "backend": "prq", "block_sizes": {-1: 128, "type": "dynamic"}}
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": weight_cfg},
        ],
        "algorithm": "max",
    }
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    model = mtq.quantize(net(), config, lambda m: m(x))
    searched = _unpinned(copy.deepcopy(model))
    linear, quantizer = model[0], model[0].weight_quantizer

    search = prq.quantize._cuda_quantize
    searches = []
    monkeypatch.setattr(
        prq.quantize, "_cuda_quantize", lambda *a, **k: searches.append(1) or search(*a, **k)
    )
    pinned_out = model(x)
    packed = prq.pack_weight(linear.weight, quantizer)
    upcast = quantizer(linear.weight.float())  # as --vllm_fakequant_export hands it over
    assert not searches
    assert torch.equal(upcast.bfloat16(), quantizer(linear.weight))
    assert torch.equal(pinned_out, searched(x))
    fresh = prq.encode_weight(linear.weight, fmt, 128, global_amax=float(quantizer.amax))
    assert prq.pinned_encoding(quantizer, linear.weight, float(quantizer.amax)) is not None
    for name, tensor in fresh.items():
        assert torch.equal(
            packed[name].reshape(-1).view(torch.uint8), tensor.reshape(-1).view(torch.uint8)
        )
    assert prq.pinned_encoding(quantizer, linear.weight, 2 * float(quantizer.amax)) is None
    quantizer.num_bits = "prq1" if fmt == "prq3" else "prq3"  # a pin of another format
    assert prq.pinned_encoding(quantizer, linear.weight, float(quantizer.amax)) is None
    quantizer.num_bits = fmt
    quantizer.set_from_attribute_config({"backend_extra_args": {"sign_scale": False}})
    assert prq.pinned_encoding(quantizer, linear.weight, float(quantizer.amax)) is None
    quantizer.set_from_attribute_config({"backend_extra_args": {"sign_scale": True}})

    model.float().bfloat16()
    buffer = io.BytesIO()
    mto.save(model, buffer)
    buffer.seek(0)
    searches.clear()
    assert torch.equal(mto.restore(net(), buffer)(x), pinned_out)
    assert not searches  # the restore loaded the pins rather than searching again

    with torch.no_grad():
        linear.weight.mul_(1.01)
        searched[0].weight.mul_(1.01)
    assert prq.pinned_encoding(quantizer, linear.weight) is None
    searches.clear()
    assert torch.equal(model(x), searched(x))
    assert searches


class _GatedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(256, 512), nn.Linear(256, 512)
        self.down_proj = nn.Linear(512, 256)
        with torch.no_grad():
            self.up_proj.weight.mul_(3)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _LinearAttn(nn.Module):
    def __init__(self):
        super().__init__()
        for name, scale in [
            ("in_proj_qkv", 1),
            ("in_proj_z", 2),
            ("in_proj_a", 1),
            ("in_proj_b", 4),
        ]:
            setattr(self, name, nn.Linear(256, 256))
            with torch.no_grad():
                getattr(self, name).weight.mul_(scale)

    def forward(self, x):
        return sum(
            getattr(self, n)(x) for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")
        )


def test_max_calibration_shares_fused_amax_so_export_reuses_every_pin():
    torch.manual_seed(0)
    weight_cfg = {"num_bits": "prq3", "backend": "prq", "block_sizes": {-1: 128, "type": "dynamic"}}
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": weight_cfg},
        ],
        "algorithm": "max",
    }
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    model = mtq.quantize(_GatedMLP().cuda().bfloat16(), config, lambda m: m(x))
    gate, up, down = model.gate_proj, model.up_proj, model.down_proj

    shared = float(up.weight.abs().amax())
    assert float(prq.fused_amax(gate.weight_quantizer)) == shared
    assert float(prq.fused_amax(up.weight_quantizer)) == shared
    assert float(prq.fused_amax(down.weight_quantizer)) == float(down.weight.abs().amax())
    for linear in (gate, up, down):  # each keeps its own calibrated range
        assert float(linear.weight_quantizer.amax) == float(linear.weight.abs().amax())
    for linear in (gate, up, down):
        quantizer = linear.weight_quantizer
        anchor = float(prq.fused_amax(quantizer))
        assert prq.pinned_encoding(quantizer, linear.weight, anchor) is not None
        assert prq.pack_weight(linear.weight, quantizer) is not None
        searched = prq_fake_quant(linear.weight, "prq3", block_size=128, global_amax=anchor)
        assert torch.equal(quantizer(linear.weight), searched)
    assert not torch.equal(
        gate.weight_quantizer(gate.weight), prq_fake_quant(gate.weight, "prq3", block_size=128)
    )
    preprocess_linear_fusion([gate, up])  # as export fuses them
    for linear in (gate, up, down):
        quantizer = linear.weight_quantizer
        assert torch.equal(
            prq.pack_weight(linear.weight, quantizer)["weight"],
            prq.pinned_encoding(quantizer, linear.weight)["weight"],
        )

    # Qwen's linear attention: one input, but vLLM fuses qkv+z and a+b as separate groups.
    model = nn.Sequential(nn.Module()).cuda()
    model[0].linear_attn = _LinearAttn()
    model = mtq.quantize(model.cuda().bfloat16(), config, lambda m: m[0].linear_attn(x))
    proj = {
        n: getattr(model[0].linear_attn, n)
        for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")
    }
    amax = {n: float(prq.fused_amax(p.weight_quantizer)) for n, p in proj.items()}
    assert amax["in_proj_qkv"] == amax["in_proj_z"] == float(proj["in_proj_z"].weight.abs().amax())
    assert amax["in_proj_a"] == amax["in_proj_b"] == float(proj["in_proj_b"].weight.abs().amax())


def test_fused_expert_export_packs_gate_and_up_from_the_fused_pin(monkeypatch):
    pytest.importorskip("transformers")  # the fused-experts quant wrapper is the HF plugin's
    from _test_utils.torch.quantization.models import ToyFusedExperts, ToyMoE

    torch.manual_seed(0)
    weight_cfg = {"num_bits": "prq3", "backend": "prq", "block_sizes": {-1: 128, "type": "dynamic"}}
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*experts*weight_quantizer*", "cfg": weight_cfg},
        ],
        "algorithm": "max",
    }
    x = torch.randn(96, 256, device="cuda", dtype=torch.bfloat16)
    try:
        moe = mtq.quantize(ToyMoE().cuda().bfloat16(), config, lambda m: m(x))
        experts = moe.mlp.experts
        pins = [
            prq.pinned_encoding(quantizers, experts.gate_up_proj[idx])
            for idx, quantizers in enumerate(experts.gate_up_proj_weight_quantizers)
        ]
        assert all(pin is not None for pin in pins)
        pins = [{k: v.clone() for k, v in pin.items()} for pin in pins]
        searches = []
        search = prq.quantize._cuda_quantize
        monkeypatch.setattr(
            prq.quantize, "_cuda_quantize", lambda *a, **k: searches.append(1) or search(*a, **k)
        )

        _export_fused_experts(experts, torch.bfloat16)
    finally:
        if QuantModuleRegistry.get(ToyFusedExperts) is not None:
            QuantModuleRegistry.unregister(ToyFusedExperts)

    assert not searches
    for idx, pin in enumerate(pins):
        expert = getattr(experts, str(idx))
        for proj, rows in (
            (expert.gate_proj, slice(None, 256)),
            (expert.up_proj, slice(256, None)),
        ):
            assert torch.equal(proj.weight, pin["weight"][rows])
            assert torch.equal(
                proj.weight_scale.view(torch.uint8), pin["weight_scale"][rows].view(torch.uint8)
            )
            assert torch.equal(proj.weight_scale_2.float().reshape(()), pin["weight_scale_2"])


@pytest.mark.parametrize(("gate_amax", "up_amax"), [(1.0, 2.0), (1.0, None)])
def test_max_calibration_keeps_configured_amaxes_out_of_fused_sharing(gate_amax, up_amax):
    torch.manual_seed(0)
    weight_cfg = {"num_bits": "prq3", "backend": "prq", "block_sizes": {-1: 128, "type": "dynamic"}}
    quant_cfg = [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*weight_quantizer", "cfg": weight_cfg},
    ]
    for name, amax in (("gate_proj", gate_amax), ("up_proj", up_amax)):
        if amax is not None:
            quant_cfg.append(
                {
                    "quantizer_name": f"*{name}.weight_quantizer",
                    "cfg": {**weight_cfg, "constant_amax": amax},
                }
            )
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    model = _GatedMLP().cuda().bfloat16()

    model = mtq.quantize(model, {"quant_cfg": quant_cfg, "algorithm": "max"}, lambda m: m(x))

    for name, amax in (("gate_proj", gate_amax), ("up_proj", up_amax)):
        linear = getattr(model, name)
        expected = float(linear.weight.abs().amax()) if amax is None else amax
        assert float(linear.weight_quantizer.amax) == expected

    # Export fuses the pair at its largest range, on whichever devices the ranges sit.
    fused = max(float(m.weight_quantizer.amax) for m in (model.gate_proj, model.up_proj))
    preprocess_linear_fusion([model.gate_proj, model.up_proj])
    for linear in (model.gate_proj, model.up_proj):
        packed = prq.pack_weight(linear.weight, linear.weight_quantizer)
        assert float(packed["weight_scale_2"]) == float(
            prq.encode_weight(linear.weight, "prq3", 128, global_amax=fused)["weight_scale_2"]
        )


def test_fused_amax_sharing_does_not_depend_on_the_calibration_forward():
    # Groups come from module names, so a rank whose batches skip a module, or a weight-only
    # calibration that skips the forward, shares the same amaxes.
    weight_cfg = {"num_bits": "prq3", "backend": "prq", "block_sizes": {-1: 128, "type": "dynamic"}}
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": weight_cfg},
        ],
        "algorithm": "max",
    }
    torch.manual_seed(0)
    reference = _GatedMLP().cuda().bfloat16()
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    without_forward = mtq.quantize(copy.deepcopy(reference), config)
    with_forward = mtq.quantize(reference, config, lambda m: m(x))

    for name in ("gate_proj", "up_proj", "down_proj"):
        a = prq.fused_amax(getattr(without_forward, name).weight_quantizer)
        b = prq.fused_amax(getattr(with_forward, name).weight_quantizer)
        assert torch.equal(a, b), name
    assert float(prq.fused_amax(without_forward.gate_proj.weight_quantizer)) == float(
        without_forward.up_proj.weight.abs().amax()
    )


class _CrossAttention(nn.Module):
    """Whisper's decoder cross-attention: q reads decoder states, k/v read encoder states."""

    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(256, 256) for _ in range(3))
        with torch.no_grad():
            self.k_proj.weight.mul_(3)

    def forward(self, x, memory):
        return self.q_proj(x) + self.k_proj(memory) + self.v_proj(memory)


def test_fused_amax_follows_the_inputs_and_recalibration(monkeypatch):
    torch.manual_seed(0)
    weight_cfg = {"num_bits": "prq3", "backend": "prq", "block_sizes": {-1: 128, "type": "dynamic"}}
    quant_cfg = [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*weight_quantizer", "cfg": weight_cfg},
    ]
    x, memory = (torch.randn(4, 256, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    model = nn.Sequential(nn.Module()).cuda()
    model[0].encoder_attn = _CrossAttention()
    model[0].linear_attn = _LinearAttn()

    def forward_loop(m):
        m[0].encoder_attn(x, memory)
        m[0].linear_attn(x)

    model = mtq.quantize(
        model.cuda().bfloat16(), {"quant_cfg": quant_cfg, "algorithm": "max"}, forward_loop
    )
    attn = model[0].encoder_attn
    own = {n: float(getattr(attn, n).weight.abs().amax()) for n in ("q_proj", "k_proj", "v_proj")}

    assert float(prq.fused_amax(attn.q_proj.weight_quantizer)) == own["q_proj"]
    assert float(prq.fused_amax(attn.v_proj.weight_quantizer)) == own["k_proj"]
    searches = []
    search = prq.quantize._cuda_quantize
    monkeypatch.setattr(
        prq.quantize, "_cuda_quantize", lambda *a, **k: searches.append(1) or search(*a, **k)
    )
    preprocess_linear_fusion([attn.k_proj, attn.v_proj])  # export keeps q apart, as here
    for name in ("q_proj", "k_proj", "v_proj"):
        assert prq.pack_weight(getattr(attn, name).weight, getattr(attn, name).weight_quantizer)
    assert not searches

    no_sharing = {"method": "max", "shared_states": {"weight_global_amax": {"patterns": []}}}
    mtq.calibrate(model, no_sharing, forward_loop)

    for module in model.modules():
        assert "_fused_amax" not in getattr(module, "_buffers", {})
