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
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import QuantModuleRegistry, TensorQuantizer
from modelopt.torch.quantization.plugins.huggingface import _transposed_quantize
from modelopt.torch.quantization.prq import PRQ_FORMATS, prq_encode, prq_fake_quant
from modelopt.torch.quantization.prq.backend import scale_anchor
from modelopt.torch.quantization.prq.pinning import _PRQCache, pin_weight
from modelopt.torch.quantization.prq.reference import prq_encode_reference, prq_fake_quant_reference
from modelopt.torch.quantization.utils import sync_moe_expert_amax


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


_PRQ = {"backend": "prq", "block_sizes": {-1: 128, "type": "dynamic"}}


def _config(fmt="prq3", extra=()):
    prq_cfg = {"quantizer_name": "*weight_quantizer", "cfg": {**_PRQ, "num_bits": fmt}}
    return {
        "quant_cfg": [{"quantizer_name": "*", "enable": False}, prq_cfg, *extra],
        "algorithm": "max",
    }


@pytest.fixture
def searches(monkeypatch):
    calls, search = [], prq.quantize._cuda_quantize
    monkeypatch.setattr(
        prq.quantize, "_cuda_quantize", lambda *a, **k: calls.append(1) or search(*a, **k)
    )
    return calls


def _own(linear):
    return float(linear.weight.abs().amax())


@pytest.mark.parametrize("fmt", ["prq1", "prq3"])
@torch.no_grad()
def test_inference_forwards_pin_codes_that_later_forwards_and_export_reuse(fmt, searches):
    def net():
        return nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).cuda().bfloat16()

    torch.manual_seed(0)
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    model = mtq.quantize(net(), _config(fmt), lambda m: m(x))
    searched = copy.deepcopy(model)
    for module in searched.modules():
        module._quantizer_cache = None
    linear, quantizer = model[0], model[0].weight_quantizer
    amax = float(quantizer.amax)

    searches.clear()
    pinned_out = model(x)
    assert torch.equal(model(x), pinned_out)
    assert len(searches) == 4  # one search per weight and forward, as without pins; then pinned
    searches.clear()
    assert torch.equal(model(x), pinned_out)
    packed = prq.pack_weight(linear.weight, quantizer)
    upcast = quantizer(linear.weight.float())  # as --vllm_fakequant_export hands it over
    assert not searches
    assert torch.equal(upcast.bfloat16(), quantizer(linear.weight))
    assert torch.equal(pinned_out, searched(x))
    for name, tensor in prq.encode_weight(linear.weight, fmt, 128, global_amax=amax).items():
        assert torch.equal(
            packed[name].view(-1).view(torch.uint8), tensor.view(-1).view(torch.uint8)
        )
    assert prq.pinned_encoding(quantizer, linear.weight, 2 * amax) is None
    packed["weight"].zero_()  # the caller's own: the pin and later forwards are unchanged
    assert torch.equal(model(x), pinned_out)

    mto.save(model, buffer := io.BytesIO())
    assert b"_PRQCache" not in buffer.getvalue() and b"row_keys" not in buffer.getvalue()
    buffer.seek(0)
    assert torch.equal(mto.restore(net(), buffer)(x), pinned_out)
    model.float().bfloat16()  # a transform drops the pins
    assert prq.pinned_encoding(quantizer, linear.weight) is None

    model(x), model(x)
    with torch.enable_grad():  # a forward that can train the weights frees their pins and searches
        searches.clear()
        assert torch.equal(model(x), pinned_out)
        assert len(searches) == 2 and prq.pinned_encoding(quantizer, linear.weight) is None
    model(x)
    linear.weight.data.mul_(1.01)
    searched[0].weight.data.mul_(1.01)
    searches.clear()
    assert torch.equal(model(x), searched(x))
    assert searches
    assert prq.pinned_encoding(quantizer, linear.weight) is None  # its new values seen once
    model(x)
    assert prq.pinned_encoding(quantizer, linear.weight) is not None
    mtq.fold_weight(model)
    assert quantizer._quantizer_cache is None  # folding frees the pin


@torch.no_grad()
def test_weights_offloaded_by_an_ancestor_hook_are_not_pinned():
    accelerate_hooks = pytest.importorskip("accelerate.hooks")
    block = nn.Sequential(nn.Linear(64, 64))
    model = nn.Sequential(block, nn.Linear(64, 64)).cuda()
    weights = {k: v.cpu() for k, v in block.state_dict().items()}
    hook = accelerate_hooks.AlignDevicesHook(
        execution_device=0, offload=True, weights_map=weights, place_submodules=True
    )
    accelerate_hooks.add_hook_to_module(block, hook)  # as preload_module_classes leaves block[0]
    x = torch.randn(2, 64, device="cuda")

    mtq.quantize(model, _config(), lambda m: m(x))

    assert not block[0].weight_quantizer._quantizer_cache.enabled
    assert model[1].weight_quantizer._quantizer_cache.enabled


def test_transposed_expert_forwards_pin_only_when_they_cannot_train_the_weight():
    weight = nn.Parameter(torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16))
    transposed = weight.detach().transpose(-1, -2).contiguous()
    quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits="prq3", **_PRQ)).cuda()
    quantizer.amax = transposed.abs().amax().float()
    quantizer._quantizer_cache = _PRQCache(enabled=True)

    for _ in range(3):
        _transposed_quantize(weight, quantizer).sum().backward()
    trained = prq.pinned_encoding(quantizer, transposed)
    with torch.no_grad():
        _transposed_quantize(weight, quantizer), _transposed_quantize(weight, quantizer)

    assert trained is None
    assert prq.pinned_encoding(quantizer, transposed) is not None


def test_pinned_forward_of_a_trainable_expert_weight_holds_no_full_size_temporary():
    weight = nn.Parameter(torch.randn(32, 4096, 1024, device="cuda", dtype=torch.bfloat16))
    quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits="prq3", **_PRQ)).cuda()
    quantizer.amax = weight.detach().abs().amax().float()
    pin_weight(weight.detach(), quantizer)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()

    quantizer(weight)

    # The output and bounded decode and hash chunks; an abs() or straight-through copy adds 1x more.
    assert torch.cuda.max_memory_allocated() - base < 2 * weight.numel() * weight.element_size()


class _GatedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(256, 512), nn.Linear(256, 512)
        self.down_proj = nn.Linear(512, 256)
        self.up_proj.weight.data.mul_(3)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _Block(nn.Module):
    """Gate/up, Qwen linear attention (vLLM fuses qkv+z, a+b) and Whisper's cross-attention."""

    def __init__(self):
        super().__init__()
        names = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")
        self.mlp = _GatedMLP()
        self.linear_attn = nn.ModuleDict({n: nn.Linear(256, 256) for n in names})
        self.encoder_attn = nn.ModuleDict(
            {n: nn.Linear(256, 256) for n in ("q_proj", "k_proj", "v_proj")}
        )
        for name, scale in (("in_proj_z", 2), ("in_proj_b", 4)):
            self.linear_attn[name].weight.data.mul_(scale)
        self.encoder_attn.k_proj.weight.data.mul_(3)

    def forward(self, x, memory):
        attn = self.encoder_attn
        out = self.mlp(x) + sum(linear(x) for linear in self.linear_attn.values())
        return out + attn.q_proj(x) + attn.k_proj(memory) + attn.v_proj(memory)


@pytest.mark.parametrize("skip_forward", [False, True])
def test_max_calibration_shares_fused_amax_as_export_fuses(skip_forward, searches):
    torch.manual_seed(0)
    x, memory = (torch.randn(4, 256, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    algorithm = {"method": "max", "skip_forward_without_activation_calib": skip_forward}
    config = {**_config(), "algorithm": algorithm}
    model = mtq.quantize(_Block().cuda().bfloat16(), config, lambda m: m(x, memory))
    mlp, la, attn = model.mlp, model.linear_attn, model.encoder_attn
    expected = {mlp.gate_proj: _own(mlp.up_proj), attn.v_proj: _own(attn.k_proj)}
    expected.update({la.in_proj_qkv: _own(la.in_proj_z), la.in_proj_a: _own(la.in_proj_b)})
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    for linear in linears:
        assert float(linear.weight_quantizer.amax) == _own(linear)  # each keeps its own range
        assert float(prq.fused_amax(linear.weight_quantizer)) == expected.get(linear, _own(linear))

    # Export fuses gate/up and k/v, keeping cross-attention q apart, and writes what forwards use.
    with torch.no_grad():
        model(x, memory), model(x, memory)
        searches.clear()
        for group in ([mlp.gate_proj, mlp.up_proj], [attn.k_proj, attn.v_proj]):
            preprocess_linear_fusion(group)
        qkv = [attn[name] for name in ("q_proj", "k_proj", "v_proj")]
        for linear in (mlp.gate_proj, mlp.up_proj, mlp.down_proj, *qkv):
            packed = prq.pack_weight(linear.weight, linear.weight_quantizer)
            decoded = prq.decode_weight(
                **packed, fmt="prq3", in_features=linear.in_features, dtype=torch.bfloat16
            )
            assert torch.equal(decoded, linear.weight_quantizer(linear.weight))
    assert not searches

    no_sharing = {"method": "max", "shared_states": {"weight_global_amax": {"patterns": []}}}
    mtq.calibrate(model, no_sharing, lambda m: m(x, memory))
    assert not [name for name, _ in model.named_buffers() if name.endswith("_fused_amax")]


def test_fused_expert_export_packs_gate_and_up_of_each_routed_expert_from_its_pin(searches):
    pytest.importorskip("transformers")  # the fused-experts quant wrapper is the HF plugin's
    from _test_utils.torch.quantization.models import ToyFusedExperts, ToyMoE

    torch.manual_seed(0)
    x = torch.randn(96, 256, device="cuda", dtype=torch.bfloat16)
    try:
        model = mtq.quantize(ToyMoE().cuda().bfloat16(), _config(), lambda m: m(x))
        with torch.no_grad():
            model(x), model(x)
        experts = model.mlp.experts
        quantizers = enumerate(experts.gate_up_proj_weight_quantizers)
        pins = [prq.pinned_encoding(q, experts.gate_up_proj[i]) for i, q in quantizers]
        quantizer = experts.gate_up_proj_weight_quantizers[0]
        assert copy.deepcopy(quantizer)._quantizer_cache.entry is quantizer._quantizer_cache.entry
        searches.clear()
        _export_fused_experts(experts, torch.bfloat16)
    finally:
        QuantModuleRegistry.unregister(ToyFusedExperts)

    assert pins[-1] is None  # no token reaches the last expert, so export searches it, as before
    assert len(searches) == 3  # its gate and up halves and its down projection
    for idx, pin in enumerate(pins[:-1]):
        expert = getattr(experts, str(idx))
        for proj, rows in ((expert.gate_proj, slice(256)), (expert.up_proj, slice(256, None))):
            assert torch.equal(proj.weight, pin["weight"][rows])
            assert torch.equal(proj.weight_scale.float(), pin["weight_scale"][rows].float())
            for t in (proj.weight, proj.weight_scale):  # each holds only its own rows
                assert t.untyped_storage().nbytes() == t.numel() * t.element_size()
        assert (
            expert.gate_proj.weight_scale_2.data_ptr() != expert.up_proj.weight_scale_2.data_ptr()
        )


class _Experts(nn.ModuleDict):
    """Linears that an MoE layer's local-expert sync treats as its experts."""

    def forward(self, x):
        return [self[name](x) for name in self.names]

    def layer_sync_moe_local_experts_amax(self, sync_weight_amax=False):
        sync_moe_expert_amax([self[name] for name in self.names], sync_weight_amax)


_GATE_UP = [{"gate_proj": 1.0, "up_proj": 2.0}, {"gate_proj": 1.0, "up_proj": None}]
_CALIBRATED = {"gate_proj": None, "up_proj": None}
_MLA_DOWN = {"linear_q_down_proj": 1.0, "linear_kv_down_proj": 2.0}  # Megatron syncs their ranges
_EXPERTS = {"0": 1.0, "1": 2.0, "2": None}  # with sync_expert_weight_amax


def _fake_quant_anchors_at(quantizer, weight, amax):
    expected = prq_fake_quant(weight, "prq3", block_size=128, global_amax=amax)
    return torch.equal(quantizer(weight), expected)


@pytest.mark.parametrize("amaxes", [*_GATE_UP, _CALIBRATED, _MLA_DOWN, _EXPERTS])
def test_configured_amaxes_stay_through_calibration_fusion_and_export(amaxes):
    torch.manual_seed(0)
    cfg = {**_PRQ, "num_bits": "prq3"}
    fixed = [
        {"quantizer_name": f"*{name}.weight_quantizer", "cfg": {**cfg, "constant_amax": amax}}
        for name, amax in amaxes.items()
        if amax is not None
    ]
    algorithm = {"method": "max", "sync_expert_weight_amax": amaxes is _EXPERTS}
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    model = _Experts({name: nn.Linear(256, 256) for name in amaxes}).cuda().bfloat16()
    model.names = list(amaxes)
    for scale, name in enumerate(amaxes, 1):
        model[name].weight.data.mul_(scale)  # distinct ranges
    config = {**_config(extra=fixed), "algorithm": algorithm}
    model = mtq.quantize(model, config, lambda m: m(x))
    linears = [model[name] for name in amaxes]

    for linear, amax in zip(linears, amaxes.values()):
        assert float(linear.weight_quantizer.amax) == (amax or _own(linear))
        if amax is not None:
            assert _fake_quant_anchors_at(linear.weight_quantizer, linear.weight, amax)
    # A range configured after calibration replaces the fused one, with or without a cached pin.
    name = min(amaxes, key=lambda n: _own(model[n]))
    small, unpinned = model[name], copy.deepcopy(model)
    with torch.no_grad():
        model(x), model(x)
    old = float(scale_anchor(small.weight_quantizer, small.weight))
    new = float(torch.tensor((old + _own(small)) / 2))
    for net in (model, unpinned):
        mtq.set_quantizer_attributes_partial(
            net, f"*{name}.weight_quantizer", {"constant_amax": new}
        )
        assert _fake_quant_anchors_at(net[name].weight_quantizer, small.weight, new)
    assert old == new or prq.pinned_encoding(small.weight_quantizer, small.weight) is None

    # Export fuses the group at its largest range, on whichever devices the ranges sit.
    fused = max(float(linear.weight_quantizer.amax) for linear in linears)
    preprocess_linear_fusion(linears)
    for linear in linears:
        packed = prq.pack_weight(linear.weight, linear.weight_quantizer)
        own = prq.encode_weight(linear.weight, "prq3", 128, global_amax=fused)
        assert torch.equal(packed["weight_scale_2"], own["weight_scale_2"])


@pytest.mark.parametrize("config", [{"constant_amax": 2.0}, {"use_constant_amax": True}])
def test_configured_scale_anchor_captures_without_host_copy(config):
    q = TensorQuantizer().cuda()
    q.set_from_attribute_config(config)
    weight = torch.ones(2, 16, device="cuda")
    expected = scale_anchor(q, weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = scale_anchor(q, weight)
    graph.replay()
    assert torch.equal(captured, expected)
