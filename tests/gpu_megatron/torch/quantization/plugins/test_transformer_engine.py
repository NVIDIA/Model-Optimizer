# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from functools import wraps

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformer_engine as te
from _test_utils.torch.megatron.utils import initialize_for_megatron
from _test_utils.torch.misc import set_seed
from _test_utils.torch.quantization.quantize_common import quantize_model_and_forward
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.transformer import TransformerConfig
from transformer_engine.common.recipe import NVFP4BlockScaling
from transformer_engine.pytorch.quantization import RecipeState, check_nvfp4_support

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization.conversion import set_quantizer_attributes_partial
from modelopt.torch.quantization.extensions import get_cuda_ext_mx
from modelopt.torch.quantization.model_calib import _nvfp4_16x16_grid
from modelopt.torch.quantization.nn import GroupedQuantizer, QuantModule
from modelopt.torch.quantization.utils.calib_utils import forward_and_gemm_input
from modelopt.torch.quantization.utils.core_utils import apply_without_qdq


class TELinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            te.pytorch.Linear(16, 32), te.pytorch.LayerNormLinear(32, 16, normalization="RMSNorm")
        )

    def forward(self, x):
        return self.net(x)

    def get_input(self):
        return torch.randn(2, 16)


class TEGroupedLinear(nn.Module):
    """Exercises `_QuantTEGroupedLinear`, used by MoE expert grouped GEMMs."""

    num_gemms = 3
    bias = True

    def __init__(self):
        super().__init__()
        self.net = te.pytorch.GroupedLinear(self.num_gemms, 16, 32, bias=self.bias)

    def forward(self, x):
        m_splits = [x.shape[0] // self.num_gemms] * self.num_gemms
        return self.net(x, m_splits)

    def get_input(self):
        return torch.randn(self.num_gemms * 2, 16)


class TEGroupedLinearNoBias(TEGroupedLinear):
    """Megatron-Core's MoE experts: TE 2.21+ passes the grouped GEMM no bias tensors."""

    bias = False


# AWQ-lite and SmoothQuant calibration (model_calib.py's `AWQLiteHelper` and its
# SmoothQuant counterpart) read `module.weight` directly. `_QuantTEGroupedLinear`
# deletes `self.weight` and stores per-expert weights as `weight0..weightN` (see
# `iter_weights_for_calibration`), so these algorithms don't support GroupedLinear yet.
# That's a separate, pre-existing gap from the TE-signature-compat fix this test
# module otherwise covers - skip rather than silently expanding scope here.
_AWQ_SMOOTHQUANT_CFGS = [
    mtq.W4A8_AWQ_BETA_CFG,
    mtq.INT8_SMOOTHQUANT_CFG,
    mtq.INT4_AWQ_CFG,
    mtq.NVFP4_AWQ_LITE_CFG,
]


@pytest.mark.parametrize("model_cls", [TELinear, TEGroupedLinear, TEGroupedLinearNoBias])
@pytest.mark.parametrize(
    "config",
    [
        mtq.INT8_DEFAULT_CFG,
        mtq.FP8_DEFAULT_CFG,
        mtq.W4A8_AWQ_BETA_CFG,
        mtq.INT8_SMOOTHQUANT_CFG,
        mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
        mtq.INT4_AWQ_CFG,
        mtq.NVFP4_DEFAULT_CFG,
        mtq.NVFP4_AWQ_LITE_CFG,
        mtq.MXFP8_DEFAULT_CFG,
        mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG,
    ],
)
def test_quantize(model_cls, config):
    """Test quantize function can run without problems."""
    if issubclass(model_cls, TEGroupedLinear) and config in _AWQ_SMOOTHQUANT_CFGS:
        pytest.skip("AWQ-lite/SmoothQuant calibration doesn't support GroupedLinear yet")

    if (
        config
        in [
            mtq.NVFP4_DEFAULT_CFG,
            mtq.NVFP4_AWQ_LITE_CFG,
            mtq.MXFP8_DEFAULT_CFG,
            mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG,
        ]
        and get_cuda_ext_mx() is None
    ):
        pytest.skip("cuda_ext_mx is not available")

    if config == mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG:
        # reduce block sizes for simple testing models
        config = copy.deepcopy(config)
        for entry in config["quant_cfg"]:
            if entry.get("quantizer_name") == "*weight_quantizer":
                entry["cfg"]["block_sizes"] = {-1: 8, -2: 8}
                break
    model = model_cls().cuda()
    calib_data = [model.get_input().cuda() for _ in range(1)]
    quantize_model_and_forward(model, config, calib_data)
    if issubclass(model_cls, TEGroupedLinear):
        _assert_experts_quantize_their_weights(model, calib_data[0])


def _assert_experts_quantize_their_weights(model, x):
    """Each expert's quantizer must get that expert's weight, in inference and autograd forwards."""
    grouped_linear = model.net
    seen = {}
    hooks = [
        quantizer.register_forward_hook(lambda m, args, out, i=i: seen.update({i: args[0]}))
        for i, quantizer in enumerate(grouped_linear.weight_quantizer)
    ]
    expected = {
        i: getattr(grouped_linear, f"weight{i}").data_ptr() for i in range(grouped_linear.num_gemms)
    }
    try:
        for grad_enabled in (False, True):
            seen.clear()
            with torch.set_grad_enabled(grad_enabled):
                model(x)
            assert {i: w.data_ptr() for i, w in seen.items()} == expected, grad_enabled
    finally:
        for hook in hooks:
            hook.remove()


@pytest.mark.skipif(
    not tensor_quant._nvfp4_triton_kernel_enabled(), reason="needs the Triton NVFP4 kernel"
)
def test_grouped_nvfp4_direct_fake_quant(distributed_setup_size_1, monkeypatch):
    """One launch must preserve per-expert scales, weight gradients and DDP pre-hooks."""
    initialize_for_megatron()
    # Autograd's gradient accumulators must warm up on the same side stream used for capture.
    with torch.cuda.stream(torch.cuda.Stream()):
        _check_grouped_nvfp4_direct_fake_quant(monkeypatch)


def _check_grouped_nvfp4_direct_fake_quant(monkeypatch):
    model = TEGroupedLinearNoBias().cuda()
    x = model.get_input().cuda()
    weights = [getattr(model.net, f"weight{i}") for i in range(model.num_gemms)]
    with torch.no_grad():
        for i, weight in enumerate(weights):
            weight.mul_(i + 1)
    mtq.quantize(model, mtq.NVFP4_DEFAULT_CFG, lambda m: m(x))
    quantizers = model.net.weight_quantizer
    events = []
    grouped = tensor_quant.grouped_nvfp4_fake_quant

    def record_grouped(*args):
        events.append("grouped")
        return grouped(*args)

    monkeypatch.setattr(tensor_quant, "grouped_nvfp4_fake_quant", record_grouped)

    def forward_backward(module):
        out = module(x)
        return out, torch.autograd.grad(out.sum(), weights)

    actual = forward_backward(model)
    assert events == ["grouped"]
    events.clear()
    # A user hook on one expert forces the whole projection through the per-expert loop.
    with quantizers[-1].register_forward_pre_hook(lambda q, args: events.append(q)):
        reference = forward_backward(model)
    assert events == [quantizers[-1]]
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    events.clear()

    mtq.utils.enable_weight_cache(model)
    with mtq.utils.weight_cache_scope(model) as stats:
        first = model(x)
        assert torch.equal(model(x), first)
        assert stats.hits == model.num_gemms
    assert not events

    ddp = DistributedDataParallel(
        TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=1),
        DistributedDataParallelConfig(
            use_distributed_optimizer=True, overlap_grad_reduce=True, overlap_param_gather=True
        ),
        model,
    )
    # Observe the installed hooks without adding a user hook that would force fallback.
    for quantizer in quantizers:
        ((key, hook),) = quantizer._forward_pre_hooks.items()

        @wraps(hook)
        def record_hook(module, args, hook=hook):
            result = hook(module, args)
            events.append(module)
            return result

        monkeypatch.setitem(quantizer._forward_pre_hooks, key, record_hook)

    torch.testing.assert_close(forward_backward(ddp), reference, rtol=0, atol=0)
    assert events == [*quantizers, "grouped"]

    # Capture must read the packed DDP weights directly, including updates between replays.
    events.clear()
    stack = torch.stack

    def record_stack(tensors, *args, **kwargs):
        if tensors[0] is weights[0]:
            events.append("stacked")
        return stack(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "stack", record_stack)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = forward_backward(ddp)
    assert events == [*quantizers, "grouped"]
    graph.replay()
    torch.testing.assert_close(captured, reference, rtol=0, atol=0)
    with torch.no_grad():
        weights[-1].neg_()
    graph.replay()
    torch.testing.assert_close(captured, forward_backward(ddp), rtol=0, atol=0)


@pytest.mark.parametrize("pinned_per_channel", [False, True])
def test_grouped_post_restore_preserves_weight_amax(pinned_per_channel):
    """Grouped restore must not clear calibrated state for non-representative experts."""
    model = TEGroupedLinear().cuda()
    with torch.no_grad():
        for index in range(model.num_gemms):
            getattr(model.net, f"weight{index}").fill_(0.25 + index)

    data = model.get_input().cuda()
    config = mtq.INT8_DEFAULT_CFG if pinned_per_channel else mtq.FP8_DEFAULT_CFG
    mtq.quantize(model, copy.deepcopy(config), lambda module: module(data))

    quantizers = model.net.weight_quantizer
    assert isinstance(quantizers, GroupedQuantizer)
    if pinned_per_channel:
        # A per-channel quantizer's one-entry amax (e.g. a constant_amax pin) fits every channel.
        for index, quantizer in enumerate(quantizers):
            quantizer.reset_amax()
            quantizer.amax = torch.tensor(2.0 + index, device="cuda")
    before_restore = [quantizer.amax.clone() for quantizer in quantizers]

    model.net.modelopt_post_restore()

    for quantizer, expected in zip(quantizers, before_restore):
        torch.testing.assert_close(quantizer.amax, expected)


def test_grouped_post_restore_resizes_per_channel_amax_off_cuda():
    """A per-channel amax restored at another TP size takes the weight's channels on any device."""
    model = TEGroupedLinear().cuda()
    data = model.get_input().cuda()
    mtq.quantize(model, copy.deepcopy(mtq.INT8_DEFAULT_CFG), lambda module: module(data))
    model.cpu()
    for quantizer in model.net.weight_quantizer:
        quantizer.reset_amax()
        quantizer.amax = torch.ones(model.net.weight0.shape[0] // 2, 1)  # saved at twice the TP

    # As Megatron's sharded extra-state restore runs it.
    model.net._modelopt_resharding_restore = True
    model.net.modelopt_post_restore()

    for quantizer in model.net.weight_quantizer:
        assert quantizer.amax.shape == (model.net.weight0.shape[0], 1)


@pytest.mark.parametrize(
    "case", ["disable", "disable_quant", "use_constant_amax", "fp8_other_axis", "oversized"]
)
def test_grouped_restore_keeps_disabled_quantizer_amax(case):
    """A saved amax the weight still takes (or doesn't use) keeps its shape on an unchanged restore."""
    model_quant, model_ref = TEGroupedLinear().cuda(), TEGroupedLinear().cuda()
    data = model_quant.get_input().cuda()
    config = mtq.FP8_PER_CHANNEL_PER_TOKEN_CFG if case == "fp8_other_axis" else mtq.INT8_DEFAULT_CFG
    mtq.quantize(model_quant, copy.deepcopy(config), lambda module: module(data))
    if case == "disable_quant":
        for quantizer in model_quant.net.weight_quantizer:
            quantizer.disable_quant()
    if case == "oversized":
        # The INT8 kernel indexes only the first entries of a larger per-channel amax.
        for quantizer in model_quant.net.weight_quantizer:
            quantizer.reset_amax()
            quantizer.amax = torch.ones(2 * model_quant.net.weight0.shape[0], 1, device="cuda")
    else:
        # The configured axis no longer describes the saved amax, which the kernels still use.
        attributes = {"axis": 1}
        if case == "disable":
            attributes["enable"] = False
        elif case == "use_constant_amax":
            attributes["use_constant_amax"] = True
        set_quantizer_attributes_partial(model_quant, "*weight_quantizer*", attributes)

    mto.restore_from_modelopt_state(model_ref, mto.modelopt_state(model_quant))
    model_ref.load_state_dict(model_quant.state_dict())
    for restored, saved in zip(model_ref.net.weight_quantizer, model_quant.net.weight_quantizer):
        assert torch.equal(restored.amax, saved.amax)


@pytest.mark.parametrize("share_weight_quantizer", [False, True])
def test_fold_weight_grouped_linear(share_weight_quantizer):
    model = TEGroupedLinear().cuda()
    calib_data = [model.get_input().cuda()]
    quantize_model_and_forward(model, mtq.INT8_DEFAULT_CFG, calib_data)

    grouped_linear = model.net
    assert isinstance(grouped_linear.weight_quantizer, GroupedQuantizer)
    if share_weight_quantizer:
        grouped_linear.weight_quantizer = grouped_linear.weight_quantizer[0]
    weights = [getattr(grouped_linear, f"weight{i}") for i in range(grouped_linear.num_gemms)]
    quantizers = [quantizer for _, quantizer in grouped_linear.iter_weights_for_calibration()]
    with torch.no_grad():
        output_before = model(calib_data[0])
        expected_weights = [
            quantizer(weight.float().contiguous()).to(weight.dtype)
            for weight, quantizer in zip(weights, quantizers)
        ]

    mtq.fold_weight(model)

    with torch.no_grad():
        output_after = model(calib_data[0])
    if isinstance(output_before, tuple):
        output_before = output_before[0]
        output_after = output_after[0]
    assert torch.allclose(output_after, output_before)

    for weight, expected_weight, quantizer in zip(weights, expected_weights, quantizers):
        assert torch.allclose(weight, expected_weight)
        assert not quantizer.is_enabled
        assert not hasattr(quantizer, "_amax")


@pytest.mark.parametrize("share_weight_quantizer", [False, True])
def test_initialize_grouped_weights(share_weight_quantizer):
    model = TEGroupedLinear().cuda()
    data = [model.get_input().cuda()]
    quantize_model_and_forward(model, mtq.INT8_DEFAULT_CFG, data)
    module = model.net
    if share_weight_quantizer:
        module.weight_quantizer = module.weight_quantizer[0]
    pairs = list(module.iter_weights_for_calibration())
    expected = [q(weight).detach().clone() for weight, q in pairs]
    parameters = dict(model.named_parameters())
    mtq.initialize_qdq_weights(model)
    for (weight, q), target in zip(pairs, expected):
        torch.testing.assert_close(weight, target, rtol=0, atol=0)
        assert q.is_enabled
    assert all(p is parameters[name] for name, p in model.named_parameters())


def test_initialize_preserves_unquantized_output_rows():
    model = TELinear().cuda()
    quantize_model_and_forward(model, mtq.INT8_DEFAULT_CFG, [model.get_input().cuda()])
    layer = model.net[1]
    rows = slice(2, 5)
    layer._modelopt_unquantized_output_rows = rows
    original = layer.weight.detach().clone()
    expected = layer.weight_quantizer(layer.weight).detach().clone()
    expected[rows] = original[rows]
    mtq.initialize_qdq_weights(model)
    with torch.enable_grad():
        layer._initialize_qdq_weights(set())
    torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)


def test_quantize_forward_backward():
    set_seed()
    model = TELinear().cuda()
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.data.copy_(param.data.abs() + 0.1)  # hack to get non-zero gradient

    # hack to get non-zero gradient
    calib_data = [model.get_input().cuda().abs() + 0.1 for _ in range(1)]

    quantize_model_and_forward(model, mtq.INT8_DEFAULT_CFG, calib_data)

    model.train()
    for name, param in model.named_parameters():
        param.grad = None

    loss = model(calib_data[0]).sum()
    loss.backward()

    for i, linear in enumerate(model.net):
        assert isinstance(linear, QuantModule)
        # In-directly tests that data was passed to the quantizers
        assert linear.input_quantizer.amax is not None
        assert linear.weight_quantizer.amax is not None

        # In-directly tests that gradients were computed correctly
        assert linear.weight.grad is not None and linear.weight.grad.abs().sum() > 0.0


def _layernorm_linear_reference(layer, x):
    """Plain-autograd LayerNormLinear with the layer's quantizers (STE) and unquantized rows."""
    ln_out = F.rms_norm(x, (x.shape[-1],), layer.layer_norm_weight, layer.eps)
    out = F.linear(layer.input_quantizer(ln_out), layer.weight_quantizer(layer.weight), layer.bias)
    rows = layer._modelopt_unquantized_output_rows
    if rows is not None:
        row_weight = apply_without_qdq(layer.weight_quantizer, layer.weight[rows])
        row_out = F.linear(apply_without_qdq(layer.input_quantizer, ln_out), row_weight)
        out = torch.cat((out[:, : rows.start], row_out + layer.bias[rows], out[:, rows.stop :]), -1)
    return out


@pytest.mark.parametrize("unquantized_rows", [None, slice(2, 5)])
@pytest.mark.parametrize("transform", ["pre_quant_scale", "rotate"])
def test_layernorm_linear_backward_matches_autograd(transform, unquantized_rows):
    """Input and weight gradients include the quantizers' pre-quant scale / rotation VJPs."""
    set_seed()
    model = TELinear().cuda()
    config = mtq.INT8_SMOOTHQUANT_CFG if transform == "pre_quant_scale" else mtq.INT8_DEFAULT_CFG
    quantize_model_and_forward(model, config, [model.get_input().cuda()])
    layer = model.net[1]
    if transform == "rotate":
        pytest.importorskip("fast_hadamard_transform")
        for quantizer in (layer.input_quantizer, layer.weight_quantizer):
            quantizer.set_from_attribute_config({"rotate": True})
    else:
        assert layer.input_quantizer.pre_quant_scale is not None
    layer._modelopt_unquantized_output_rows = unquantized_rows
    x = torch.randn(4, 32, device="cuda")
    grad_output = torch.randn(4, 16, device="cuda")

    def gradients(forward):
        layer.zero_grad()
        inp = x.clone().requires_grad_()
        forward(inp).backward(grad_output)
        return inp.grad, layer.weight.grad, layer.layer_norm_weight.grad, layer.bias.grad

    expected = gradients(lambda inp: _layernorm_linear_reference(layer, inp))
    # Loose enough for QDQ rounding flips from TE's norm kernel; missing VJPs are O(1) off.
    for actual, reference in zip(gradients(layer), expected):
        torch.testing.assert_close(actual, reference, rtol=1e-2, atol=1e-2)


def test_layernorm_linear_backward_bf16_scale_after_dgrad():
    """In BF16 the pre-quant scale's VJP goes on the dgrad, not the weight: scaling these two
    weights by 1.25 rounds them to one value, which would cancel their dgrad."""
    set_seed()
    layer = te.pytorch.LayerNormLinear(32, 16, normalization="RMSNorm", params_dtype=torch.bfloat16)
    model = nn.Sequential(layer).cuda()
    mtq.quantize(model, mtq.INT8_SMOOTHQUANT_CFG, lambda m: m(torch.randn(4, 32).cuda().bfloat16()))
    layer.weight_quantizer.disable()
    with torch.no_grad():
        layer.input_quantizer.pre_quant_scale.fill_(1.25)
        layer.weight.zero_()
        layer.weight[:2, 0] = torch.tensor([0.2041015625, 0.205078125])
    grad_output = torch.zeros(4, 16, device="cuda", dtype=torch.bfloat16)
    grad_output[:, 0], grad_output[:, 1] = 16, -16
    x = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer(x).backward(grad_output)
    # Only ln_out[:, 0] gets a gradient: 1.25 * 16 * (0.2041015625 - 0.205078125) per token.
    rms = x.detach().float().pow(2).mean(-1).add(layer.eps).rsqrt()
    expected_ln_weight_grad = torch.zeros(32, device="cuda")
    expected_ln_weight_grad[0] = (-0.01953125 * x.detach()[:, 0].float() * rms).sum()
    torch.testing.assert_close(
        layer.layer_norm_weight.grad.float(), expected_ln_weight_grad, rtol=1e-2, atol=1e-4
    )


def _test_layernorm_linear_backward_tp(rank, size):
    torch.manual_seed(0)
    layer = te.pytorch.LayerNormLinear(
        32, 32, normalization="RMSNorm", parallel_mode="column", tp_group=None, tp_size=size
    )
    layer.set_tensor_parallel_group(torch.distributed.group.WORLD)
    model = nn.Sequential(layer).cuda()
    x = torch.randn(4, 32, device="cuda")
    mtq.quantize(model, mtq.INT8_SMOOTHQUANT_CFG, lambda m: m(x))
    with torch.no_grad():
        # Scales can differ across TP ranks: e.g. SmoothQuant doesn't sync a standalone layer's.
        layer.input_quantizer.pre_quant_scale.fill_(1.0 + rank)
    layer._modelopt_unquantized_output_rows = None
    generator = torch.Generator("cuda").manual_seed(rank)
    grad_output = torch.randn(4, 32 // size, device="cuda", generator=generator)
    inp = x.clone().requires_grad_()
    layer(inp).backward(grad_output)
    # Each rank's input gradient through its own scale, summed over ranks.
    reference = x.clone().requires_grad_()
    _layernorm_linear_reference(layer, reference).backward(grad_output)
    expected = reference.grad.clone()
    torch.distributed.all_reduce(expected)
    torch.testing.assert_close(inp.grad, expected, rtol=1e-2, atol=1e-2)


def test_layernorm_linear_backward_tp(dist_workers_size_2):
    """At TP 2, each rank's input transform VJP goes on its own dgrad, before TE reduces it."""
    dist_workers_size_2.run(_test_layernorm_linear_backward_tp)


def _test_layernorm_linear_backward_userbuffers(rank, size):
    from transformer_engine.pytorch.module.base import destroy_ub, initialize_ub

    tokens, hidden = 8, 32
    with pytest.MonkeyPatch.context() as monkeypatch:
        # CUDA IPC rather than multicast, which not every GPU / driver supports.
        monkeypatch.setenv("UB_SKIPMC", "1")
        initialize_ub(
            [tokens, hidden],
            size,
            dtype=torch.bfloat16,
            ub_cfgs={"qkv_dgrad": {"method": "ring_exchange"}},
            bootstrap_backend="nccl",
        )
    try:
        x = torch.randn(tokens // size, hidden, device="cuda", dtype=torch.bfloat16)
        grad_output = torch.zeros(tokens, hidden // size, device="cuda", dtype=torch.bfloat16)
        grad_output[:, 0], grad_output[:, 1] = 16, -16
        grads = []
        for ub_overlap_rs_dgrad in (False, True):
            layer = te.pytorch.LayerNormLinear(
                hidden,
                hidden,
                normalization="RMSNorm",
                params_dtype=torch.bfloat16,
                parallel_mode="column",
                sequence_parallel=True,
                tp_group=torch.distributed.group.WORLD,
                tp_size=size,
                ub_overlap_rs_dgrad=ub_overlap_rs_dgrad,
                ub_name="qkv",
            ).cuda()
            mtq.quantize(nn.Sequential(layer), mtq.INT8_DEFAULT_CFG, lambda m: m(x))
            layer.weight_quantizer.disable()
            with torch.no_grad():
                # As in test_layernorm_linear_backward_bf16_scale_after_dgrad, on rank 0 only: the
                # other rank, without input transforms, must still join its reduce-scatter.
                if rank == 0:
                    layer.input_quantizer.pre_quant_scale = torch.full(
                        (hidden,), 1.25, device="cuda", dtype=torch.bfloat16
                    )
                layer.weight.zero_()
                layer.weight[:2, 0] = torch.tensor([0.2041015625, 0.205078125])
            inp = x.clone().requires_grad_()
            layer(inp).backward(grad_output)
            grads.append((inp.grad, layer.layer_norm_weight.grad))
    finally:
        destroy_ub()
    # The GEMM's own reduce-scatter gives the gradients of TE's separate one.
    for ub_grad, grad in zip(grads[1], grads[0]):
        torch.testing.assert_close(ub_grad, grad)


def test_layernorm_linear_backward_userbuffers(dist_workers_size_2):
    """With TE's userbuffer dgrad reduce-scatter, the input transform VJP still goes on the dgrad
    (in BF16 it would cancel the two weights' dgrad on the weight), also when only one TP rank has
    such transforms."""
    dist_workers_size_2.run(_test_layernorm_linear_backward_userbuffers)


@torch.no_grad()
def test_layernorm_linear_calibration_reads_the_normalized_input():
    """GPTQ, AWQ, local Hessian and imatrix read a ``LayerNormLinear``'s GEMM input, which is the
    normalized forward argument, not the argument itself."""
    set_seed()
    model = nn.Sequential(te.pytorch.LayerNormLinear(32, 16, normalization="RMSNorm")).cuda()
    model[0].layer_norm_weight.uniform_(0.5, 2.0)
    mtq.quantize(model, mtq.INT8_DEFAULT_CFG, lambda m: m(torch.randn(4, 32, device="cuda")))
    layer = model[0]
    x = 10 * torch.randn(4, 32, device="cuda")
    out, gemm_input = forward_and_gemm_input(layer, layer.forward, x)
    rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + layer.eps)
    torch.testing.assert_close(gemm_input, x * rms * layer.layer_norm_weight)
    torch.testing.assert_close(out, layer(x))


@pytest.mark.parametrize(
    ("model_cls", "quant_config"),
    [
        (TELinear, mtq.INT8_SMOOTHQUANT_CFG),
    ],
)
def test_save_restore(model_cls, quant_config):
    # test restoring to an unquantized model
    # Transformer Engine does not support cpu device
    device = "cuda"
    model_quant = model_cls().to(device)
    model_ref = model_cls().to(device)

    calib_data = [model_quant.get_input().to(device) for _ in range(2)]
    quantize_model_and_forward(model_quant.to(device), quant_config, calib_data)

    state_dict = mto.modelopt_state(model_quant)

    mto.restore_from_modelopt_state(model_ref, state_dict)
    model_ref.load_state_dict(model_quant.state_dict())
    assert torch.allclose(model_quant(calib_data[0]), model_ref(calib_data[0]))


def _te_nvfp4_weight_quantizer():
    """TE's NVFP4 forward weight quantizer (16x16 blocks), as a linear layer builds it."""
    supported, reason = check_nvfp4_support()
    if not supported:
        pytest.skip(reason)
    recipe_state = RecipeState.create(NVFP4BlockScaling(), mode="forward", num_quantizers=3)
    quantizer = recipe_state.make_quantizers()[1]  # a linear's quantizers: input, weight, output
    quantizer.set_usage(rowwise=True, columnwise=False)
    return quantizer


@pytest.mark.parametrize("shape", [(256, 512), (48, 2048), (4096, 1024)])
def test_nvfp4_training_grid_matches_te(shape):
    """The training grid is TE's 16x16 NVFP4 rounding of the weight, value for value."""
    quantizer = _te_nvfp4_weight_quantizer()
    set_seed()
    weight = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02
    weight[0, :16] *= 1e5  # a large global amax makes many block scales subnormal or zero
    expected = quantizer.quantize(weight).dequantize(dtype=torch.bfloat16)
    grid, _ = _nvfp4_16x16_grid(weight, weight.float().abs().amax())
    assert torch.equal(grid, expected)


def test_nvfp4_training_grid_on_te_grouped_linear():
    """Each expert of a TE grouped linear gets TE's 16x16 rounding of its own weight."""
    quantizer = _te_nvfp4_weight_quantizer()
    model = TEGroupedLinearNoBias().cuda().to(torch.bfloat16)
    weights = [getattr(model.net, f"weight{i}").detach().clone() for i in range(model.num_gemms)]
    static = {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "static", "scale_bits": (4, 3)}}
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": static},
        ],
        "algorithm": "nvfp4_training_grid",
    }
    x = model.get_input().cuda().to(torch.bfloat16)
    mtq.quantize(model, config, lambda m: m(x))
    for i, weight in enumerate(weights):
        expected = quantizer.quantize(weight).dequantize(dtype=torch.bfloat16)
        assert torch.equal(getattr(model.net, f"weight{i}"), expected), i
