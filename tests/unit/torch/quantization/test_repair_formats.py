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


"""Native replay precision, saved tensors and observable quantizer behavior."""

import builtins
import copy
import importlib.util
from types import SimpleNamespace

import pytest
import torch
from _test_utils.torch.quantization.quant_utils import inference_warmed_iq_grid
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F

import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.repair_formats as repair_formats
from modelopt.torch.kernels import quantization as kernels
from modelopt.torch.quantization.ggml import IQ_FORMAT_REGISTRY
from modelopt.torch.quantization.ggml.common import pin_packed_weight, pinned_packed_weight
from modelopt.torch.quantization.repair import IQRepairPolicy, plan_iq_repair
from modelopt.torch.quantization.repair_formats import IQScaleState, _native_scale_kernels
from modelopt.torch.quantization.utils import export_torch_mode


def _config(entries):
    return {"quant_cfg": [{"quantizer_name": "*", "enable": False}, *entries], "algorithm": "max"}


def _iq(path, name):
    return {"quantizer_name": path, "cfg": {"num_bits": name, "backend": "ggml"}}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("name", sorted(IQ_FORMAT_REGISTRY))
def test_materialized_iq_replay_saves_int8_levels_and_matches_native_vjp(dtype, name, monkeypatch):
    torch.manual_seed(104)
    model = nn.Linear(512, 2, bias=False).to(dtype)
    mtq.quantize(model, _config([_iq("weight_quantizer", name)]))
    quantizer = model.weight_quantizer
    processed_weight = (
        quantizer._process_for_blockquant(model.weight)
        if quantizer.is_static_block_quant
        else model.weight
    )
    state = IQScaleState(
        quantizer, processed_weight, model.weight.shape, field_prefix="weight_quantizer"
    )
    if dtype == torch.float16:
        state.global_base.fill_(2**-24)
    reference = copy.deepcopy(state)
    assert state.projection_counts == reference.projection_counts == {}
    saved, unpacked = [], []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda value: saved.append((value.numel(), value.dtype)) or value,
        lambda value: unpacked.append((value.numel(), value.dtype)) or value,
    ):
        # TensorQuantizer can expose an equivalent block view of the logical weight.
        actual = state(model._parameters["weight"].reshape(4, 256))
    assert state.projection_counts == {"materialized": 1}
    assert reference.projection_counts == {}
    fmt = IQ_FORMAT_REGISTRY[name]
    levels, _ = fmt.decode_int8(reference.packed, torch.tensor(reference.weight_shape))
    steps = reference.projected_steps()
    expected = (
        (levels.reshape(-1, steps.shape[-1], fmt.int8_group_size).float() * steps.unsqueeze(-1))
        .reshape(actual.shape)
        .to(dtype)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradient = torch.randn_like(actual)
    actual_gradients = torch.autograd.grad(actual, tuple(state.parameters()), gradient)
    expected_gradients = torch.autograd.grad(expected, tuple(reference.parameters()), gradient)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)
    assert (model.weight.numel(), torch.int8) in saved
    assert unpacked.count((model.weight.numel(), torch.int8)) == 1
    assert (model.weight.numel(), torch.float32) not in saved

    if name == "iq1_m" and dtype == torch.float32:
        try:
            # Triton is optional for materialized replay and its CPU tests.
            from modelopt.torch.kernels.quantization.repair import apply_block_scales
        except ImportError as exc:
            if not (exc.name or "").startswith("triton"):
                raise
        else:
            for level_device, scale_device in (("cpu", "meta"), ("meta", "cpu"), ("cpu", "cpu")):
                with pytest.raises(ValueError):
                    apply_block_scales(
                        torch.empty(16, dtype=torch.int8, device=level_device),
                        torch.empty(1, device=scale_device),
                        dtype,
                    )

        original_import = builtins.__import__
        for error in (
            ImportError("Optional Triton import failed", name="triton.language"),
            ImportError("Unrelated import failed", name="other_dependency"),
            RuntimeError("Unrelated runtime failure"),
        ):

            def unavailable_kernel(module, *args, _error=error, **kwargs):
                if module == "modelopt.torch.kernels.quantization":
                    raise _error
                return original_import(module, *args, **kwargs)

            with monkeypatch.context() as context:
                context.setattr(builtins, "__import__", unavailable_kernel)
                # Only optional-import selection is exercised, never tensor math.
                metadata = SimpleNamespace(is_cuda=True)
                if isinstance(error, ImportError) and error.name == "triton.language":
                    assert _native_scale_kernels(metadata) is None
                else:
                    with pytest.raises(type(error)):
                        _native_scale_kernels(metadata)

    # An initial update favoring a smaller scale must not prevent a later increase.
    with torch.no_grad():
        state.global_base.fill_(2**-5)
        state.global_base[0] = 0
    direction = levels.float().reshape(-1, fmt.block_size)
    direction = direction / direction.square().sum(-1, keepdim=True)
    direction = (direction * state.global_sign[:, None]).reshape(actual.shape)
    weight = model._parameters["weight"]
    before = state(weight).detach().reshape(-1, fmt.block_size)
    optimizer = torch.optim.SGD([state.global_delta], lr=1024)
    for sign in (1, -1):
        state.zero_grad(set_to_none=True)
        (sign * (state(weight).float().reshape_as(direction) * direction).sum()).backward()
        optimizer.step()
        state.project_()
        updated = state(weight).detach().reshape(-1, fmt.block_size)
        if sign == 1:
            assert updated[0].count_nonzero() == 0
            assert updated[1:].norm() < before[1:].norm()
    assert torch.isfinite(updated).all()
    assert updated[0].count_nonzero() > 0

    with torch.no_grad():
        state.global_delta.fill_(1000)
        state.local_delta.fill_(1000)
    global_scale, local_scale = state.scales()
    assert torch.isfinite(global_scale).all()
    assert torch.isfinite(local_scale).all()
    native = state.native_payload()
    if dtype == torch.float16:
        decoded = fmt.dequantize(native, torch.tensor(state.weight_shape), dtype=dtype)
        assert torch.isinf(decoded).any()
        quantizer = model.weight_quantizer
        raw_before = weight.detach().clone()
        flags = quantizer._enable_pre_quant_scale, copy.deepcopy(quantizer._rotate)
        pinned_before = pinned_packed_weight(quantizer, name)
        with pytest.raises(ValueError):
            state.finalize_(quantizer, weight, native=native)
        torch.testing.assert_close(weight, raw_before, rtol=0, atol=0)
        assert (quantizer._enable_pre_quant_scale, quantizer._rotate) == flags
        assert pinned_packed_weight(quantizer, name) is pinned_before
    with torch.no_grad():
        state.global_delta[0] = float("nan")
    with pytest.raises(ValueError):
        state.native_payload()

    for width in (512, 384):
        model = nn.Linear(width, 2, bias=False).to(dtype)
        entry = _iq("weight_quantizer", name)
        entry["cfg"]["block_sizes"] = {-1: 256}
        mtq.quantize(model, _config([entry]))
        quantizer = model.weight_quantizer
        quantizer.pre_quant_scale = torch.full((width,), 1.25, dtype=dtype)
        weight = model._parameters["weight"]
        before = quantizer(weight).detach()
        processed_weight = quantizer._process_for_blockquant(weight * quantizer.pre_quant_scale)
        finite_state = IQScaleState(
            quantizer, processed_weight, weight.shape, field_prefix="weight_quantizer"
        )
        assert finite_state.projection_counts == {}
        with torch.no_grad():
            finite_state.global_delta.fill_(0.25)
            finite_state.local_delta.fill_(1)
        native = finite_state.native_payload()
        assert not torch.equal(native, finite_state.packed)
        decoded = fmt.dequantize(native, torch.tensor((2, 512)), dtype=dtype)
        torch.testing.assert_close(
            finite_state(processed_weight).reshape_as(decoded), decoded, rtol=0, atol=0
        )
        if width < 512:
            assert decoded[:, width:].count_nonzero()
        expected = decoded[:, :width]
        assert not torch.equal(expected, before)
        assert not torch.equal(expected, weight)

        # The caller supplies processed coordinates; baking must clear one-time transforms.
        quantizer.set_from_attribute_config({"rotate": {"enable": True}})
        assert quantizer.pre_quant_scale is not None and quantizer.rotate_is_enabled
        pin_packed_weight(quantizer, name, finite_state.packed, source=processed_weight)
        finite_state.finalize_(quantizer, weight, native=native)
        torch.testing.assert_close(weight, expected, rtol=0, atol=0)
        pinned = pinned_packed_weight(quantizer, name)
        assert pinned is not None and torch.equal(pinned, native)
        assert not quantizer._enable_pre_quant_scale
        assert not quantizer.rotate_is_enabled
        source = torch.nn.functional.pad(weight, (0, 512 - width)).reshape(-1, 256)
        assert torch.equal(fmt.pack(source, quantizer).reshape_as(native), native)
        torch.testing.assert_close(quantizer(weight), expected, rtol=0, atol=0)


@pytest.mark.parametrize("name", sorted(IQ_FORMAT_REGISTRY))
def test_native_codebook_warmed_in_inference_can_be_saved_for_backward(monkeypatch, name):
    # Native kernel metadata is optional when Triton is unavailable.
    pytest.importorskip("triton")
    from modelopt.torch.kernels.quantization import repair

    repair._iq_metadata.cache_clear()
    raw = inference_warmed_iq_grid(monkeypatch, name, "cpu")
    with torch.inference_mode():
        grid, _ = repair.iq_metadata("cpu", name)
    parameter = torch.ones_like(grid, requires_grad=True)
    actual = torch.autograd.grad((parameter * grid).sum(), parameter)[0]
    torch.testing.assert_close(actual, raw, rtol=0, atol=0)
    assert repair.iq_metadata("cpu", name)[0] is grid


def test_native_iq_kernel_exports_are_available_without_dispatch(monkeypatch):
    original_import = builtins.__import__

    def require_optional_dependency(name, *args, **kwargs):
        if name in {"iq_gemm", "repair"} or name.split(".")[0] == "triton":
            raise ModuleNotFoundError("Optional Triton dependency unavailable", name="triton")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", require_optional_dependency)
    # Run the package initializer in a fresh namespace; reload would keep earlier exports.
    spec = importlib.util.find_spec(kernels.__name__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert all(
        callable(getattr(fresh, name, None))
        for name in ("iq_linear", "apply_block_scales", "decode_iq_levels")
    )


def test_native_iq_launch_geometry_refuses_invalid_shapes():
    pytest.importorskip("triton")
    # Metadata-only CUDA tensors exercise admission of otherwise very large matrices.
    from modelopt.torch.kernels.quantization.iq_gemm import iq_linear
    from modelopt.torch.kernels.quantization.repair import apply_block_scales, decode_iq_levels

    fmt = IQ_FORMAT_REGISTRY["iq1_s"]
    with FakeTensorMode():

        def tensor(shape, dtype):
            return torch.empty(shape, dtype=dtype, device="cuda:0")

        for shape, input_shape in (
            ((0, 256), (1, 256)),
            ((13, 0), (2, 0)),
            ((1, 256), ()),
            ((2097121, 256), (1, 256)),
            ((1, 4194304), (1, 4194304)),
        ):
            n, k = shape
            blocks = n * k // fmt.block_size
            with pytest.raises(ValueError):
                iq_linear(
                    tensor(input_shape, torch.float16).requires_grad_(),
                    tensor((blocks * fmt.block_bytes,), torch.uint8),
                    tensor((blocks, fmt.block_size // fmt.int8_group_size), torch.float32),
                    "iq1_s",
                    shape,
                )
        for shape, blocks in (((), 0), ((0, 256), 0), ((2, 128), 1)):
            with pytest.raises(ValueError):
                decode_iq_levels(tensor((blocks * fmt.block_bytes,), torch.uint8), "iq1_s", shape)
        for length, count, dtype in ((0, 0, torch.float32), (16, 1, torch.float64)):
            with pytest.raises(ValueError):
                apply_block_scales(
                    tensor((length,), torch.int8), tensor((count,), dtype), torch.float32
                )


@pytest.mark.parametrize(
    "behavior",
    [
        "disabled",
        "hooked",
        "global_hooked",
        "subclass",
        "wrapped",
        "weight_dtype",
        "forward_patched",
    ],
)
def test_packed_replay_gate_preserves_weight_quantizer_behavior(monkeypatch, behavior):

    model = nn.Linear(256, 2)
    patched_calls = []
    if behavior == "forward_patched":
        # Conversion keeps this as _forward_pre_dm; active repair must still run it.
        def patched_forward(value):
            patched_calls.append(value.shape)
            return F.linear(value, model.weight, model.bias)

        model.forward = patched_forward
    mtq.quantize(model, _config([_iq("weight_quantizer", "iq1_s")]))
    if behavior == "subclass":

        class DoubleQuantizer(mtq.nn.TensorQuantizer):
            def forward(self, value):
                return super().forward(value) * 2

        model.weight_quantizer.__class__ = DoubleQuantizer
    elif behavior == "weight_dtype":
        model = model.half()
    policy = IQRepairPolicy()
    handle = None
    try:
        policy.prepare_plan(plan_iq_repair([model]), 0)
        quantizer = model.weight_quantizer
        if behavior == "disabled":
            quantizer.disable()
        elif behavior == "wrapped":
            forward = quantizer.forward
            monkeypatch.setattr(quantizer, "forward", lambda value: forward(value) * 2)
        elif behavior == "hooked":
            handle = quantizer.register_forward_hook(lambda _module, _args, output: output * 2)
        elif behavior == "global_hooked":
            handle = nn.modules.module.register_module_forward_hook(
                lambda module, _args, output: output * 2 if module is quantizer else None
            )

        # Qualify CPU inputs solely to reach the unavailable CUDA optimization's gate.
        monkeypatch.setattr(repair_formats, "_packed_projection_qualified", lambda *args: True)

        def unavailable(*args, **kwargs):
            raise AssertionError("Packed projection bypassed observable quantizer behavior")

        monkeypatch.setattr(repair_formats.IQScaleState, "linear", unavailable)
        inputs = torch.randn(3, 256, dtype=model._parameters["weight"].dtype, requires_grad=True)
        if behavior == "weight_dtype":
            inputs = inputs.to(torch.bfloat16).detach().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=behavior == "weight_dtype"):
            expected = F.linear(inputs, quantizer(model._parameters["weight"]), model.bias)
            actual = model(inputs)
        assert bool(patched_calls) == (behavior == "forward_patched")
        if behavior in ("subclass", "wrapped", "weight_dtype"):
            assert (
                repair_formats.repair_grouped_linear(
                    [quantizer] * 4, inputs, torch.tensor([0, 1, 2, 3], dtype=torch.int32)
                )
                is None
            )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), inputs)[0],
            torch.autograd.grad(expected.sum(), inputs)[0],
            rtol=0,
            atol=0,
        )
    finally:
        if handle is not None:
            handle.remove()
        policy.close()
    monkeypatch.undo()
    quantizer.enable()
    try:
        policy.prepare_plan(plan_iq_repair([model]), 0)
        fresh = quantizer._local_repair_state
        assert fresh.projection_counts == {}
        model(inputs.to(model._parameters["weight"].dtype))
        assert fresh.projection_counts == {"materialized": 1}
    finally:
        policy.close()


@pytest.mark.parametrize("stage", ["input", "output"])
@pytest.mark.parametrize("scope", ["local", "global", "subclass", "wrapped"])
def test_activation_hooks_observe_repaired_weight_context(monkeypatch, stage, scope):
    model = nn.Linear(256, 2)
    mtq.quantize(model, _config([_iq("weight_quantizer", "iq1_s")]))
    policy = IQRepairPolicy()
    handle = None
    try:
        policy.prepare_plan(plan_iq_repair([model]), 0)
        with torch.no_grad():
            model.weight_quantizer._local_repair_state.global_delta.fill_(1)
        target = getattr(model, stage + "_quantizer")

        def observe(module, args, output):
            if module is target:
                return output * model.weight.float().square().mean().to(output.dtype)

        if scope == "subclass":

            class ObservingQuantizer(type(target)):
                def forward(self, value):
                    return observe(self, (), super().forward(value))

            target.__class__ = ObservingQuantizer
        elif scope == "wrapped":
            forward = target.forward
            monkeypatch.setattr(
                target, "forward", lambda value: observe(target, (), forward(value))
            )
        else:
            handle = (
                target.register_forward_hook(observe)
                if scope == "local"
                else nn.modules.module.register_module_forward_hook(observe)
            )
        monkeypatch.setattr(repair_formats, "_packed_projection_qualified", lambda *args: True)
        monkeypatch.setattr(repair_formats, "repair_linear", lambda *args: None)
        inputs = torch.randn(3, 256, requires_grad=True)
        with model.quantize_weight():
            expected = model.output_quantizer(
                F.linear(model.input_quantizer(inputs), model.weight, model.bias)
            )
        actual = model(inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), inputs)[0],
            torch.autograd.grad(expected.sum(), inputs)[0],
            rtol=0,
            atol=0,
        )
    finally:
        if handle is not None:
            handle.remove()
        policy.close()


@pytest.mark.parametrize(
    "unsupported",
    [
        "offset-shape",
        "offset-dtype",
        "offset-stride",
        "bias-shape",
        "bias-dtype",
        "routed-bias",
        "weight-dtype",
    ],
)
def test_grouped_replay_refuses_unsupported_layout_before_cuda_dispatch(monkeypatch, unsupported):
    model = nn.ModuleList([nn.Linear(256, 2, bias=False) for _ in range(4)])
    mtq.quantize(model, _config([_iq("*weight_quantizer", "iq1_s")]))
    policy = IQRepairPolicy()
    try:
        policy.prepare_plan(plan_iq_repair([model]), 0)
        quantizers = [module.weight_quantizer for module in model]
        inputs = torch.randn(3, 256)
        offsets = torch.tensor([1, 2, 3, 3], dtype=torch.int32)
        bias = None
        if unsupported == "offset-shape":
            offsets = offsets[:-1]
        elif unsupported == "offset-dtype":
            offsets = offsets.float()
        elif unsupported == "offset-stride":
            offsets = torch.stack([offsets, offsets], dim=-1)[:, 0]
        elif unsupported == "bias-shape":
            bias = torch.zeros(3, 2)
        elif unsupported == "bias-dtype":
            bias = torch.zeros(4, 2, dtype=torch.float64)
        elif unsupported == "routed-bias":
            inputs = torch.randn(4, 256)
            offsets = torch.tensor([2, 3, 4, 4], dtype=torch.int32)
            bias = torch.tensor([[1, 2], [1, 2], [3, 4], [5, 6]], dtype=inputs.dtype)
        else:
            inputs = inputs.bfloat16()
        # Exercise metadata refusal on CPU; no optimized CUDA implementation is replaced.
        monkeypatch.setattr(repair_formats, "_packed_projection_qualified", lambda *args: True)
        original_import = builtins.__import__

        def forbidden_kernel(module, *args, **kwargs):
            if module == "modelopt.torch.kernels.quantization.iq_grouped_gemm":
                raise AssertionError("Malformed metadata reached grouped kernel import")
            return original_import(module, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", forbidden_kernel)
        assert repair_formats.repair_grouped_linear(quantizers, inputs, offsets, bias) is None
    finally:
        policy.close()


@pytest.mark.parametrize(
    "unsupported", ["weight-dtype", "noncontiguous-bias", "strided-bias", "strided-vector"]
)
def test_dense_state_preserves_native_projection_dtype_and_bias(monkeypatch, unsupported):
    model = nn.Linear(256, 2).to(torch.bfloat16)
    mtq.quantize(model, _config([_iq("weight_quantizer", "iq1_s")]))
    policy = IQRepairPolicy()
    try:
        policy.prepare_plan(plan_iq_repair([model]), 0)
        state = model.weight_quantizer._local_repair_state
        inputs = torch.randn(2, 4, 256, dtype=torch.bfloat16).transpose(0, 1)
        bias = model.bias
        if unsupported == "weight-dtype":
            inputs = inputs.contiguous().float()
        elif unsupported == "strided-bias":
            # Native linear rounds before this bias even for contiguous rank-three input.
            inputs, bias = inputs.contiguous(), torch.randn(4, dtype=torch.bfloat16)[::2]
        elif unsupported == "strided-vector":
            inputs = torch.randn(512, dtype=torch.bfloat16)[::2]
        monkeypatch.setattr(repair_formats, "_packed_projection_qualified", lambda *args: True)
        original_import = builtins.__import__

        def forbidden_kernel(module, *args, **kwargs):
            if module == "modelopt.torch.kernels.quantization.iq_gemm":
                raise AssertionError("Incompatible dense input reached packed projection")
            return original_import(module, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", forbidden_kernel)
        assert state.linear(inputs, None if unsupported == "weight-dtype" else bias) is None
    finally:
        policy.close()


def test_active_repair_export_retains_base_linear_path(monkeypatch):
    model = nn.Linear(256, 2)
    mtq.quantize(model, _config([_iq("weight_quantizer", "iq1_s")]))
    policy = IQRepairPolicy()
    try:
        policy.prepare_plan(plan_iq_repair([model]), 0)
        model.weight_quantizer.disable()
        inputs = torch.randn(3, 256, requires_grad=True)
        expected = F.linear(inputs, model._parameters["weight"], model.bias)
        # Reach the otherwise hardware-specific override on CPU; keep export real.
        monkeypatch.setattr(repair_formats, "_packed_projection_qualified", lambda *args: True)

        def forbidden_context():
            raise AssertionError("Export entered the weight-mutation context")

        monkeypatch.setattr(model, "quantize_weight", forbidden_context)
        with export_torch_mode():
            actual = model(inputs)
            exported = torch.export.export(model, (inputs,), strict=False)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(exported.module()(inputs), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), inputs)[0],
            torch.autograd.grad(expected.sum(), inputs)[0],
            rtol=0,
            atol=0,
        )
    finally:
        policy.close()


def test_packed_replay_without_optional_triton_retains_materialized_output(monkeypatch):
    model = nn.Linear(256, 2)
    mtq.quantize(model, _config([_iq("weight_quantizer", "iq1_s")]))
    policy = IQRepairPolicy()
    try:
        policy.prepare_plan(plan_iq_repair([model]), 0)
        inputs = torch.randn(3, 256, requires_grad=True)
        expected = model(inputs)
        original_import = builtins.__import__

        attempted = []

        def without_triton(module, *args, **kwargs):
            if module in (
                "modelopt.torch.kernels.quantization.iq_gemm",
                "modelopt.torch.kernels.quantization.iq_grouped_gemm",
            ):
                attempted.append(module)
                raise ModuleNotFoundError("Optional Triton is unavailable", name="triton")
            return original_import(module, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", without_triton)
        # Reach the CUDA-only dispatch gate while exercising real CPU fallback math.
        monkeypatch.setattr(repair_formats, "_packed_projection_qualified", lambda *args: True)
        actual = model(inputs)
        assert (
            repair_formats.repair_grouped_linear(
                [model.weight_quantizer] * 4,
                inputs,
                torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            )
            is None
        )
        assert attempted == [
            "modelopt.torch.kernels.quantization.iq_gemm",
            "modelopt.torch.kernels.quantization.iq_grouped_gemm",
        ]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), inputs)[0],
            torch.autograd.grad(expected.sum(), inputs)[0],
            rtol=0,
            atol=0,
        )
    finally:
        policy.close()
