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

"""Tests of tensor quantization function and module."""

import copy

import numpy as np
import pytest
import torch
import yaml
from _test_utils.torch.quantization.models import SimpleLinear
from _test_utils.torch.quantization.tensor_quant_common import FakeTensorQuantTester

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.model_quant as model_quant_module
import modelopt.torch.quantization.nn.modules.tensor_quantizer as tensor_quantizer_module
from modelopt.torch.export.quant_utils import get_quantization_format
from modelopt.torch.quantization import QuantModuleRegistry, tensor_quant
from modelopt.torch.quantization.config import QuantizerAttributeConfig, RotateConfig
from modelopt.torch.quantization.conversion import create_and_replace_svdquant_linear_on_the_fly
from modelopt.torch.quantization.nn import (
    SequentialQuantizer,
    TensorQuantizer,
    register_quant_backend,
    unregister_quant_backend,
)


class TestFakeTensorQuantCPU(FakeTensorQuantTester):
    device = "cpu"


def _legacy_integer_qdq(inputs, amax, num_bits=8, unsigned=False, narrow_range=True):
    """Frozen reference for the public nearest-rounding behavior before stochastic support."""
    input_dtype = inputs.dtype
    inputs, amax = inputs.float(), amax.float()
    min_amax = amax.min()
    max_bound = torch.tensor((2.0 ** (num_bits - 1 + int(unsigned))) - 1.0)
    min_bound = 0 if unsigned else -max_bound if narrow_range else -max_bound - 1
    scale = max_bound / amax
    if min_amax <= 1.0 / (1 << 24):
        zero_amax_mask = amax <= 1.0 / (1 << 24)
        scale[zero_amax_mask] = 0
    outputs = torch.clamp((inputs * scale).round_(), min_bound, max_bound)
    if min_amax <= 1.0 / (1 << 24):
        scale[zero_amax_mask] = 1.0
    return (outputs / scale).to(input_dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nearest_integer_rounding_is_bit_exact_with_legacy_path(dtype):
    torch.manual_seed(0)
    inputs = torch.randn(256, 128, dtype=dtype)
    amax = inputs.abs().amax(dim=0, keepdim=True)
    expected = _legacy_integer_qdq(inputs, amax)
    actual = tensor_quant.fake_tensor_quant(inputs, amax, None, 8, False, True)
    assert torch.equal(actual, expected)


def test_nearest_integer_rounding_golden_ties():
    step = 1.0 / 127.0
    inputs = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]) * step
    expected = torch.tensor([-2.0, -2.0, 0.0, 0.0, 2.0, 2.0]) * step
    actual = tensor_quant.fake_tensor_quant(inputs, torch.tensor(1.0), None, 8, False, True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_custom_op_schemas_keep_legacy_positional_calls():
    inputs = torch.randn(4, 32)
    amax = torch.tensor(1.0)
    fp8 = torch.ops.tensorrt.quantize_op(inputs, amax, 8, 4, False, False)
    mxfp8 = torch.ops.tensorrt.dynamic_block_quantize_op.overload(inputs, 32, None, 8, 4, 9, 8)

    assert (fp8.shape, fp8.dtype) == (inputs.shape, inputs.dtype)
    assert (mxfp8.shape, mxfp8.dtype) == (inputs.shape, inputs.dtype)


@pytest.mark.parametrize("num_bits", [8, 4])
def test_cpu_integer_carrier_strict_capture_preserves_custom_op(num_bits):
    class QuantizeCarrier(torch.nn.Module):
        def forward(self, inputs, amax):
            return torch.ops.tensorrt.quantize_op(inputs, amax, num_bits, 0, False, False, "Float")

    inputs = torch.randn(4, 32)
    amax = torch.tensor(1.0)
    exported = torch.export.export(QuantizeCarrier(), (inputs, amax), strict=True)

    assert any(
        node.target == torch.ops.tensorrt.quantize_op.default for node in exported.graph.nodes
    )
    expected = tensor_quant.fake_tensor_quant(inputs, amax, None, num_bits, False, False)
    torch.testing.assert_close(exported.module()(inputs, amax), expected)


@pytest.mark.parametrize("num_bits", [8, (4, 3)])
def test_cpu_quantizer_strict_capture_preserves_custom_op(num_bits):
    quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=num_bits, narrow_range=False))
    quantizer.amax = torch.tensor(1.0)
    inputs = (torch.randn(4, 32),)

    exported = torch.export.export(quantizer, inputs, strict=True)

    assert any(
        node.target == torch.ops.tensorrt.quantize_op.default for node in exported.graph.nodes
    )
    torch.testing.assert_close(exported.module()(*inputs), quantizer(*inputs))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize(
    ("amax_shape", "num_bits", "block_size", "axis"),
    [([], 8, None, None), ([2, 1], 8, None, 0), ([4, 1], 4, 2, 1)],
    ids=["scalar", "per_axis", "block"],
)
def test_registered_cpu_quantize_matches_eager(amax_shape, num_bits, block_size, axis, dtype):
    inputs = torch.linspace(-3, 3, 8, dtype=dtype).reshape(2, 4)
    if block_size is not None:
        inputs = inputs.reshape(-1, block_size)
    amax = torch.full(amax_shape, 2.0, dtype=dtype)
    if amax.numel() > 1:
        amax[0] = 0
    expected = tensor_quant.fake_tensor_quant(inputs, amax, None, num_bits, False, True)

    legacy = torch.ops.tensorrt.quantize_op(inputs, amax, num_bits, 0, False, True)
    with_metadata = torch.ops.tensorrt.quantize_op(
        inputs, amax, num_bits, 0, False, True, "Float", block_size, axis
    )

    torch.testing.assert_close(legacy, expected, rtol=0, atol=0)
    torch.testing.assert_close(with_metadata, expected, rtol=0, atol=0)


class TestQuantizerAttributeConfig:
    def test_scaled_mode(self):
        num_bits = np.random.randint(1, 16)

        test_quant_attr_cfg = QuantizerAttributeConfig(num_bits=num_bits)
        assert test_quant_attr_cfg.num_bits == num_bits
        assert test_quant_attr_cfg.axis is None

        axis = (0, 1, 3)
        test_quant_attr_cfg = QuantizerAttributeConfig(axis=axis)
        assert test_quant_attr_cfg.num_bits == 8  # default value
        assert test_quant_attr_cfg.axis == axis

    def test_from_to_dict(self, verbose):
        quant_attr_cfg_1 = QuantizerAttributeConfig(
            num_bits=2,
            fake_quant=True,
            axis=(1, 2),
        )
        quant_attr_cfg_2 = QuantizerAttributeConfig(**quant_attr_cfg_1.dict())
        assert quant_attr_cfg_1 == quant_attr_cfg_2

        quant_attr_cfg_1 = QuantizerAttributeConfig(num_bits=2, unsigned=True)
        quant_attr_cfg_2 = QuantizerAttributeConfig(**quant_attr_cfg_1.dict())
        assert quant_attr_cfg_1 == quant_attr_cfg_2

    def test_rotate_mode_serialization(self):
        quant_attr_cfg = QuantizerAttributeConfig(
            rotate={"enable": True, "mode": "rotate_back", "rotate_fp32": True, "block_size": 8}
        )

        assert quant_attr_cfg.model_dump(exclude_unset=True)["rotate"] == {
            "enable": True,
            "mode": "rotate_back",
            "rotate_fp32": True,
            "block_size": 8,
        }

    def test_num_bits(self):
        """Test num_bits for both integer and tuple cases."""

        with pytest.raises(
            ValueError,
            match=r"Invalid quantizer config: Cannot specify only {'enable': True}. "
            r"Additional parameters are required when enabling quantization.",
        ):
            QuantizerAttributeConfig(enable=True)

        with pytest.raises(
            ValueError,
            match=r"num_bits must be a positive integer or a tuple of positive integers.",
        ):
            QuantizerAttributeConfig(enable=True, num_bits=0)

        with pytest.raises(
            ValueError,
            match=r"num_bits must be a positive integer or a tuple of positive integers.",
        ):
            QuantizerAttributeConfig(enable=True, num_bits=-1)

        # # Test positive tuple validation
        with pytest.raises(
            ValueError,
            match=r"num_bits must be a positive integer or a tuple of positive integers.",
        ):
            QuantizerAttributeConfig(enable=True, num_bits=(0, 3))

        with pytest.raises(
            ValueError,
            match=r"num_bits must be a positive integer or a tuple of positive integers.",
        ):
            QuantizerAttributeConfig(enable=True, num_bits=(-1, 2))


def _run_rotated_backend(monkeypatch, rotate):
    calls = []

    def rotate_fn(inputs, rotate_fp32=False, block_size=None):
        calls.append((rotate_fp32, block_size))
        return inputs + 10

    def backend(inputs, _tq):
        return inputs * 2

    monkeypatch.setattr(tensor_quantizer_module, "normalized_hadamard_transform", rotate_fn)
    register_quant_backend("test_rotate_mode_backend", backend)
    try:
        quantizer = TensorQuantizer(
            QuantizerAttributeConfig(rotate=rotate, backend="test_rotate_mode_backend")
        )
        inputs = torch.tensor([[1.0, 2.0]])
        return quantizer(inputs), inputs, calls, quantizer
    finally:
        unregister_quant_backend("test_rotate_mode_backend")


@pytest.mark.parametrize(
    ("rotate", "rotate_back_enabled", "expected_calls", "expected_fn"),
    [
        ({"enable": True}, False, [(False, None)], lambda inputs: (inputs + 10) * 2),
        (
            {"enable": True, "mode": "rotate_back", "rotate_fp32": True, "block_size": 8},
            True,
            [(True, 8), (True, 8)],
            lambda inputs: ((inputs + 10) * 2) + 10,
        ),
    ],
)
def test_tensor_quantizer_rotate_modes(
    monkeypatch, rotate, rotate_back_enabled, expected_calls, expected_fn
):
    outputs, inputs, calls, quantizer = _run_rotated_backend(
        monkeypatch,
        rotate=rotate,
    )

    assert quantizer.rotate_back_is_enabled is rotate_back_enabled
    assert torch.equal(outputs, expected_fn(inputs))
    assert calls == expected_calls


def test_tensor_quantizer_rotate_back_rejects_real_quant(monkeypatch):
    def fail_if_rotated(inputs, rotate_fp32=False, block_size=None):
        raise AssertionError("rotate_back with fake_quant=False should fail before rotation")

    monkeypatch.setattr(
        tensor_quantizer_module,
        "normalized_hadamard_transform",
        fail_if_rotated,
    )
    quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=8,
            fake_quant=False,
            rotate={"enable": True, "mode": "rotate_back"},
        )
    )

    with pytest.raises(ValueError, match="rotate_back mode is only supported with fake_quant=True"):
        quantizer(torch.tensor([[1.0, 2.0]]))


@pytest.mark.parametrize(
    ("rotate", "rotate_back_enabled", "expected_call_count", "expected_fn"),
    [
        ({"enable": True}, False, 1, lambda inputs: inputs + 10),
        ({"enable": True, "mode": "rotate_back"}, True, 2, lambda inputs: inputs + 20),
    ],
)
def test_tensor_quantizer_disabled_rotate_modes_roundtrip(
    monkeypatch, rotate, rotate_back_enabled, expected_call_count, expected_fn
):
    calls = []

    def rotate_fn(inputs, rotate_fp32=False, block_size=None):
        calls.append((rotate_fp32, block_size))
        return inputs + 10

    monkeypatch.setattr(tensor_quantizer_module, "normalized_hadamard_transform", rotate_fn)
    quantizer = TensorQuantizer(QuantizerAttributeConfig(rotate=rotate, enable=False))
    inputs = torch.tensor([[1.0, 2.0]])

    outputs = quantizer(inputs)

    assert quantizer.rotate_back_is_enabled is rotate_back_enabled
    assert torch.equal(outputs, expected_fn(inputs))
    assert len(calls) == expected_call_count


def test_disable_only_update_clears_regular_quantizer_rotate_state():
    quantizer = TensorQuantizer(
        QuantizerAttributeConfig(rotate={"enable": True, "mode": "rotate_back", "block_size": 8})
    )
    assert quantizer.rotate_is_enabled
    assert quantizer.rotate_back_is_enabled

    quantizer.set_from_attribute_config({"enable": False})

    assert not quantizer.is_enabled
    assert not quantizer.rotate_is_enabled
    assert isinstance(quantizer._rotate, RotateConfig)
    assert quantizer._rotate.mode == "rotate_back"
    assert quantizer._rotate.block_size == 8


def test_disable_rotate_preserves_type():
    # RotateConfig: enable off, other fields retained.
    quantizer = TensorQuantizer(
        QuantizerAttributeConfig(rotate={"enable": True, "mode": "rotate_back", "block_size": 8})
    )
    assert isinstance(quantizer._rotate, RotateConfig)
    quantizer.disable_rotate()
    assert isinstance(quantizer._rotate, RotateConfig)
    assert quantizer._rotate.enable is False
    assert quantizer._rotate.mode == "rotate_back"
    assert quantizer._rotate.block_size == 8
    assert not quantizer.rotate_is_enabled
    quantizer.disable_rotate()  # idempotent
    assert quantizer._rotate.enable is False

    # Raw dict (old checkpoints).
    quantizer._rotate = {"enable": True, "mode": "rotate", "block_size": 4}
    quantizer.disable_rotate()
    assert quantizer._rotate == {"enable": False, "mode": "rotate", "block_size": 4}

    # Bool.
    quantizer._rotate = True
    quantizer.disable_rotate()
    assert quantizer._rotate is False


def test_sequential_quantizer_disable_rotate_delegates():
    q0 = TensorQuantizer(QuantizerAttributeConfig(rotate={"enable": True}))
    q1 = TensorQuantizer(QuantizerAttributeConfig(rotate={"enable": True, "mode": "rotate_back"}))
    seq = SequentialQuantizer(q0, q1)

    seq.disable_rotate()

    assert not q0.rotate_is_enabled
    assert not q1.rotate_is_enabled


def _make_qlinear_with_backend(monkeypatch, calls, backend_name, rotate=False):
    def rotate_fn(inputs, rotate_fp32=False, block_size=None):
        calls.append((rotate_fp32, block_size))
        return inputs + 10

    def backend(inputs, _tq):
        return inputs * 2

    monkeypatch.setattr(tensor_quantizer_module, "normalized_hadamard_transform", rotate_fn)
    register_quant_backend(backend_name, backend)
    qlinear = QuantModuleRegistry.convert(torch.nn.Linear(4, 3))
    qlinear.input_quantizer.disable()
    qlinear.output_quantizer.disable()
    qlinear.weight_quantizer.set_from_attribute_config(
        QuantizerAttributeConfig(rotate=rotate, backend=backend_name)
    )
    return qlinear


@pytest.mark.parametrize(
    ("rotate", "expected_weight_fn"),
    [
        ({"enable": True}, lambda weight: (weight + 10) * 2),
        ({"enable": True, "mode": "rotate_back"}, lambda weight: ((weight + 10) * 2) + 10),
    ],
)
def test_fold_weight_disables_quantizer_without_extra_transform(
    monkeypatch, rotate, expected_weight_fn
):
    calls = []
    backend_name = "test_fold_backend"
    qlinear = _make_qlinear_with_backend(monkeypatch, calls, backend_name, rotate=rotate)
    try:
        qlinear.weight_quantizer.amax = torch.tensor(1.0)
        weight0 = qlinear.weight.detach().clone()
        x = torch.randn(2, 4)
        out_before = qlinear(x)

        qlinear.fold_weight()

        assert torch.allclose(qlinear.weight, expected_weight_fn(weight0))
        assert not qlinear.weight_quantizer.is_enabled
        assert not qlinear.weight_quantizer.rotate_is_enabled
        assert not hasattr(qlinear.weight_quantizer, "_amax")

        calls_after_fold = len(calls)
        out_after = qlinear(x)
        assert torch.allclose(out_after, out_before)
        assert len(calls) == calls_after_fold

        # Second fold is a no-op: quantizer is disabled.
        weight_after = qlinear.weight.detach().clone()
        qlinear.fold_weight()
        assert torch.allclose(qlinear.weight, weight_after)
    finally:
        unregister_quant_backend(backend_name)


def test_fold_weight_keep_attrs_keeps_calibration_attrs_inactive(monkeypatch):
    calls = []
    backend_name = "test_fold_backend_keep"
    qlinear = _make_qlinear_with_backend(monkeypatch, calls, backend_name)
    try:
        qlinear.weight_quantizer.amax = torch.tensor(1.0)
        qlinear.weight_quantizer.pre_quant_scale = torch.tensor([[0.5, 1.0, 1.5, 2.0]])
        inputs = torch.randn(2, 4)
        output_before = qlinear(inputs)

        qlinear.fold_weight(keep_attrs=True)

        assert hasattr(qlinear.weight_quantizer, "_amax")
        assert hasattr(qlinear.weight_quantizer, "_pre_quant_scale")
        assert qlinear.weight_quantizer.pre_quant_scale is None
        assert not qlinear.weight_quantizer.is_enabled
        assert torch.allclose(qlinear(inputs), output_before)
    finally:
        unregister_quant_backend(backend_name)


def test_fold_weight_folds_svdquant_lora():
    model = torch.nn.Sequential(torch.nn.Linear(4, 3))
    inputs = torch.randn(2, 4)
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": None}},
        ],
        "algorithm": "max",
    }
    mtq.quantize(model, config, lambda m: m(inputs))
    create_and_replace_svdquant_linear_on_the_fly(model)
    model[0].weight_quantizer.svdquant_lora_a = torch.randn(2, 4)
    model[0].weight_quantizer.svdquant_lora_b = torch.randn(3, 2)
    output_before = model(inputs)

    mtq.fold_weight(model)

    assert not hasattr(model[0].weight_quantizer, "_svdquant_lora_a")
    assert torch.allclose(model(inputs), output_before, atol=1e-6)


@torch.no_grad()
def test_fold_weight_folds_sequential_weight_quantizer():
    model = SimpleLinear()
    inputs = model.get_input()
    mtq.quantize(model, {**WINT4INT8_CFG, "algorithm": "max"}, lambda m: m(inputs))
    expected = {
        module: module.weight_quantizer(module.weight)
        for module in model.modules()
        if isinstance(getattr(module, "weight_quantizer", None), SequentialQuantizer)
    }
    assert expected

    mtq.fold_weight(model)

    for module, weight in expected.items():
        assert torch.equal(module.weight, weight)
        assert not any(q.is_enabled or hasattr(q, "_amax") for q in module.weight_quantizer)


def test_temporarily_fold_weights_restores_after_exception(monkeypatch):
    calls = []
    backend_name = "test_temporary_fold_backend"
    qlinear = _make_qlinear_with_backend(
        monkeypatch,
        calls,
        backend_name,
        rotate={"enable": True},
    )
    try:
        quantizer = qlinear.weight_quantizer
        quantizer.amax = torch.tensor(1.0)
        quantizer.pre_quant_scale = torch.tensor([[0.5, 1.0, 1.5, 2.0]])
        original_weight = qlinear.weight.detach().clone()
        original_storage = qlinear.weight.data_ptr()
        original_rotate = quantizer._rotate
        original_pre_quant_scale = quantizer.pre_quant_scale.detach().clone()
        original_input_dtype = quantizer._input_dtype
        inputs = torch.randn(2, 4)
        output_before = qlinear(inputs)

        with (
            pytest.raises(RuntimeError, match="test error"),
            mtq.temporarily_fold_weights(qlinear, snapshot_device="cpu"),
        ):
            assert not torch.equal(qlinear.weight, original_weight)
            assert qlinear.weight.data_ptr() == original_storage
            assert not quantizer.is_enabled
            assert not quantizer.rotate_is_enabled
            assert hasattr(quantizer, "_pre_quant_scale")
            assert quantizer.pre_quant_scale is None
            assert torch.allclose(qlinear(inputs), output_before)
            raise RuntimeError("test error")

        assert torch.equal(qlinear.weight, original_weight)
        assert qlinear.weight.data_ptr() == original_storage
        assert quantizer.is_enabled
        assert quantizer._rotate == original_rotate
        assert torch.equal(quantizer.pre_quant_scale, original_pre_quant_scale)
        assert quantizer._input_dtype == original_input_dtype
        assert torch.allclose(qlinear(inputs), output_before)
    finally:
        unregister_quant_backend(backend_name)


def test_temporarily_fold_weights_handles_disabled_transform_and_none_weight():
    disabled = QuantModuleRegistry.convert(torch.nn.Linear(4, 3, bias=False))
    pre_quant_scale = torch.tensor([[0.5, 1.0, 1.5, 2.0]])
    disabled.weight_quantizer.pre_quant_scale = pre_quant_scale
    disabled.weight_quantizer.disable()
    original_weight = disabled.weight.detach().clone()

    tied_output = QuantModuleRegistry.convert(torch.nn.Linear(4, 3, bias=False))
    tied_output.weight = None

    with mtq.temporarily_fold_weights(torch.nn.ModuleList([disabled, tied_output])):
        assert torch.equal(disabled.weight, original_weight * pre_quant_scale)
        assert not disabled.weight_quantizer.is_enabled
        assert disabled.weight_quantizer.pre_quant_scale is None
        assert tied_output.weight_quantizer.is_enabled

    assert torch.equal(disabled.weight, original_weight)
    assert not disabled.weight_quantizer.is_enabled
    assert torch.equal(disabled.weight_quantizer.pre_quant_scale, pre_quant_scale)
    assert tied_output.weight_quantizer.is_enabled


def test_temporarily_fold_weights_restores_when_folding_fails(monkeypatch):
    first_calls = []
    second_calls = []
    first_backend = "test_temporary_fold_first_backend"
    second_backend = "test_temporary_fold_failing_backend"
    first = _make_qlinear_with_backend(monkeypatch, first_calls, first_backend)
    second = _make_qlinear_with_backend(monkeypatch, second_calls, second_backend)

    def failing_backend(inputs, _quantizer):
        raise RuntimeError("fold failed")

    unregister_quant_backend(second_backend)
    register_quant_backend(second_backend, failing_backend)
    model = torch.nn.ModuleList([first, second])
    original_weights = [module.weight.detach().clone() for module in model]
    try:
        with pytest.raises(RuntimeError, match="fold failed"), mtq.temporarily_fold_weights(model):
            pass

        for module, original_weight in zip(model, original_weights):
            assert torch.equal(module.weight, original_weight)
            assert module.weight_quantizer.is_enabled
    finally:
        unregister_quant_backend(first_backend)
        unregister_quant_backend(second_backend)


def test_temporarily_fold_weights_rejects_sequential_quantizer():
    qlinear = QuantModuleRegistry.convert(torch.nn.Linear(4, 3, bias=False))
    qlinear.weight_quantizer = SequentialQuantizer(TensorQuantizer(), TensorQuantizer())

    with (
        pytest.raises(NotImplementedError, match="does not support SequentialQuantizer"),
        mtq.temporarily_fold_weights(qlinear),
    ):
        pass


WINT4INT8_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {
            "quantizer_name": "*weight_quantizer",
            "cfg": [
                {"num_bits": 4, "block_sizes": {-1: 128, "type": "static"}},
                {"num_bits": 8, "axis": 0},
            ],
            "enable": True,
        },
        {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": 8}, "enable": True},
    ],
    "algorithm": "awq_full",
}


def test_set_quantizer_cxt():
    model = SimpleLinear()
    model.eval()
    inputs = model.get_input()
    mtq.quantize(model, WINT4INT8_CFG, lambda model: model(inputs))
    state_dict = model.state_dict()
    output_ref = model(inputs)

    mtq.set_quantizer_by_cfg(model, [{"quantizer_name": "*output_quantizer", "enable": True}])

    with mtq.set_quantizer_by_cfg_context(
        model,
        [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*output_quantizer", "enable": True},
        ],
    ):
        for name, module in model.named_modules():
            if not isinstance(module, TensorQuantizer):
                continue
            if name.endswith("output_quantizer"):
                assert module.is_enabled
            else:
                assert not module.is_enabled
        mtq.calibrate(model, "max", lambda model: model(inputs * 10))

    mtq.set_quantizer_by_cfg(model, [{"quantizer_name": "*output_quantizer", "enable": False}])

    output_test = model(inputs)
    assert torch.allclose(output_ref, output_test)

    state_dict_test = model.state_dict()
    for k, v in state_dict_test.items():
        if "output_quantizer" in k:
            continue
        assert torch.allclose(v, state_dict[k])


def test_set_quantizer_cxt_restores_on_exception():
    """Quantizer properties must be fully restored when the context body raises.

    Guards the try/finally in `set_quantizer_by_cfg_context`: regressing it
    silently corrupts state for every caller (AWQ-lite, GPTQ Hessian, etc.)
    when calibration / forward_loop bodies raise. The snapshot uses the same
    `get_modelopt_state(properties_only=True)` API the context manager itself
    uses for save/restore, so a regression in any tracked property is caught.
    """
    model = SimpleLinear()
    model.eval()
    mtq.quantize(model, mtq.INT8_DEFAULT_CFG, lambda m: m(model.get_input()))

    pre_state = {
        name: module.get_modelopt_state(properties_only=True)
        for name, module in model.named_modules()
        if isinstance(module, TensorQuantizer)
    }
    assert any(not s.get("_disabled", True) for s in pre_state.values()), (
        "expected at least one enabled quantizer after quantize()"
    )

    class _BoomError(RuntimeError):
        pass

    with (
        pytest.raises(_BoomError),
        mtq.set_quantizer_by_cfg_context(model, [{"quantizer_name": "*", "enable": False}]),
    ):
        for module in model.modules():
            if isinstance(module, TensorQuantizer):
                assert not module.is_enabled
        raise _BoomError("simulate calibration failure inside context body")

    post_state = {
        name: module.get_modelopt_state(properties_only=True)
        for name, module in model.named_modules()
        if isinstance(module, TensorQuantizer)
    }
    assert post_state == pre_state


def test_preserve_quantizer_attributes_context_restores_type_and_properties():
    model = QuantModuleRegistry.convert(torch.nn.Linear(4, 3, bias=False))
    model.weight_quantizer = SequentialQuantizer(TensorQuantizer(), TensorQuantizer())
    original_states = [
        quantizer.get_modelopt_state(properties_only=True) for quantizer in model.weight_quantizer
    ]

    with mtq.preserve_quantizer_attributes_context(model):
        mtq.set_quantizer_by_cfg(
            model,
            [{"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 4}}],
        )
        assert isinstance(model.weight_quantizer, TensorQuantizer)

    assert isinstance(model.weight_quantizer, SequentialQuantizer)
    restored_states = [
        quantizer.get_modelopt_state(properties_only=True) for quantizer in model.weight_quantizer
    ]
    assert restored_states == original_states


def test_set_quantizer_by_cfg_exact_names_match_the_full_walk():
    def make_model():
        model = torch.nn.Sequential(
            *(QuantModuleRegistry.convert(torch.nn.Linear(4, 4)) for _ in range(2))
        )
        # A fused-experts quantizer list, whose members the singular name also matches.
        model.add_module("experts", torch.nn.Module())
        model.experts.gate_up_proj_weight_quantizers = torch.nn.ModuleList(
            TensorQuantizer() for _ in range(2)
        )
        return model

    def states(model):
        return [
            (
                name,
                type(module).__name__,
                module.get_modelopt_state(properties_only=True)
                if isinstance(module, TensorQuantizer)
                else None,
            )
            for name, module in model.named_modules()
        ]

    quant_cfg = [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "0.weight_quantizer", "cfg": {"num_bits": 4, "axis": 0}},
        # Replaces the quantizer with a SequentialQuantizer, whose members the next entry names.
        {"quantizer_name": "0.input_quantizer", "cfg": [{"num_bits": 4}, {"num_bits": 8}]},
        {"quantizer_name": "0.input_quantizer.1", "cfg": {"num_bits": (4, 3)}},
        {
            "quantizer_name": "1.weight_quantizer",
            "cfg": {"num_bits": 8},
            "parent_class": "nn.Linear",
        },
        {"quantizer_name": "1.input_quantizer", "enable": True},
        {"quantizer_name": "experts.gate_up_proj_weight_quantizer", "cfg": {"num_bits": 4}},
        {"quantizer_name": "experts.gate_up_proj_weight_quantizers.1", "enable": False},
        # Replaces the SequentialQuantizer with a TensorQuantizer again.
        {"quantizer_name": "0.input_quantizer", "cfg": {"num_bits": 8}},
        {"quantizer_name": "missing.weight_quantizer", "cfg": {"num_bits": 4}},
    ]
    # A one-character class makes a name a wildcard, which walks the whole model.
    walked_cfg = [
        {
            **entry,
            "quantizer_name": f"{entry['quantizer_name'][:-1]}[{entry['quantizer_name'][-1]}]",
        }
        if entry["quantizer_name"] != "*"
        else entry
        for entry in quant_cfg
    ]
    model, walked = make_model(), make_model()
    mtq.set_quantizer_by_cfg(model, quant_cfg)
    mtq.set_quantizer_by_cfg(walked, walked_cfg)
    assert states(model) == states(walked) != states(make_model())

    # A call walks the model once, not once per exact entry.
    walks = []
    walk = model.named_modules
    model.named_modules = lambda *args, **kwargs: walks.append(None) or walk(*args, **kwargs)
    names = [name for name, module in walk() if isinstance(module, TensorQuantizer)]
    mtq.set_quantizer_by_cfg(model, [{"quantizer_name": n, "enable": True} for n in names])
    assert len(walks) == 1


@pytest.mark.parametrize("bits", [8, (4, 3)])
@pytest.mark.parametrize("pass_through", [True, False])
def test_stochastic_rounding_clipping_and_ste(bits, pass_through):
    quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=bits,
            rounding="stochastic",
            pass_through_bwd=pass_through,
            narrow_range=True,
        ),
        amax=torch.tensor(1.0),
    )
    inputs = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], requires_grad=True)
    actual = quantizer(inputs)
    torch.testing.assert_close(actual, inputs.clamp(-1, 1), rtol=0, atol=0)
    actual.sum().backward()
    expected = torch.ones_like(inputs) if pass_through else (inputs.abs() <= 1).float()
    torch.testing.assert_close(inputs.grad, expected)


def test_stochastic_rounding_uses_independent_noise_with_non_unit_scale():
    quantizer = TensorQuantizer(
        QuantizerAttributeConfig(num_bits=8, rounding="stochastic"),
        amax=torch.tensor(3.7),
    )
    inputs = torch.full((4096, 8), 0.37)
    torch.manual_seed(123)
    actual = quantizer(inputs)

    # 0.37 lies 70% of the way between adjacent codes when amax=3.7. Independent
    # elementwise draws must produce both codes in every column, with an unbiased mean.
    assert all(torch.unique(actual[:, column]).numel() == 2 for column in range(actual.shape[1]))
    torch.testing.assert_close(actual.mean(0), inputs[0], rtol=0, atol=8e-4)


@pytest.mark.parametrize(
    "options",
    [
        {"fake_quant": False},
        {"backend": "custom"},
        {"num_bits": (2, 1), "block_sizes": {-1: 32, "type": "dynamic", "scale_bits": (4, 3)}},
    ],
)
def test_stochastic_rounding_rejects_unsupported_backends(options):
    with pytest.raises(ValueError):
        QuantizerAttributeConfig(rounding="stochastic", **options)


@pytest.mark.parametrize(
    "format_cfg",
    [
        {"num_bits": 8},
        {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}},
    ],
)
def test_stochastic_rounding_checkpoint_and_export(tmp_path, format_cfg):
    model = mtq.quantize(
        torch.nn.Linear(16, 16),
        {
            "quant_cfg": [
                {
                    "quantizer_name": "*",
                    "cfg": {**format_cfg, "type": "dynamic", "rounding": "stochastic"},
                }
            ],
            "algorithm": None,
        },
    )
    path = tmp_path / "model.pth"
    mto.save(model, path)
    restored = mto.restore(torch.nn.Linear(16, 16), path)
    assert restored.weight_quantizer.rounding == "stochastic"
    with torch.random.fork_rng(devices=[]):
        inputs = torch.randn(2, 16)
        torch.manual_seed(41)
        expected = model(inputs)
        torch.manual_seed(41)
        torch.testing.assert_close(restored(inputs), expected, rtol=0, atol=0)
    with pytest.raises(NotImplementedError):
        get_quantization_format(restored)
    with pytest.raises(NotImplementedError):
        torch.export.export(restored.weight_quantizer, (torch.randn(16, 16),), strict=False)
    legacy = TensorQuantizer()
    state = legacy.get_modelopt_state()
    state.pop("_rounding")
    legacy.set_from_modelopt_state(state)
    assert legacy.rounding == "nearest"


def _stochastic_int8_weight_model():
    model = QuantModuleRegistry.convert(torch.nn.Linear(32, 16, bias=False))
    model.weight_quantizer.set_from_attribute_config(
        QuantizerAttributeConfig(num_bits=8, axis=0, rounding="stochastic")
    )
    model.weight_quantizer.amax = model.weight.detach().abs().amax(dim=1, keepdim=True)
    return model


def test_fold_weight_forces_nearest_and_restores_policy():
    model = _stochastic_int8_weight_model()
    left, right = copy.deepcopy(model), copy.deepcopy(model)
    torch.manual_seed(1)
    left.fold_weight()
    torch.manual_seed(2)
    right.fold_weight()
    assert torch.equal(left.weight, right.weight)
    assert left.weight_quantizer.rounding == "stochastic"
    assert right.weight_quantizer.rounding == "stochastic"


def test_calibration_forces_nearest_and_restores_policy(monkeypatch):
    model = _stochastic_int8_weight_model()
    observed = []

    def calibration_mode(model, **_kwargs):
        observed.extend(
            module.rounding
            for module in model.modules()
            if isinstance(module, TensorQuantizer) and module.is_enabled
        )

    monkeypatch.setattr(model_quant_module, "apply_mode", calibration_mode)
    mtq.calibrate(model, algorithm={"method": "mse"})
    assert observed and set(observed) == {"nearest"}
    assert model.weight_quantizer.rounding == "stochastic"


def test_mse_calibration_is_seed_independent_with_stochastic_policy():
    left = _stochastic_int8_weight_model()
    right = copy.deepcopy(left)

    torch.manual_seed(1)
    mtq.calibrate(left, algorithm={"method": "mse"})
    torch.manual_seed(2)
    mtq.calibrate(right, algorithm={"method": "mse"})

    assert torch.equal(left.weight_quantizer.amax, right.weight_quantizer.amax)
    assert left.weight_quantizer.rounding == "stochastic"
    assert right.weight_quantizer.rounding == "stochastic"


@pytest.mark.parametrize(
    "attribute_cfg",
    [
        {
            "num_bits": (2, 1),
            "axis": None,
            "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
        },
        {"num_bits": (4, 3), "axis": None, "use_constant_amax": True},
        {"num_bits": 8, "axis": 0, "unsigned": True, "narrow_range": True, "type": "dynamic"},
        {"num_bits": "custom", "backend": "custom_backend", "backend_extra_args": {"offset": 0.25}},
        {"enable": False},
    ],
)
def test_attribute_config_from_modelopt_state_round_trips_yaml(attribute_cfg):
    quantizer = TensorQuantizer(QuantizerAttributeConfig(**attribute_cfg))
    state = quantizer.get_modelopt_state(properties_only=True)
    restored_cfg = TensorQuantizer.attribute_config_from_modelopt_state(
        yaml.safe_load(yaml.safe_dump(state))
    )
    restored = TensorQuantizer(QuantizerAttributeConfig(**restored_cfg))
    assert restored.get_modelopt_state(properties_only=True) == state
