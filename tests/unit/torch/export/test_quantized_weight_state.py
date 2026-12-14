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

import pytest
import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

import modelopt.torch.export.quantized_weight_export as weight_export
import modelopt.torch.quantization as mtq
from modelopt.torch.export.convert_hf_config import convert_hf_quant_config_format
from modelopt.torch.export.quant_format import GGML_FORMATS
from modelopt.torch.export.quant_utils import get_quant_config
from modelopt.torch.export.quantized_weight_export import (
    build_hf_quantization_config,
    capture_kv_cache_export_state,
    capture_quantized_weight_export_state,
    export_quantized_weight_tensors,
    get_kv_cache_export_spec,
    get_quantized_weight_export_spec,
    merge_quantized_weight_export_states,
    restore_quantized_weight_export_state,
    select_quantized_weight_export_state,
    split_quantized_weight_export_state,
)
from modelopt.torch.export.unified_export_hf import _export_quantized_weight
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY
from modelopt.torch.quantization.ggml.common import pin_packed_weight
from modelopt.torch.quantization.model_calib import (
    disable_pre_quant_scale_and_resmooth,
    max_calibrate,
)
from modelopt.torch.quantization.nn import (
    GroupedQuantizer,
    NVFP4StaticQuantizer,
    SequentialQuantizer,
    TensorQuantizer,
)
from modelopt.torch.quantization.qtensor import MXFP4QTensor


def _fp8_linear() -> nn.Linear:
    module = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        module.weight.copy_(torch.arange(16, dtype=torch.float32).reshape(4, 4) / 8 - 1)
    return mtq.quantize(module, copy.deepcopy(mtq.FP8_DEFAULT_CFG), lambda m: m(torch.ones(2, 4)))


@pytest.mark.parametrize("fmt", ["NVFP4", "MXFP4"])
@pytest.mark.parametrize(
    "resolve", [get_quantized_weight_export_spec, capture_quantized_weight_export_state]
)
def test_residue_export_state_and_spec_rejected_without_mutation(fmt, resolve):
    config = copy.deepcopy(getattr(mtq, f"{fmt}_DEFAULT_CFG"))
    config["algorithm"] = {"method": "residue_max"}
    module = mtq.quantize(nn.Linear(64, 8), config, lambda m: m(torch.ones(2, 64)))
    before = copy.deepcopy(module.state_dict())
    parameter = module.weight

    with pytest.raises(NotImplementedError):
        resolve(module)
    assert module.weight is parameter
    assert module.state_dict().keys() == before.keys()
    for key, value in before.items():
        torch.testing.assert_close(module.state_dict()[key], value, rtol=0, atol=0)


def _static_w4a16_linear(
    weight: torch.Tensor,
    per_block_amax: torch.Tensor,
    global_amax: torch.Tensor,
) -> nn.Linear:
    module = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    module.weight.data.copy_(weight)
    cfg = QuantizerAttributeConfig(
        num_bits=(2, 1),
        block_sizes={-1: 16, "type": "static", "scale_bits": (4, 3)},
    )
    quantizer = NVFP4StaticQuantizer(quant_attribute_cfg=cfg)
    quantizer.amax = per_block_amax.clone()
    quantizer.global_amax = global_amax.clone()
    module.weight_quantizer = quantizer
    module.input_quantizer = TensorQuantizer()
    module.input_quantizer.disable()
    return module


class _SquareTransposedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.arange(512, dtype=torch.float32).reshape(2, 16, 16))
        self.down_proj = nn.Parameter(torch.arange(512, dtype=torch.float32).reshape(2, 16, 16))

        fp8_cfg = QuantizerAttributeConfig(num_bits=(4, 3))
        self.gate_up_proj_weight_quantizer = TensorQuantizer(fp8_cfg)
        self.gate_up_proj_weight_quantizer._amax = torch.tensor(2.0)
        self.gate_up_proj_input_quantizer = TensorQuantizer(fp8_cfg)
        self.gate_up_proj_input_quantizer._amax = torch.tensor(1.0)

        nvfp4_cfg = QuantizerAttributeConfig(
            num_bits=(2, 1),
            block_sizes={-1: 16, "type": "static", "scale_bits": (4, 3)},
        )
        self.down_proj_weight_quantizer = NVFP4StaticQuantizer(quant_attribute_cfg=nvfp4_cfg)
        self.down_proj_weight_quantizer.amax = torch.arange(32, dtype=torch.float32) + 1
        self.down_proj_weight_quantizer.global_amax = torch.tensor(32.0)
        self.down_proj_input_quantizer = TensorQuantizer()
        self.down_proj_input_quantizer.disable()

    def iter_weights_for_calibration(self):
        for name in ("gate_up_proj", "down_proj"):
            yield getattr(self, name).transpose(-1, -2), getattr(self, f"{name}_weight_quantizer")


class _GroupedWeights(nn.Module):
    """Minimal TEGroupedLinear-style numbered-weight layout."""

    def __init__(self):
        super().__init__()
        self.weight0 = nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(4, 4))
        self.weight1 = nn.Parameter(torch.arange(16, 32, dtype=torch.float32).reshape(4, 4))
        cfg = QuantizerAttributeConfig(num_bits=(4, 3))
        self.quantizers = nn.ModuleList([TensorQuantizer(cfg), TensorQuantizer(cfg)])
        for index, quantizer in enumerate(self.quantizers, start=1):
            quantizer._amax = torch.tensor(float(index))
        self.input_quantizer = TensorQuantizer()
        self.input_quantizer.disable()

    def iter_weights_for_calibration(self):
        yield self.weight0, self.quantizers[0]
        yield self.weight1, self.quantizers[1]


def _blockwise_export_state(width: int, *, transposed: bool = False):
    return weight_export._QuantizedWeightExportState(
        quantization_format="fp8_pb_wo",
        block_size=128,
        weight_shape=(width, 128) if transposed else (128, width),
        tensors=(
            weight_export._ExportStateTensor(
                "weight_scale",
                torch.ones(1, (width + 127) // 128),
                axes=(0, 1),
                block_sizes=(128, 128),
            ),
        ),
        packing_permutation=(1, 0) if transposed else (0, 1),
        input_quantizer_enabled=False,
    )


def test_capture_does_not_modify_zero_amax():
    module = _fp8_linear()
    module.weight_quantizer._amax.zero_()
    module.input_quantizer._amax.zero_()
    weight_amax = module.weight_quantizer._amax.clone()
    input_amax = module.input_quantizer._amax.clone()

    capture_quantized_weight_export_state(module)

    torch.testing.assert_close(module.weight_quantizer._amax, weight_amax)
    torch.testing.assert_close(module.input_quantizer._amax, input_amax)


def test_functional_fp8_export_is_repeatable():
    module = _fp8_linear()
    original_weight = module.weight
    original_buffers = {name: value.clone() for name, value in module.named_buffers()}
    state = capture_quantized_weight_export_state(module)

    base = export_quantized_weight_tensors(module.weight, state, torch.float32)
    repeated = export_quantized_weight_tensors(module.weight, state, torch.float32)
    assert module.weight is original_weight
    assert set(dict(module.named_buffers())) == set(original_buffers)
    for name, value in module.named_buffers():
        torch.testing.assert_close(value, original_buffers[name])
    for name in base:
        torch.testing.assert_close(base[name], repeated[name])


def test_functional_weight_only_mxfp4_export_packs_mxfp4_blocks():
    torch.manual_seed(0)
    module = _capture_linear("w4a16_mxfp4").to(torch.bfloat16)
    state = capture_quantized_weight_export_state(module)

    exported = export_quantized_weight_tensors(module.weight, state, torch.bfloat16)

    packed, scales = MXFP4QTensor.quantize(module.weight.detach(), block_size=32)
    assert set(exported) == {"weight", "weight_scale"}
    torch.testing.assert_close(exported["weight"], packed._quantized_data, rtol=0, atol=0)
    torch.testing.assert_close(exported["weight_scale"], scales.reshape(128, 8), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("quant_cfg", "dtype"),
    [
        (mtq.FP8_DEFAULT_CFG, torch.bfloat16),
        (mtq.INT8_WEIGHT_ONLY_CFG, torch.bfloat16),
        (mtq.INT8_WEIGHT_ONLY_CFG, torch.float16),
    ],
    ids=["fp8", "int8_wo", "int8_wo-fp16"],
)
def test_functional_export_matches_the_fake_quantized_weight(quant_cfg, dtype):
    torch.manual_seed(0)
    module = nn.Linear(64, 64, bias=False).to(dtype)
    is_int8 = quant_cfg is mtq.INT8_WEIGHT_ONLY_CFG
    if is_int8:
        with torch.no_grad():
            # Ranges of zero up to 2**-24, which the live quantizer zeroes, and 2**-23, an FP16
            # subnormal it keeps.
            module.weight[1:5] = torch.tensor([0, 2**-25, 2**-24, 2**-23]).unsqueeze(1)
    mtq.quantize(module, copy.deepcopy(quant_cfg), lambda m: m(torch.randn(2, 64, dtype=dtype)))
    if is_int8:
        with torch.no_grad():
            # Updated past the calibrated range, as training or refit can: rows 0 and 4 clip,
            # and row 1, calibrated to zero, stays zero.
            module.weight[0, 0] = -2 * module.weight[0].abs().max()
            module.weight[1, 0] = module.weight[4, 0] = 2
    state = capture_quantized_weight_export_state(module)

    exported = export_quantized_weight_tensors(module.weight, state, dtype)

    dequantized = (exported["weight"].float() * exported["weight_scale"].reshape(-1, 1)).to(dtype)
    expected = module.weight_quantizer(module.weight)
    if is_int8:
        assert not expected[1:4].any() and expected[4].any()
        # Fake quant rounds w * (127 / amax) and the packer, as in HF PTQ, w / (amax / 127); they
        # can round an exact .5 tie apart.
        scaled = module.weight.float() * (127 / module.weight_quantizer.amax.float())
        ties = scaled.abs().frac() == 0.5
        dequantized, expected = dequantized[~ties], expected[~ties]
    torch.testing.assert_close(dequantized, expected, rtol=0, atol=0)


_CAPTURE_FORMAT_CONFIGS = {
    "fp8_pc_pt": {"num_bits": (4, 3), "axis": 0},
    "fp8_pb_wo": {"num_bits": (4, 3), "block_sizes": {-2: 128, -1: 128}},
    "nvfp4": {
        "num_bits": (2, 1),
        "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
    },
    "mxfp8": {
        "num_bits": (4, 3),
        "block_sizes": {-1: 32, "type": "dynamic", "scale_bits": (8, 0)},
    },
    "mxfp4": {
        "num_bits": (2, 1),
        "block_sizes": {-1: 32, "type": "dynamic", "scale_bits": (8, 0)},
    },
    "w4a16_mxfp4": {
        "num_bits": (2, 1),
        "block_sizes": {-1: 32, "type": "dynamic", "scale_bits": (8, 0)},
    },
}


def _capture_linear(quantization_format):
    module = nn.Linear(256, 128, bias=False)
    cfg = _CAPTURE_FORMAT_CONFIGS[quantization_format]
    module.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(**cfg))
    module.input_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            **({"num_bits": (4, 3), "type": "dynamic"} if "axis" in cfg else cfg)
        )
    )
    if quantization_format in {"fp8_pb_wo", "w4a16_mxfp4"}:
        module.input_quantizer.disable()
    return module


@pytest.mark.parametrize(
    ("quantization_format", "constant_amax"),
    [(name, False) for name in _CAPTURE_FORMAT_CONFIGS] + [("mxfp4", True), ("mxfp8", True)],
)
def test_capture_preserves_format_state_and_detaches_tensors(quantization_format, constant_amax):
    module = _capture_linear(quantization_format)
    if constant_amax:
        for quantizer in (module.weight_quantizer, module.input_quantizer):
            quantizer.set_from_attribute_config({"use_constant_amax": True})
            assert quantizer.export_amax() is None
    cfg = _CAPTURE_FORMAT_CONFIGS[quantization_format]
    expected = {}
    if quantization_format == "fp8_pc_pt":
        scale = torch.arange(1, 129, dtype=torch.float32)
        module.weight_quantizer._amax = (448 * scale).reshape(128, 1)
        expected["weight_scale"] = (scale, (0,), (1,))
    elif quantization_format == "fp8_pb_wo":
        scale = torch.tensor([[1.0, 2.0]])
        module.weight_quantizer._amax = 448 * scale
        expected["weight_scale"] = (scale, (0, 1), (128, 128))
    elif quantization_format == "nvfp4":
        module.weight_quantizer._amax = torch.tensor(2 * 6 * 448.0)
        module.input_quantizer._amax = torch.tensor(3 * 6 * 448.0)
        expected["weight_scale_2"] = (torch.tensor(2.0), (), ())
        expected["input_scale"] = (torch.tensor(3.0), (), ())
    elif quantization_format == "mxfp8":
        scale = torch.full((128, 8), 127, dtype=torch.uint8)
        module.weight_quantizer._scale = scale.clone()
        expected["weight_scale"] = (scale, (0, 1), (1, 32))
    for quantizer in (module.weight_quantizer, module.input_quantizer):
        if hasattr(quantizer, "_amax"):
            quantizer._amax.requires_grad_()

    state = capture_quantized_weight_export_state(module)

    assert state.quantization_format == quantization_format
    assert state.weight_shape == (128, 256)
    assert state.packing_permutation == (0, 1)
    assert state.block_size == (cfg.get("block_sizes") or {}).get(-1, 0)
    assert state.input_quantizer_enabled is module.input_quantizer.is_enabled
    with torch.no_grad():
        for quantizer in (module.weight_quantizer, module.input_quantizer):
            for name in ("_amax", "_scale"):
                if (value := getattr(quantizer, name, None)) is not None:
                    value.zero_()
    assert {record.name for record in state.tensors} == set(expected)
    for record in state.tensors:
        value, axes, block_sizes = expected[record.name]
        torch.testing.assert_close(record.value, value)
        assert record.axes == axes
        assert record.block_sizes == block_sizes
        assert record.value.device.type == "cpu"
        assert not record.value.requires_grad


@pytest.mark.parametrize("quantization_format", _CAPTURE_FORMAT_CONFIGS)
def test_capture_requires_calibration_only_for_static_scales(quantization_format):
    module = _capture_linear(quantization_format)

    if quantization_format in {"mxfp8", "mxfp4", "w4a16_mxfp4"}:
        state = capture_quantized_weight_export_state(module)
        assert state.quantization_format == quantization_format
        assert not state.tensors
    else:
        error = "amax" if quantization_format == "nvfp4" else "Missing calibrated"
        with pytest.raises((RuntimeError, AssertionError), match=error):
            capture_quantized_weight_export_state(module)


@pytest.mark.parametrize(
    ("weight_format", "input_bits", "quant_algo"),
    [
        ("fp8", (4, 3), "FP8"),
        ("nvfp4", (2, 1), "NVFP4"),
        ("nvfp4", (4, 3), "W4A8_NVFP4_FP8"),
        ("mxfp4", (4, 3), "W4A8_MXFP4_FP8"),
    ],
)
@pytest.mark.parametrize("input_mode", ["uncalibrated", "dynamic"])
def test_static_input_export_requires_calibrated_scale(
    weight_format, input_bits, quant_algo, input_mode
):
    module = nn.Linear(32, 32, bias=False)
    weight_cfg = (
        {"num_bits": (4, 3)} if weight_format == "fp8" else _CAPTURE_FORMAT_CONFIGS[weight_format]
    )
    module.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(**weight_cfg))
    module.weight_quantizer.amax = 2688.0
    input_cfg = (
        _CAPTURE_FORMAT_CONFIGS["nvfp4"] if input_bits == (2, 1) else {"num_bits": input_bits}
    )
    module.input_quantizer = TensorQuantizer(QuantizerAttributeConfig(**input_cfg))

    if input_mode == "dynamic":
        module.input_quantizer.set_from_attribute_config({"type": "dynamic"})
        for resolve in (get_quantized_weight_export_spec, capture_quantized_weight_export_state):
            with pytest.raises(NotImplementedError, match="static input"):
                resolve(module)
    else:
        spec = get_quantized_weight_export_spec(module)
        assert build_hf_quantization_config({"proj.weight": spec})["quant_algo"] == quant_algo
        with pytest.raises(RuntimeError, match=r"Missing calibrated.*input scale"):
            capture_quantized_weight_export_state(module)

    module.input_quantizer.set_from_attribute_config({"type": "static"})
    module.input_quantizer.amax = 2688.0
    state = capture_quantized_weight_export_state(module)
    input_scale = next(record.value for record in state.tensors if record.name == "input_scale")
    torch.testing.assert_close(
        input_scale.squeeze(), torch.tensor(1.0 if input_bits == (2, 1) else 6.0)
    )
    assert build_hf_quantization_config({"proj.weight": state}) == build_hf_quantization_config(
        {"proj.weight": get_quantized_weight_export_spec(module)}
    )


def test_capture_resolves_numbered_grouped_weights_by_storage():
    module = _GroupedWeights()

    state0 = capture_quantized_weight_export_state(module, "weight0")
    state1 = capture_quantized_weight_export_state(module, "weight1")

    assert state0 is not None and state1 is not None
    assert state0.quantization_format == state1.quantization_format == "fp8"
    assert not state0.input_quantizer_enabled and not state1.input_quantizer_enabled
    assert state0.tensors[0].value.item() != state1.tensors[0].value.item()


@pytest.mark.parametrize("has_iterator", [True, False])
def test_capture_rejects_unresolved_numbered_weight(has_iterator):
    module = _GroupedWeights()
    module.weight_quantizer = GroupedQuantizer(*module.quantizers)
    module.iter_weights_for_calibration = (
        (lambda: iter(((module.weight0, module.quantizers[0]),))) if has_iterator else None
    )

    with pytest.raises(NotImplementedError, match="weight1"):
        capture_quantized_weight_export_state(module, "weight1")


def test_capture_rejects_full_fused_weight_with_per_expert_quantizers():
    module = _GroupedWeights()
    module.weight = nn.Parameter(torch.stack((module.weight0, module.weight1)))
    module.weight_quantizer = GroupedQuantizer(*module.quantizers)
    module.iter_weights_for_calibration = lambda: (
        (module.weight[index], quantizer) for index, quantizer in enumerate(module.quantizers)
    )

    with pytest.raises(NotImplementedError, match="matching full weight view"):
        capture_quantized_weight_export_state(module)


@pytest.mark.parametrize("parameter_name", ["bias", "layer_norm_weight"])
def test_unquantized_sibling_has_no_export_state_or_spec(parameter_name):
    module = _fp8_linear()
    module.register_parameter(parameter_name, nn.Parameter(torch.ones(4)))

    assert capture_quantized_weight_export_state(module, parameter_name) is None
    assert get_quantized_weight_export_spec(module, parameter_name) is None


def test_unquantized_weight_has_no_export_state_or_spec():
    module = nn.Linear(4, 4, bias=False)

    assert capture_quantized_weight_export_state(module) is None
    assert get_quantized_weight_export_spec(module) is None


@pytest.mark.parametrize(
    ("features", "quantizer_cfg", "error"),
    [
        pytest.param(4, {"num_bits": 8}, "per-output-channel", id="int8-per-tensor"),
        pytest.param(
            4, {"num_bits": 8, "axis": 0, "bias": {1: None}}, "non-affine", id="int8-affine"
        ),
        pytest.param(
            4, {"num_bits": 8, "axis": 0, "narrow_range": True}, "full-range", id="int8-narrow"
        ),
        pytest.param(4, {"num_bits": 4, "block_sizes": {-1: 4}}, "int4_awq", id="int4"),
        pytest.param(
            128,
            {"num_bits": (4, 3), "block_sizes": {-2: 64, -1: 128}},
            "only with 128x128 blocks",
            id="fp8-rectangular-blocks",
        ),
        pytest.param(
            8,
            {"num_bits": (4, 3), "axis": None, "backend": "custom"},
            "custom quantization backends",
            id="custom-backend",
        ),
    ],
)
def test_export_spec_rejects_unsupported_quantization(features, quantizer_cfg, error):
    module = nn.Linear(features, features, bias=False)
    module.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(**quantizer_cfg))
    module.input_quantizer = TensorQuantizer()
    module.input_quantizer.disable()
    max_calibrate(module, lambda m: m.weight_quantizer(m.weight))

    for export in (get_quantized_weight_export_spec, capture_quantized_weight_export_state):
        with pytest.raises(NotImplementedError, match=error):
            export(module)


@pytest.mark.parametrize(
    ("quantization_format", "quantizer_name", "mode"),
    [
        ("w4a16_mxfp4", "weight_quantizer", "rotate"),
        ("w4a16_mxfp4", "weight_quantizer", "rotate_back"),
        ("w4a16_mxfp4", "input_quantizer", "rotate"),
        ("mxfp4", "weight_quantizer", "rotate"),
        ("mxfp4", "weight_quantizer", "rotate_back"),
        ("mxfp4", "input_quantizer", "rotate"),
        ("mxfp4", "input_quantizer", "rotate_back"),
    ],
)
def test_export_rejects_rotated_quantizers(quantization_format, quantizer_name, mode):
    module = _capture_linear(quantization_format)
    getattr(module, quantizer_name).set_from_attribute_config(
        {"rotate": {"enable": True, "mode": mode}}
    )

    with pytest.raises(NotImplementedError, match="rotated quantizers"):
        get_quantized_weight_export_spec(module)
    with pytest.raises(NotImplementedError, match="rotated quantizers"):
        capture_quantized_weight_export_state(module)


def test_export_rejects_rotation_on_disabled_weight_quantizer():
    module = _capture_linear("w4a16_mxfp4")
    module.weight_quantizer.set_from_attribute_config({"rotate": {"enable": True}})
    module.weight_quantizer.disable()

    with pytest.raises(NotImplementedError, match="rotated quantizers"):
        get_quantized_weight_export_spec(module)


def test_export_allows_disabled_input_quantizer_that_rotates_back():
    module = _capture_linear("w4a16_mxfp4")
    module.input_quantizer.set_from_attribute_config(
        {"rotate": {"enable": True, "mode": "rotate_back"}}
    )

    assert get_quantized_weight_export_spec(module).quantization_format == "w4a16_mxfp4"


@pytest.mark.parametrize("quantization_format", ["fp8_pc_pt", "fp8_pb_wo"])
def test_export_rejects_pre_quant_scale(quantization_format):
    """FP8 formats don't otherwise check pre_quant_scale, with or without input quantization."""
    module = _capture_linear(quantization_format)
    module.input_quantizer.pre_quant_scale = torch.full((256,), 2.0)

    with pytest.raises(NotImplementedError, match="pre_quant_scale"):
        get_quantized_weight_export_spec(module)


def test_resmoothed_fp8_exports_as_if_never_smoothed():
    """Resmoothing keeps a disabled pre_quant_scale, which an FP8 export may ignore."""
    cfg = copy.deepcopy(mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG)
    reference = mtq.quantize(nn.Linear(256, 128, bias=False), cfg)
    module = mtq.quantize(nn.Linear(256, 128, bias=False), cfg)
    with torch.no_grad():
        module.weight.copy_(reference.weight / 2)  # what AWQ folds in for a scale of 2
    module.input_quantizer.pre_quant_scale = torch.full((256,), 2.0)
    disable_pre_quant_scale_and_resmooth(module)
    max_calibrate(reference, lambda m: m.weight_quantizer(m.weight))

    assert get_quantized_weight_export_spec(module) == get_quantized_weight_export_spec(reference)
    exported = export_quantized_weight_tensors(
        module.weight, capture_quantized_weight_export_state(module), torch.bfloat16
    )
    expected = export_quantized_weight_tensors(
        reference.weight, capture_quantized_weight_export_state(reference), torch.bfloat16
    )
    assert exported.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(exported[name], tensor), name


def test_export_rejects_sequential_input_quantizers():
    module = _capture_linear("w4a16_mxfp4")
    enabled = TensorQuantizer(QuantizerAttributeConfig(num_bits=(4, 3)))
    module.input_quantizer = SequentialQuantizer(module.input_quantizer, enabled)

    with pytest.raises(NotImplementedError, match="sequential input quantizers"):
        get_quantized_weight_export_spec(module)


@pytest.mark.parametrize("input_enabled", [True, False])
def test_export_state_split_restore_preserves_output(input_enabled):
    module = _fp8_linear()
    if not input_enabled:
        module.input_quantizer.disable()
    state = capture_quantized_weight_export_state(module)
    assert state is not None
    selected = select_quantized_weight_export_state(
        merge_quantized_weight_export_states((state, state), 0), 0, range(4)
    )
    metadata, tensors = split_quantized_weight_export_state(selected)

    restored = restore_quantized_weight_export_state(metadata, tensors)

    assert restored.input_quantizer_enabled is input_enabled
    expected = export_quantized_weight_tensors(module.weight, state, torch.float32)
    actual = export_quantized_weight_tensors(module.weight, restored, torch.float32)
    assert actual.keys() == expected.keys()
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("quantization_format", "quant_algo", "block_size", "input_enabled"),
    [("fp8", "FP8", 0, True), ("fp8", "FP8", 0, False), ("w4a16_nvfp4", "W4A16_NVFP4", 16, False)],
)
def test_export_spec_builds_config_without_tensor_state(
    quantization_format, quant_algo, block_size, input_enabled, monkeypatch
):
    if quantization_format == "fp8":
        module = _fp8_linear()
    else:
        weight = torch.arange(32, dtype=torch.float32).reshape(2, 16) / 32
        module = _static_w4a16_linear(
            weight, weight.abs().amax(dim=1, keepdim=True), torch.tensor(1.0)
        )
    monkeypatch.setattr(
        weight_export,
        "_state_tensor",
        lambda *args, **kwargs: pytest.fail("export spec materialized tensor state"),
    )

    spec = get_quantized_weight_export_spec(module)

    assert spec is not None
    assert spec.quantization_format == quantization_format
    assert spec.block_size == block_size
    if not input_enabled and module.input_quantizer.is_enabled:
        module.input_quantizer.disable()
        updated_spec = get_quantized_weight_export_spec(module)
        assert updated_spec != spec
        assert updated_spec.quantization_format == spec.quantization_format
        assert updated_spec.block_size == spec.block_size
        spec = updated_spec
    assert spec.input_quantizer_enabled is input_enabled

    if quantization_format == "fp8" and not input_enabled:
        with pytest.raises(NotImplementedError, match="requires an enabled input quantizer"):
            build_hf_quantization_config({"model.layers.0.proj.weight": spec})
        return

    config = build_hf_quantization_config({"model.layers.0.proj.weight": spec})

    assert config["quant_algo"] == quant_algo
    group = config["config_groups"]["group_0"]
    assert ("input_activations" in group) is input_enabled


@pytest.mark.parametrize("use_spec", [True, False])
@pytest.mark.parametrize("order", [(False,), (True, False), (False, True)])
def test_hf_config_rejects_disabled_fp8_input_quantization(use_spec, order):
    capture = (
        get_quantized_weight_export_spec if use_spec else capture_quantized_weight_export_state
    )
    module = _fp8_linear()
    enabled = capture(module)
    module.input_quantizer.disable()
    disabled = capture(module)
    named_states = {
        f"model.layers.0.mlp.experts.{index}.proj.weight": enabled if is_enabled else disabled
        for index, is_enabled in enumerate(order)
    }

    with pytest.raises(NotImplementedError, match="requires an enabled input quantizer"):
        build_hf_quantization_config(named_states)


def test_state_merge_rejects_different_dynamic_activation_settings():
    module = _capture_linear("mxfp8")
    enabled = capture_quantized_weight_export_state(module)
    module.input_quantizer.disable()
    disabled = capture_quantized_weight_export_state(module)
    assert not enabled.tensors and not disabled.tensors

    with pytest.raises(ValueError, match="shards are incompatible"):
        merge_quantized_weight_export_states((enabled, disabled), 0)


_FUNCTIONAL_FORMAT_CASES = (
    ("fp8", "FP8", 0, 8, True),
    ("fp8_pc_pt", "FP8_PER_CHANNEL_PER_TOKEN", 0, 8, True),
    ("fp8_pb_wo", "FP8_PB_WO", 128, 8, False),
    ("mxfp8", "MXFP8", 32, 8, True),
    ("mxfp4", "MXFP4", 32, 4, True),
    ("w4a16_mxfp4", "W4A16_MXFP4", 32, 4, False),
    ("nvfp4", "NVFP4", 16, 4, True),
    ("w4a16_nvfp4", "W4A16_NVFP4", 16, 4, False),
    ("w4a8_nvfp4_fp8", "W4A8_NVFP4_FP8", 16, 4, True),
    ("w4a8_mxfp4_fp8", "W4A8_MXFP4_FP8", 32, 4, True),
    ("int8_wo", "W8A16", 0, 8, False),
)


@pytest.mark.parametrize(
    ("quantization_format", "quant_algo", "block_size", "weight_bits", "has_input"),
    _FUNCTIONAL_FORMAT_CASES,
)
def test_functional_format_builds_canonical_hf_config(
    quantization_format, quant_algo, block_size, weight_bits, has_input
):
    spec = weight_export._QuantizedWeightExportSpec(quantization_format, block_size, has_input)

    config = build_hf_quantization_config({"model.layers.0.proj.weight": spec})

    assert config["quant_algo"] == quant_algo
    if quant_algo == "W8A16":
        # HF PTQ export writes no compressed-tensors group for it either.
        assert "config_groups" not in config
        return
    group = config["config_groups"]["group_0"]
    assert group["weights"]["num_bits"] == weight_bits
    assert ("input_activations" in group) is has_input
    if quant_algo == "FP8_PB_WO":
        assert group["weights"]["strategy"] == "block"
        assert group["weights"]["block_structure"] == [128, 128]
    elif block_size:
        assert group["weights"]["group_size"] == block_size
    if quant_algo == "FP8_PER_CHANNEL_PER_TOKEN":
        assert group["input_activations"]["dynamic"] is True
        assert group["input_activations"]["strategy"] == "token"
    elif quant_algo in {"MXFP4", "MXFP8"}:
        assert group["input_activations"]["dynamic"] is True
        assert group["input_activations"]["strategy"] == "group"


def test_all_functional_formats_have_canonical_hf_config_coverage():
    # GGML formats are covered by test_functional_ggml_export_matches_hf_export.
    assert {case[0] for case in _FUNCTIONAL_FORMAT_CASES} | GGML_FORMATS == set(
        weight_export._FUNCTIONAL_WEIGHT_EXPORT_FORMATS
    )


def _ggml_linear(num_bits, weight):
    module = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype)
    module.weight.data.copy_(weight)
    module.weight_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=num_bits,
            block_sizes={-1: GGML_FORMAT_REGISTRY[num_bits].block_size},
            backend="ggml",
        )
    )
    module.input_quantizer = TensorQuantizer()
    module.input_quantizer.disable()
    return module


@pytest.mark.parametrize("pinned", [False, True], ids=["plain", "gptq_pinned"])
@pytest.mark.parametrize("num_bits", sorted(GGML_FORMATS))
def test_functional_ggml_export_matches_hf_export(num_bits, pinned):
    ggml_format = GGML_FORMAT_REGISTRY[num_bits]
    torch.manual_seed(0)
    module = _ggml_linear(num_bits, torch.randn(4, 512, dtype=torch.bfloat16))
    if pinned:
        # As GPTQ leaves it: codes searched for another weight, pinned with their importance.
        packed, _ = ggml_format.quantize(module.weight.detach() * 0.5)
        pin_packed_weight(module.weight_quantizer, num_bits, packed, torch.rand(512) + 0.5)
    spec = get_quantized_weight_export_spec(module)
    hf_config = convert_hf_quant_config_format(get_quant_config(nn.ModuleDict({"proj": module})))

    exported = export_quantized_weight_tensors(
        module.weight, capture_quantized_weight_export_state(module), torch.bfloat16
    )

    _export_quantized_weight(module, torch.bfloat16)
    assert list(exported) == ["weight"]
    assert torch.equal(exported["weight"], module.weight)
    assert spec == weight_export._QuantizedWeightExportSpec(num_bits, ggml_format.block_size, False)
    config = build_hf_quantization_config({"proj.weight": spec})
    assert config["quant_algo"] == "MIXED_PRECISION"
    assert config["quantized_layers"]["proj"] == {
        key: hf_config[key]
        for key in ("quant_algo", "packing", "group_size", "block_payload_bytes", "effective_bits")
    }
    config = build_hf_quantization_config(
        {
            "model.layers.0.mlp.experts.0.down_proj.weight": spec,
            "model.layers.0.mlp.experts.1.down_proj.weight": spec,
            "lm_head.weight": None,
        }
    )
    assert config["quant_algo"] == "MIXED_PRECISION"
    layer_name = "model.layers.0.mlp.experts.down_proj"
    assert config["quantized_layers"] == {
        layer_name: {
            "quant_algo": num_bits.upper(),
            "packing": "ggml",
            "group_size": ggml_format.block_size,
            "block_payload_bytes": ggml_format.block_bytes,
            "effective_bits": ggml_format.effective_bits,
        }
    }
    assert config["config_groups"]["group_0"]["targets"] == [layer_name]
    assert "lm_head" in config["ignore"]


@pytest.mark.parametrize("num_bits", ["iq2_s", "q8_0"])
def test_functional_ggml_state_follows_tensor_parallel_shards(num_bits):
    """Column- and row-parallel shards merge, and fused rows select, to the full weight's payload."""

    def export(weight, state):
        return export_quantized_weight_tensors(weight, state, torch.bfloat16)["weight"]

    torch.manual_seed(0)
    weight = torch.randn(8, 512, dtype=torch.bfloat16)
    state = capture_quantized_weight_export_state(_ggml_linear(num_bits, weight))
    full = export(weight, state)

    for dim in (0, 1):
        shards = [
            capture_quantized_weight_export_state(_ggml_linear(num_bits, shard))
            for shard in weight.chunk(2, dim)
        ]
        assert torch.equal(export(weight, merge_quantized_weight_export_states(shards, dim)), full)
    up = select_quantized_weight_export_state(state, 0, range(4, 8))
    assert torch.equal(export(weight[4:], up), full[4:])
    # Whole blocks may be reordered along the input dimension; values within a block may not.
    block_size = state.block_size
    swapped = torch.cat((torch.arange(block_size, 2 * block_size), torch.arange(block_size)))
    selected = select_quantized_weight_export_state(state, 1, swapped)
    assert torch.equal(export(weight[:, swapped], selected), full[:, [1, 0]])
    with pytest.raises(ValueError, match="each block's values in order"):
        select_quantized_weight_export_state(state, 1, [1, 0, *range(2, 2 * block_size)])


def test_functional_ggml_export_refuses_blocks_straddling_shards():
    # E.g. one of two row-parallel shards of a 768-feature input: its middle block spans both.
    module = _ggml_linear("iq2_s", torch.randn(4, 384, dtype=torch.bfloat16))

    with pytest.raises(NotImplementedError, match=r"256-value blocks.*384 input features"):
        get_quantized_weight_export_spec(module)


def test_static_nvfp4_merge_recomputes_scales_from_merged_amax():
    left_weight = torch.arange(32, dtype=torch.float32).reshape(2, 16) / 32
    right_weight = torch.arange(32, 64, dtype=torch.float32).reshape(2, 16) / 16
    left_amax = left_weight.abs().amax(dim=1, keepdim=True)
    right_amax = right_weight.abs().amax(dim=1, keepdim=True)
    left = _static_w4a16_linear(left_weight, left_amax, torch.tensor(1.0))
    right = _static_w4a16_linear(right_weight, right_amax, torch.tensor(4.0))

    state = merge_quantized_weight_export_states(
        (
            capture_quantized_weight_export_state(left),
            capture_quantized_weight_export_state(right),
        ),
        0,
    )
    weight = torch.cat((left_weight, right_weight), dim=0)
    actual = export_quantized_weight_tensors(weight, state, torch.float32)

    reference = _static_w4a16_linear(
        weight,
        torch.cat((left_amax, right_amax), dim=0),
        torch.tensor(4.0),
    )
    expected = export_quantized_weight_tensors(
        reference.weight,
        capture_quantized_weight_export_state(reference),
        torch.float32,
    )
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_blockwise_state_merge_rejects_misaligned_shard_boundaries():
    with pytest.raises(ValueError, match=r"boundary 192.*block sizes.*128"):
        merge_quantized_weight_export_states(
            (_blockwise_export_state(192), _blockwise_export_state(192)), 1
        )


def test_blockwise_state_merge_accepts_aligned_cumulative_boundaries_after_permutation():
    merged = merge_quantized_weight_export_states(
        tuple(_blockwise_export_state(width, transposed=True) for width in (128, 128, 64)),
        0,
    )

    assert merged.weight_shape == (320, 128)
    assert merged.tensors[0].value.shape == (1, 3)


def test_static_nvfp4_noncontiguous_selection_tracks_block_amax():
    weight = torch.arange(64, dtype=torch.float32).reshape(4, 16) / 32
    per_block_amax = weight.abs().amax(dim=1, keepdim=True)
    module = _static_w4a16_linear(weight, per_block_amax, torch.tensor(2.0))
    indices = torch.tensor([0, 2])

    state = select_quantized_weight_export_state(
        capture_quantized_weight_export_state(module), 0, indices
    )
    actual = export_quantized_weight_tensors(weight.index_select(0, indices), state, torch.float32)

    reference = _static_w4a16_linear(
        weight.index_select(0, indices),
        per_block_amax.index_select(0, indices),
        torch.tensor(2.0),
    )
    expected = export_quantized_weight_tensors(
        reference.weight,
        capture_quantized_weight_export_state(reference),
        torch.float32,
    )
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_static_nvfp4_single_block_preserves_scale_shape():
    weight = torch.arange(16, dtype=torch.float32).reshape(1, 16)
    module = _static_w4a16_linear(weight, weight.abs().amax().reshape(1, 1), torch.tensor(1.0))

    exported = export_quantized_weight_tensors(
        module.weight,
        capture_quantized_weight_export_state(module),
        torch.float32,
    )

    assert exported["weight_scale"].shape == (1, 1)


def test_static_nvfp4_selection_rejects_duplicate_block_members():
    weight = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    module = _static_w4a16_linear(
        weight,
        weight.abs().amax(dim=1, keepdim=True),
        torch.tensor(1.0),
    )

    with pytest.raises(ValueError, match="complete quantization blocks"):
        select_quantized_weight_export_state(
            capture_quantized_weight_export_state(module),
            1,
            (0,) * 16,
        )


def test_state_rejects_invalid_dimensions():
    state = capture_quantized_weight_export_state(_fp8_linear())
    with pytest.raises(IndexError, match="invalid"):
        merge_quantized_weight_export_states((state, state), 2)
    with pytest.raises(IndexError, match="invalid"):
        select_quantized_weight_export_state(state, -3, (0,))


def test_capture_uses_the_requested_weight_format_and_transposed_layout():
    module = _SquareTransposedExperts()
    gate_state = capture_quantized_weight_export_state(module, "gate_up_proj")
    down_state = capture_quantized_weight_export_state(module, "down_proj")

    assert gate_state.quantization_format == "fp8"
    assert down_state.quantization_format == "w4a16_nvfp4"
    assert gate_state.weight_shape == down_state.weight_shape == (2, 16, 16)
    assert gate_state.packing_permutation == down_state.packing_permutation == (0, 2, 1)

    config = build_hf_quantization_config(
        {
            "model.layers.0.mlp.gate_proj.weight": gate_state,
            "model.layers.0.mlp.down_proj.weight": down_state,
        }
    )
    assert config["quantized_layers"]["model.layers.0.mlp.gate_proj"]["quant_algo"] == "FP8"
    assert config["quantized_layers"]["model.layers.0.mlp.down_proj"]["quant_algo"] == "W4A16_NVFP4"

    with pytest.raises(ValueError, match="complete quantization blocks"):
        select_quantized_weight_export_state(down_state, 1, (0,))
    select_quantized_weight_export_state(down_state, 2, (0, 2))


def test_converted_hf_config_preserves_nvfp4_group_size():
    config = convert_hf_quant_config_format(
        {
            "quantization": {
                "quant_algo": "W4A16_NVFP4",
                "group_size": 32,
            }
        }
    )

    assert config["group_size"] == 32
    assert config["config_groups"]["group_0"]["weights"]["group_size"] == 32


def test_mixed_config_groups_moe_experts_by_projection_family():
    fp8 = capture_quantized_weight_export_state(_fp8_linear())
    weight = torch.ones(4, 16)
    w4a16 = capture_quantized_weight_export_state(
        _static_w4a16_linear(weight, torch.ones(4, 1), torch.tensor(1.0))
    )
    config = build_hf_quantization_config(
        {
            "model.layers.0.mlp.experts.0.gate_proj.weight": fp8,
            "model.layers.0.mlp.experts.1.gate_proj.weight": fp8,
            "model.layers.0.mlp.experts.0.down_proj.weight": w4a16,
            "model.layers.0.mlp.experts.1.down_proj.weight": w4a16,
            "lm_head.weight": None,
        }
    )

    assert config["quant_algo"] == "MIXED_PRECISION"
    assert set(config["quantized_layers"]) == {
        "model.layers.0.mlp.experts.gate_proj",
        "model.layers.0.mlp.experts.down_proj",
    }
    assert "lm_head" in config["ignore"]


_FP8_KV = {"num_bits": (4, 3)}
_NVFP4_KV = {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}}


def _kv_attention(k_cfg, v_cfg, k_amax=896.0, v_amax=224.0) -> nn.Module:
    attention = nn.Module()
    for name, cfg, amax in (("k_bmm_quantizer", k_cfg, k_amax), ("v_bmm_quantizer", v_cfg, v_amax)):
        quantizer = TensorQuantizer(QuantizerAttributeConfig(**cfg))
        quantizer.amax = torch.tensor(amax)
        setattr(attention, name, quantizer)
    return attention


@pytest.mark.parametrize(
    ("k_cfg", "v_cfg", "quantization_format", "k_scale", "v_scale"),
    [
        # Scales are amax / 448; FP8 ones are raised to at least 1.0 like the other exporters do.
        (_FP8_KV, _FP8_KV, "FP8", 2.0, 1.0),
        (_NVFP4_KV, _NVFP4_KV, "NVFP4", 2.0, 0.5),
        (_FP8_KV, _NVFP4_KV, "FP8_K_NVFP4_V", 2.0, 0.5),
    ],
)
@pytest.mark.parametrize(
    ("constant_axes", "keep_amax"),
    [((), False), (("k", "v"), False), (("k", "v"), True), (("k",), False), (("v",), True)],
)
def test_kv_cache_capture(
    k_cfg, v_cfg, quantization_format, k_scale, v_scale, constant_axes, keep_amax, recwarn
):
    attention = _kv_attention(k_cfg, v_cfg)
    for axis in constant_axes:
        quantizer = getattr(attention, f"{axis}_bmm_quantizer")
        quantizer.set_from_attribute_config({"use_constant_amax": True})
        if not keep_amax:
            del quantizer._amax
            assert quantizer.export_amax() is None
    k_scale = 1.0 if "k" in constant_axes else k_scale
    v_scale = 1.0 if "v" in constant_axes else v_scale
    original_buffers = {name: value.clone() for name, value in attention.named_buffers()}

    state = capture_kv_cache_export_state(attention)

    calibrated_fp8_k = quantization_format in {"FP8", "FP8_K_NVFP4_V"} and "k" not in constant_axes
    assert sum("Large KV activation" in str(w.message) for w in recwarn) == int(calibrated_fp8_k)
    assert get_kv_cache_export_spec(attention) == state.quantization_format == quantization_format
    torch.testing.assert_close(state.k_scale.squeeze(), torch.tensor(k_scale))
    torch.testing.assert_close(state.v_scale.squeeze(), torch.tensor(v_scale))
    assert not state.k_scale.requires_grad and state.k_scale.device.type == "cpu"
    if quantization_format == "FP8":
        unclamped = capture_kv_cache_export_state(attention, clamp_fp8_scales=False)
        assert unclamped.v_scale.item() == (1.0 if "v" in constant_axes else 0.5)
    assert set(dict(attention.named_buffers())) == set(original_buffers)
    for name, value in attention.named_buffers():
        torch.testing.assert_close(value, original_buffers[name])


def test_kv_cache_capture_ignores_stale_dynamic_constant_amax():
    cfg = {**_FP8_KV, "type": "dynamic", "use_constant_amax": True}
    attention = _kv_attention(cfg, _FP8_KV)

    state = capture_kv_cache_export_state(attention, clamp_fp8_scales=False)

    assert state.k_scale.item() == 1.0
    assert state.v_scale.item() == 0.5
    assert attention.k_bmm_quantizer._amax.item() == 896.0


def test_kv_cache_spec_rejects_what_it_cannot_export():
    attention = _kv_attention(_FP8_KV, _FP8_KV)
    attention.k_bmm_quantizer.disable()
    attention.v_bmm_quantizer.disable()
    assert get_kv_cache_export_spec(attention) is None
    assert capture_kv_cache_export_state(attention) is None
    assert get_kv_cache_export_spec(nn.Linear(2, 2)) is None

    attention.k_bmm_quantizer.enable()
    with pytest.raises(NotImplementedError, match="both or neither"):
        get_kv_cache_export_spec(attention)

    attention = _kv_attention({"num_bits": 8}, {"num_bits": 8})
    with pytest.raises(NotImplementedError, match="'INT8' KV cache"):
        get_kv_cache_export_spec(attention)

    mx = {**_CAPTURE_FORMAT_CONFIGS["mxfp8"], "use_constant_amax": True}
    with pytest.raises(RuntimeError, match="Missing calibrated KV-cache scales"):
        capture_kv_cache_export_state(_kv_attention(mx, mx))

    affine_fp8 = {**_FP8_KV, "bias": {-2: None, -4: None, "type": "static"}}
    attention = _kv_attention(affine_fp8, affine_fp8)
    with pytest.raises(NotImplementedError, match="affine KV caches"):
        get_kv_cache_export_spec(attention)


@pytest.mark.parametrize(
    "weight_spec", [None, weight_export._QuantizedWeightExportSpec("fp8", 0, True)]
)
def test_hf_config_carries_the_kv_cache_format(weight_spec):
    named_specs = {"model.layers.0.proj.weight": weight_spec}

    config = build_hf_quantization_config(named_specs, kv_cache_formats=["FP8", None, "FP8"])

    assert config["kv_cache_scheme"] == {"dynamic": False, "num_bits": 8, "type": "float"}
    assert "kv_cache_scheme" not in build_hf_quantization_config(named_specs)
    config = build_hf_quantization_config(named_specs, kv_cache_formats=["FP8_K_NVFP4_V"])
    assert config["kv_cache_quant_algo"] == "FP8_K_NVFP4_V"
    with pytest.raises(NotImplementedError, match="mixed KV-cache formats"):
        build_hf_quantization_config(named_specs, kv_cache_formats=["FP8", "NVFP4"])


class _ShardedTransposedExperts(nn.Module):
    def __init__(self, mesh, width):
        super().__init__()
        for name, shape, amax in (("w1", (1, 16, width), 2.0), ("w3", (1, width, 16), 8.0)):
            weight = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
            local = weight if mesh.get_local_rank() == 0 else weight[:0].clone()
            sharded = DTensor.from_local(
                local, mesh, (Shard(0),), shape=weight.shape, stride=weight.stride()
            )
            setattr(self, name, nn.Parameter(sharded))
            for kind, maximum in (("weight", amax), ("input", 1.0)):
                quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=(4, 3)))
                quantizer.amax = maximum
                setattr(self, f"{name}_{kind}_quantizer", quantizer)

    def iter_weights_for_calibration(self):
        for name in ("w1", "w3"):
            yield getattr(self, name).mT, getattr(self, f"{name}_weight_quantizer")


def _empty_local_experts_keep_their_own_quantizers(rank, size):
    mesh = init_device_mesh("cpu", (size,), mesh_dim_names=("shard",))
    for width in (16, 32):
        module = _ShardedTransposedExperts(mesh, width)
        if rank > 0:
            assert module.w1.to_local().numel() == module.w3.to_local().numel() == 0
        weights = {name: getattr(module, name).full_tensor() for name in ("w1", "w3")}
        for name, amax in (("w1", 2.0), ("w3", 8.0)):
            state = capture_quantized_weight_export_state(module, name)
            tensors = export_quantized_weight_tensors(weights[name], state, torch.float32)
            torch.testing.assert_close(tensors["weight_scale"], torch.tensor(amax / 448.0))


def test_empty_local_experts_keep_their_own_quantizers(cpu_dist_workers):
    cpu_dist_workers.run(_empty_local_experts_keep_their_own_quantizers)
