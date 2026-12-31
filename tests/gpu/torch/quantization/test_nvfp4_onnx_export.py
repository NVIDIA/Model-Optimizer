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

import copy
import os

import numpy as np
import onnx
import pytest
import torch
from _test_utils.torch.quantization.models import SimpleLinear

import modelopt.torch.quantization as mtq
from modelopt.onnx.export import NVFP4QuantExporter
from modelopt.torch._deploy.utils import OnnxBytes, get_onnx_bytes_and_metadata
from modelopt.torch.quantization.nn.functional import normalized_hadamard_transform
from modelopt.torch.quantization.qtensor import NVFP4QTensor
from modelopt.torch.quantization.utils import export_torch_mode, is_quantized_linear

dtype_to_onnx_type_name = {
    "Float": "FLOAT",
    "BFloat16": "BFLOAT16",
    "Half": "FLOAT16",
}


def _get_initializer_type_by_name(model, initializer_name):
    for initializer in model.graph.initializer:
        if initializer.name == initializer_name:
            return onnx.TensorProto.DataType.Name(initializer.data_type)
    return None


def _check_gemm_quantized(model, dtype):
    nodes = model.graph.node
    for node in nodes:
        if node.op_type == "Gemm":
            for input_name in node.input:
                # Both input nodes are of type DequantizeLinear, optionally passed through Cast
                assert (
                    "DequantizeLinear" in input_name
                    or "TRT_FP4QDQ" in input_name
                    or "bias" in input_name
                )
        if node.op_type in ["DequantizeLinear", "TRT_FP4DynamicQuantize"]:
            scale_type = _get_initializer_type_by_name(model, node.input[1])
            if "fp8_scale" in node.input[1]:
                assert scale_type == dtype_to_onnx_type_name["Float"]
            elif "fp16_scale" in node.input[1]:
                assert scale_type == dtype_to_onnx_type_name[dtype]

            output_type = _get_initializer_type_by_name(model, node.output[0])
            assert not output_type or output_type == dtype_to_onnx_type_name[dtype]


@pytest.mark.parametrize(
    "dtype",
    ["Half", "BFloat16"],
)
def test_simple_linear(tmp_path, dtype: str):
    def forward_loop(model, run_backward=False):
        for batch in calib_data:
            output = model(batch)
            if run_backward:
                output.sum().backward()

    config = mtq.NVFP4_DEFAULT_CFG
    model = SimpleLinear().cuda()
    calib_data = [model.get_input().cuda() for _ in range(8)]
    sample_input = model.get_input().cuda()
    if dtype == "BFloat16":
        model = model.to(torch.bfloat16)
        calib_data = [data.to(torch.bfloat16) for data in calib_data]
        sample_input = sample_input.to(torch.bfloat16)

    model = mtq.quantize(model, config, forward_loop=forward_loop)
    for module in model.modules():
        assert not isinstance(module, torch.nn.Linear) or is_quantized_linear(module)
        if isinstance(module, torch.nn.Linear):
            module.input_quantizer._trt_high_precision_dtype = dtype
            module.input_quantizer._onnx_quantizer_type = "dynamic"
            module.weight_quantizer._onnx_quantizer_type = "static"

    # Export the model to ONNX
    onnx_path = os.path.join(tmp_path, "simple_linear_qdq.onnx")
    torch.onnx.export(
        model,
        sample_input,
        onnx_path,
        input_names=["x"],
        output_names=["output"],
        export_params=True,
        opset_version=17,
        dynamo=False,
    )

    onnx_model = NVFP4QuantExporter.process_model(onnx.load(onnx_path))
    _check_gemm_quantized(onnx_model, dtype)


def _require_fast_hadamard_transform():
    fht = pytest.importorskip("fast_hadamard_transform")
    if torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("fast_hadamard_transform requires CUDA compute capability >= 7.5")
    try:
        fht.hadamard_transform(torch.randn(1, 2, device="cuda"))
    except RuntimeError as exc:
        if "no kernel image is available" in str(exc):
            pytest.skip(f"fast_hadamard_transform kernel image unavailable for this GPU: {exc}")
        raise


@pytest.mark.parametrize("dtype", ["Half", "BFloat16"])
@pytest.mark.parametrize("rotate_fp32", [False, True])
def test_nvfp4_rotate_export_gpu(tmp_path, dtype: str, rotate_fp32: bool):
    _require_fast_hadamard_transform()
    torch_dtype = torch.bfloat16 if dtype == "BFloat16" else torch.float16
    torch.manual_seed(0)

    model = torch.nn.Sequential(
        torch.nn.Linear(48, 32, bias=False),
        torch.nn.Linear(32, 16, bias=True),
    ).to(device="cuda", dtype=torch_dtype)
    calib_data = [torch.randn(2, 48, device="cuda", dtype=torch_dtype) for _ in range(4)]
    sample_input = torch.randn(2, 48, device="cuda", dtype=torch_dtype)

    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    for entry in cfg["quant_cfg"]:
        if entry["quantizer_name"] in {"*input_quantizer", "*weight_quantizer"}:
            entry["cfg"]["rotate"] = {
                "enable": True,
                "rotate_fp32": rotate_fp32,
                "block_size": 16,
            }

    model = mtq.quantize(model, cfg, forward_loop=lambda m: [m(batch) for batch in calib_data])
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.input_quantizer._trt_high_precision_dtype = dtype
            module.input_quantizer._onnx_quantizer_type = "dynamic"
            module.weight_quantizer._onnx_quantizer_type = "static"

    # Verify export-mode butterfly matches CUDA fast_hadamard_transform on GPU.
    eager_rot = normalized_hadamard_transform(sample_input, rotate_fp32=rotate_fp32, block_size=16)
    with export_torch_mode():
        export_rot = normalized_hadamard_transform(
            sample_input, rotate_fp32=rotate_fp32, block_size=16
        )
    torch.testing.assert_close(export_rot, eager_rot, rtol=1e-2, atol=1e-2)

    onnx_path = os.path.join(tmp_path, f"rotated_nvfp4_{dtype}.onnx")
    torch.onnx.export(
        model,
        sample_input,
        onnx_path,
        input_names=["x"],
        output_names=["output"],
        export_params=True,
        opset_version=20,
        dynamo=False,
    )
    onnx_model = NVFP4QuantExporter.process_model(onnx.load(onnx_path))
    onnx.checker.check_model(onnx_model)
    _check_gemm_quantized(onnx_model, dtype)

    # Verify packed FP4 weights match eager quantization of the rotated weights.
    w0_rot = normalized_hadamard_transform(
        model[0].weight.detach(), rotate_fp32=rotate_fp32, block_size=16
    )
    eager_q0, _, _ = NVFP4QTensor.quantize(w0_rot.float(), 16)
    f4_inits = [
        init
        for init in onnx_model.graph.initializer
        if init.name.endswith("_f4") and list(init.dims) == [32, 48]
    ]
    assert len(f4_inits) == 1
    np.testing.assert_array_equal(
        np.frombuffer(f4_inits[0].raw_data, dtype=np.uint8),
        eager_q0._quantized_data.cpu().numpy().reshape(-1),
    )


def test_nvfp4_rotate_dynamo_export_gpu(tmp_path):
    _require_fast_hadamard_transform()
    pytest.importorskip("onnxscript")
    torch.manual_seed(0)

    model = torch.nn.Linear(48, 32, bias=True).cuda().half()
    sample_input = torch.randn(2, 48, device="cuda", dtype=torch.float16)

    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    for entry in cfg["quant_cfg"]:
        if entry["quantizer_name"] in {"*input_quantizer", "*weight_quantizer"}:
            entry["cfg"]["rotate"] = {"enable": True, "rotate_fp32": True, "block_size": 16}

    model = mtq.quantize(model, cfg, forward_loop=lambda m: m(sample_input))
    payload, _ = get_onnx_bytes_and_metadata(
        model, (sample_input,), dynamo_export=True, onnx_opset=23
    )
    pkg = OnnxBytes.from_bytes(payload)
    pkg.write_to_disk(str(tmp_path))
    exported = onnx.load(tmp_path / f"{pkg.model_name}.onnx", load_external_data=True)
    onnx.checker.check_model(exported, full_check=True)
    assert not any(node.op_type == "TRT_FP4QDQ" for node in exported.graph.node)
    assert any(node.op_type == "TRT_FP4DynamicQuantize" for node in exported.graph.node)
