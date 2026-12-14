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

import os

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest
from _test_utils.onnx.lib_test_models import (
    build_conv_act_pool_model,
    build_conv_batchnorm_sig_mul_model,
    build_conv_isinf_model,
    build_conv_layernorm_model,
    build_convtranspose_conv_residual_model,
    build_matmul_1xn_model,
    build_r1a_model,
    build_resnet_block,
    build_resnet_block_with_downsample,
    build_small_grouped_conv_model,
    export_as_onnx,
)
from _test_utils.onnx.quantization.utils import assert_nodes_are_quantized

from modelopt.onnx.quantization.quantize import quantize
from modelopt.onnx.utils import get_opset_version, save_onnx


def assert_nodes_are_not_quantized(nodes):
    for node in nodes:
        for inp_idx, inp in enumerate(node.inputs):
            if isinstance(inp, gs.Variable) and inp.inputs:
                assert node.i(inp_idx).op != "DequantizeLinear", (
                    f"Input '{inp.name}' of node '{node.name}' is quantized but shouldn't be!"
                )
    return True


def test_bias_add_rule(tmp_path):
    # Copy the test model to the tmp_path
    model = build_r1a_model()
    onnx_path = os.path.join(tmp_path, "model.onnx")
    onnx.save(model, onnx_path)

    # Quantize the input model
    quantize(onnx_path)

    # Output model should be produced in the same tmp_path
    output_onnx_path = onnx_path.replace(".onnx", ".quant.onnx")

    # Check that quantized explicit model is generated
    assert os.path.isfile(output_onnx_path)

    # Load the output model and check QDQ node placements
    graph = gs.import_onnx(onnx.load(output_onnx_path))

    #   Check that all Conv nodes are quantized
    conv_nodes = [n for n in graph.nodes if n.op == "Conv"]
    assert assert_nodes_are_quantized(conv_nodes, ignore_identity_inputs=True)

    #   Check that all other nodes are not quantized
    other_nodes = [
        n for n in graph.nodes if n.op not in ["Conv", "QuantizeLinear", "DequantizeLinear"]
    ]
    assert assert_nodes_are_not_quantized(other_nodes)


def _check_resnet_residual_connection(onnx_path, trt_runtime="general"):
    # Quantize the input model
    output_onnx_path = onnx_path.replace(".onnx", ".quant.onnx")
    quantize(onnx_path, trt_runtime=trt_runtime)

    # Check that quantized explicit model is generated
    assert os.path.isfile(output_onnx_path)

    # Load the output model and check QDQ node placements
    graph = gs.import_onnx(onnx.load(output_onnx_path))

    #   Check that all Conv nodes are quantized
    conv_nodes = [n for n in graph.nodes if n.op == "Conv"]
    assert assert_nodes_are_quantized(conv_nodes, ignore_identity_inputs=True)

    #   Check that the left-side branch of Add contains a QDQ node
    #   In this case, this means that the inputs of Add should be DequantizeLinear and Conv.
    add_node = next(n for n in graph.nodes if n.op == "Add")
    add_input_ops = [inp.inputs[0].op for inp in add_node.inputs]
    assert np.isin(add_input_ops, ["Conv", "DequantizeLinear"]).all(), (
        f"Add node {add_node.name} was not quantized correctly!"
    )

    #   Check that all other nodes are not quantized
    other_nodes = [
        n for n in graph.nodes if n.op not in ["Conv", "Add", "QuantizeLinear", "DequantizeLinear"]
    ]
    assert assert_nodes_are_not_quantized(other_nodes)


# Safety keeps the INT8 skip input of a Conv-fused residual Add, like General.
@pytest.mark.parametrize("trt_runtime", ["general", "safety"])
def test_resnet_residual_connections(tmp_path, trt_runtime):
    model_torch, input_tensor = build_resnet_block()
    onnx_path = os.path.join(tmp_path, "model.onnx")
    export_as_onnx(model_torch, input_tensor, onnx_filename=onnx_path)
    _check_resnet_residual_connection(onnx_path, trt_runtime)


def test_resnet_residual_connection_with_downsample(tmp_path):
    model_torch, input_tensor = build_resnet_block_with_downsample()
    onnx_path = os.path.join(tmp_path, "model.onnx")
    export_as_onnx(model_torch, input_tensor, onnx_filename=onnx_path)
    _check_resnet_residual_connection(onnx_path)


def test_convtranspose_conv_residual_int8(tmp_path):
    onnx_model = build_convtranspose_conv_residual_model()
    onnx_path = os.path.join(tmp_path, "convtranspose_conv_residual_model.onnx")
    save_onnx(onnx_model, onnx_path)

    quantize(onnx_path, quantize_mode="int8", high_precision_dtype="fp16")

    # Output model should be produced in the same tmp_path
    output_onnx_path = onnx_path.replace(".onnx", ".quant.onnx")

    # Check that quantized explicit model is generated
    assert os.path.isfile(output_onnx_path)

    # Load the output model and check QDQ node placements
    graph = gs.import_onnx(onnx.load(output_onnx_path))

    # Check that Conv and ConvTransposed are quantized
    conv_nodes = [n for n in graph.nodes if "Conv" in n.op]
    assert assert_nodes_are_quantized(conv_nodes, ignore_identity_inputs=True)

    # Check that only 1 input of Add is quantized
    add_nodes = [n for n in graph.nodes if n.op == "Add"]
    for node in add_nodes:
        quantized_inputs = [inp for inp in node.inputs if inp.inputs[0].op == "DequantizeLinear"]
        assert len(quantized_inputs) == 1, (
            f"More than one input of {node.name} is being quantized, but only one should be quantized!"
        )


def test_conv_batchnorm_sig_mul_int8(tmp_path):
    onnx_model = build_conv_batchnorm_sig_mul_model()
    onnx_path = os.path.join(tmp_path, "conv_batchnorm_sig_mul_model.onnx")
    save_onnx(onnx_model, onnx_path)

    quantize(onnx_path, quantize_mode="int8", high_precision_dtype="fp16")

    # Output model should be produced in the same tmp_path
    output_onnx_path = onnx_path.replace(".onnx", ".quant.onnx")

    # Check that quantized explicit model is generated
    assert os.path.isfile(output_onnx_path)

    # Load the output model and check QDQ node placements
    graph = gs.import_onnx(onnx.load(output_onnx_path))

    # Check that Conv and ConvTransposed are quantized
    conv_nodes = [n for n in graph.nodes if "Conv" in n.op]
    assert assert_nodes_are_quantized(conv_nodes, ignore_identity_inputs=True)

    # Check that only 1 input of Add is quantized
    add_nodes = [n for n in graph.nodes if n.op == "Add"]
    for node in add_nodes:
        quantized_inputs = [inp for inp in node.inputs if inp.inputs[0].op == "DequantizeLinear"]
        assert len(quantized_inputs) == 1, (
            f"More than one input of {node.name} is being quantized, but only one should be quantized!"
        )


@pytest.mark.parametrize("include_reshape_node", [False, True])
def test_conv_act_pool_int8(tmp_path, include_reshape_node):
    onnx_model = build_conv_act_pool_model(include_reshape_node)
    onnx_path = os.path.join(tmp_path, f"conv_act_pool_model_{include_reshape_node}.onnx")
    save_onnx(onnx_model, onnx_path)

    quantize(onnx_path, quantize_mode="int8", high_precision_dtype="fp16")

    # Output model should be produced in the same tmp_path
    output_onnx_path = onnx_path.replace(".onnx", ".quant.onnx")

    # Check that quantized explicit model is generated
    assert os.path.isfile(output_onnx_path)

    # Load the output model and check QDQ node placements
    graph = gs.import_onnx(onnx.load(output_onnx_path))

    # Check that Conv is quantized
    conv_nodes = [n for n in graph.nodes if n.op == "Conv"]
    assert assert_nodes_are_quantized(conv_nodes, ignore_identity_inputs=True)

    # Check that MaxPool is not quantized
    pool_nodes = [n for n in graph.nodes if n.op == "MaxPool"]
    assert assert_nodes_are_not_quantized(pool_nodes)


def test_conv_isinf_int8(tmp_path):
    onnx_model = build_conv_isinf_model()
    onnx_path = os.path.join(tmp_path, "conv_isinf_model.onnx")
    save_onnx(onnx_model, onnx_path)

    quantize(onnx_path, quantize_mode="int8", high_precision_dtype="fp16")

    # Output model should be produced in the same tmp_path
    output_onnx_path = onnx_path.replace(".onnx", ".quant.onnx")

    # Check that quantized explicit model is generated
    assert os.path.isfile(output_onnx_path)

    # Load the output model and check QDQ node placements
    onnx_model = onnx.load(output_onnx_path)
    graph = gs.import_onnx(onnx_model)

    # Check that Conv is quantized
    conv_nodes = [n for n in graph.nodes if "Conv" in n.op]
    assert assert_nodes_are_quantized(conv_nodes, ignore_identity_inputs=True)

    # Check that IsInf is running in the lowest supported precision:
    # - FP32 if opset < 20, or
    # - FP16 if opset >= 20
    isinf_nodes = [n for n in graph.nodes if n.op == "IsInf"]
    opset_version = get_opset_version(onnx_model)
    supported_dtype = "float32" if opset_version < 20 else "float16"
    for node in isinf_nodes:
        for inp in node.inputs:
            assert inp.dtype == supported_dtype, (
                f"Node of type {node.op} has type {inp.dtype} but should have type {supported_dtype}"
            )


def test_conv_layernorm_quantization(tmp_path):
    """Test that Conv -> LayerNorm pattern gets Q/DQ on the Conv output.

    Bug 5271237: ModelOpt should detect Conv -> LayerNorm pattern and quantize
    the Conv output (LayerNorm input) to enable faster INT8 kernels in TRT.
    """
    model = build_conv_layernorm_model()
    onnx_path = os.path.join(tmp_path, "model.onnx")
    onnx.save(model, onnx_path)

    # Quantize the input model
    quantize(onnx_path)

    output_onnx_path = onnx_path.replace(".onnx", ".quant.onnx")
    assert os.path.isfile(output_onnx_path)

    # Load the output model and check QDQ node placements
    graph = gs.import_onnx(onnx.load(output_onnx_path))

    # Check that Conv nodes are quantized (inputs have Q/DQ)
    conv_nodes = [n for n in graph.nodes if n.op == "Conv"]
    assert assert_nodes_are_quantized(conv_nodes, ignore_identity_inputs=True)

    # Check that LayerNormalization has Q/DQ on its activation input
    ln_nodes = [n for n in graph.nodes if n.op == "LayerNormalization"]
    assert len(ln_nodes) == 1, f"Expected 1 LayerNorm node, found {len(ln_nodes)}"

    ln_node = ln_nodes[0]
    # The activation input (input[0]) should come from a DequantizeLinear node
    activation_input = ln_node.inputs[0]
    assert activation_input.inputs, "LayerNorm activation input has no producer"
    producer = activation_input.inputs[0]
    assert producer.op == "DequantizeLinear", (
        f"LayerNorm activation input should come from DequantizeLinear, "
        f"but comes from {producer.op}. Conv->LayerNorm output quantization is missing!"
    )


@pytest.mark.parametrize(
    ("target_dla", "trt_runtime"), [(False, "general"), (True, "general"), (False, "dla")]
)
def test_target_dla_conv(tmp_path, target_dla, trt_runtime):
    model = build_small_grouped_conv_model()
    onnx_path = os.path.join(tmp_path, "model.onnx")
    onnx.save(model, onnx_path)

    quantize(
        onnx_path,
        quantize_mode="int8",
        high_precision_dtype="fp16",
        target_dla=target_dla,
        trt_runtime=trt_runtime,
    )
    target_dla = target_dla or trt_runtime == "dla"  # target_dla=True is the deprecated alias

    # Output model should be produced in the same tmp_path
    output_onnx_path = onnx_path.replace(".onnx", ".quant.onnx")

    # Check that quantized explicit model is generated
    assert os.path.isfile(output_onnx_path)

    # Load the output model and check QDQ node placements
    graph = gs.import_onnx(onnx.load(output_onnx_path))

    # Check quantized nodes
    conv_nodes = [n for n in graph.nodes if "Conv" in n.op]
    mul_nodes = [n for n in graph.nodes if "Mul" in n.op]
    if target_dla:
        # Check that all Convs and Mul nodes are quantized
        assert assert_nodes_are_quantized(conv_nodes, ignore_identity_inputs=True)
        assert assert_nodes_are_quantized(mul_nodes, ignore_identity_inputs=True)
    else:
        # Check that only the 1st Conv is quantized
        assert assert_nodes_are_quantized([conv_nodes[0]])
        assert assert_nodes_are_not_quantized(mul_nodes)


@pytest.mark.parametrize("target_dla", [False, True])
def test_target_dla_matmul(tmp_path, target_dla):
    model = build_matmul_1xn_model()
    onnx_path = os.path.join(tmp_path, "model.onnx")
    onnx.save(model, onnx_path)

    quantize(onnx_path, quantize_mode="int8", high_precision_dtype="fp16", target_dla=target_dla)

    output_onnx_path = onnx_path.replace(".onnx", ".quant.onnx")
    assert os.path.isfile(output_onnx_path)

    graph = gs.import_onnx(onnx.load(output_onnx_path))
    matmul_nodes = [n for n in graph.nodes if n.op == "MatMul"]
    if target_dla:
        # Check that MatMul is quantized
        assert assert_nodes_are_quantized(matmul_nodes, ignore_identity_inputs=True)
    else:
        # GEMV detection excludes the MatMul (m=1) from quantization.
        assert assert_nodes_are_not_quantized(matmul_nodes)
