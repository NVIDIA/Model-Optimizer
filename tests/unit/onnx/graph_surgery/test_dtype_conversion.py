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

import os

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from modelopt.onnx.graph_surgery.utils.dtype_conversion import (
    convert_fp16_to_bf16,
    fp16_to_bf16_array,
)
from modelopt.onnx.graph_surgery.utils.graph_utils import convert_model_fp16_to_bf16


def test_fp16_to_bf16_array_matches_torch_bfloat16_bits():
    # Include tie-to-even rounding boundaries (1 + 2^-8 -> 1.0, 1 + 3*2^-8 -> 1 + 2^-6).
    fp16_values = np.array(
        [0.0, -0.0, 1.0, -2.5, 1.0 + 2**-8, 1.0 + 3 * 2**-8, 65504.0, -65504.0],
        dtype=np.float16,
    )
    expected = (
        torch.from_numpy(fp16_values.astype(np.float32))
        .to(torch.bfloat16)
        .view(torch.uint16)
        .numpy()
    )
    np.testing.assert_array_equal(fp16_to_bf16_array(fp16_values), expected)


@pytest.mark.parametrize("external_data", [False, True])
def test_convert_fp16_to_bf16_end_to_end(tmp_path, external_data):
    weight_fp16 = np.array([[1.0, -2.0], [0.5, 3.25]], dtype=np.float16)
    const_fp16 = np.array([0.25, -0.75], dtype=np.float16)
    int_init_vals = np.array([1, 2], dtype=np.int64)

    nodes = [
        helper.make_node(
            "Constant", [], ["c_fp16"], name="const_fp16", value=numpy_helper.from_array(const_fp16)
        ),
        helper.make_node(
            "Cast", ["x_fp32"], ["x_cast_fp16"], name="cast_to_fp16", to=TensorProto.FLOAT16
        ),
        helper.make_node("MatMul", ["x_fp16", "w_fp16"], ["mm_out"], name="matmul"),
        helper.make_node("Add", ["mm_out", "c_fp16"], ["add_out"], name="add"),
        helper.make_node("Add", ["add_out", "x_cast_fp16"], ["y_fp16"], name="add2"),
        helper.make_node("Cast", ["y_fp16"], ["y_fp32"], name="cast_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Add", ["idx_in", "idx_init"], ["idx_out"], name="idx_add"),
    ]
    graph = helper.make_graph(
        nodes,
        "fp16_model",
        inputs=[
            helper.make_tensor_value_info("x_fp16", TensorProto.FLOAT16, [1, 2]),
            helper.make_tensor_value_info("x_fp32", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("idx_in", TensorProto.INT64, [2]),
        ],
        outputs=[
            helper.make_tensor_value_info("y_fp16", TensorProto.FLOAT16, [1, 2]),
            helper.make_tensor_value_info("y_fp32", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("idx_out", TensorProto.INT64, [2]),
        ],
        initializer=[
            numpy_helper.from_array(weight_fp16, name="w_fp16"),
            numpy_helper.from_array(int_init_vals, name="idx_init"),
        ],
        value_info=[
            helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1, 2])
            for name in ("mm_out", "add_out")
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    in_path = str(tmp_path / "model_fp16.onnx")
    out_path = str(tmp_path / "nested" / "model_bf16.onnx")
    onnx.save(model, in_path)

    stats = convert_fp16_to_bf16(in_path, out_path, external_data=external_data, verbose=False)

    assert stats == {
        "initializers_converted": 1,
        "constants_converted": 1,
        "casts_converted": 1,
        "value_info_converted": 2,
        "inputs_converted": 1,
        "outputs_converted": 1,
    }
    if external_data:
        assert os.path.isfile(out_path + ".data")

    converted = onnx.load(out_path, load_external_data=True)
    onnx.checker.check_model(converted)

    inits = {i.name: i for i in converted.graph.initializer}
    assert inits["w_fp16"].data_type == TensorProto.BFLOAT16
    assert inits["w_fp16"].raw_data == fp16_to_bf16_array(weight_fp16).tobytes()
    assert inits["idx_init"].data_type == TensorProto.INT64

    const_node = next(n for n in converted.graph.node if n.name == "const_fp16")
    assert const_node.attribute[0].t.data_type == TensorProto.BFLOAT16
    assert const_node.attribute[0].t.raw_data == fp16_to_bf16_array(const_fp16).tobytes()

    cast_targets = {
        n.name: next(a.i for a in n.attribute if a.name == "to")
        for n in converted.graph.node
        if n.op_type == "Cast"
    }
    assert cast_targets == {
        "cast_to_fp16": TensorProto.BFLOAT16,
        "cast_to_fp32": TensorProto.FLOAT,
    }
    assert {i.name: i.type.tensor_type.elem_type for i in converted.graph.input} == {
        "x_fp16": TensorProto.BFLOAT16,
        "x_fp32": TensorProto.FLOAT,
        "idx_in": TensorProto.INT64,
    }
    assert {o.name: o.type.tensor_type.elem_type for o in converted.graph.output} == {
        "y_fp16": TensorProto.BFLOAT16,
        "y_fp32": TensorProto.FLOAT,
        "idx_out": TensorProto.INT64,
    }
    assert {vi.type.tensor_type.elem_type for vi in converted.graph.value_info} == {
        TensorProto.BFLOAT16
    }


def _fp16_model_with_constant_of_shape(opset) -> onnx.ModelProto:
    # TorchScript exports torch.full(..., dtype=torch.float16) with a dynamic shape this way.
    fill = numpy_helper.from_array(np.array([-65504.0], dtype=np.float16), "fill")
    nodes = [
        helper.make_node("Shape", ["x"], ["shape"]),
        helper.make_node("ConstantOfShape", ["shape"], ["mask"], value=fill),
        helper.make_node("Add", ["x", "mask"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "fp16_mask",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["s", "s"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, ["s", "s"])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


def _convert_file(model, tmp_path):
    onnx.save(model, tmp_path / "fp16.onnx")
    convert_fp16_to_bf16(
        str(tmp_path / "fp16.onnx"), str(tmp_path / "bf16.onnx"), external_data=False, verbose=False
    )
    return onnx.load(tmp_path / "bf16.onnx")


def _convert_graph(model, tmp_path):
    convert_model_fp16_to_bf16(model.graph, verbose=False)
    return model


# ConstantOfShape itself only supports BF16 from opset 20.
@pytest.mark.parametrize("opset", [17, 21])
@pytest.mark.parametrize("convert", [_convert_file, _convert_graph])
def test_constant_of_shape_value_is_converted_to_bf16(convert, opset, tmp_path):
    model = convert(_fp16_model_with_constant_of_shape(opset), tmp_path)

    onnx.checker.check_model(model, full_check=True)
    fill, cast = model.graph.node[1:3]
    assert numpy_helper.to_array(fill.attribute[0].t).tolist() == [-65504.0]
    assert (cast.op_type, cast.attribute[0].i) == ("Cast", TensorProto.BFLOAT16)
