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

"""Regression tests for type inference during FP8 ONNX export."""

from unittest.mock import patch

import onnx
import pytest
from onnx import TensorProto, helper, shape_inference

from modelopt.onnx.export.fp8_exporter import FP8QuantExporter


@pytest.mark.parametrize(
    ("dtype", "typed_value"),
    [
        (TensorProto.FLOAT, True),
        (TensorProto.BFLOAT16, True),
        (TensorProto.FLOAT16, False),
        (TensorProto.BFLOAT16, False),
    ],
)
def test_softmax_export_shape_inference(dtype, typed_value):
    """Infer types at most once across two heads with untyped Softmax scores.

    Args:
        dtype: Element type of the graph inputs and output.
        typed_value: Whether the value tensor is a typed MatMul input.

    Returns:
        None.

    Raises:
        AssertionError: If inference runs unnecessarily or the scales have the wrong type.
    """
    inputs = [helper.make_tensor_value_info(name, dtype, [2, 2]) for name in ("q", "kt", "x")]
    nodes = [helper.make_node("MatMul", ["q", "kt"], ["scores"])]
    if not typed_value:
        nodes.append(helper.make_node("Identity", ["x"], ["v"]))
    for head in ("a", "b"):
        nodes.append(helper.make_node("Softmax", ["scores"], [head], name=head, axis=-1))
        nodes.append(
            helper.make_node("MatMul", [head, "x" if typed_value else "v"], [head + "_out"])
        )
    nodes.append(helper.make_node("Add", ["a_out", "b_out"], ["y"]))
    graph = helper.make_graph(
        nodes,
        "attention",
        inputs,
        [helper.make_tensor_value_info("y", dtype, [2, 2])],
        value_info=[helper.make_tensor_value_info("a", TensorProto.UNDEFINED, [2, 2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    with patch.object(shape_inference, "infer_shapes", wraps=shape_inference.infer_shapes) as infer:
        exported = FP8QuantExporter.process_model(model)

    assert infer.call_count == (0 if typed_value else 1)
    onnx.checker.check_model(exported, full_check=True)
    scales = {i.name: i.data_type for i in exported.graph.initializer}
    for head in ("a", "b"):
        assert scales[f"{head}/softmax_q_scale"] == scales[f"{head}/softmax_dq_scale"] == dtype
