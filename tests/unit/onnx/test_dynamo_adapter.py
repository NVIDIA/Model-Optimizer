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

"""Behavior-level tests for the private Dynamo ONNX graph adapter."""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from modelopt.onnx.export._dynamo_adapter import (
    finalize_dynamo_export,
    normalize_dynamo_weight_paths,
)
from modelopt.onnx.export.int4_exporter import INT4QuantExporter
from modelopt.onnx.export.nvfp4_exporter import NVFP4QuantExporter


def _tensor(name, values, dtype=np.float32):
    return numpy_helper.from_array(np.asarray(values, dtype=dtype), name)


def _model(
    nodes,
    *,
    initializers=(),
    inputs=(),
    outputs=(),
    value_info=(),
    opset=23,
    trt_opset=None,
):
    graph = helper.make_graph(
        nodes,
        "dynamo_adapter",
        list(inputs),
        list(outputs),
        list(initializers),
        value_info=list(value_info),
    )
    imports = [helper.make_opsetid("", opset)]
    if trt_opset is not None:
        imports.append(helper.make_opsetid("trt", trt_opset))
    return helper.make_model(graph, opset_imports=imports)


def _value(name, dtype=TensorProto.FLOAT, shape=(2, 4)):
    return helper.make_tensor_value_info(name, dtype, list(shape))


def _nvfp4_marker(weight="weight", output="weight_dq"):
    return helper.make_node("TRT_FP4QDQ", [weight], [output], domain="trt", block_size=16)


@pytest.mark.parametrize("static_source", [False, True])
def test_normalize_handles_deep_shared_provenance(static_source):
    nodes = []
    source = "source"
    for index in range(2000):
        output = f"value_{index}"
        nodes.append(helper.make_node("Add" if index % 2 else "Mul", [source, source], [output]))
        source = output
    for index in range(2):
        nodes.extend(
            [
                helper.make_node("QuantizeLinear", [source, "scale", "zero"], [f"q_{index}"]),
                helper.make_node(
                    "DequantizeLinear", [f"q_{index}", "scale", "zero"], [f"dq_{index}"]
                ),
                helper.make_node("MatMul", ["other", f"dq_{index}"], [f"output_{index}"]),
            ]
        )
    model = _model(
        nodes,
        initializers=[
            _tensor("scale", 0.25),
            _tensor("zero", 0, np.uint8),
            *([_tensor("source", np.ones((4, 4)))] if static_source else []),
        ],
        inputs=[_value("other"), *([] if static_source else [_value("source", shape=(4, 4))])],
        outputs=[_value(f"output_{index}") for index in range(2)],
    )
    original = model.SerializeToString()

    if static_source:
        with pytest.raises(NotImplementedError, match="before the quantization marker"):
            normalize_dynamo_weight_paths(model)
    else:
        assert normalize_dynamo_weight_paths(model) is model
    assert model.SerializeToString() == original


@pytest.mark.parametrize(
    ("quantize_op", "dequantize_op", "domain"),
    [
        ("TRT_FP8QuantizeLinear", "TRT_FP8DequantizeLinear", "trt"),
        ("QuantizeLinear", "DequantizeLinear", ""),
    ],
)
def test_normalize_accepts_canonical_qdq_weight_path(quantize_op, dequantize_op, domain):
    weight = _tensor("weight", np.ones((4, 4)))
    blocked_shape = _tensor("blocked_shape", [2, 2, 4], np.int64)
    restored_shape = _tensor("restored_shape", [4, 4], np.int64)
    scale = _tensor("scale", 0.25)
    zero = _tensor("zero", 0, np.uint8)
    model = _model(
        [
            helper.make_node("Reshape", ["weight", "blocked_shape"], ["blocked"]),
            helper.make_node(
                quantize_op, ["blocked", "scale", "zero"], ["weight_q"], domain=domain
            ),
            helper.make_node(
                dequantize_op, ["weight_q", "scale", "zero"], ["weight_dq"], domain=domain
            ),
            helper.make_node("Reshape", ["weight_dq", "restored_shape"], ["restored"]),
            helper.make_node("MatMul", ["input", "restored"], ["output"]),
        ],
        initializers=[weight, blocked_shape, restored_shape, scale, zero],
        inputs=[_value("input", shape=(2, 4))],
        outputs=[_value("output", shape=(2, 4))],
        trt_opset=1 if domain else None,
    )

    assert normalize_dynamo_weight_paths(model) is model
    assert [node.op_type for node in model.graph.node] == [
        quantize_op,
        dequantize_op,
        "Reshape",
        "MatMul",
    ]
    quantizer = model.graph.node[0]
    assert quantizer.input[0] == "weight"
    assert list(next(item for item in model.graph.initializer if item.name == "weight").dims) == [
        2,
        2,
        4,
    ]


def test_normalize_rejects_mismatched_qdq_parameters():
    model = _model(
        [
            helper.make_node("QuantizeLinear", ["weight", "scale", "zero"], ["weight_q"]),
            helper.make_node(
                "DequantizeLinear", ["weight_q", "other_scale", "zero"], ["weight_dq"]
            ),
            helper.make_node("MatMul", ["input", "weight_dq"], ["output"]),
        ],
        initializers=[
            _tensor("weight", np.ones((4, 4))),
            _tensor("scale", 0.25),
            _tensor("other_scale", 0.5),
            _tensor("zero", 0, np.uint8),
        ],
        inputs=[_value("input")],
        outputs=[_value("output")],
    )

    with pytest.raises(NotImplementedError, match="scale and zero-point inputs must match"):
        normalize_dynamo_weight_paths(model)


@pytest.mark.parametrize(
    ("view_order", "trans_b"),
    [("reshape_cast", None), ("cast_reshape", 0), ("cast_reshape", 1)],
)
def test_normalize_canonical_nvfp4_path_removes_export_only_views(view_order, trans_b):
    weight = _tensor("weight", np.ones((2, 4)))
    blocked_shape = _tensor("blocked_shape", [1, 2, 4], np.int64)
    restored_shape = _tensor("restored_shape", [2, 4], np.int64)
    views = {
        "reshape_cast": [
            helper.make_node("Reshape", ["identity", "restored_shape"], ["restored"]),
            helper.make_node("Cast", ["restored"], ["cast"], to=TensorProto.FLOAT16),
        ],
        "cast_reshape": [
            helper.make_node("Cast", ["identity"], ["cast"], to=TensorProto.FLOAT16),
            helper.make_node("Reshape", ["cast", "restored_shape"], ["restored"]),
        ],
    }[view_order]
    view_output = views[-1].output[0]
    model = _model(
        [
            helper.make_node("Reshape", ["weight", "blocked_shape"], ["blocked"]),
            _nvfp4_marker("blocked", "marked"),
            helper.make_node("Identity", ["marked"], ["identity"]),
            *views,
            helper.make_node("Transpose", [view_output], ["transposed"], perm=[1, 0]),
            helper.make_node(
                "Gemm",
                ["input", "transposed"],
                ["output"],
                **({} if trans_b is None else {"transB": trans_b}),
            ),
        ],
        initializers=[weight, blocked_shape, restored_shape],
        inputs=[_value("input", TensorProto.FLOAT16, (1, 2 if trans_b else 4))],
        outputs=[_value("output", TensorProto.FLOAT16, (1, 4 if trans_b else 2))],
        trt_opset=1,
    )

    normalize_dynamo_weight_paths(model)

    assert [node.op_type for node in model.graph.node] == ["TRT_FP4QDQ", "Gemm"]
    marker, gemm = model.graph.node
    assert marker.input[0] == "weight"
    assert gemm.input[1] == marker.output[0]
    assert helper.get_attribute_value(
        next(attr for attr in gemm.attribute if attr.name == "transB")
    ) == 1 - (trans_b or 0)


@pytest.mark.parametrize(
    ("view_op", "weight_source"),
    [
        ("Slice", "initializer"),
        ("Transpose", "initializer"),
        ("Expand", "initializer"),
        ("Gather", "initializer"),
        ("GatherND", "initializer"),
        ("GatherND", "constant"),
    ],
)
def test_normalize_rejects_static_view_before_quantizer(view_op, weight_source):
    if view_op == "Slice":
        view = helper.make_node("Slice", ["weight"], ["view"])
    elif view_op == "Transpose":
        view = helper.make_node("Transpose", ["weight"], ["view"], perm=[1, 0])
    elif view_op == "Expand":
        view = helper.make_node("Expand", ["weight", "expanded_shape"], ["view"])
    else:
        view = helper.make_node(view_op, ["weight", "runtime_indices"], ["view"])
    weight = _tensor("weight", np.ones((4, 4)))
    weight_nodes = (
        [helper.make_node("Constant", [], ["weight"], value=weight)]
        if weight_source == "constant"
        else []
    )
    inputs = [_value("input")]
    if view_op in {"Gather", "GatherND"}:
        shape = (4, 1) if view_op == "GatherND" else (4,)
        inputs.append(_value("runtime_indices", TensorProto.INT64, shape))
    model = _model(
        [
            *weight_nodes,
            view,
            helper.make_node("QuantizeLinear", ["view", "scale", "zero"], ["weight_q"]),
            helper.make_node("DequantizeLinear", ["weight_q", "scale", "zero"], ["weight_dq"]),
            helper.make_node("MatMul", ["input", "weight_dq"], ["output"]),
        ],
        initializers=[
            *([weight] if weight_source == "initializer" else []),
            _tensor("scale", 0.25),
            _tensor("zero", 0, np.uint8),
            _tensor("expanded_shape", [4, 4], np.int64),
        ],
        inputs=inputs,
        outputs=[_value("output")],
    )

    with pytest.raises(NotImplementedError, match="before the quantization marker"):
        normalize_dynamo_weight_paths(model)


def test_normalize_rejects_static_quantizer_without_matching_dequantizer():
    model = _model(
        [
            helper.make_node("QuantizeLinear", ["weight", "scale", "zero"], ["weight_q"]),
            helper.make_node("Identity", ["weight_q"], ["weight_dq"]),
            helper.make_node("MatMul", ["input", "weight_dq"], ["output"]),
        ],
        initializers=[
            _tensor("weight", np.ones((4, 4))),
            _tensor("scale", 0.25),
            _tensor("zero", 0, np.uint8),
        ],
        inputs=[_value("input")],
        outputs=[_value("output")],
    )

    with pytest.raises(NotImplementedError, match="matching DequantizeLinear"):
        normalize_dynamo_weight_paths(model)


def test_normalize_rejects_wrong_marker_domain():
    model = _model(
        [
            helper.make_node(
                "QuantizeLinear", ["weight", "scale", "zero"], ["weight_q"], domain="custom"
            ),
            helper.make_node(
                "DequantizeLinear",
                ["weight_q", "scale", "zero"],
                ["weight_dq"],
                domain="custom",
            ),
            helper.make_node("MatMul", ["input", "weight_dq"], ["output"]),
        ],
        initializers=[
            _tensor("weight", np.ones((4, 4))),
            _tensor("scale", 0.25),
            _tensor("zero", 0, np.uint8),
        ],
        inputs=[_value("input")],
        outputs=[_value("output")],
    )

    with pytest.raises(NotImplementedError, match="unexpected domain"):
        normalize_dynamo_weight_paths(model)


def test_normalize_rejects_mismatched_post_marker_reshape():
    model = _model(
        [
            helper.make_node("QuantizeLinear", ["weight", "scale", "zero"], ["weight_q"]),
            helper.make_node("DequantizeLinear", ["weight_q", "scale", "zero"], ["weight_dq"]),
            helper.make_node("Reshape", ["weight_dq", "wrong_shape"], ["restored"]),
            helper.make_node("MatMul", ["input", "restored"], ["output"]),
        ],
        initializers=[
            _tensor("weight", np.ones((4, 4))),
            _tensor("scale", 0.25),
            _tensor("zero", 0, np.uint8),
            _tensor("wrong_shape", [2, 8], np.int64),
        ],
        inputs=[_value("input")],
        outputs=[_value("output")],
    )

    with pytest.raises(NotImplementedError, match="restoring Reshape does not match"):
        normalize_dynamo_weight_paths(model)


def test_normalize_materializes_mxfp8_prefix_reshape():
    model = _model(
        [
            helper.make_node("Reshape", ["linear.weight", "blocked_shape"], ["blocked"]),
            helper.make_node(
                "TRT_MXFP8DequantizeLinear",
                ["blocked", "scale"],
                ["weight_dq"],
                domain="trt",
                axis=-1,
                block_size=32,
                output_dtype=TensorProto.FLOAT,
            ),
            helper.make_node("Reshape", ["weight_dq", "restored_shape"], ["restored"]),
            helper.make_node("MatMul", ["input", "restored"], ["output"]),
        ],
        initializers=[
            _tensor("linear.weight", np.ones((2, 64))),
            _tensor("blocked_shape", [4, 32], np.int64),
            _tensor("restored_shape", [2, 64], np.int64),
            _tensor("scale", 1.0),
        ],
        inputs=[_value("input", shape=(1, 2))],
        outputs=[_value("output", shape=(1, 64))],
        trt_opset=1,
    )

    normalize_dynamo_weight_paths(model)

    marker = next(node for node in model.graph.node if node.op_type.startswith("TRT_MXFP8"))
    assert marker.input[0] == "linear.weight"
    weight = next(item for item in model.graph.initializer if item.name == "linear.weight")
    assert list(weight.dims) == [4, 32]


def _unsupported_nvfp4_model(kind):
    weight = _tensor("weight", np.ones((2, 4)))
    marker = _nvfp4_marker()
    common = {
        "initializers": [weight],
        "inputs": [_value("input")],
        "outputs": [_value("output")],
        "trt_opset": 1,
    }
    if kind == "shared weight":
        nodes = [
            marker,
            helper.make_node("Identity", ["weight"], ["other_weight_use"]),
            helper.make_node("MatMul", ["input", "weight_dq"], ["output"]),
        ]
    elif kind == "fanout":
        nodes = [
            marker,
            helper.make_node("MatMul", ["input", "weight_dq"], ["output"]),
            helper.make_node("Identity", ["weight_dq"], ["other_output"]),
        ]
    elif kind == "Slice":
        nodes = [
            marker,
            helper.make_node("Slice", ["weight_dq"], ["view"]),
            helper.make_node("MatMul", ["input", "view"], ["output"]),
        ]
    else:
        nodes = [marker, helper.make_node("Relu", ["weight_dq"], ["output"])]
    return _model(nodes, **common)


@pytest.mark.parametrize("kind", ["shared weight", "fanout", "Slice", "non-compute"])
def test_normalize_rejects_unsupported_weight_topologies(kind):
    with pytest.raises(NotImplementedError, match="Unsupported Dynamo quantized weight topology"):
        normalize_dynamo_weight_paths(_unsupported_nvfp4_model(kind))


@pytest.mark.parametrize("domain", ["", "trt"])
@pytest.mark.parametrize(
    ("prefix_shape", "transpose", "axis"),
    [
        (None, False, -1),
        (None, False, 1),
        (None, False, None),
        ((2, 2, 2), False, 2),
        ((2, 2, 2), True, -1),
    ],
)
def test_normalize_int4_path_preserves_values_and_layout(prefix_shape, transpose, axis, domain):
    values = np.arange(-4, 4, dtype=np.float32).reshape(2, 4)
    scale_shape = (*prefix_shape[:-1], 1) if prefix_shape else (2, 2)
    initializers = [_tensor("weight", values), _tensor("scale", np.ones(scale_shape))]
    nodes = []
    if prefix_shape:
        initializers.extend(
            [
                _tensor("blocked_shape", prefix_shape, np.int64),
                _tensor("restored_shape", values.shape, np.int64),
            ]
        )
        nodes.append(helper.make_node("Reshape", ["weight", "blocked_shape"], ["blocked"]))
    nodes.append(
        helper.make_node(
            "DequantizeLinear",
            ["blocked" if prefix_shape else "weight", "scale"],
            ["weight_dq"],
            name="weight_dequantizer",
            domain=domain,
            block_size=2,
            **({} if axis is None else {"axis": axis}),
        )
    )
    output = "weight_dq"
    if prefix_shape:
        nodes.extend(
            [
                helper.make_node("Reshape", [output, "restored_shape"], ["restored"]),
                helper.make_node("Cast", ["restored"], ["cast"], to=TensorProto.FLOAT16),
            ]
        )
        output = "cast"
    if transpose:
        nodes.append(helper.make_node("Transpose", [output], ["transposed"], perm=[1, 0]))
        output = "transposed"
    nodes.append(helper.make_node("MatMul", ["input", output], ["output"]))
    dtype = TensorProto.FLOAT16 if prefix_shape else TensorProto.FLOAT
    model = _model(
        nodes,
        initializers=initializers,
        inputs=[_value("input", dtype, (1, 4 if transpose else 2))],
        outputs=[_value("output", dtype, (1, 2 if transpose else 4))],
        trt_opset=1 if domain else None,
    )

    normalize_dynamo_weight_paths(model)

    assert [node.op_type for node in model.graph.node] == [
        "DequantizeLinear",
        *(["Cast"] if prefix_shape else []),
        "MatMul",
    ]
    marker = model.graph.node[0]
    assert marker.name == "__modelopt_dynamo_int4__weight_dequantizer"
    assert marker.domain == ""
    assert marker.input[0] == "weight"
    attributes = {attr.name: helper.get_attribute_value(attr) for attr in marker.attribute}
    assert attributes["_target_shape"] == [2, 4]
    if transpose:
        assert attributes["_transpose_perm"] == [1, 0]
    else:
        assert "_transpose_perm" not in attributes
    tensors = {tensor.name: tensor for tensor in model.graph.initializer}
    np.testing.assert_array_equal(
        numpy_helper.to_array(tensors["weight"]), values.reshape(prefix_shape or (4, 2))
    )
    np.testing.assert_array_equal(numpy_helper.to_array(tensors[marker.input[1]]), np.ones((4, 1)))
    if prefix_shape:
        assert model.graph.node[1].input[0] == marker.output[0]
    assert model.graph.node[-1].input[1] == ("cast" if prefix_shape else marker.output[0])


@pytest.mark.parametrize(
    ("weight_shape", "prefix_shape", "axis", "message"),
    [
        ((2, 4), None, 0, "axis"),
        ((2, 4), (2, 2, 2), 0, "axis"),
        ((2, 4), (2, 2, 2), 1, "axis"),
        ((2, 4), (2, 2, 2), None, "axis"),
        ((2, 3), None, -1, "block size"),
        ((2, 3), (3, 2), -1, "block size"),
    ],
)
def test_normalize_rejects_unsupported_int4_blocks(weight_shape, prefix_shape, axis, message):
    initializers = [_tensor("weight", np.ones(weight_shape)), _tensor("scale", 1.0)]
    nodes = []
    if prefix_shape:
        initializers.append(_tensor("blocked_shape", prefix_shape, np.int64))
        nodes.append(helper.make_node("Reshape", ["weight", "blocked_shape"], ["blocked"]))
    nodes.extend(
        [
            helper.make_node(
                "DequantizeLinear",
                ["blocked" if prefix_shape else "weight", "scale"],
                ["weight_dq"],
                block_size=2,
                **({} if axis is None else {"axis": axis}),
            ),
            helper.make_node("MatMul", ["input", "weight_dq"], ["output"]),
        ]
    )
    model = _model(
        nodes,
        initializers=initializers,
        inputs=[_value("input", shape=(1, weight_shape[0]))],
        outputs=[_value("output", shape=(1, weight_shape[1]))],
    )

    with pytest.raises(NotImplementedError, match=message):
        normalize_dynamo_weight_paths(model)


@pytest.mark.parametrize("format_name", ["int4", "nvfp4"])
def test_normalize_rejects_unmatched_restoring_reshape(format_name):
    weight = _tensor("weight", np.ones((2, 4)))
    scale = _tensor("scale", np.ones((1, 2)))
    blocked_shape = _tensor("blocked_shape", [2, 2, 2], np.int64)
    wrong_shape = _tensor("wrong_shape", [4, 2], np.int64)
    model = _model(
        [
            helper.make_node("Reshape", ["weight", "blocked_shape"], ["blocked"]),
            (
                helper.make_node(
                    "DequantizeLinear",
                    ["blocked", "scale"],
                    ["weight_dq"],
                    axis=-1,
                    block_size=2,
                )
                if format_name == "int4"
                else _nvfp4_marker("blocked")
            ),
            helper.make_node("Reshape", ["weight_dq", "wrong_shape"], ["restored"]),
            helper.make_node("MatMul", ["input", "restored"], ["output"]),
        ],
        initializers=[weight, scale, blocked_shape, wrong_shape],
        inputs=[_value("input")],
        outputs=[_value("output")],
        trt_opset=1 if format_name == "nvfp4" else None,
    )

    with pytest.raises(NotImplementedError, match="restoring Reshape does not match"):
        normalize_dynamo_weight_paths(model)


def test_normalize_rejects_unpaired_nvfp4_restoring_reshape():
    model = _model(
        [
            _nvfp4_marker(),
            helper.make_node("Reshape", ["weight_dq", "view_shape"], ["view"]),
            helper.make_node("MatMul", ["input", "view"], ["output"]),
        ],
        initializers=[
            _tensor("weight", np.ones((2, 4))),
            _tensor("view_shape", [4, 2], np.int64),
        ],
        inputs=[_value("input")],
        outputs=[_value("output")],
        trt_opset=1,
    )

    with pytest.raises(NotImplementedError, match="restoring Reshape requires a pre-Reshape"):
        normalize_dynamo_weight_paths(model)


@pytest.mark.parametrize("format_name", ["int4", "mxfp8"])
def test_normalize_splits_shared_scale_without_mutating_source(format_name):
    marker_op = "DequantizeLinear" if format_name == "int4" else "TRT_MXFP8DequantizeLinear"
    source_scale = np.asarray([[0.25, 0.5], [0.75, 1.0]], dtype=np.float32)
    initializers = [
        _tensor("weight_a", np.ones((2, 64))),
        _tensor("weight_b", np.ones((2, 64))),
        _tensor("shared_scale", source_scale),
    ]
    nodes = []
    for suffix in ("a", "b"):
        nodes.extend(
            [
                helper.make_node(
                    marker_op,
                    [f"weight_{suffix}", "shared_scale"],
                    [f"weight_{suffix}_dq"],
                    name=f"dequantize_{suffix}",
                    domain="" if format_name == "int4" else "trt",
                    axis=-1,
                    block_size=32,
                ),
                helper.make_node(
                    "MatMul", [f"input_{suffix}", f"weight_{suffix}_dq"], [f"output_{suffix}"]
                ),
            ]
        )
    model = _model(
        nodes,
        initializers=initializers,
        inputs=[_value("input_a", shape=(1, 2)), _value("input_b", shape=(1, 2))],
        outputs=[_value("output_a", shape=(1, 64)), _value("output_b", shape=(1, 64))],
        trt_opset=1 if format_name == "mxfp8" else None,
    )

    normalize_dynamo_weight_paths(model)

    dequantizers = [node for node in model.graph.node if node.op_type == marker_op]
    assert [node.name for node in dequantizers] == [
        f"__modelopt_dynamo_{format_name}__dequantize_{suffix}" for suffix in ("a", "b")
    ]
    split_names = [node.input[1] for node in dequantizers]
    assert len(set(split_names)) == 2
    assert "shared_scale" not in split_names
    tensors = {tensor.name: tensor for tensor in model.graph.initializer}
    np.testing.assert_array_equal(numpy_helper.to_array(tensors["shared_scale"]), source_scale)
    constants = {
        node.output[0]: helper.get_attribute_value(node.attribute[0])
        for node in model.graph.node
        if node.op_type == "Constant"
    }
    for name in split_names:
        if format_name == "int4":
            np.testing.assert_array_equal(
                numpy_helper.to_array(tensors[name]), source_scale.reshape(-1, 1)
            )
        else:
            assert name not in tensors
            np.testing.assert_array_equal(numpy_helper.to_array(constants[name]), source_scale)


@pytest.mark.parametrize("domain", ["", "trt"])
@pytest.mark.parametrize("operand", ["query", "key", "value", "projected_key"])
def test_normalize_leaves_fp8_attention_activation_qdq_intact(domain, operand):
    transposed = operand in {"key", "projected_key"}
    activation_shape = (2, 8, 4) if operand == "value" else (2, 4, 8)
    other_shape = (2, 8, 4) if operand == "query" else (2, 4, 8)
    initializers = [
        _tensor("scale", 0.25),
        helper.make_tensor("zero", TensorProto.FLOAT8E4M3FN, [], [0]),
    ]
    nodes = []
    quantizer_input = "activation"
    if operand == "projected_key":
        initializers.append(_tensor("projection_weight", np.ones((8, 8))))
        nodes.extend(
            [
                helper.make_node("MatMul", ["activation", "projection_weight"], ["projected"]),
                helper.make_node("Identity", ["projected"], ["prepared"]),
            ]
        )
        quantizer_input = "prepared"
    prefix = "TRT_FP8" if domain else ""
    nodes.extend(
        [
            helper.make_node(
                f"{prefix}QuantizeLinear",
                [quantizer_input, "scale", "zero"],
                ["activation_q"],
                domain=domain,
            ),
            helper.make_node(
                f"{prefix}DequantizeLinear",
                ["activation_q", "scale", "zero"],
                ["activation_dq"],
                domain=domain,
            ),
        ]
    )
    activation_output = "activation_dq"
    if transposed:
        nodes.append(
            helper.make_node("Transpose", [activation_output], ["transposed"], perm=[0, 2, 1])
        )
        activation_output = "transposed"
    operands = [activation_output, "other"] if operand == "query" else ["other", activation_output]
    nodes.append(helper.make_node("MatMul", operands, ["output"]))
    model = _model(
        nodes,
        initializers=initializers,
        inputs=[_value("activation", shape=activation_shape), _value("other", shape=other_shape)],
        outputs=[_value("output", shape=(2, 4, 4))],
        trt_opset=1 if domain else None,
    )
    original = model.SerializeToString()

    assert normalize_dynamo_weight_paths(model) is model
    assert model.SerializeToString() == original


def test_int4_packer_ignores_standard_int8_qdq_in_dynamo_graph():
    # An odd first dimension checks that packing keeps the logical shape.
    values = np.arange(-3, 3, dtype=np.float32).reshape(3, 2)
    weight = _tensor("weight", values)
    int4_scale = _tensor("int4_scale", np.ones((3, 1)))
    int8_scale = _tensor("int8_scale", 0.25)
    int8_zero = _tensor("int8_zero", 0, np.int8)
    model = _model(
        [
            helper.make_node(
                "DequantizeLinear",
                ["weight", "int4_scale"],
                ["weight_dq"],
                name="int4_weight_dq",
                axis=1,
                block_size=2,
            ),
            helper.make_node("MatMul", ["input", "weight_dq"], ["matmul_output"], name="matmul"),
            helper.make_node(
                "QuantizeLinear",
                ["matmul_output", "int8_scale", "int8_zero"],
                ["int8_q"],
                name="int8_q",
            ),
            helper.make_node(
                "DequantizeLinear",
                ["int8_q", "int8_scale", "int8_zero"],
                ["output"],
                name="int8_dq",
            ),
        ],
        initializers=[
            weight,
            int4_scale,
            int8_scale,
            int8_zero,
        ],
        inputs=[_value("input", shape=(2, 3))],
        outputs=[_value("output", shape=(2, 2))],
    )

    normalize_dynamo_weight_paths(model)
    INT4QuantExporter.process_model(model)

    packed = next(tensor for tensor in model.graph.initializer if tensor.name == "weight")
    assert packed.data_type == TensorProto.INT4
    assert list(packed.dims) == [3, 2]
    np.testing.assert_array_equal(numpy_helper.to_array(packed), values)

    int8_dq = next(node for node in model.graph.node if node.output[0] == "output")
    assert int8_dq.op_type == "DequantizeLinear" and len(int8_dq.input) == 3
    int4_dq = next(
        node
        for node in model.graph.node
        if node.op_type == "DequantizeLinear" and len(node.input) == 2
    )
    assert next(attr.i for attr in int4_dq.attribute if attr.name == "block_size") == 2


def test_normalize_leaves_standard_int8_conv_weight_qdq_intact():
    model = _model(
        [
            helper.make_node("QuantizeLinear", ["weight", "scale", "zero"], ["weight_q"]),
            helper.make_node("DequantizeLinear", ["weight_q", "scale", "zero"], ["weight_dq"]),
            helper.make_node("Conv", ["input", "weight_dq"], ["output"]),
        ],
        initializers=[
            _tensor("weight", np.ones((4, 3, 1, 1))),
            _tensor("scale", np.ones(4)),
            _tensor("zero", np.zeros(4), np.int8),
        ],
        inputs=[_value("input", shape=(1, 3, 2, 2))],
        outputs=[_value("output", shape=(1, 4, 2, 2))],
    )

    normalize_dynamo_weight_paths(model)

    assert [node.op_type for node in model.graph.node] == [
        "QuantizeLinear",
        "DequantizeLinear",
        "Conv",
    ]


@pytest.mark.parametrize(
    ("domain", "op_type", "name"),
    [
        ("tensorrt", "quantize_op", ""),
        ("", "dynamic_block_quantize_op", ""),
        ("trt", "TRT_FP4QDQ", ""),
        ("trt", "DequantizeLinear", ""),
        ("trt", "UnsupportedQuantize", ""),
        ("custom", "QuantizeLinear", ""),
        ("", "TRT_FP4DynamicQuantize", ""),
        ("", "DequantizeLinear", "__modelopt_dynamo_int4__weight"),
        ("trt", "TRT_MXFP8DequantizeLinear", "__modelopt_dynamo_mxfp8__weight"),
    ],
)
def test_finalize_rejects_unresolved_or_unapproved_operators(domain, op_type, name):
    model = _model(
        [helper.make_node(op_type, ["input"], ["output"], domain=domain, name=name)],
        inputs=[_value("input")],
        outputs=[_value("output")],
        trt_opset=1,
    )

    with pytest.raises(RuntimeError, match="unresolved quantization operators"):
        finalize_dynamo_export(model, 23)


@pytest.mark.parametrize(
    ("domain", "op_type"),
    [
        ("trt", "TRT_FP8QuantizeLinear"),
        ("trt", "TRT_FP4QDQ"),
        ("trt", "TRT_FP4DynamicQuantize"),
        ("custom", "Identity"),
        ("", "QuantizeLinear"),
        ("", "Identity"),
    ],
)
def test_finalize_checks_nested_if_branches_before_mutation(domain, op_type):
    branch = helper.make_graph(
        [helper.make_node(op_type, ["input"], ["branch_output"], domain=domain)],
        "nested_branch",
        [],
        [_value("branch_output")],
    )
    for depth in range(2):
        branch = helper.make_graph(
            [
                helper.make_node(
                    "If",
                    ["condition"],
                    [f"if_output_{depth}"],
                    then_branch=branch,
                    else_branch=branch,
                )
            ],
            f"branch_{depth}",
            [],
            [_value(f"if_output_{depth}")],
        )
    model = _model(
        list(branch.node),
        inputs=[_value("input"), _value("condition", TensorProto.BOOL, ())],
        outputs=list(branch.output),
        trt_opset=1,
    )
    original = model.SerializeToString()
    if domain or op_type != "Identity":
        with pytest.raises(NotImplementedError, match="subgraphs"):
            finalize_dynamo_export(model, 23)
        assert model.SerializeToString() == original
    else:
        assert finalize_dynamo_export(model, 23) is model
        assert [(item.domain, item.version) for item in model.opset_import] == [("", 23)]


def test_finalize_synchronizes_initializer_and_dq_metadata_and_drops_unused_trt_import():
    weight = _tensor("weight", np.ones((2, 4)), np.uint8)
    scale = _tensor("scale", 0.5)
    model = _model(
        [
            helper.make_node("DequantizeLinear", ["weight", "scale"], ["weight_dq"]),
            helper.make_node("Cast", ["weight_dq"], ["weight_half"], to=TensorProto.FLOAT16),
        ],
        initializers=[weight, scale],
        inputs=[_value("weight", TensorProto.FLOAT, (9,))],
        outputs=[_value("weight_half", TensorProto.FLOAT, (9,))],
        value_info=[
            _value("weight", TensorProto.FLOAT, (9,)),
            _value("weight_dq", TensorProto.FLOAT, (9,)),
        ],
        trt_opset=1,
    )

    finalize_dynamo_export(model, 23)

    assert [(item.domain, item.version) for item in model.opset_import] == [("", 23)]
    weight_type = model.graph.input[0].type.tensor_type
    duplicate_weight_type = model.graph.value_info[0].type.tensor_type
    dq_type = model.graph.value_info[1].type.tensor_type
    output_type = model.graph.output[0].type.tensor_type
    assert weight_type.elem_type == TensorProto.UINT8
    assert [dim.dim_value for dim in weight_type.shape.dim] == [2, 4]
    assert duplicate_weight_type.elem_type == TensorProto.UINT8
    assert [dim.dim_value for dim in duplicate_weight_type.shape.dim] == [2, 4]
    assert dq_type.elem_type == TensorProto.FLOAT
    assert [dim.dim_value for dim in dq_type.shape.dim] == [2, 4]
    assert output_type.elem_type == TensorProto.FLOAT16
    assert [dim.dim_value for dim in output_type.shape.dim] == [2, 4]


def test_finalize_keeps_explicit_dq_output_dtype():
    # Opset 23 DQ can output FP16 from an FP32 scale.
    model = _model(
        [
            helper.make_node(
                "DequantizeLinear",
                ["weight", "scale"],
                ["weight_dq"],
                output_dtype=TensorProto.FLOAT16,
            ),
            helper.make_node("Relu", ["weight_dq"], ["output"]),
        ],
        initializers=[_tensor("weight", np.ones((2, 4)), np.uint8), _tensor("scale", 0.5)],
        outputs=[_value("output", TensorProto.FLOAT16)],
        value_info=[_value("weight_dq", TensorProto.FLOAT16)],
    )

    finalize_dynamo_export(model, 23)

    (dq_value,) = (value for value in model.graph.value_info if value.name == "weight_dq")
    assert dq_value.type.tensor_type.elem_type == TensorProto.FLOAT16
    onnx.checker.check_model(model, full_check=True)


@pytest.mark.parametrize(
    ("model_opset", "trt_opset", "message"),
    [
        (24, None, "found 24"),
        (23, None, "TensorRT-domain operators require trt opset 1"),
        (23, 2, "TensorRT-domain operators require trt opset 1"),
    ],
)
def test_finalize_requires_exact_opset_imports(model_opset, trt_opset, message):
    nodes = []
    if model_opset == 23:
        nodes.append(
            helper.make_node("TRT_FP4DynamicQuantize", ["input"], ["output"], domain="trt")
        )
    model = _model(
        nodes,
        inputs=[_value("input")],
        outputs=[_value("output")],
        opset=model_opset,
        trt_opset=trt_opset,
    )

    with pytest.raises(RuntimeError, match=message):
        finalize_dynamo_export(model, 23)


def test_normalize_folds_nvfp4_constant_rotation_subgraph():
    weight = _tensor("weight", np.ones((4, 16), dtype=np.float32))
    scale = _tensor("scale", np.full((4, 16), 0.5, dtype=np.float32))
    model = _model(
        [
            helper.make_node("Mul", ["weight", "scale"], ["rotated"]),
            _nvfp4_marker("rotated", "weight_dq"),
            helper.make_node("Transpose", ["weight_dq"], ["transposed"], perm=[1, 0]),
            helper.make_node("Gemm", ["input", "transposed"], ["output"]),
        ],
        initializers=[weight, scale],
        inputs=[_value("input", shape=(1, 16))],
        outputs=[_value("output", shape=(1, 4))],
        trt_opset=1,
    )

    normalize_dynamo_weight_paths(model)

    assert [node.op_type for node in model.graph.node] == ["TRT_FP4QDQ", "Gemm"]
    marker, gemm = model.graph.node
    assert marker.input[0] == "rotated"
    assert gemm.input[1] == marker.output[0]
    assert any(attr.name == "transB" and attr.i == 1 for attr in gemm.attribute)
    init_names = {init.name for init in model.graph.initializer}
    assert init_names == {"rotated"}
    assert list(model.graph.initializer[0].dims) == [4, 16]
    in_dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim]
    assert in_dims == [1, 16] and out_dims == [1, 4]
    rotated = numpy_helper.to_array(model.graph.initializer[0])
    np.testing.assert_allclose(rotated, np.full((4, 16), 0.5, dtype=np.float32))


def test_normalize_rejects_shared_weight_inside_nvfp4_constant_subgraph():
    weight = _tensor("weight", np.ones((2, 4), dtype=np.float32))
    scale = _tensor("scale", np.full((2, 4), 0.5, dtype=np.float32))
    model = _model(
        [
            helper.make_node("Mul", ["weight", "scale"], ["rotated"]),
            helper.make_node("Identity", ["weight"], ["other_weight_use"]),
            _nvfp4_marker("rotated", "weight_dq"),
            helper.make_node("MatMul", ["input", "weight_dq"], ["output"]),
        ],
        initializers=[weight, scale],
        inputs=[_value("input", shape=(1, 2))],
        outputs=[_value("output", shape=(1, 4))],
        trt_opset=1,
    )

    with pytest.raises(NotImplementedError, match="data input must be a static initializer"):
        normalize_dynamo_weight_paths(model)


def test_normalize_nvfp4_preserves_graph_output_on_post_marker_cast():
    weight = _tensor("weight", np.ones((4, 16), dtype=np.float32))
    model = _model(
        [
            _nvfp4_marker("weight", "weight_dq"),
            helper.make_node("Cast", ["weight_dq"], ["weight_f16_out"], to=TensorProto.FLOAT16),
            helper.make_node("Transpose", ["weight_f16_out"], ["weight_t"], perm=[1, 0]),
            helper.make_node("Gemm", ["input", "weight_t"], ["output"]),
        ],
        initializers=[weight],
        inputs=[_value("input", TensorProto.FLOAT16, shape=(1, 16))],
        outputs=[
            _value("output", TensorProto.FLOAT16, shape=(1, 4)),
            _value("weight_f16_out", TensorProto.FLOAT16, shape=(4, 16)),
        ],
        trt_opset=1,
    )

    normalize_dynamo_weight_paths(model)
    produced_outputs = {out for node in model.graph.node for out in node.output}
    assert "weight_f16_out" in produced_outputs

    packed = NVFP4QuantExporter.process_model(model)
    finalize_dynamo_export(packed, 23)
    onnx.checker.check_model(packed, full_check=True)


def test_normalize_nvfp4_preserves_blocked_public_identity_output():
    weight = _tensor("weight", np.ones((4, 16), dtype=np.float32))
    blocked_shape = _tensor("blocked_shape", [1, 4, 16], np.int64)
    orig_shape = _tensor("orig_shape", [4, 16], np.int64)
    model = _model(
        [
            helper.make_node("Reshape", ["weight", "blocked_shape"], ["blocked"]),
            _nvfp4_marker("blocked", "weight_dq"),
            helper.make_node("Identity", ["weight_dq"], ["public_blocked_id"]),
            helper.make_node("Reshape", ["public_blocked_id", "orig_shape"], ["restored"]),
            helper.make_node("Transpose", ["restored"], ["weight_t"], perm=[1, 0]),
            helper.make_node("Gemm", ["input", "weight_t"], ["output"]),
        ],
        initializers=[weight, blocked_shape, orig_shape],
        inputs=[_value("input", TensorProto.FLOAT16, shape=(1, 16))],
        outputs=[
            _value("output", TensorProto.FLOAT16, shape=(1, 4)),
            _value("public_blocked_id", TensorProto.FLOAT, shape=(1, 4, 16)),
        ],
        value_info=[_value("weight_dq", TensorProto.FLOAT, shape=(1, 4, 16))],
        trt_opset=1,
    )

    normalize_dynamo_weight_paths(model)
    packed = NVFP4QuantExporter.process_model(model)
    finalize_dynamo_export(packed, 23)
    onnx.checker.check_model(packed, full_check=True)

    # Also verify exposing the raw blocked marker output declared as FLOAT16, and public INT4 Identity.
    raw_marker_model = _model(
        [
            helper.make_node("Reshape", ["weight", "blocked_shape"], ["blocked"]),
            _nvfp4_marker("blocked", "public_blocked_dq"),
            helper.make_node("Reshape", ["public_blocked_dq", "orig_shape"], ["restored"]),
            helper.make_node("Transpose", ["restored"], ["weight_t"], perm=[1, 0]),
            helper.make_node("Gemm", ["input", "weight_t"], ["output"]),
        ],
        initializers=[
            _tensor("weight", np.ones((4, 16), dtype=np.float16), np.float16),
            blocked_shape,
            orig_shape,
        ],
        inputs=[_value("input", TensorProto.FLOAT16, shape=(1, 16))],
        outputs=[
            _value("output", TensorProto.FLOAT16, shape=(1, 4)),
            _value("public_blocked_dq", TensorProto.FLOAT16, shape=(1, 4, 16)),
        ],
        trt_opset=1,
    )
    normalize_dynamo_weight_paths(raw_marker_model)
    packed_raw = NVFP4QuantExporter.process_model(raw_marker_model)
    finalize_dynamo_export(packed_raw, 23)
    onnx.checker.check_model(packed_raw, full_check=True)

    int4_id_model = _model(
        [
            helper.make_node(
                "DequantizeLinear",
                ["int4_w", "int4_scale"],
                ["int4_dq"],
                axis=-1,
                block_size=4,
            ),
            helper.make_node("Identity", ["int4_dq"], ["public_int4_id"]),
            helper.make_node("MatMul", ["int4_in", "public_int4_id"], ["int4_out"]),
        ],
        initializers=[
            _tensor("int4_w", np.ones((2, 4), dtype=np.float32)),
            _tensor("int4_scale", np.ones((2, 1), dtype=np.float32)),
        ],
        inputs=[_value("int4_in", TensorProto.FLOAT, shape=(1, 2))],
        outputs=[
            _value("int4_out", TensorProto.FLOAT, shape=(1, 4)),
            _value("public_int4_id", TensorProto.FLOAT, shape=(2, 4)),
        ],
    )
    normalize_dynamo_weight_paths(int4_id_model)
    assert "public_int4_id" in {out for n in int4_id_model.graph.node for out in n.output}


def test_normalize_nvfp4_preserves_public_cast_transposed_matmul_output():
    weight = _tensor("weight", np.ones((4, 16), dtype=np.float32))
    model = _model(
        [
            _nvfp4_marker("weight", "weight_dq"),
            helper.make_node("Cast", ["weight_dq"], ["weight_f16"], to=TensorProto.FLOAT16),
            helper.make_node("Transpose", ["weight_f16"], ["public_weight_t"], perm=[1, 0]),
            helper.make_node("MatMul", ["input", "public_weight_t"], ["output"]),
        ],
        initializers=[weight],
        inputs=[_value("input", TensorProto.FLOAT16, shape=(1, 16))],
        outputs=[
            _value("output", TensorProto.FLOAT16, shape=(1, 4)),
            _value("public_weight_t", TensorProto.FLOAT16, shape=(16, 4)),
        ],
        trt_opset=1,
    )

    normalize_dynamo_weight_paths(model)
    packed = NVFP4QuantExporter.process_model(model)
    finalize_dynamo_export(packed, 23)
    onnx.checker.check_model(packed, full_check=True)
