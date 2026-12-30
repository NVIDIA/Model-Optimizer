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

"""Tests for the pseudo-random activation scales used in autotune candidates."""

import functools
import itertools
import logging
from types import SimpleNamespace

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.calibrate import (
    HistogramCalibrater,
    HistogramCollector,
    MinMaxCalibrater,
)

import modelopt.onnx.quantization.autotune.export_utils as export_utils
import modelopt.onnx.quantization.ort_calibration_per_node as ort_calibration_per_node
from modelopt.onnx.quantization.autotune import QDQAutotuner
from modelopt.onnx.quantization.autotune.common import Config
from modelopt.onnx.quantization.autotune.export_utils import (
    _ACTIVATION_SCALE_RANGE,
    build_activation_scales,
    build_scale_group_map,
    export_qdq_onnx,
)
from modelopt.onnx.quantization.autotune.insertion_points import ResolvedInsertionPoint
from modelopt.onnx.quantization.calib_utils import CalibrationDataProvider
from modelopt.onnx.quantization.int8 import quantize as quantize_int8
from modelopt.onnx.quantization.precision_utils import _convert_to_runtime_precision


def _weight(name, shape, seed):
    rng = np.random.RandomState(seed)
    return numpy_helper.from_array((rng.randn(*shape) * 0.1).astype(np.float32), name)


@pytest.fixture
def model():
    """Conv -> Relu -> MaxPool -> Conv, with the Relu output also feeding a Concat."""
    nodes = [
        helper.make_node("Conv", ["x", "w1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"], name="relu1"),
        helper.make_node(
            "MaxPool", ["r1"], ["p1"], name="pool1", kernel_shape=[2, 2], strides=[2, 2]
        ),
        helper.make_node("Conv", ["p1", "w2"], ["c2"], name="conv2", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c2"], ["r2"], name="relu2"),
        helper.make_node("Concat", ["p1", "r2"], ["cat"], name="concat1", axis=1),
        helper.make_node("Conv", ["cat", "w3"], ["out"], name="conv3", pads=[1, 1, 1, 1]),
    ]
    inits = [
        _weight("w1", (8, 4, 3, 3), 0),
        _weight("w2", (8, 8, 3, 3), 1),
        _weight("w3", (4, 16, 3, 3), 2),
    ]
    graph = helper.make_graph(
        nodes,
        "scales",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 16, 16])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializer=inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


@pytest.fixture
def rearrange_model():
    """Conv1 output feeds Conv3 directly and Conv2 through Reshape -> Transpose."""
    nodes = [
        helper.make_node("Conv", ["x", "w1"], ["a"], name="conv1"),
        helper.make_node("Conv", ["a", "w3"], ["out1"], name="conv3"),
        helper.make_node("Reshape", ["a", "shape"], ["b"], name="reshape1"),
        helper.make_node("Transpose", ["b"], ["c"], name="transpose1", perm=[0, 1, 3, 2]),
        helper.make_node("Conv", ["c", "w2"], ["out2"], name="conv2"),
    ]
    inits = [
        _weight("w1", (8, 4, 1, 1), 0),
        _weight("w2", (4, 8, 1, 1), 1),
        _weight("w3", (4, 8, 1, 1), 2),
        numpy_helper.from_array(np.array([1, 8, 16, 1], dtype=np.int64), "shape"),
    ]
    graph = helper.make_graph(
        nodes,
        "rearrange",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4, 4])],
        [
            helper.make_tensor_value_info("out1", TensorProto.FLOAT, [1, 4, 4, 4]),
            helper.make_tensor_value_info("out2", TensorProto.FLOAT, [1, 4, 1, 16]),
        ],
        initializer=inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def _points(model, specs):
    graph = gs.import_onnx(model)
    graph.toposort()
    index = {node.name: i for i, node in enumerate(graph.nodes)}
    return {
        ResolvedInsertionPoint(tensor_name=tensor, node_index=index[node], input_index=inp)
        for node, inp, tensor in specs
    }


def _activation_scales(model):
    inits = {i.name: i for i in model.graph.initializer}
    return {
        node.input[0]: float(np.asarray(numpy_helper.to_array(inits[node.input[1]])).flatten()[0])
        for node in model.graph.node
        if node.op_type == "QuantizeLinear" and node.input[0] not in inits
    }


def test_groups_get_their_own_scale(model):
    """Tensors share a scale exactly when they are in one group."""
    graph = gs.import_onnx(model)
    graph.toposort()
    quantized = {"x", "c1", "r1", "p1", "c2", "r2", "cat", "out"}
    groups = build_scale_group_map(graph, quantized)
    scales = build_activation_scales(quantized, groups)
    low, high = _ACTIVATION_SCALE_RANGE
    assert all(low <= value <= high for value in scales.values())
    for a in quantized:
        for b in quantized:
            same_group = groups.get(a, a) == groups.get(b, b)
            assert (scales[a] == scales[b]) == same_group


@pytest.mark.parametrize(("bfloat16", "count"), [(False, 3000), (True, 1500)])
def test_distinct_groups_never_share_a_scale(bfloat16, count):
    """Hashed scales of unrelated groups collide once rounded to 16 bits; they must not."""
    scales = build_activation_scales({f"t{i}" for i in range(count)}, {}, bfloat16=bfloat16)
    values = np.array(list(scales.values()), dtype=np.float32)
    low, high = _ACTIVATION_SCALE_RANGE
    assert len(set(values.tolist())) == count
    assert np.all((values >= low * 0.99) & (values <= high))
    if bfloat16:
        assert np.all(values.view(np.uint32) & 0xFFFF == 0)
    else:
        assert np.array_equal(values.astype(np.float16).astype(np.float32), values)


@pytest.mark.parametrize(
    ("scale_type", "groups"),
    [(TensorProto.FLOAT16, 3000), (TensorProto.BFLOAT16, 1500)],
    ids=["float16", "bfloat16"],
)
def test_fp8_scales_stay_distinct_after_conversion(scale_type, groups):
    """int8_to_fp8 rescales by 448/127 in the scale dtype, which merges some adjacent grid values."""
    dtype = helper.tensor_dtype_to_np_dtype(scale_type)
    scales = build_activation_scales(
        {f"t{i}" for i in range(groups)},
        {},
        bfloat16=scale_type == TensorProto.BFLOAT16,
        fp8=True,
    )
    stored = np.array(list(scales.values())).astype(dtype)
    converted = ((stored * 448.0) / 127.0).astype(dtype)
    assert len(set(converted.view(np.uint16).tolist())) == len(scales)


def _names_merged_by_fp8_rescale(scale_type):
    """First two tensor names whose hashed scales differ but are equal after the FP8 rescale."""
    bfloat16 = scale_type == TensorProto.BFLOAT16
    dtype = helper.tensor_dtype_to_np_dtype(scale_type)
    first_by_converted = {}
    for i in itertools.count():
        name = f"t{i}"
        bits = export_utils._to_grid(export_utils._hashed_scale(name), bfloat16)
        scale = np.array([bits], dtype=np.uint16).view(dtype)
        converted = int(((scale * 448.0) / 127.0).astype(dtype).view(np.uint16)[0])
        other, other_bits = first_by_converted.setdefault(converted, (name, bits))
        if other_bits != bits:
            return other, name


@pytest.mark.parametrize(
    ("scale_type", "high_precision_dtype", "default_dq_dtype"),
    [(TensorProto.FLOAT16, "fp16", "float16"), (TensorProto.BFLOAT16, "bf16", "bfloat16")],
    ids=["float16", "bfloat16"],
)
def test_fp8_export_keeps_converted_scales_distinct(
    scale_type, high_precision_dtype, default_dq_dtype
):
    """Groups whose scales int8_to_fp8 would merge keep distinct scales in the exported candidate."""
    a, b = _names_merged_by_fp8_rescale(scale_type)
    graph = helper.make_graph(
        [
            helper.make_node("Relu", ["x"], [a], name="relu"),
            helper.make_node("Sigmoid", ["x"], [b], name="sigmoid"),
            helper.make_node("Add", [a, b], ["y"], name="add"),
        ],
        "fp8_pair",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    # The Config and the precision conversion that quantize(autotune=...) uses for FP8.
    exported = export_qdq_onnx(
        model,
        _points(model, [("add", 0, a), ("add", 1, b)]),
        Config(default_quant_type="fp8", default_dq_dtype=default_dq_dtype),
        needs_fp8_conversion=True,
        model_transform=functools.partial(
            _convert_to_runtime_precision,
            quantize_mode="fp8",
            high_precision_dtype=high_precision_dtype,
        ),
    )
    inits = {i.name: i for i in exported.graph.initializer}
    quantize_nodes = [n for n in exported.graph.node if n.op_type == "QuantizeLinear"]
    assert {inits[n.input[1]].data_type for n in quantize_nodes} == {scale_type}
    assert {inits[n.input[2]].data_type for n in quantize_nodes} == {TensorProto.FLOAT8E4M3FN}
    scales = _activation_scales(exported)
    assert scales[a] != scales[b]


def test_more_groups_than_scales_stay_in_range():
    scales = build_activation_scales({f"t{i}" for i in range(2000)}, {}, bfloat16=True)
    low, high = _ACTIVATION_SCALE_RANGE
    assert all(low * 0.99 <= value <= high for value in scales.values())


@pytest.mark.parametrize("fp8", [False, True])
def test_warns_when_groups_exceed_distinct_scales(caplog, fp8):
    """1,600 bfloat16 groups fit the 1,711 grid values but not the 1,523 left after the FP8 rescale."""
    caplog.set_level(logging.WARNING, logger="modelopt.onnx")
    build_activation_scales({f"t{i}" for i in range(1600)}, {}, bfloat16=True, fp8=fp8)
    assert ("1600 activation scale groups exceed" in caplog.text) == fp8


def test_scale_is_stable_across_candidates(model):
    """A tensor keeps its scale when unrelated insertion points change, absent hash collisions."""
    common = ("conv3", 0, "cat")
    a = _activation_scales(
        export_qdq_onnx(model, _points(model, [common, ("conv1", 0, "x")]), Config())
    )
    b = _activation_scales(export_qdq_onnx(model, _points(model, [common]), Config()))
    assert a["cat"] == b["cat"]


def test_concat_does_not_share_with_unquantized_inputs(model):
    graph = gs.import_onnx(model)
    graph.toposort()
    assert build_scale_group_map(graph, {"cat"}) == {"cat": "cat"}
    assert build_scale_group_map(graph, {"p1", "r2"}) == {"p1": "p1", "r2": "r2"}


def test_maxpool_does_not_share(model):
    """MaxPool changes the value distribution, so the two sides are calibrated apart."""
    scales = _activation_scales(
        export_qdq_onnx(model, _points(model, [("pool1", 0, "r1"), ("conv2", 0, "p1")]), Config())
    )
    assert scales["r1"] != scales["p1"]


def test_concat_shares_scale_with_its_quantized_inputs(model):
    scales = _activation_scales(
        export_qdq_onnx(model, _points(model, [("conv2", 0, "p1"), ("conv3", 0, "cat")]), Config())
    )
    assert scales["p1"] == scales["cat"]


def test_rearrange_chain_shares_scale_through_unquantized_tensor(rearrange_model):
    """Reshape -> Transpose only reorder values, so both ends share a scale without Q/DQ on b."""
    points = _points(rearrange_model, [("conv3", 0, "a"), ("conv2", 0, "c")])
    scales = _activation_scales(export_qdq_onnx(rearrange_model, points, Config()))
    assert set(scales) == {"a", "c"}
    assert scales["a"] == scales["c"]


def test_rearrange_shape_input_is_not_grouped(rearrange_model):
    graph = gs.import_onnx(rearrange_model)
    graph.toposort()
    groups = build_scale_group_map(graph, {"a", "c", "shape"})
    assert groups["a"] == groups["c"]
    assert groups["shape"] != groups["a"]


def _graph(nodes, inputs, outputs, initializer=()):
    """Return the graphsurgeon graph of float tensors ``inputs``/``outputs`` ({name: shape})."""
    return gs.import_onnx(
        helper.make_model(
            helper.make_graph(
                nodes,
                "groups",
                [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in inputs.items()],
                [
                    helper.make_tensor_value_info(n, TensorProto.FLOAT, s)
                    for n, s in outputs.items()
                ],
                initializer=list(initializer),
            ),
            opset_imports=[helper.make_opsetid("", 13)],
        )
    )


def test_concat_input_leaves_its_rearrange_chain():
    """Concat elimination widens the range of a Concat input, not of its rearrange neighbors.

    ``b`` is a Transpose of ``a``, a Reshape source of ``e`` and a Concat input. The quantized
    model gives ``b`` the scale of its Concat group, while ``a`` and ``e`` keep the range they
    share. ``f`` rearranges the output of the only Concat in the group, which holds every value
    of the group, so ``f`` shares the group's scale.
    """
    shape = [1, 4, 4, 4]
    nodes = [
        helper.make_node("Transpose", ["a"], ["b"], name="transpose1", perm=[0, 1, 3, 2]),
        helper.make_node("Reshape", ["b", "shape"], ["e"], name="reshape1"),
        helper.make_node("Concat", ["b", "d"], ["cat"], name="concat1", axis=1),
        helper.make_node("Transpose", ["cat"], ["f"], name="transpose2", perm=[0, 1, 3, 2]),
    ]
    graph = _graph(
        nodes,
        {"a": shape, "d": shape},
        {"e": shape, "f": [1, 8, 4, 4]},
        [numpy_helper.from_array(np.array(shape, dtype=np.int64), "shape")],
    )
    groups = build_scale_group_map(graph, {"a", "b", "d", "cat", "e", "f"})
    assert groups["b"] == groups["d"] == groups["cat"] == groups["f"]
    assert groups["a"] == groups["e"]
    assert groups["a"] != groups["b"]


def test_concats_sharing_an_input_leave_their_output_rearrange_chains():
    """Concats sharing ``b`` form one group, whose range exceeds that of either output.

    ``f`` rearranges ``cat1`` and keeps the range of ``cat1`` alone in the quantized model.
    """
    shape = [1, 4, 4, 4]
    nodes = [
        helper.make_node("Concat", ["b", "d"], ["cat1"], name="concat1", axis=1),
        helper.make_node("Transpose", ["cat1"], ["f"], name="transpose1", perm=[0, 1, 3, 2]),
        helper.make_node("Concat", ["b", "e"], ["cat2"], name="concat2", axis=1),
        helper.make_node("Relu", ["cat2"], ["g"], name="relu1"),
    ]
    graph = _graph(
        nodes, {"b": shape, "d": shape, "e": shape}, {"f": [1, 8, 4, 4], "g": [1, 8, 4, 4]}
    )
    groups = build_scale_group_map(graph, {"b", "d", "e", "cat1", "cat2", "f"})
    assert groups["b"] == groups["d"] == groups["e"] == groups["cat1"] == groups["cat2"]
    assert groups["f"] != groups["cat1"]


def test_concats_joined_by_an_input_without_qdq_share_a_scale():
    """``b`` has no Q/DQ, but the quantized Concats read it, so their groups join through it."""
    shape = [1, 4, 4, 4]
    nodes = [
        helper.make_node("Concat", ["a", "b"], ["x"], name="concat1", axis=1),
        helper.make_node("Concat", ["b", "c"], ["y"], name="concat2", axis=1),
        helper.make_node("Add", ["x", "y"], ["s"], name="add1"),
    ]
    graph = _graph(nodes, {"a": shape, "b": shape, "c": shape}, {"s": [1, 8, 4, 4]})
    groups = build_scale_group_map(graph, {"x", "y"})
    assert groups["x"] == groups["y"]


def _concat_add_model(shared_input):
    """Convs make a, b, c, d of different ranges; Add(Concat(a, b), Concat(b or d, c))."""
    nodes = [
        helper.make_node("Conv", ["inp", f"w_{name}"], [name], name=f"conv_{name}")
        for name in "abcd"
    ]
    nodes += [
        helper.make_node("Concat", ["a", "b"], ["x"], name="concat1", axis=1),
        helper.make_node(
            "Concat", ["b" if shared_input else "d", "c"], ["y"], name="concat2", axis=1
        ),
        helper.make_node("Add", ["x", "y"], ["s"], name="add1"),
    ]
    rng = np.random.RandomState(0)
    inits = [
        numpy_helper.from_array((rng.randn(4, 4, 1, 1) * scale).astype(np.float32), f"w_{name}")
        for name, scale in zip("abcd", (1.0, 3.0, 10.0, 0.3))
    ]
    graph = helper.make_graph(
        nodes,
        "concat_add",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4, 4, 4])],
        [helper.make_tensor_value_info("s", TensorProto.FLOAT, [1, 8, 4, 4])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    return model


def _candidate_and_calibrated_scales(
    model,
    points,
    calibration_method,
    tmp_path,
    monkeypatch,
    nodes_to_quantize=None,
    nodes_to_exclude=None,
    calibrate_per_node=False,
):
    """Activation scales of the candidate and of the model calibrated for the same ``points``.

    The quantizer gets what get_ort_quantization_config derives, as ``quantize(autotune=...)``
    passes it, with the caller's ``nodes_to_quantize`` and ``nodes_to_exclude``; the candidate
    gets the Config ``quantize()`` gives Autotune for them.
    """
    config = Config(
        concat_elimination=not calibrate_per_node,
        final_nodes_to_quantize=nodes_to_quantize,
        final_nodes_to_exclude=nodes_to_exclude,
    )
    candidate = _activation_scales(export_qdq_onnx(model, points, config))
    autotuner = QDQAutotuner(model)
    autotuner.initialize(Config())
    monkeypatch.setattr(autotuner, "get_resolved_insertion_points", lambda best=False: set(points))
    nodes, op_types, no_quantize_inputs, output_quant_ops = autotuner.get_ort_quantization_config()
    path = str(tmp_path / "model.onnx")
    onnx.save(model, path)
    # Per-node calibration runs every node in its own session for every sample; one is enough.
    samples = 1 if calibrate_per_node else 16
    calibration_data = {"inp": np.random.RandomState(1).randn(samples, 4, 4, 4).astype(np.float32)}
    calibrated = quantize_int8(
        onnx_path=path,
        calibration_method=calibration_method,
        calibration_data_reader=CalibrationDataProvider(path, calibration_data),
        calibration_eps=["cpu"],
        op_types_to_quantize=op_types,
        nodes_to_quantize=nodes_to_quantize or nodes,
        nodes_to_exclude=list(nodes_to_exclude or []),
        high_precision_dtype="fp32",
        calibrate_per_node=calibrate_per_node,
        autotune=True,
        no_quantize_inputs=no_quantize_inputs,
        op_types_needing_output_quant=output_quant_ops,
    )
    return candidate, _activation_scales(calibrated)


@pytest.mark.parametrize("calibration_method", ["max", "entropy"])
@pytest.mark.parametrize("shared_input", [True, False])
def test_candidate_scale_sharing_matches_the_calibrated_model(
    tmp_path, monkeypatch, calibration_method, shared_input
):
    """Q/DQ on the two Add inputs only: x and y share a scale exactly when the Concats share b."""
    model = _concat_add_model(shared_input)
    points = _points(model, [("add1", 0, "x"), ("add1", 1, "y")])
    candidate, calibrated = _candidate_and_calibrated_scales(
        model, points, calibration_method, tmp_path, monkeypatch
    )
    assert set(calibrated) == {"x", "y"}
    assert (calibrated["x"] == calibrated["y"]) is shared_input
    assert (candidate["x"] == candidate["y"]) is shared_input


@pytest.mark.parametrize("calibration_method", ["max", "entropy"])
@pytest.mark.parametrize(
    ("nodes_to_quantize", "nodes_to_exclude"),
    [
        (None, ["concat1", "concat2"]),
        (["add1"], None),
        (["add1", "concat1", "concat2"], ["concat1", "concat2"]),
    ],
    ids=["both_concats_excluded", "only_add_given", "concats_given_and_excluded"],
)
def test_candidate_scale_sharing_follows_the_final_node_selection(
    tmp_path, monkeypatch, calibration_method, nodes_to_quantize, nodes_to_exclude
):
    """Q/DQ on the two Add inputs, but neither Concat is quantized in the end.

    No quantized node reads b then, so x and y keep separate scales although the Concats share b.
    """
    model = _concat_add_model(shared_input=True)
    points = _points(model, [("add1", 0, "x"), ("add1", 1, "y")])
    candidate, calibrated = _candidate_and_calibrated_scales(
        model,
        points,
        calibration_method,
        tmp_path,
        monkeypatch,
        nodes_to_quantize=nodes_to_quantize,
        nodes_to_exclude=nodes_to_exclude,
    )
    assert set(calibrated) == {"x", "y"}
    assert calibrated["x"] != calibrated["y"]
    assert candidate["x"] != candidate["y"]


def _restore_ort_calibration_after_test(monkeypatch):
    """Per-node calibration patches ORT's calibrators for the whole process; undo it afterwards."""
    patched = {
        MinMaxCalibrater: ("augment_graph", "collect_data", "compute_data", "merge_range"),
        HistogramCalibrater: ("augment_graph", "collect_data"),
        HistogramCollector: ("collect", "collect_value", "collect_absolute_value"),
    }
    for cls, names in patched.items():
        for name in names:
            monkeypatch.setattr(cls, name, getattr(cls, name))


@pytest.mark.parametrize("calibration_method", ["max", "entropy"])
def test_per_node_calibration_shares_no_concat_scale(tmp_path, monkeypatch, calibration_method):
    """Per-node calibration ranges x and y on their own although the Concats share b."""
    _restore_ort_calibration_after_test(monkeypatch)
    # Per-node calibration collects garbage after every node and sample, which is most of its
    # run time here; skipping it changes no range.
    monkeypatch.setattr(ort_calibration_per_node, "gc", SimpleNamespace(collect=lambda *args: 0))
    model = _concat_add_model(shared_input=True)
    points = _points(model, [("add1", 0, "x"), ("add1", 1, "y")])
    candidate, calibrated = _candidate_and_calibrated_scales(
        model, points, calibration_method, tmp_path, monkeypatch, calibrate_per_node=True
    )
    assert set(calibrated) == {"x", "y"}
    assert calibrated["x"] != calibrated["y"]
    assert candidate["x"] != candidate["y"]


@pytest.mark.parametrize("calibration_method", ["max", "entropy"])
def test_concat_read_only_without_qdq_forms_no_group(tmp_path, monkeypatch, calibration_method):
    """The candidate puts Q/DQ on t and u only before their Convs, not before the Concat or Add.

    The quantizer then quantizes neither the Concat nor the Add, so t and u keep separate scales.
    """
    nodes = [
        helper.make_node("Conv", ["inp", f"w_{name}"], [name], name=f"conv_{name}")
        for name in "tuv"
    ]
    nodes += [
        helper.make_node("Conv", [src, f"w_{dst}"], [dst], name=f"conv_{dst}")
        for src, dst in (("t", "x"), ("u", "y"), ("v", "z"))
    ]
    nodes += [
        helper.make_node("Concat", ["t", "u"], ["cat"], name="concat1", axis=1),
        helper.make_node("Add", ["cat", "v"], ["s"], name="add1"),
    ]
    rng = np.random.RandomState(0)
    shapes = {"t": (4, 4), "u": (4, 4), "v": (8, 4), "x": (4, 4), "y": (4, 4), "z": (4, 8)}
    scales = {"t": 1.0, "u": 3.0, "v": 10.0, "x": 1.0, "y": 1.0, "z": 1.0}
    inits = [
        numpy_helper.from_array(
            (rng.randn(*shapes[name], 1, 1) * scales[name]).astype(np.float32), f"w_{name}"
        )
        for name in shapes
    ]
    outputs = {"x": 4, "y": 4, "z": 4, "s": 8}
    graph = helper.make_graph(
        nodes,
        "concat_without_qdq",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4, 4, 4])],
        [
            helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, c, 4, 4])
            for n, c in outputs.items()
        ],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    points = _points(model, [("conv_x", 0, "t"), ("conv_y", 0, "u"), ("conv_z", 0, "v")])
    candidate, calibrated = _candidate_and_calibrated_scales(
        model, points, calibration_method, tmp_path, monkeypatch
    )
    assert calibrated["t"] != calibrated["u"]
    assert candidate["t"] != candidate["u"]


def test_out_of_range_insertion_point_is_reported(model):
    points = {ResolvedInsertionPoint(tensor_name="p1", node_index=99, input_index=0)}
    with pytest.raises(IndexError, match="Node index out of range: 99"):
        export_qdq_onnx(model, points, Config())


def test_concat_keeps_separate_scales_without_concat_elimination(model):
    points = _points(model, [("conv2", 0, "p1"), ("conv3", 0, "cat")])
    scales = _activation_scales(export_qdq_onnx(model, points, Config(concat_elimination=False)))
    assert scales["p1"] != scales["cat"]


def test_rearrange_chains_join_concat_members_without_concat_elimination():
    """Without the pass no Concat group forms, so Concat members keep their rearrange chains."""
    shape = [1, 4, 4, 4]
    nodes = [
        helper.make_node("Transpose", ["a"], ["b"], name="transpose1", perm=[0, 1, 3, 2]),
        helper.make_node("Concat", ["b", "d"], ["cat"], name="concat1", axis=1),
        helper.make_node("Transpose", ["cat"], ["f"], name="transpose2", perm=[0, 1, 3, 2]),
    ]
    graph = _graph(nodes, {"a": shape, "d": shape}, {"f": [1, 8, 4, 4]})
    groups = build_scale_group_map(graph, {"a", "b", "d", "cat", "f"}, concat_elimination=False)
    assert groups["a"] == groups["b"]
    assert groups["cat"] == groups["f"]
    assert len({groups["b"], groups["d"], groups["cat"]}) == 3


def test_flag_off_restores_the_uniform_scale(model):
    points = _points(model, [("pool1", 0, "r1"), ("conv2", 0, "p1"), ("conv3", 0, "cat")])
    config = Config(use_varied_activation_scales=False)
    scales = _activation_scales(export_qdq_onnx(model, points, config))
    assert scales
    assert all(value == pytest.approx(config.default_q_scale) for value in scales.values())


def test_weights_keep_the_default_scale(model):
    config = Config()
    points = _points(model, [("conv1", 0, "x"), ("conv1", 1, "w1")])
    exported = export_qdq_onnx(model, points, config)
    inits = {i.name: i for i in exported.graph.initializer}
    weight_scales = [
        float(np.asarray(numpy_helper.to_array(inits[node.input[1]])).flatten()[0])
        for node in exported.graph.node
        if node.op_type == "QuantizeLinear" and node.input[0] in inits
    ]
    assert weight_scales
    assert all(value == pytest.approx(config.default_q_scale) for value in weight_scales)
    activations = _activation_scales(exported).values()
    assert all(value != pytest.approx(config.default_q_scale) for value in activations)
