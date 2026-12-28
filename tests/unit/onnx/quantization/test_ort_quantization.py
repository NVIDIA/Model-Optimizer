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

"""Tests for ONNX Runtime histogram quantization patches."""

from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.calibrate import (
    CalibrationDataReader,
    CalibrationMethod,
    HistogramCollector,
    TensorData,
    TensorsData,
)

from modelopt.onnx.quantization import ort_calibration_per_node, ort_patches
from modelopt.onnx.quantization.ort_calibration import (
    _collect_value,
    _prepare_histogram_data,
    _restore_histogram_calibration_dtypes,
)
from modelopt.onnx.quantization.ort_calibration_per_node import (
    _collect_value_histogram_collector_single_node_calibration,
)
from modelopt.onnx.quantization.ort_patches import patch_ort_modules
from modelopt.onnx.quantization.ort_quantization import (
    _adjust_tensor_ranges,
    _compute_scale_zp,
    _quantize_static,
)


def test_patch_composition_uses_capability_owners(monkeypatch):
    patch_targets = (
        (
            ort_patches.MinMaxCalibrater,
            ("augment_graph", "collect_data", "compute_data", "merge_range"),
        ),
        (ort_patches.HistogramCalibrater, ("augment_graph", "collect_data")),
        (
            ort_patches.HistogramCollector,
            ("collect", "collect_value", "collect_absolute_value"),
        ),
        (ort_patches.calibrate, ("create_calibrator",)),
        (
            ort_patches.CalibraterBase,
            ("__init__", "create_inference_session", "select_tensors_to_calibrate"),
        ),
        (ort_patches.QDQQuantizer, ("check_opset_version", "_make_scale_zp_initializers")),
        (ort_patches.BaseQuantizer, ("adjust_tensor_ranges",)),
        (ort_patches.qdq_quantizer, ("compute_scale_zp",)),
    )
    for owner, attributes in patch_targets:
        for attribute in attributes:
            monkeypatch.setattr(owner, attribute, getattr(owner, attribute, None), raising=False)

    patch_ort_modules(False)
    assert HistogramCollector.collect_value is _collect_value

    patch_ort_modules(True)
    assert (
        HistogramCollector.collect_value
        is _collect_value_histogram_collector_single_node_calibration
    )


def test_compute_scale_zp_fp16_overflow_fallback():
    zero_point, scale = _compute_scale_zp(
        np.array(-65504, dtype=np.float16),
        np.array(65504, dtype=np.float16),
        np.array(-128, dtype=np.int8),
        np.array(127, dtype=np.int8),
        symmetric=True,
    )

    assert zero_point.dtype == np.int8
    assert zero_point == 0
    assert scale.dtype == np.float16
    assert scale == np.float16(514)


def test_quantize_static_fp16_high_range_scale(tmp_path):
    class HighRangeDataReader(CalibrationDataReader):
        def __init__(self):
            self.rewind()

        def get_next(self):
            return next(self.data, None)

        def rewind(self):
            values = np.array([[-65504, 65504, -32752, 32752]], dtype=np.float16)
            self.data = iter([{"input": values}])

    model_path = tmp_path / "model.onnx"
    output_path = tmp_path / "model.quant.onnx"
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weight"], ["output"], name="matmul")],
        "fp16_high_range",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT16, [1, 4])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, 4])],
        [numpy_helper.from_array(np.eye(4, dtype=np.float16), name="weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = min(model.ir_version, 10)
    onnx.save(model, model_path)

    patch_ort_modules(False)
    _quantize_static(
        model_path,
        output_path,
        HighRangeDataReader(),
        nodes_to_quantize=["matmul"],
        op_types_to_quantize=["MatMul"],
        calibrate_method=CalibrationMethod.Entropy,
        extra_options={
            "ExecutionProviders": ["CPUExecutionProvider"],
            "ActivationSymmetric": True,
            "AddQDQPairToWeight": True,
        },
    )

    quantized_model = onnx.load(output_path)
    initializers = {
        initializer.name: initializer for initializer in quantized_model.graph.initializer
    }
    scale_initializers = [
        initializers[node.input[1]]
        for node in quantized_model.graph.node
        if node.op_type in {"QuantizeLinear", "DequantizeLinear"} and node.input[1] in initializers
    ]
    assert scale_initializers
    assert {initializer.data_type for initializer in scale_initializers} == {TensorProto.FLOAT16}
    assert all(
        np.isfinite(numpy_helper.to_array(initializer)).all() for initializer in scale_initializers
    )
    ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize(
    "collect_value",
    [
        _collect_value,
        _collect_value_histogram_collector_single_node_calibration,
    ],
)
def test_collect_value_fp16_narrow_range(collect_value):
    collector = HistogramCollector(
        method="entropy",
        symmetric=False,
        num_bins=128,
        num_quantized_bins=128,
        percentile=None,
        scenario="same",
    )
    activations = np.zeros(1000, dtype=np.float16)
    for activation_max in (1e-6, 1e-6, 2e-6):
        activations[0] = np.float16(activation_max)
        collect_value(collector, {"narrow_fp16_tensor": [activations]})

    hist, edges, _, _, threshold = collector.histogram_dict["narrow_fp16_tensor"]
    assert hist.sum() == 3 * activations.size
    assert len(hist) > collector.num_bins
    assert edges.dtype == np.float32
    assert np.all(np.diff(edges) > 0), "fp16 bin edges are not strictly increasing"
    assert np.asarray(threshold).dtype.itemsize >= np.dtype(np.float32).itemsize

    tensors_range = TensorsData(CalibrationMethod.Entropy, collector.compute_collection_result())
    _restore_histogram_calibration_dtypes(collector, tensors_range)
    tensor_range = tensors_range["narrow_fp16_tensor"]
    assert tensor_range.lowest.dtype == np.float16
    assert tensor_range.highest.dtype == np.float16
    assert tensor_range.bins.dtype == np.float32


def test_restore_histogram_calibration_dtypes_clamps_fp16():
    collector = HistogramCollector(
        method="distribution",
        symmetric=False,
        num_bins=512,
        num_quantized_bins=128,
        percentile=None,
        scenario="same",
    )
    _prepare_histogram_data(collector, "tensor", np.array([], dtype=np.float16))
    _prepare_histogram_data(collector, "missing_tensor", np.array([], dtype=np.float16))

    fp32_max = np.finfo(np.float32).max
    tensor_data = TensorData(
        lowest=np.float32(-fp32_max),
        highest=np.float32(fp32_max),
        avg=np.float32(fp32_max),
        std=np.float32(fp32_max),
        hist=np.array([1]),
        hist_edges=np.array([-1, 1], dtype=np.float32),
    )
    tensors_range = TensorsData(CalibrationMethod.Distribution, {"tensor": tensor_data})

    _restore_histogram_calibration_dtypes(collector, tensors_range)

    fp16_limits = np.finfo(np.float16)
    tensor_range = tensors_range["tensor"]
    assert tensor_range.lowest == fp16_limits.min
    assert tensor_range.highest == fp16_limits.max
    assert tensor_range.avg == fp16_limits.max
    assert tensor_range.std == fp16_limits.max
    assert tensor_range.hist_edges.dtype == np.float32
    assert "missing_tensor" not in tensors_range


def _snapshot_ort_patch_targets(monkeypatch):
    """Save current ORT class/module attributes so monkeypatch restores them on teardown."""
    patch_targets = (
        (
            ort_patches.MinMaxCalibrater,
            ("augment_graph", "collect_data", "compute_data", "merge_range"),
        ),
        (ort_patches.HistogramCalibrater, ("augment_graph", "collect_data")),
        (
            ort_patches.HistogramCollector,
            ("collect", "collect_value", "collect_absolute_value"),
        ),
        (ort_patches.calibrate, ("create_calibrator",)),
        (
            ort_patches.CalibraterBase,
            ("__init__", "create_inference_session", "select_tensors_to_calibrate"),
        ),
        (ort_patches.QDQQuantizer, ("check_opset_version", "_make_scale_zp_initializers")),
        (ort_patches.BaseQuantizer, ("adjust_tensor_ranges",)),
        (ort_patches.qdq_quantizer, ("compute_scale_zp",)),
    )
    for owner, attributes in patch_targets:
        for attribute in attributes:
            monkeypatch.setattr(owner, attribute, getattr(owner, attribute, None), raising=False)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_adjust_tensor_ranges_preserves_dtype(dtype):
    """Check all replacement bounds and Softmax statistics.

    Args:
        dtype: Calibrated floating-point type.

    Returns:
        None.

    Raises:
        AssertionError: If an adjusted value or dtype is incorrect.
    """
    softmax = helper.make_node("Softmax", ["logits"], ["probs"])
    ranges = {
        "logits": TensorData(lowest=dtype(np.nan), highest=dtype(2)),
        "probs": TensorData(lowest=dtype(0.2), highest=dtype(0.8)),
    }
    quantizer = SimpleNamespace(
        model=SimpleNamespace(nodes=lambda: [softmax]), tensors_range=ranges
    )

    _adjust_tensor_ranges(quantizer)

    probs = ranges["probs"]
    assert probs.range_value == (0, 1)
    assert probs.avg_std == (0, 1)
    assert ranges["logits"].range_value == (0, 448)
    for value in (*probs.range_value, *probs.avg_std, *ranges["logits"].range_value):
        assert value.dtype == dtype


class _TwoBatchReader(CalibrationDataReader):
    def __init__(self, batches):
        self._batches = batches
        self.rewind()

    def get_next(self):
        batch = next(self._iter, None)
        return dict(batch) if batch is not None else None

    def rewind(self):
        self._iter = iter(self._batches)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("method", [CalibrationMethod.Entropy, CalibrationMethod.MinMax])
def test_quantize_static_softmax_scale(tmp_path, monkeypatch, dtype, method):
    """Check that the quantized Softmax output loads and runs on CPU.

    Args:
        tmp_path: Directory for the quantized model.
        monkeypatch: Fixture that restores the ORT patches.
        dtype: Floating-point type of the input model.
        method: Calibration method.

    Returns:
        None.

    Raises:
        AssertionError: If scales have the wrong type or inference is nonfinite.
    """
    tensor_type = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w1"], ["logits"], name="mm1"),
            helper.make_node("Softmax", ["logits"], ["probs"], name="softmax"),
            helper.make_node("MatMul", ["probs", "w2"], ["y"], name="mm2"),
        ],
        "softmax_matmul",
        [helper.make_tensor_value_info("x", tensor_type, [2, 4])],
        [helper.make_tensor_value_info("y", tensor_type, [2, 4])],
        [numpy_helper.from_array(np.eye(4, dtype=dtype), name) for name in ("w1", "w2")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    model.ir_version = 10
    inputs = {"x": np.arange(8, dtype=dtype).reshape(2, 4)}
    output_path = tmp_path / "model.quant.onnx"
    _snapshot_ort_patch_targets(monkeypatch)
    patch_ort_modules(False)
    _quantize_static(
        model,
        output_path,
        _TwoBatchReader([inputs]),
        nodes_to_quantize=["mm1", "mm2"],
        op_types_to_quantize=["MatMul"],
        calibrate_method=method,
        extra_options={"ExecutionProviders": ["CPUExecutionProvider"]},
    )

    quantized = onnx.load(output_path)
    assert any(
        node.op_type == "QuantizeLinear" and node.input[:2] == ["probs", "probs_scale"]
        for node in quantized.graph.node
    )
    scales = {i.name: i.data_type for i in quantized.graph.initializer if i.name.endswith("_scale")}
    assert scales["probs_scale"] == tensor_type
    assert set(scales.values()) == {tensor_type}
    onnx.checker.check_model(quantized, full_check=True)
    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    assert np.isfinite(session.run(None, inputs)[0]).all()


@pytest.mark.parametrize(
    ("calibrate_method", "calib_extra", "num_batches"),
    [
        (CalibrationMethod.MinMax, {"CalibTensorRangeSymmetric": True}, 1),
        (
            CalibrationMethod.MinMax,
            {
                "CalibTensorRangeSymmetric": False,
                "CalibMovingAverage": True,
                "CalibMovingAverageConstant": 0.25,
            },
            2,
        ),
        (CalibrationMethod.Entropy, {"CalibTensorRangeSymmetric": True}, 2),
        (CalibrationMethod.Percentile, {"CalibTensorRangeSymmetric": True}, 2),
        (CalibrationMethod.Percentile, {"CalibTensorRangeSymmetric": False}, 2),
    ],
)
def test_single_node_calibration_end_to_end(
    tmp_path, monkeypatch, calibrate_method, calib_extra, num_batches
):
    # Avoid repeated full-process GC pauses inside per-node calibration loops on tiny test graphs.
    monkeypatch.setattr(ort_calibration_per_node.gc, "collect", lambda: 0)
    const_bias = numpy_helper.from_array(np.array([[0.5, -0.5, 0.25, -0.25]], dtype=np.float32))
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["bias"], name="const_bias", value=const_bias),
            helper.make_node("Add", ["input", "bias"], ["output"], name="add_0"),
        ],
        "per_node_calib",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    all_batches = [
        {"input": np.array([[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -1.5, 2.5]], dtype=np.float32)},
        {"input": np.array([[-3.0, 4.0, -1.0, 2.0], [2.0, -0.5, 0.5, -2.0]], dtype=np.float32)},
    ]
    batches = all_batches[:num_batches]
    extra_options = {
        "ExecutionProviders": ["CPUExecutionProvider"],
        "ActivationSymmetric": calib_extra.get("CalibTensorRangeSymmetric", True),
        **calib_extra,
    }

    std_scales = None
    if calibrate_method == CalibrationMethod.MinMax and not calib_extra.get("CalibMovingAverage"):
        # Capture standard MinMax scales before patch_ort_modules(True) replaces augment_graph.
        with monkeypatch.context() as mp:
            _snapshot_ort_patch_targets(mp)
            std_out = tmp_path / "standard.quant.onnx"
            patch_ort_modules(False)
            _quantize_static(
                model_path,
                std_out,
                _TwoBatchReader(batches),
                nodes_to_quantize=["add_0"],
                op_types_to_quantize=["Add"],
                calibrate_method=calibrate_method,
                extra_options=extra_options,
            )
            std_scales = {
                i.name: numpy_helper.to_array(i)
                for i in onnx.load(std_out).graph.initializer
                if i.name.endswith("_scale")
            }

    with monkeypatch.context() as mp:
        _snapshot_ort_patch_targets(mp)
        per_node_out = tmp_path / "per_node.quant.onnx"
        patch_ort_modules(True)
        _quantize_static(
            model_path,
            per_node_out,
            _TwoBatchReader(batches),
            nodes_to_quantize=["add_0"],
            op_types_to_quantize=["Add"],
            calibrate_method=calibrate_method,
            extra_options=extra_options,
        )

    quantized = onnx.load(per_node_out)
    assert any(n.op_type == "QuantizeLinear" for n in quantized.graph.node)
    assert any(n.op_type == "DequantizeLinear" for n in quantized.graph.node)
    sess = ort.InferenceSession(per_node_out, providers=["CPUExecutionProvider"])
    out = sess.run(None, batches[0])[0]
    assert out.shape == (2, 4) and np.isfinite(out).all()

    if std_scales is not None:
        per_node_scales = {
            i.name: numpy_helper.to_array(i)
            for i in quantized.graph.initializer
            if i.name.endswith("_scale")
        }
        assert set(per_node_scales) == set(std_scales)
        for name in per_node_scales:
            np.testing.assert_allclose(
                per_node_scales[name], std_scales[name], rtol=1e-5, atol=1e-6
            )
