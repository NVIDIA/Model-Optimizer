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

import ctypes.util
import logging

import numpy as np
import onnx
import pytest

from modelopt.onnx import trt_utils

pytest.importorskip("tensorrt")


@pytest.mark.parametrize("log_level", [logging.WARNING, logging.DEBUG])
def test_get_custom_layers_with_plugin_library(caplog, log_level):
    """Loading a plugin library must preserve ONNX parsing at either log level."""
    plugin_library = ctypes.util.find_library("nvinfer_plugin")
    assert plugin_library is not None
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", ["x"], ["y"])],
            "identity",
            [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])],
            [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 13)],
        ir_version=10,
    )

    with caplog.at_level(log_level, logger=trt_utils.logger.name):
        custom_layers, tensor_info = trt_utils.get_custom_layers(model, [plugin_library])

    assert custom_layers == []
    assert tensor_info == {
        name: {"shape": [1], "dtype": trt_utils.trt.float32} for name in ["x", "y"]
    }


def test_get_custom_layers_file_backed_keeps_zero_size_initializers(monkeypatch):
    """TensorRT cannot import a zero-size initializer from external data, so it must stay inline."""
    weight = onnx.numpy_helper.from_array(np.ones((1, 256), dtype=np.float32), "weight")
    empty = onnx.numpy_helper.from_array(np.zeros((1, 0), dtype=np.float32), "empty")
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [
                onnx.helper.make_node("Add", ["x", "weight"], ["sum"]),
                onnx.helper.make_node("Concat", ["empty", "sum"], ["y"], axis=1),
            ],
            "concat_with_empty",
            [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 256])],
            [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 256])],
            initializer=[weight, empty],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 13)],
        ir_version=10,
    )
    in_memory = trt_utils.get_custom_layers(model, None)

    monkeypatch.setattr(trt_utils, "_requires_file_backed_parse", lambda _model: True)
    file_backed = trt_utils.get_custom_layers(model, None)

    assert file_backed == in_memory
