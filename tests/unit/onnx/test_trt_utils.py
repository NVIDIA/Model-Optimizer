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

import onnx
import pytest
from onnx import TensorProto, helper

import modelopt.onnx.trt_utils as trt_utils


@pytest.mark.parametrize("override_shapes", [None, "x:4x3"])
def test_load_onnx_model_with_unnamed_dimension(tmp_path, monkeypatch, override_shapes):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 3])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "identity", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    path = tmp_path / "identity.onnx"
    onnx.save(model, path)

    loaded, _, _, _, _ = trt_utils.load_onnx_model(str(path), override_shapes=override_shapes)

    batch, features = loaded.graph.input[0].type.tensor_type.shape.dim
    if override_shapes is None:
        assert batch.WhichOneof("value") is None
    else:
        assert batch.dim_value == 4
    assert features.dim_value == 3


def test_get_custom_layers_without_tensorrt_says_how_to_remediate(monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)

    with pytest.raises(ImportError, match="Install or repair"):
        trt_utils.get_custom_layers("model.onnx", [])
