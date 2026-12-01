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

import hashlib
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest

from modelopt.onnx.autocast.graphsanitizer import GraphSanitizer
from modelopt.onnx.autocast.precisionconverter import PrecisionConverter
from modelopt.onnx.export.fp8_exporter import FP8QuantExporter
from modelopt.onnx.quantization.autotune.autotuner_base import QDQAutotunerBase
from modelopt.onnx.quantization.gs_patching import patch_gs_modules
from modelopt.onnx.quantization.int4 import quantize_rtn
from modelopt.onnx.trt_utils import infer_types_shapes, load_onnx_model, set_trt_plugin_domain
from modelopt.onnx.utils import export_onnx, save_onnx


@pytest.mark.manual
@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "route",
    [
        "load",
        "rtn",
        "subgraph",
        "capture",
        "plugin_domain",
        "plugin_shapes",
        "autotune_file",
        "fp8_compress",
        "fp8_post",
        "sanitize",
        "precision",
    ],
)
def test_export_initializer_over_protobuf_limit(tmp_path, route):
    """Large unquantized weights must survive preprocessing and INT4 graph reconstruction."""
    size = onnx.checker.MAXIMUM_PROTOBUF // 2 + 1
    large = gs.Constant("large", np.broadcast_to(np.float16(1), (size,)))
    x = gs.Variable("x", dtype=np.float16, shape=[1, 2])
    y = gs.Variable("y", dtype=np.float16, shape=[1, 2])
    z = gs.Variable("z", dtype=np.float16, shape=[size])
    graph = gs.Graph(
        nodes=[
            gs.Node(
                "MatMul",
                name="matmul",
                inputs=[x, gs.Constant("w", np.ones((2, 2), np.float16))],
                outputs=[y],
            ),
            gs.Node("Identity", inputs=[large], outputs=[z]),
        ],
        inputs=[x],
        outputs=[y, z],
        opset=21,
    )
    expected = hashlib.sha256(large.values.tobytes()).digest()
    if route in ("subgraph", "capture"):
        # Keep the initializer scoped inside an If branch.
        branch = gs.Graph(nodes=[graph.nodes[1]], outputs=[z], opset=21)
        condition = gs.Variable("condition", dtype=np.bool_, shape=[])
        result = gs.Variable("result", dtype=np.float16, shape=[size])
        graph = gs.Graph(
            nodes=[
                gs.Node(
                    "If",
                    inputs=[condition],
                    outputs=[result],
                    attrs={"then_branch": branch, "else_branch": branch.copy()},
                )
            ],
            inputs=[condition],
            outputs=[result],
            opset=21,
        )
        if route == "capture":
            # Both branches capture the constant also used by the enclosing graph.
            graph.nodes[0].attrs["else_branch"].nodes[0].inputs[0] = large
            outer_result = gs.Variable("outer_result", dtype=np.float16, shape=[size])
            graph.nodes.insert(0, gs.Node("Identity", inputs=[large], outputs=[outer_result]))
            graph.outputs.append(outer_result)
        model = export_onnx(graph)
        branches = model.graph.node[-1].attribute
        if route == "capture":
            assert all(not attr.g.initializer for attr in branches)
            assert len(model.graph.initializer) == 1
            initializers = list(model.graph.initializer)
        else:
            initializers = [attr.g.initializer[0] for attr in branches]
        assert isinstance(large, gs.Constant)
    else:
        # Construct input data without the repeated-field serialization being tested.
        graph.nodes.pop()
        graph.outputs.pop()
        model = gs.export_onnx(graph)
        model.graph.node.add(op_type="Identity", input=["large"], output=["z"])
        model.graph.output.add().CopyFrom(
            onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT16, [size])
        )
        model.graph.initializer.add(
            name="large", data_type=onnx.TensorProto.FLOAT16, dims=[size]
        ).raw_data = large.values.tobytes()
        model.ir_version = 10
        if route == "load":
            input_path = str(tmp_path / "input.onnx")
            save_onnx(model, input_path, save_as_external_data=True)
            model, _, _, _, external = load_onnx_model(input_path)
            assert external
        elif route == "autotune_file":
            patch_gs_modules()
            autotuner = QDQAutotunerBase(model)
            autotuner.initialize()
            output_path = str(tmp_path / "autotune.onnx")
            assert autotuner.export_onnx(output_path, insert_qdq=False) is None
            model = onnx.load(output_path)
        elif route == "plugin_domain":
            model = set_trt_plugin_domain(model, ["Identity"])
            assert model.graph.node[-1].domain == "trt.plugins"
        elif route == "plugin_shapes":
            pytest.importorskip("tensorrt")
            model = infer_types_shapes(model, {})
        elif route == "fp8_compress":
            model = FP8QuantExporter.compress_weights(model)
        elif route == "fp8_post":
            model = FP8QuantExporter.post_process(model)
        elif route == "sanitize":
            sanitizer = GraphSanitizer(model)
            sanitizer.cleanup_model()
            model = sanitizer.model
        elif route == "precision":
            converter = PrecisionConverter(
                model, {}, {}, {}, custom_ops=set(), sanitize_model=False
            )
            model = converter._propagate_types_shapes_custom_ops(converter.model)
        else:
            patch_gs_modules()
            model = quantize_rtn(model, block_size=2, dq_only=True)
            assert any(node.op_type == "DequantizeLinear" for node in model.graph.node)
        initializers = [tensor for tensor in model.graph.initializer if tensor.name == "large"]
    assert initializers
    for tensor in initializers:
        assert hashlib.sha256(tensor.raw_data).digest() == expected
    output = str(tmp_path / "output.onnx")
    save_onnx(model, output, save_as_external_data=True)
    onnx.checker.check_model(output)


@pytest.mark.parametrize("with_newer_version", [False, True])
def test_simplified_layer_norm_schema_survives_interpreter_exit(with_newer_version):
    """ModelOpt's v1 schema is removed before shutdown, leaving any newer version in place.

    ONNX 1.21 crashes at exit if the Python inference function outlives the interpreter.
    """
    code = textwrap.dedent(
        f"""
        import atexit

        import onnx
        from onnx.defs import OpSchema
        from onnx.helper import make_graph, make_model, make_node, make_tensor_value_info

        from modelopt.onnx.utils import register_simplified_layer_norm_schema

        OP = "SimplifiedLayerNormalization"


        def report():
            # atexit runs handlers in reverse order, so this runs after ModelOpt's cleanup.
            try:
                onnx.defs.get_schema(OP, 1, "")
                print("v1 kept")
            except onnx.defs.SchemaError:
                print("v1 removed")
            print("v2 kept" if onnx.defs.has(OP, "") else "no newer version")


        atexit.register(report)
        register_simplified_layer_norm_schema()
        node = make_node(OP, ["X", "scale"], ["Y"])
        x = make_tensor_value_info("X", onnx.TensorProto.FLOAT, [4])
        scale = make_tensor_value_info("scale", onnx.TensorProto.FLOAT, [4])
        y = make_tensor_value_info("Y", onnx.TensorProto.UNDEFINED, None)
        graph = make_graph([node], "g", [x, scale], [y])
        onnx.shape_inference.infer_shapes(make_model(graph), strict_mode=True)
        if {with_newer_version}:
            # Another library's newer version, without a Python inference function.
            onnx.defs.register_schema(
                OpSchema(
                    OP,
                    "",
                    2,
                    inputs=[OpSchema.FormalParameter("X", "T")],
                    outputs=[OpSchema.FormalParameter("Y", "T")],
                    type_constraints=[("T", ["tensor(float)"], "")],
                )
            )
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    expected = ["v1 removed", "v2 kept" if with_newer_version else "no newer version"]
    assert result.stdout.splitlines() == expected
