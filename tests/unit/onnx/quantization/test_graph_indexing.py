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

import gc
import weakref

import numpy as np
import onnx_graphsurgeon as gs
import pytest

from modelopt.onnx.quantization.graph_indexing import has_path_type, is_const_input
from modelopt.onnx.quantization.partitioning import find_quantizable_nodes


def test_path_matching_does_not_retain_graph_nodes():
    node = gs.Node(op="Relu", name="relu")
    graph = gs.Graph(nodes=[node])
    reference = weakref.ref(node)
    assert has_path_type(node, graph, ["Relu"], True)
    path = []
    assert has_path_type(node, graph, ["Relu"], True, path_nodes=path)
    assert path == [node]
    del node, graph, path
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("depth", [1, 2])
def test_is_const_input_follows_identity_data_input(depth):
    dynamic = gs.Variable("input", dtype=np.float32, shape=[1])
    wrapped = dynamic
    nodes = []
    for i in range(depth):
        output = gs.Variable(f"identity_{i}_output", dtype=np.float32, shape=[1])
        nodes.append(gs.Node("Identity", f"identity_{i}", inputs=[wrapped], outputs=[output]))
        wrapped = output

    assert not is_const_input(wrapped)

    constant = gs.Constant("constant", values=np.array([1.0], dtype=np.float32))
    const_output = gs.Variable("const_identity_output", dtype=np.float32, shape=[1])
    gs.Node("Identity", "const_identity", inputs=[constant], outputs=[const_output])
    assert is_const_input(const_output)


@pytest.mark.parametrize(
    ("data_is_constant", "bounds_are_constant", "include_bounds"),
    [(False, True, True), (True, False, True), (True, True, True), (True, True, False)],
)
def test_is_const_input_clip_exp_checks_value_inputs(
    data_is_constant, bounds_are_constant, include_bounds
):
    data = (
        gs.Constant("data", values=np.array([1.0], dtype=np.float32))
        if data_is_constant
        else gs.Variable("data", dtype=np.float32, shape=[1])
    )
    clip_inputs = [data]
    if include_bounds:
        for bound in ("min", "max"):
            bound_input = (
                gs.Constant(bound, values=np.array([1.0], dtype=np.float32))
                if bounds_are_constant
                else gs.Variable(bound, dtype=np.float32, shape=[1])
            )
            clip_inputs.append(bound_input)
    clip_output = gs.Variable("clip_output", dtype=np.float32, shape=[1])
    gs.Node("Clip", "clip", inputs=clip_inputs, outputs=[clip_output])
    exp_output = gs.Variable("exp_output", dtype=np.float32, shape=[1])
    gs.Node("Exp", "exp", inputs=[clip_output], outputs=[exp_output])
    expected_constant = data_is_constant and (bounds_are_constant or not include_bounds)
    assert is_const_input(exp_output) is expected_constant


@pytest.mark.parametrize("missing_bounds", [1, 2])
def test_is_const_input_clip_exp_ignores_missing_optional_bounds(missing_bounds):
    data = gs.Constant("data", values=np.array([1.0], dtype=np.float32))
    empty_inputs = [gs.Variable("", dtype=None, shape=None) for _ in range(missing_bounds)]
    clip_output = gs.Variable("clip_output", dtype=np.float32, shape=[1])
    gs.Node("Clip", "clip", inputs=[data, *empty_inputs], outputs=[clip_output])
    exp_output = gs.Variable("exp_output", dtype=np.float32, shape=[1])
    gs.Node("Exp", "exp", inputs=[clip_output], outputs=[exp_output])

    assert is_const_input(exp_output)


@pytest.mark.parametrize("wrapper", ["identity", "clip_exp", "clip_exp_dynamic_bound"])
def test_dynamic_pointwise_input_remains_quantizable_through_wrappers(wrapper):
    x = gs.Variable("x", dtype=np.float32, shape=[1])
    y = gs.Variable("y", dtype=np.float32, shape=[1])
    nodes = []
    graph_inputs = [x, y]
    wrapped_x = x
    if wrapper == "identity":
        wrapped_x = gs.Variable("identity_output", dtype=np.float32, shape=[1])
        nodes.append(gs.Node("Identity", "identity", inputs=[x], outputs=[wrapped_x]))
    else:
        clip_output = gs.Variable("clip_output", dtype=np.float32, shape=[1])
        nodes.append(
            gs.Node(
                "Clip",
                "clip",
                inputs=[
                    x,
                    gs.Constant("min", values=np.array([0.0], dtype=np.float32))
                    if wrapper == "clip_exp"
                    else gs.Variable("min", dtype=np.float32, shape=[1]),
                    gs.Constant("max", values=np.array([2.0], dtype=np.float32)),
                ],
                outputs=[clip_output],
            )
        )
        if wrapper == "clip_exp_dynamic_bound":
            graph_inputs.append(nodes[-1].inputs[1])
        wrapped_x = gs.Variable("exp_output", dtype=np.float32, shape=[1])
        nodes.append(gs.Node("Exp", "exp", inputs=[clip_output], outputs=[wrapped_x]))

    output = gs.Variable("output", dtype=np.float32, shape=[1])
    add = gs.Node("Add", "add", inputs=[wrapped_x, y], outputs=[output])
    graph = gs.Graph(nodes=[*nodes, add], inputs=graph_inputs, outputs=[output])

    assert find_quantizable_nodes(graph, [], set(), ["Add"]) == [add]
    assert has_path_type(add, graph, ["NonBiasAdd"], is_forward=False)


@pytest.mark.parametrize("recursive_site", ["identity", "clip_data", "clip_bound"])
def test_producerless_exp_inputs_remain_dynamic_through_recursive_checks(recursive_site):
    x = gs.Variable("x", dtype=np.float32, shape=[1])
    y = gs.Variable("y", dtype=np.float32, shape=[1])
    constant = gs.Constant("constant", values=np.array([1.0], dtype=np.float32))
    nodes = []

    if recursive_site == "identity":
        exp_output = gs.Variable("exp_output", dtype=np.float32, shape=[1])
        nodes.append(gs.Node("Exp", "exp", inputs=[x], outputs=[exp_output]))
        dynamic = gs.Variable("identity_output", dtype=np.float32, shape=[1])
        nodes.append(gs.Node("Identity", "identity", inputs=[exp_output], outputs=[dynamic]))
    else:
        clip_data = constant
        clip_min = constant
        if recursive_site == "clip_data":
            clip_data = gs.Variable("exp_data", dtype=np.float32, shape=[1])
            nodes.append(gs.Node("Exp", "inner_exp", inputs=[x], outputs=[clip_data]))
        else:
            clip_min = gs.Variable("exp_min", dtype=np.float32, shape=[1])
            nodes.append(gs.Node("Exp", "inner_exp", inputs=[x], outputs=[clip_min]))

        clip_output = gs.Variable("clip_output", dtype=np.float32, shape=[1])
        nodes.append(
            gs.Node(
                "Clip",
                "clip",
                inputs=[clip_data, clip_min, constant],
                outputs=[clip_output],
            )
        )
        dynamic = gs.Variable("exp_output", dtype=np.float32, shape=[1])
        nodes.append(gs.Node("Exp", "outer_exp", inputs=[clip_output], outputs=[dynamic]))

    output = gs.Variable("output", dtype=np.float32, shape=[1])
    add = gs.Node("Add", "add", inputs=[dynamic, y], outputs=[output])
    graph = gs.Graph(nodes=[*nodes, add], inputs=[x, y], outputs=[output])

    assert not is_const_input(dynamic)
    assert find_quantizable_nodes(graph, [], set(), ["Add"]) == [add]


@pytest.mark.parametrize("op", ["Add", "Mul"])
@pytest.mark.parametrize("wrapper", ["constant", "identity", "clip_exp"])
def test_constant_pointwise_input_remains_excluded_from_quantization(op, wrapper):
    x = gs.Variable("x", dtype=np.float32, shape=[1])
    constant = gs.Constant("constant", values=np.array([1.0], dtype=np.float32))
    nodes = []
    if wrapper == "constant":
        wrapped_constant = constant
    elif wrapper == "identity":
        wrapped_constant = gs.Variable("identity_output", dtype=np.float32, shape=[1])
        nodes.append(gs.Node("Identity", "identity", inputs=[constant], outputs=[wrapped_constant]))
    else:
        clip_output = gs.Variable("clip_output", dtype=np.float32, shape=[1])
        nodes.append(
            gs.Node(
                "Clip",
                "clip",
                inputs=[
                    constant,
                    gs.Constant("min", values=np.array([0.0], dtype=np.float32)),
                    gs.Constant("max", values=np.array([2.0], dtype=np.float32)),
                ],
                outputs=[clip_output],
            )
        )
        wrapped_constant = gs.Variable("exp_output", dtype=np.float32, shape=[1])
        nodes.append(gs.Node("Exp", "exp", inputs=[clip_output], outputs=[wrapped_constant]))

    output = gs.Variable("output", dtype=np.float32, shape=[1])
    node = gs.Node(op, "pointwise", inputs=[x, wrapped_constant], outputs=[output])
    graph = gs.Graph(nodes=[*nodes, node], inputs=[x], outputs=[output])

    assert find_quantizable_nodes(graph, [], set(), [op]) == []
