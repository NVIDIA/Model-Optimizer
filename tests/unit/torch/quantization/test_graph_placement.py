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

import copy
import io

import pytest
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from _test_utils.onnx.lib_test_models import UNet, build_se_residual_model

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization import graph_placement
from modelopt.torch.quantization.nn import TensorQuantizer

aten = torch.ops.aten


def test_quantize_graph_shares_quantizers():
    model, example = build_se_residual_model()

    graph_module = mtq.quantize_graph(
        model, mtq.INT8_DEFAULT_CFG, (example,), lambda m: m(example), log_level="WARNING"
    )

    quantizer_nodes = [
        node
        for node in graph_module.graph.nodes
        if node.op == "call_module"
        and isinstance(graph_module.get_submodule(node.target), TensorQuantizer)
    ]
    readers = [{user.target for user in node.users} for node in quantizer_nodes]
    # One quantizer feeds the residual add and the next conv, another the pooling and the SE multiply.
    assert {aten.add.Tensor, aten.conv2d.default} in readers
    assert {aten.adaptive_avg_pool2d.default, aten.mul.Tensor} in readers
    assert all(readers)
    # Eval-mode identities stay in front of the quantizer so they still apply in train mode.
    assert not any(aten.dropout.default in targets for targets in readers)
    for node in quantizer_nodes:
        quantizer = graph_module.get_submodule(node.target)
        assert quantizer.is_enabled and quantizer.amax is not None, node.target
    assert {"3.conv1.input_quantizer", "3.conv1.weight_quantizer"} <= {
        node.target for node in quantizer_nodes
    }
    torch.testing.assert_close(graph_module(example), model(example), rtol=0.1, atol=0.1)


def test_quantize_graph_shares_concat_scales():
    torch.manual_seed(0)
    model = UNet().eval()
    example = torch.randn(2, 1, 32, 32)

    graph_module = mtq.quantize_graph(
        model, mtq.INT8_DEFAULT_CFG, (example,), lambda m: m(example), log_level="WARNING"
    )

    # As the ONNX path groups them, a quantized Concat input and the Concat output share a scale.
    concats = [node for node in graph_module.graph.nodes if node.target == aten.cat.default]
    assert len(concats) == 3
    for concat in concats:
        (output_quantizer,) = (user.target for user in concat.users if user.op == "call_module")
        input_quantizers = {arg.target for arg in concat.args[0] if arg.op == "call_module"}
        assert input_quantizers == {output_quantizer}
    torch.testing.assert_close(graph_module(example), model(example), rtol=0.1, atol=0.1)


class _Attention(torch.nn.Module):
    def __init__(self, kv_heads=4, **sdpa_kwargs):
        super().__init__()
        self.query = torch.nn.Linear(64, 64)
        self.key_value = torch.nn.Linear(64, 2 * 16 * kv_heads)
        self.sdpa_kwargs = sdpa_kwargs

    def forward(self, x):
        query = self.query(x).unflatten(-1, (4, 16)).transpose(1, 2)
        key, value = self.key_value(x).unflatten(-1, (-1, 16)).transpose(1, 2).chunk(2, dim=1)
        out = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, **self.sdpa_kwargs
        )
        return out.transpose(1, 2).flatten(-2)


_MASK = torch.rand(16, 16, generator=torch.Generator().manual_seed(0))
_ROW_MASK = (torch.arange(16) != 3)[:, None].expand(16, 16)  # one query attends to nothing


@pytest.mark.parametrize(
    "build",
    [
        lambda: torch.nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True),
        lambda: _Attention(kv_heads=2, enable_gqa=True),
        lambda: _Attention(is_causal=True, scale=0.5),
        lambda: _Attention(attn_mask=_MASK > 0.3),
        lambda: _Attention(attn_mask=_MASK),
        lambda: _Attention(attn_mask=_ROW_MASK),
        lambda: _Attention(attn_mask=torch.zeros(16, 16).masked_fill(~_ROW_MASK, -torch.inf)),
    ],
    ids=["encoder_layer", "gqa", "causal", "bool_mask", "float_mask", "bool_row", "float_row"],
)
def test_quantize_graph_attention(build):
    torch.manual_seed(0)
    model = build().eval()
    example = torch.randn(4, 16, 64)

    graph_module = mtq.quantize_graph(
        model, mtq.INT8_DEFAULT_CFG, (example,), lambda m: m(example), log_level="WARNING"
    )

    # The ONNX path quantizes both inputs of both attention matmuls.
    matmul_inputs = [
        arg
        for node in graph_module.graph.nodes
        if node.target in (aten.matmul.default, aten.bmm.default)
        for arg in node.args[:2]
    ]
    assert len(matmul_inputs) == 4
    assert all(arg.op == "call_module" for arg in matmul_inputs)
    torch.testing.assert_close(graph_module(example), model(example), rtol=0.1, atol=0.1)
    example.requires_grad_()
    graph_module(example).sum().backward()
    assert example.grad.isfinite().all()

    # Without quantization noise, the decomposed attention matches the fused op.
    for module in graph_module.modules():
        if isinstance(module, TensorQuantizer):
            module.disable()
    torch.testing.assert_close(graph_module(example), model(example))


def test_quantize_graph_attention_fp16_scales_before_overflow():
    # The unscaled product, 64 * 40 * 40, is over the fp16 range and the scaled one is not.
    x = torch.full((1, 1, 2, 64), 40.0, dtype=torch.float16)
    torch.testing.assert_close(graph_placement._sdpa_math(x, x, x), x)


def test_quantize_graph_probes_placement_with_example_shapes():
    # The convolutions cannot run on an input of size 1 in the dynamic dimensions.
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3), torch.nn.Conv2d(16, 16, 3))
    example = torch.randn(2, 3, 32, 32)
    size = torch.export.Dim("size", min=16, max=64)
    graph_module = mtq.quantize_graph(
        model,
        mtq.INT8_DEFAULT_CFG,
        (example,),
        lambda m: m(example),
        dynamic_shapes=({2: size, 3: size},),
        log_level="WARNING",
    )
    assert graph_module.get_submodule("1.input_quantizer").amax is not None


class _Branches(torch.nn.Module):
    """Two convolutions reading one tensor."""

    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Conv2d(3, 128, 3, padding=1)
        self.a = torch.nn.Conv2d(128, 128, 3, padding=1)
        self.b = torch.nn.Conv2d(128, 128, 3, padding=1)

    def forward(self, x):
        y = torch.relu(self.stem(x))
        return self.a(y) + self.b(y)


@pytest.mark.parametrize("quantize_mode", ["int8", "fp8"])
def test_quantize_graph_resolves_selectors_on_shared_input(quantize_mode):
    default = mtq.INT8_DEFAULT_CFG if quantize_mode == "int8" else mtq.FP8_DEFAULT_CFG
    example = torch.randn(2, 3, 16, 16)

    def quantize(*entries):
        config = copy.deepcopy(default)
        config["quant_cfg"].extend(entries)
        return mtq.quantize_graph(
            _Branches(),
            config,
            (example,),
            lambda m: m(example),
            quantize_mode=quantize_mode,
            log_level="WARNING",
        )

    graph_module = quantize()
    shared = graph_module.get_submodule("a.input_quantizer")
    readers = [node for node in graph_module.graph.nodes if node.target == "a.input_quantizer"]
    assert {user.target for node in readers for user in node.users} == {aten.conv2d.default}
    assert len(readers[0].users) == 2
    assert shared.amax is not None
    assert shared.num_bits == ((4, 3) if quantize_mode == "fp8" else 8)

    # A class exclusion reaches the quantizer, and leaves the weights quantized.
    disable = {"quantizer_name": "*input_quantizer", "enable": False}
    graph_module = quantize({**disable, "parent_class": "nn.Conv2d"})
    assert not graph_module.get_submodule("a.input_quantizer").is_enabled
    assert graph_module.get_submodule("a.weight_quantizer").is_enabled

    # The name of the second reader applies too, unless the readers disagree.
    with pytest.raises(ValueError, match=r"b\.input_quantizer"):
        quantize({"quantizer_name": "b.input_quantizer", "enable": False})
    graph_module = quantize(
        {"quantizer_name": "a.input_quantizer", "enable": False},
        {"quantizer_name": "b.input_quantizer", "enable": False},
    )
    assert not graph_module.get_submodule("a.input_quantizer").is_enabled


class _SharedFactor(torch.nn.Module):
    """Reads the weight of ``a`` in a second layer, tied or transposed."""

    def __init__(self, transposed):
        super().__init__()
        self.a = torch.nn.Linear(16, 16)
        self.b = torch.nn.Linear(16, 16)
        self.b.weight = self.a.weight
        self.transposed = transposed

    def forward(self, x):
        y = torch.relu(self.a(x))
        return y @ self.a.weight if self.transposed else self.b(y)


@pytest.mark.parametrize("transposed", [False, True], ids=["tied", "transposed"])
def test_quantize_graph_shared_weight(transposed):
    model = _SharedFactor(transposed)
    example = torch.randn(4, 16)
    graph_module = mtq.quantize_graph(
        model, mtq.INT8_DEFAULT_CFG, (example,), lambda m: m(example), log_level="WARNING"
    )

    # A tied weight has one quantizer; one read transposed has its own, on its output channels.
    (weight,) = (
        node
        for node in graph_module.graph.nodes
        if node.op == "get_attr" and node.target.endswith("weight") and node.users
    )
    quantizers = {user.target: graph_module.get_submodule(user.target) for user in weight.users}
    assert all(target.endswith("weight_quantizer") for target in quantizers)
    assert sorted(q.axis for q in quantizers.values()) == ([0, 1] if transposed else [0])
    readers = {reader for quantizer in weight.users for reader in quantizer.users}
    assert len(readers) == 2
    expected = graph_module(example)
    torch.testing.assert_close(expected, model(example), rtol=0.1, atol=0.1)

    buffer = io.BytesIO()
    mto.save(graph_module, buffer)
    buffer.seek(0)
    restored = mto.restore(_SharedFactor(transposed), buffer)
    torch.testing.assert_close(restored(example), expected, rtol=0, atol=0)


def test_quantize_graph_warns_of_another_weight_axis():
    config = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    config["quant_cfg"].append({"quantizer_name": "*weight_quantizer", "cfg": {"axis": 1}})
    example = torch.randn(4, 16)
    with pytest.warns(UserWarning, match="b.weight_quantizer"):
        graph_module = mtq.quantize_graph(
            _SharedFactor(True), config, (example,), lambda m: m(example), log_level="WARNING"
        )
    # The config's axis is kept.
    assert graph_module.get_submodule("b.weight_quantizer").axis == 1


class _Root(torch.nn.Conv2d):
    def forward(self, x):
        return torch.relu(super().forward(x))


def test_quantize_graph_root_layer():
    example = torch.randn(2, 3, 16, 16)
    graph_module = mtq.quantize_graph(
        _Root(3, 16, 3), mtq.INT8_DEFAULT_CFG, (example,), lambda m: m(example), log_level="WARNING"
    )
    assert graph_module.input_quantizer.amax is not None  # named as in module-based quantization

    # Weight-only max calibration needs no data.
    config = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    config["quant_cfg"].append({"quantizer_name": "*input_quantizer", "enable": False})
    model = _Root(3, 16, 3)
    graph_module = mtq.quantize_graph(model, config, (example,), log_level="WARNING")
    torch.testing.assert_close(
        graph_module.weight_quantizer.amax, model.weight.abs().amax((1, 2, 3), keepdim=True)
    )


class _CollidingConstants(torch.nn.Module):
    """Reads, in train mode only, two constants whose names flatten to the same one."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 16, 3)
        self.a = torch.nn.Module()
        self.a.b = torch.tensor(1.0)
        self.a_b = torch.tensor(100.0)

    def forward(self, x):
        y = torch.relu(self.conv(x))
        return y + self.a.b + 2 * self.a_b if self.training else y


def test_quantize_graph_keeps_train_only_constants_apart():
    example = torch.randn(2, 3, 16, 16)
    graph_module = mtq.quantize_graph(
        _CollidingConstants(),
        mtq.INT8_DEFAULT_CFG,
        (example,),
        lambda m: m(example),
        log_level="WARNING",
    )
    expected = graph_module.eval()(example) + 201
    torch.testing.assert_close(graph_module.train()(example), expected)


class _TrainOnlyCodeBlock(torch.nn.Module):
    """A residual block with train-only code: noise, an auxiliary head and in-place dropout."""

    def __init__(self, momentum=0.1):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(16, 16, 3, padding=1)
        self.bn = torch.nn.BatchNorm2d(16, momentum=momentum)
        self.conv2 = torch.nn.Conv2d(16, 16, 3, padding=1)
        self.drop = torch.nn.Dropout(0.5, inplace=True)
        self.aux = torch.nn.Conv2d(16, 4, 1)

    def forward(self, x):
        z = self.bn(self.conv1(x))
        if self.training:  # an add of the same module ahead of the residual add
            z = z + 0.01 * torch.randn_like(z)
        y = torch.relu(z + x)
        if self.training:  # conv2 on another line than in eval mode
            return self.drop(self.conv2(y)), self.aux(y)
        return self.drop(self.conv2(y))


def _quantized_readers(graph):
    return {
        (node.target, user.target, user.meta["stack_trace"])
        for node in graph.nodes
        if "quantizer" in str(node.target)
        for user in node.users
    }


def test_quantize_graph_trains_train_only_code():
    model = _TrainOnlyCodeBlock()
    example = torch.randn(4, 16, 8, 8)
    graph_module = mtq.quantize_graph(
        model,
        mtq.INT8_DEFAULT_CFG,
        (example,),
        lambda m: m(example),
        dynamic_shapes=({0: torch.export.Dim.DYNAMIC},),
        log_level="WARNING",
    )
    assert graph_module.training  # as the model
    eval_readers = _quantized_readers(graph_module.eval().graph)
    assert "conv2.input_quantizer" in {quantizer for quantizer, *_ in eval_readers}

    # Each quantizer feeds the same ops in train mode, not the train-only ops ahead of them.
    graph_module.train()
    train_readers = _quantized_readers(graph_module.graph)
    assert {reader[:2] for reader in train_readers} == {reader[:2] for reader in eval_readers}
    assert {r for r in train_readers if "conv2" not in r[0]} == {
        r for r in eval_readers if "conv2" not in r[0]
    }
    out, aux = graph_module(example)
    assert (out == 0).float().mean() == pytest.approx(0.5, abs=0.1)  # in-place dropout
    aux.sum().backward()
    assert all(param.grad is not None for param in model.aux.parameters())

    graph_module.eval()
    torch.testing.assert_close(graph_module(example), model.eval()(example), rtol=0.1, atol=0.1)


class _MatMul(torch.nn.Module):
    def forward(self, a, b):
        return a @ b


class _Wrapper(torch.nn.Module):
    def __init__(self, rectify):
        super().__init__()
        self.rectify = rectify

    def forward(self, matmul, x):
        if self.rectify:
            return matmul(torch.relu(x), x)
        return matmul(x, x)


class _ReorderedCalls(torch.nn.Module):
    """Calls one module from two wrappers, in reverse order in train mode."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(16, 16)
        self.matmul = _MatMul()
        self.wrappers = torch.nn.ModuleList([_Wrapper(False), _Wrapper(True)])

    def forward(self, x):
        x = self.proj(x)
        wrappers = self.wrappers[::-1] if self.training else self.wrappers
        return [wrapper(self.matmul, x) for wrapper in wrappers]


def test_quantize_graph_follows_reordered_calls():
    example = torch.randn(4, 16, 16)
    graph_module = mtq.quantize_graph(
        _ReorderedCalls(),
        mtq.INT8_DEFAULT_CFG,
        (example,),
        lambda m: m(example),
        log_level="WARNING",
    )

    # Both matmuls keep their quantized inputs in train mode, where they run in the other order.
    eval_readers = _quantized_readers(graph_module.eval().graph)
    assert len({r[2] for r in eval_readers if r[1] == aten.matmul.default}) == 2
    assert _quantized_readers(graph_module.train().graph) == eval_readers


def test_quantize_graph_refuses_train_mode_it_cannot_export():
    # A cumulative moving average divides by its counter, which export cannot trace in train mode.
    model = _TrainOnlyCodeBlock(momentum=None)  # in train mode
    example = torch.randn(4, 16, 8, 8)
    with pytest.warns(UserWarning, match="returned in eval mode"):
        graph_module = mtq.quantize_graph(
            model, mtq.INT8_DEFAULT_CFG, (example,), lambda m: m(example), log_level="WARNING"
        )
    assert not graph_module.training
    with pytest.raises(NotImplementedError, match="could not be exported in train mode"):
        graph_module.train()
    assert not graph_module.training
    graph_module(example)


def test_quantize_graph_qat_save_restore():
    model, example = build_se_residual_model()
    example = example.repeat(2, 1, 1, 1)
    size = torch.export.Dim("size", min=16, max=64)
    graph_module = mtq.quantize_graph(
        model,
        mtq.INT8_DEFAULT_CFG,
        (example,),
        lambda m: m(example),
        dynamic_shapes=({0: torch.export.Dim.DYNAMIC, 2: size, 3: size},),
        log_level="WARNING",
    )

    # Train mode uses batch statistics and trains the eager model's parameters in place.
    graph_module.train()
    batch_norm = model[2].bn1
    running_mean = batch_norm.running_mean.clone()
    graph_module(example).square().mean().backward()
    assert not torch.equal(batch_norm.running_mean, running_mean)
    assert all(param.grad is not None for param in model.parameters())
    copied = copy.deepcopy(graph_module)  # in train mode
    graph_module.eval()
    train_batch = example
    example = torch.randn(1, 3, 48, 48)  # the batch and image size are dynamic
    expected = graph_module(example)
    torch.testing.assert_close(copied.eval()(example), expected)

    buffer = io.BytesIO()
    mto.save(graph_module, buffer)
    buffer.seek(0)
    restored_model, _ = build_se_residual_model()
    restored = mto.restore(restored_model, buffer)
    torch.testing.assert_close(restored(example), expected, rtol=0, atol=0)

    # The restored model resumes QAT: train mode works, trains the restored model's parameters and
    # the update changes the eval output.
    restored.train()
    optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.1)
    restored(train_batch).square().mean().backward()
    assert all(param.grad is not None for param in restored_model.parameters())
    optimizer.step()
    restored.eval()
    assert not torch.equal(restored(example), expected)
