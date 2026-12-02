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

"""Independent mathematical checks for Bypass updates."""

import copy
from contextlib import nullcontext

import pytest
import torch

from modelopt.torch.distill._bypass_capture import (
    _MSE_CHUNK_ELEMENTS,
    BypassUnit,
    ModuleBypassAdapter,
    mse_statistics,
    validate_unit_ownership,
)
from modelopt.torch.distill.config import BypassConfig
from modelopt.torch.quantization.nn import TensorQuantizer


@pytest.mark.parametrize("invalid_kind", ["missing", "scalar", "scalar_tuple"])
@pytest.mark.parametrize("input_name", ["inputs_embeds", "hidden_states"])
def test_optional_unset_inputs_preserve_batch_size_and_sequence_budget(input_name, invalid_kind):
    batch = {"input_ids": None, "inputs_embeds": None, "cache_position": torch.arange(3)}
    batch[input_name] = torch.randn(2, 3, 4)
    adapter = ModuleBypassAdapter()
    assert adapter.batch_size(batch) == 2
    adapter.validate_batch(batch, BypassConfig(sequence_length=3))
    with pytest.raises(ValueError, match="sequence_length"):
        adapter.validate_batch(batch, BypassConfig(sequence_length=4))
    assert all(item[input_name].shape == (1, 3, 4) for item in adapter.microbatches(batch, 1))
    del batch["cache_position"]
    batch[input_name] = None if invalid_kind == "missing" else torch.tensor(0)
    invalid = (torch.tensor(0),) if invalid_kind == "scalar_tuple" else batch
    with pytest.raises(ValueError):
        adapter.validate_batch(invalid, BypassConfig(sequence_length=3))
        adapter.batch_size(invalid)


def test_replay_snapshot_keeps_repeated_tensor_arguments_coupled():
    class Coupled(torch.nn.Module):
        def forward(self, left, *, right, projection):
            left.add_(1)
            return projection(right) * 3

    inputs = torch.ones(2, 3)
    projection = torch.nn.Linear(3, 3, bias=False)
    args, kwargs = ModuleBypassAdapter().snapshot_inputs(
        (inputs,), {"right": inputs, "projection": projection}
    )
    model = Coupled()
    expected = model(inputs, right=inputs, projection=projection)
    actual = model(*args, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    torch.testing.assert_close(projection.weight.grad, torch.full_like(projection.weight, 12))


@pytest.mark.parametrize("invalid", [{"seed": 2**64}, {"modules": ["mlp"], "layer_indices": [0]}])
def test_bypass_config_rejects_invalid_bounds_and_selectors(invalid):
    assert BypassConfig(seed=2**64 - 1).seed == 2**64 - 1
    with pytest.raises(ValueError):
        BypassConfig(**invalid)
    config = BypassConfig(modules=["mlp"])
    with pytest.raises(ValueError):
        config.layer_indices = [0]
    assert config.layer_indices is None


def test_positional_only_cache_override_preserves_omitted_keyword_defaults():
    class CacheAware(torch.nn.Module):
        def forward(self, inputs, use_cache=True, /, *, marker=None):
            assert use_cache is False
            return inputs + 1

    inputs = torch.ones(1, 2)
    model = CacheAware()

    def observe(module, args, kwargs):
        assert not kwargs, "An omitted keyword default was made explicit"

    with model.register_forward_pre_hook(observe, with_kwargs=True):
        actual = ModuleBypassAdapter().forward_teacher(model, (inputs,), {})
    torch.testing.assert_close(actual, inputs + 1)


@pytest.mark.parametrize("chunk_elements", [1 << 16, 1 << 24])
def test_masked_mse_keeps_narrow_saved_activations_and_fp32_vjp(monkeypatch, chunk_elements):
    monkeypatch.setitem(_MSE_CHUNK_ELEMENTS, "cpu", chunk_elements)
    torch.manual_seed(18)
    prediction = torch.randn(2, 513, 257, dtype=torch.bfloat16, requires_grad=True)
    target = torch.randn_like(prediction, requires_grad=True)
    mask = torch.arange(513).expand(2, -1) % 3 != 0
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda value: saved.append((value.numel(), value.dtype)) or value, lambda value: value
    ):
        actual, count = mse_statistics(prediction, target, mask)
    expected = torch.where(mask[..., None], prediction.float() - target.float(), 0).square().sum()
    torch.testing.assert_close(actual, expected)
    assert count == mask.sum() * 257
    actual_gradients = torch.autograd.grad(actual, (prediction, target))
    expected_gradients = torch.autograd.grad(expected, (prediction, target))
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)
    assert (prediction.numel(), torch.float32) not in saved


@pytest.mark.parametrize(("training", "fail"), [(True, False), (False, False), (True, True)])
def test_teacher_stream_leaves_replay_grad_mode_to_consumer(training, fail):
    teacher = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False))
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        teacher[0].weight.fill_(0.25)
        student[0].weight.fill_(0.5)
    adapter = ModuleBypassAdapter()
    inputs = torch.arange(6.0).reshape(2, 3).requires_grad_()
    seen = []

    def consume(unit, record):
        assert not torch.is_grad_enabled()
        assert not record.target.requires_grad and not record.args[0].requires_grad
        with torch.set_grad_enabled(training):
            prediction = adapter.replay(student[0], record)
            loss = (prediction - record.target).square().sum()
            assert loss.requires_grad == training
            if training:
                loss.backward()
        seen.append(unit.name)
        if fail:
            raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed") if fail else nullcontext():
        adapter.teacher_microbatch(teacher, [BypassUnit("0", "0", "0")], inputs, consume)
    assert seen == ["0"]
    assert teacher[0].weight.grad is None and inputs.grad is None
    assert (student[0].weight.grad is not None) == training
    assert not teacher[0]._forward_hooks and not teacher[0]._forward_pre_hooks


@pytest.mark.parametrize(
    "sharing",
    [
        "valid",
        "empty",
        "missing",
        "overlap",
        "tensor",
        "storage",
        "buffer",
        "quantizer",
        "teacher",
        "teacher_storage",
        "router",
    ],
)
def test_capture_boundary_ownership_is_checked_before_replay(sharing):
    student = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    teacher = copy.deepcopy(student)
    units = [BypassUnit("0", "0", "0")]
    if sharing == "empty":
        units = []
    elif sharing == "missing":
        units = [BypassUnit("missing", "missing", "0")]
    elif sharing == "overlap":
        units += [BypassUnit("root", "", "")]
    elif sharing == "tensor":
        student[1].weight = student[0].weight
    elif sharing == "storage":
        student[1].weight = torch.nn.Parameter(student[0].weight.detach())
    elif sharing == "buffer":
        state = torch.ones(4)
        student[0].register_buffer("state", state)
        student[1].register_buffer("state", state.view(4))
    elif sharing == "quantizer":
        quantizer = TensorQuantizer()
        student[0].add_module("input_quantizer", quantizer)
        student[1].add_module("input_quantizer", quantizer)
    elif sharing == "teacher":
        teacher[1].weight = teacher[0].weight
        units += [BypassUnit("1", "1", "1")]
    elif sharing == "teacher_storage":
        student[0].weight = torch.nn.Parameter(teacher[0].weight.detach())
    elif sharing == "router":
        student = torch.nn.ModuleDict(
            {"experts": torch.nn.ModuleList([torch.nn.Linear(4, 4)]), "gate": torch.nn.Linear(4, 4)}
        )
        teacher = copy.deepcopy(student)
        units = [BypassUnit("gate", "gate", "gate")]
    before = tuple(
        (name, id(value)) for name, value in student.named_parameters(remove_duplicate=False)
    )
    with nullcontext() if sharing == "valid" else pytest.raises(ValueError):
        validate_unit_ownership(student, teacher, units)
    assert (
        tuple((name, id(value)) for name, value in student.named_parameters(remove_duplicate=False))
        == before
    )
