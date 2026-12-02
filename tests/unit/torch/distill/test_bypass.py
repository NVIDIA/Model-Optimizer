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

import pytest
import torch

from modelopt.torch.distill import BypassConfig
from modelopt.torch.distill._bypass_capture import (
    _MSE_CHUNK_ELEMENTS,
    ModuleBypassAdapter,
    mse_statistics,
)


@pytest.mark.parametrize("input_name", ["inputs_embeds", "hidden_states"])
def test_optional_unset_inputs_preserve_batch_size_and_sequence_budget(input_name):
    batch = {"input_ids": None, "inputs_embeds": None, "cache_position": torch.arange(3)}
    batch[input_name] = torch.randn(2, 3, 4)
    adapter = ModuleBypassAdapter()
    assert adapter.batch_size(batch) == 2
    adapter.validate_batch(batch, BypassConfig(sequence_length=3))
    with pytest.raises(ValueError, match="sequence_length"):
        adapter.validate_batch(batch, BypassConfig(sequence_length=4))
    assert all(item[input_name].shape == (1, 3, 4) for item in adapter.microbatches(batch, 1))


def test_replay_snapshot_keeps_repeated_tensor_arguments_coupled():
    class Coupled(torch.nn.Module):
        def forward(self, left, *, right):
            left.add_(1)
            return right * 3

    inputs = torch.ones(2, 3)
    args, kwargs = ModuleBypassAdapter().snapshot_inputs((inputs,), {"right": inputs})
    model = Coupled()
    expected = model(inputs, right=inputs)
    actual = model(*args, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_bypass_seed_rejects_values_above_torch_generator_range():
    assert BypassConfig(seed=2**64 - 1).seed == 2**64 - 1
    with pytest.raises(ValueError):
        BypassConfig(seed=2**64)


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
