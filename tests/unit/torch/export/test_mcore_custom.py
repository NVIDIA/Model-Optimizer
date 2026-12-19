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

import pytest
import torch

from modelopt.torch.export.plugins import mcore_custom


@pytest.mark.parametrize(
    "mapping",
    [
        mcore_custom.CustomModuleMapping,
        mcore_custom.NameRemapping,
        mcore_custom.GroupedMLPSlicing,
        mcore_custom.GroupedGatedMLPSlicing,
        mcore_custom.QKVSlicing,
        mcore_custom.SelfAttentionScaling,
        mcore_custom.GatedMLPSlicing,
        mcore_custom.GatedDeltaNetSlicing,
        mcore_custom.PackNameRemapping,
        mcore_custom.PackNameRemappingGPT,
    ],
)
def test_mapping_default_kwargs_are_isolated(mapping):
    first = mapping()
    original = dict(first.func_kwargs)
    first.func_kwargs["custom_option"] = True
    assert mapping().func_kwargs == original


@pytest.mark.parametrize("shape", [(128, 256), (129, 263)])
def test_get_safetensor_preserves_bf16_scale_rounding(monkeypatch, tmp_path, shape):
    rows, cols = shape
    weight = torch.full(shape, 1.125).to(torch.float8_e4m3fn)
    grid = ((rows + 127) // 128, (cols + 127) // 128)
    scales = (1.588 + 0.117 * torch.arange(grid[0] * grid[1])).reshape(grid)
    monkeypatch.setattr(mcore_custom, "_get_safetensor_slices", lambda *_: weight)
    monkeypatch.setattr(mcore_custom, "_get_dsfp8_weight_scale_inv", lambda *_: scales)

    actual = mcore_custom.get_safetensor(tmp_path, "weight", dequantize=True)
    dense = scales.repeat_interleave(128, 0).repeat_interleave(128, 1)[:rows, :cols]
    expected = weight.to(torch.bfloat16) * dense.to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.is_contiguous()
    # Casting after multiplication is not equivalent for arbitrary float scales.
    assert not torch.equal(actual, (weight.float() * dense).to(torch.bfloat16))


@pytest.mark.parametrize("grid", [(2, 2), (1, 3), (1, 1)])
def test_get_safetensor_rejects_mismatched_aligned_scale_grid(monkeypatch, tmp_path, grid):
    weight = torch.ones((128, 256)).to(torch.float8_e4m3fn)
    scales = torch.ones(grid)
    monkeypatch.setattr(mcore_custom, "_get_safetensor_slices", lambda *_: weight)
    monkeypatch.setattr(mcore_custom, "_get_dsfp8_weight_scale_inv", lambda *_: scales)

    with pytest.raises(ValueError, match="Invalid scale grid"):
        mcore_custom.get_safetensor(tmp_path, "weight", dequantize=True)
