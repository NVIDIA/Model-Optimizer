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

"""Tests for the ``nvfp4_training_grid`` calibration algorithm."""

from contextlib import nullcontext
from functools import partial
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from _test_utils.torch.distributed.utils import bounded_collectives

import modelopt.torch.quantization as mtq
from modelopt.torch.export.quantized_weight_export import (
    capture_quantized_weight_export_state,
    export_quantized_weight_tensors,
)
from modelopt.torch.quantization.model_calib import _nvfp4_16x16_grid, _round_to_nvfp4_16x16_grid_
from modelopt.torch.quantization.qtensor import NVFP4QTensor
from modelopt.torch.utils.distributed import ParallelState


def _config(weight_block_type: str = "static") -> dict:
    weight_cfg = {
        "num_bits": (2, 1),
        "block_sizes": {-1: 16, "type": weight_block_type, "scale_bits": (4, 3)},
    }
    return {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": weight_cfg},
        ],
        "algorithm": "nvfp4_training_grid",
    }


def _quantize(model: nn.Module, in_features: int, cfg: dict | None = None) -> nn.Module:
    data = torch.randn(4, in_features, dtype=torch.bfloat16)
    return mtq.quantize(model, cfg or _config(), forward_loop=lambda m: m(data))


def _export(linear: nn.Module) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(block scales, global scale, dequantized export)`` of a quantized linear's weight."""
    state = capture_quantized_weight_export_state(linear)
    tensors = export_quantized_weight_tensors(linear.weight, state, linear.weight.dtype)
    scale, scale_2 = tensors["weight_scale"], tensors["weight_scale_2"]
    dequant = NVFP4QTensor(linear.weight.shape, linear.weight.dtype, tensors["weight"]).dequantize(
        scale=scale, double_scale=scale_2, block_sizes={-1: 16}, dtype=torch.float32
    )
    return scale.float(), scale_2.float(), dequant


def _linear(weight: torch.Tensor) -> nn.Linear:
    linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False).to(torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(weight)
    return linear


def test_rounds_in_16x16_blocks():
    weight = torch.zeros(32, 32)
    weight[0, 0] = 6.0  # global amax 6, and tile (0, 0)'s scale 448: unit steps in that tile
    weight[1, :4] = torch.tensor([0.6, 0.75, -1.25, 2.6])  # shares row 0's scale
    weight[16, 16], weight[17, 20] = 0.3, 0.1  # tile (1, 1): amax 0.3 -> E4M3 scale 22
    linear = _quantize(_linear(weight), 32)

    expected = torch.zeros(32, 32)
    expected[0, 0] = 6.0
    expected[1, :4] = torch.tensor([0.5, 1.0, -1.0, 3.0])  # 0.75 and -1.25 are ties to even
    expected[16, 16], expected[17, 20] = 6 * 22 * 6 / 2688, 2 * 22 * 6 / 2688
    assert torch.equal(linear.weight.float(), expected.to(torch.bfloat16).float())

    # One E4M3 scale per 16x16 block, under the global scale of the original weight.
    scale, scale_2, dequant = _export(linear)
    assert torch.equal(scale[:16, 0], torch.full((16,), 448.0))
    assert torch.equal(scale[16:, 1], torch.full((16,), 22.0))
    assert torch.allclose(scale_2, torch.tensor(6 / 2688), rtol=1e-6)
    assert torch.allclose(dequant, expected, rtol=1e-6, atol=0)


def test_bands_round_as_the_whole_weight():
    """Rounding in bands of whole 16-row blocks, the last one partial, gives the whole rounding."""
    torch.manual_seed(0)
    weight = (torch.randn(80, 64) * 0.02).to(torch.bfloat16)
    amax = weight.float().abs().amax()
    grid, scale = _nvfp4_16x16_grid(weight, amax)
    banded = weight.clone()
    banded_scale = _round_to_nvfp4_16x16_grid_(banded, amax, band_elements=40 * 64)
    assert torch.equal(banded, grid)
    assert torch.equal(banded_scale, scale)


class _Attention(nn.Module):
    def __init__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = _linear(q), _linear(k), _linear(v)

    def forward(self, x):
        return self.q_proj(x) + self.k_proj(x).repeat(1, 2) + self.v_proj(x).repeat(1, 2)


def test_fused_projections_get_the_fused_grid():
    """q/k/v trained as one fused tensor share its global scale; their 16x16 blocks are its blocks."""
    torch.manual_seed(0)
    q, k, v = torch.randn(32, 64) * 0.02, torch.randn(16, 64) * 0.2, torch.randn(16, 64) * 0.02
    attention = _quantize(nn.Sequential(_Attention(q, k, v)), 64)[0]
    fused = _quantize(_linear(torch.cat([q, k, v])), 64)

    snapped = torch.cat([attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight])
    assert torch.equal(snapped, fused.weight)
    global_scales = {
        float(_export(p)[1]) for p in (attention.q_proj, attention.k_proj, attention.v_proj)
    }
    assert global_scales == {float(_export(fused)[1])}


def test_input_scales_see_the_rounded_weights():
    """The second linear's input range is the one the rounded first linear gives it, as deployed."""
    torch.manual_seed(0)
    model = nn.Sequential(_linear(torch.randn(32, 64)), _linear(torch.randn(16, 32)))
    original = model[0].weight.clone()
    data = torch.randn(4, 64, dtype=torch.bfloat16)
    cfg = _config()
    input_cfg = {
        "num_bits": (2, 1),
        "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
    }
    cfg["quant_cfg"].append({"quantizer_name": "*input_quantizer", "cfg": input_cfg})
    mtq.quantize(model, cfg, forward_loop=lambda m: m(data))

    assert not torch.equal(model[0].weight, original)
    expected = nn.functional.linear(data, model[0].weight).abs().amax().float()
    assert torch.equal(model[1].input_quantizer.amax.float().reshape(()), expected)


class _MLADownProjections(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_q_down_proj = _linear(torch.randn(32, 64))
        self.linear_kv_down_proj = _linear(torch.randn(16, 64))

    def forward(self, x):
        return self.linear_q_down_proj(x).sum() + self.linear_kv_down_proj(x).sum()


def test_warns_on_mla_down_projections():
    """Megatron-Core trains MLA's down-projections as separate linears, which the export fuses."""
    with pytest.warns(UserWarning):
        _quantize(nn.Sequential(_MLADownProjections()), 64)


def test_refuses_weights_tied_to_an_unrounded_module():
    """Rounding a tied weight in place would round it for the module it is tied to as well."""
    model = nn.Sequential(_linear(torch.randn(32, 32)), _linear(torch.randn(32, 32)))
    model[1].weight = model[0].weight
    cfg = _config()
    cfg["quant_cfg"].append({"quantizer_name": "1.weight_quantizer", "enable": False})
    before = model[0].weight.clone()
    with pytest.raises(NotImplementedError):
        _quantize(model, 32, cfg)
    assert torch.equal(model[0].weight, before)


class _FusedExperts(nn.Module):
    """Experts in 3-D parameters, as transformers' MoE models hold them (quantized per expert)."""

    def __init__(self):
        super().__init__()
        self.num_experts = 2
        self.gate_up_proj = nn.Parameter(torch.randn(2, 64, 32, dtype=torch.bfloat16))
        self.down_proj = nn.Parameter(torch.randn(2, 32, 32, dtype=torch.bfloat16))
        self.act_fn = nn.SiLU()

    def forward(self, x):
        out = 0
        for e in range(self.num_experts):
            gate, up = F.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1)
            out = out + F.linear(self.act_fn(gate) * up, self.down_proj[e])
        return out


def test_refuses_fused_expert_weights_tied_to_another_module():
    """Each expert's weight is a view, whose base the other module also holds."""
    pytest.importorskip("transformers")  # its plugin quantizes the 3-D experts
    model = nn.Sequential(_FusedExperts())
    model.add_module("tied", nn.Module())
    model.tied.weight = model[0].gate_up_proj
    before = model[0].gate_up_proj.clone()
    with pytest.raises(NotImplementedError):
        _quantize(model, 32)
    assert torch.equal(model[0].gate_up_proj, before)


def test_calibrates_static_bias_inputs():
    """The weight-only pass leaves out activation quantizers, which see no data in it."""
    cfg = _config()
    input_cfg = {"num_bits": 8, "axis": None, "bias": {-1: None, "type": "static"}}
    cfg["quant_cfg"].append({"quantizer_name": "*input_quantizer", "cfg": input_cfg})
    linear = _quantize(_linear(torch.randn(32, 32)), 32, cfg)
    assert linear.input_quantizer.bias_value is not None


def test_refuses_to_round_a_model_again():
    """A failure after rounding leaves the weights rounded, which a retry would round again."""
    linear = _linear(torch.randn(32, 32))
    with pytest.raises(ZeroDivisionError):  # in the forward that follows the rounding
        mtq.quantize(linear, _config(), forward_loop=lambda m: 1 / 0)
    data = torch.randn(4, 32, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        mtq.calibrate(linear, "nvfp4_training_grid", forward_loop=lambda m: m(data))


class _TensorParallelGroupOf2:
    def is_initialized(self):
        return True

    def world_size(self):
        return 2


@pytest.mark.parametrize(
    ("last_block_type", "last_out_features", "last_tensor_parallel", "error"),
    [
        ("dynamic", 32, False, ValueError),
        ("static", 24, False, NotImplementedError),
        ("static", 32, True, NotImplementedError),
    ],
)
def test_refuses_before_changing_weights(
    last_block_type, last_out_features, last_tensor_parallel, error
):
    """A refusal of the last linear leaves the valid one before it unrounded too."""
    model = nn.Sequential(_linear(torch.randn(32, 64)), _linear(torch.randn(last_out_features, 32)))
    if last_tensor_parallel:  # kept by quantize, which sets only a missing parallel state
        state = ParallelState(data_parallel_group=-1)
        state.tensor_parallel_group = _TensorParallelGroupOf2()
        model[1]._parallel_state = state
    cfg = _config()
    cfg["quant_cfg"].append(
        {**_config(last_block_type)["quant_cfg"][-1], "quantizer_name": "1.weight_quantizer"}
    )
    before = [linear.weight.clone() for linear in model]
    with pytest.raises(error):
        _quantize(model, 64, cfg)
    assert all(torch.equal(linear.weight, b) for linear, b in zip(model, before))


def _failure_on_one_rank_job(rank, size, rounding):
    # Rank 1, like a pipeline stage holding a layer of its own, fails in the checks or the rounding.
    model = nn.Sequential(
        _linear(torch.randn(32, 64)),
        _linear(torch.randn(24 if rank and not rounding else 32, 32)),
    )
    for linear in model:  # a stage's own layers: no amax sync with the other ranks
        linear._parallel_state = ParallelState(data_parallel_group=-1)
    before = [linear.weight.clone() for linear in model]
    error = (MemoryError if rounding else NotImplementedError) if rank else RuntimeError
    fail = mock.patch(
        "modelopt.torch.quantization.model_calib._round_to_nvfp4_16x16_grid_",
        side_effect=MemoryError,
    )
    with bounded_collectives(), fail if rank and rounding else nullcontext(), pytest.raises(error):
        _quantize(model, 64)
    if not rounding:
        assert all(torch.equal(linear.weight, b) for linear, b in zip(model, before))


@pytest.mark.parametrize("rounding", [False, True])
def test_a_refusal_on_one_rank_refuses_on_every_rank(cpu_dist_workers, rounding):
    """A rank failing alone would leave the other waiting for it in calibration."""
    cpu_dist_workers.run(partial(_failure_on_one_rank_job, rounding=rounding))
