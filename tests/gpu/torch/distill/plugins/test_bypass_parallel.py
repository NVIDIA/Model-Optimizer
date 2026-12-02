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

"""Real fused-expert TP geometry and quantizer-field VJPs."""

import copy

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.placement_types import _StridedShard
from torch.nn import functional as F

import modelopt.torch.quantization as mtq
from modelopt.torch.distill._bypass_parallel import (
    BypassMeshContext,
    _tp_quantizer_layouts,
    prepare_quantizer_partitions,
)
from modelopt.torch.distill.plugins.transformers.bypass import _require_transformers
from modelopt.torch.distill.plugins.transformers.parallel import (
    _validate_parameter_geometry,
    apply_hf_tensor_parallelism,
    validate_hf_tensor_parallelism,
)

try:
    _require_transformers()
except ImportError as exc:
    pytest.skip(str(exc), allow_module_level=True)


def _linear_pair():
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8, bias=False), torch.nn.Linear(8, 8, bias=False)
    )
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        ],
        "algorithm": "max",
    }
    return mtq.quantize(model, config, lambda model: model(torch.randn(2, 8)))


def _native_geometry_preflight_worker(rank, size):
    # Stable 5.23 private modules exist only after the module-level version gate.
    from transformers import Qwen3MoeConfig
    from transformers.distributed.expert_parallel import MoEParamShard
    from transformers.distributed.tensor_parallel import ALL_PARALLEL_STYLES
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    from modelopt.torch.quantization.plugins.huggingface import register_fused_experts_on_the_fly

    mesh = init_device_mesh("cpu", (size,), mesh_dim_names=("tp",))
    with pytest.raises(ValueError, match="one-dimensional"):
        validate_hf_tensor_parallelism(
            torch.nn.Module(), init_device_mesh("cpu", (1, size), mesh_dim_names=("dp", "tp"))
        )
    pair = _linear_pair()
    for plan in (
        # HF would shard the weight before failing on the module style.
        {"0.weight": "colwise", "0": "unknown_style"},
        # A colwise forward hook cannot consume a rowwise local weight.
        {"0.weight": "rowwise", "0": "colwise"},
    ):
        with pytest.raises(ValueError):
            validate_hf_tensor_parallelism(pair, mesh, plan)
    validate_hf_tensor_parallelism(pair, mesh, {"0.weight": "colwise", "0": "colwise_rep"})
    # One threshold cannot serve both a sharded and an unsharded weight.
    pair[1].weight_quantizer = pair[0].weight_quantizer
    before = copy.deepcopy(pair.state_dict())
    with pytest.raises(ValueError, match="incompatible TP layouts"):
        validate_hf_tensor_parallelism(pair, mesh, {"0.weight": "colwise"})
    validate_hf_tensor_parallelism(pair, mesh, {"0.weight": "colwise", "1.weight": "colwise"})
    assert all(torch.equal(value, before[name]) for name, value in pair.state_dict().items())
    apply_hf_tensor_parallelism(pair, mesh, {"0.weight": "colwise"})
    with pytest.raises(ValueError, match="incompatible TP layouts"):
        _tp_quantizer_layouts(pair)
    expert_mesh = init_device_mesh("cpu", (size,), mesh_dim_names=("ep",))
    torch.manual_seed(54)
    config = Qwen3MoeConfig(
        hidden_size=8, moe_intermediate_size=8, num_experts=4, num_experts_per_tok=1
    )
    config._experts_implementation = "eager"
    original = torch.nn.Module()
    original.experts = Qwen3MoeExperts(config)
    with torch.no_grad():
        for parameter in original.parameters():
            parameter.normal_(std=0.3)
    register_fused_experts_on_the_fly(original)
    mtq.quantize(
        original,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*gate_up_proj_weight_quantizers*",
                    # Clipped STE saves the placed threshold for backward.
                    "cfg": {"num_bits": 8, "axis": 0, "pass_through_bwd": False},
                },
            ],
            "algorithm": "max",
        },
        lambda model: model.experts(
            torch.randn(4, 8), torch.arange(4).reshape(4, 1), torch.ones(4, 1)
        ),
    )
    before = copy.deepcopy(original.state_dict())
    parameter = original.experts.gate_up_proj
    quantizers = original.experts.gate_up_proj_weight_quantizers
    with pytest.raises(ValueError, match="physical matrix or fused expert views"):
        validate_hf_tensor_parallelism(original, mesh, {"experts.gate_up_proj": "grouped_gemm"})
    # The same whole-expert placement is legal on EP and must remain metadata-only here.
    _validate_parameter_geometry(
        original.experts,
        "gate_up_proj",
        ALL_PARALLEL_STYLES["grouped_gemm"],
        expert_mesh,
        "experts.gate_up_proj",
        allow_expert_axis=True,
    )
    with pytest.raises(ValueError, match="physical matrix or fused expert views"):
        _validate_parameter_geometry(
            original.experts,
            "gate_up_proj",
            MoEParamShard(_StridedShard(0, split_factor=2), shards_expert_dim=True),
            expert_mesh,
            "experts.gate_up_proj",
            allow_expert_axis=True,
        )
    assert original.experts.gate_up_proj is parameter
    assert original.experts.num_experts == 4 and len(quantizers) == 4
    assert all(torch.equal(value, before[name]) for name, value in original.state_dict().items())
    for style in ("packed_colwise", "rowwise"):
        model = copy.deepcopy(original)
        plan = validate_hf_tensor_parallelism(model, mesh, {"experts.gate_up_proj": style})
        apply_hf_tensor_parallelism(model, mesh, plan)
        context = BypassMeshContext(device_mesh=mesh)
        placed = model.experts.gate_up_proj_weight_quantizers
        global_amax = [quantizer.amax for quantizer in placed]
        if rank == 1:
            placed[0].enable_calib()
        # A single rank's refusal stops every rank before any field changes.
        with pytest.raises(ValueError, match="calibration must be disabled"):
            prepare_quantizer_partitions(model, context)
        assert all(q.amax is amax for q, amax in zip(placed, global_amax))
        placed[0].disable_calib()
        # PTQ and evaluation callers may hold inference mode; fields must still train.
        with torch.inference_mode():
            prepare_quantizer_partitions(model, context)
        local = model.experts.gate_up_proj.to_local()
        for index, quantizer in enumerate(model.experts.gate_up_proj_weight_quantizers):
            reference_weight = quantizers[index](parameter[index])
            amax = quantizers[index].amax
            if style == "packed_colwise":
                rows = torch.cat((torch.arange(4) + rank * 4, torch.arange(4) + 8 + rank * 4))
                reference_weight, amax = reference_weight[rows], amax[rows]
            else:
                reference_weight = reference_weight[:, rank * 4 : (rank + 1) * 4]
            torch.testing.assert_close(quantizer.amax, amax, rtol=0, atol=0)
            inputs = torch.randn(3, local.shape[-1], requires_grad=True)
            expected_inputs = inputs.detach().clone().requires_grad_()
            actual = F.linear(inputs, quantizer(local[index]))
            expected = F.linear(expected_inputs, reference_weight)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual.square().sum().backward()
            expected.square().sum().backward()
            torch.testing.assert_close(inputs.grad, expected_inputs.grad, rtol=0, atol=0)


@pytest.mark.timeout(180)
def test_native_geometry_preflight_matches_physical_field_ownership(bypass_cpu_workers):
    bypass_cpu_workers.run(_native_geometry_preflight_worker)
