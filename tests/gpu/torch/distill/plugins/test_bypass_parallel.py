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
from torch.nn import functional as F

import modelopt.torch.quantization as mtq
from modelopt.torch.distill.plugins.transformers.bypass import _require_transformers

try:
    _require_transformers()
except ImportError as exc:
    pytest.skip(str(exc), allow_module_level=True)


def _native_geometry_preflight_worker(rank, size):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor.placement_types import _StridedShard
    from transformers import Qwen3MoeConfig
    from transformers.distributed.expert_parallel import MoEParamShard
    from transformers.distributed.tensor_parallel import ALL_PARALLEL_STYLES
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    from modelopt.torch.distill._bypass_parallel import (
        _tp_quantizer_layouts,
        apply_tp_quantizer_fields,
    )
    from modelopt.torch.distill.plugins.transformers.parallel import (
        _validate_parameter_geometry,
        apply_hf_tensor_parallelism,
        validate_hf_tensor_parallelism,
    )
    from modelopt.torch.quantization.plugins.huggingface import register_fused_experts_on_the_fly

    mesh = init_device_mesh("cpu", (size,), mesh_dim_names=("tp",))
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
                    "cfg": {"num_bits": 8, "axis": 0},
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
        plan = {"experts.gate_up_proj": style}
        validate_hf_tensor_parallelism(model, mesh, plan)
        apply_hf_tensor_parallelism(model, mesh, plan)
        for quantizer, fields, _, _ in _tp_quantizer_layouts(model):
            apply_tp_quantizer_fields(quantizer, fields)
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
