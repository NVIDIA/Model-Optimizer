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

"""Exercise native-name recipe search, finalization, and checkpoint reuse without Megatron."""

import copy

import pytest
import torch
from torch import nn

import modelopt.torch.opt as mto
from examples.megatron_bridge.megatron_autoquant import run_auto_quantize, validate_auto_quantize
from modelopt.recipe import ModelOptAutoQuantizeRecipe
from modelopt.torch.quantization.hf_to_megatron import ModuleMapping
from modelopt.torch.quantization.utils import is_quantized


class _MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList()
        for _ in range(2):
            layer = nn.Module()
            layer.mlp = nn.Module()
            layer.mlp.experts = nn.Module()
            layer.mlp.experts.local_experts = nn.ModuleList()
            for _ in range(2):
                expert = nn.Module()
                expert.linear_fc1 = nn.Linear(16, 16, bias=False)
                expert.linear_fc2 = nn.Linear(16, 16, bias=False)
                layer.mlp.experts.local_experts.append(expert)
            self.decoder.layers.append(layer)

    def forward(self, x):
        for layer in self.decoder.layers:
            x = (
                sum(e.linear_fc2(e.linear_fc1(x).relu()) for e in layer.mlp.experts.local_experts)
                / 2
            )
        return x


_MAPPINGS = [
    ModuleMapping(
        f"decoder.layers.*.mlp.experts.local_experts.*.{fc}",
        (f"backbone.layers.*.mixer.experts.*.{hf}",),
    )
    for fc, hf in [("linear_fc1", "up_proj"), ("linear_fc2", "down_proj")]
]


def _recipe(finalize=None, method="kl_div"):
    return ModelOptAutoQuantizeRecipe.model_validate(
        {
            "quantize": {"quant_cfg": [{"quantizer_name": "*", "enable": False}]},
            "auto_quantize": {
                "constraints": {"effective_bits": 6},
                "auto_quantize_method": method,
                "score_size": 2,
                "finalize_algorithm": finalize,
                "module_search_spaces": [
                    {
                        "module_name_patterns": ["*mixer.experts*"],
                        "allow_no_quant": False,
                        "candidate_formats": [
                            {
                                "quant_cfg": [
                                    {"quantizer_name": "*", "enable": False},
                                    {
                                        "quantizer_name": "*weight_quantizer",
                                        "cfg": {"num_bits": bits, "axis": 0},
                                    },
                                ]
                            }
                            for bits in (4, 8)
                        ],
                    }
                ],
            },
        }
    )


@pytest.mark.parametrize(
    ("method", "finalize"), [("gradient", None), ("kl_div", None), ("kl_div", "max")]
)
def test_search_checkpoint_trains_after_roundtrip(tmp_path, method, finalize):
    """HF selectors reach native experts; the selected student survives checkpointing and KD."""
    torch.manual_seed(1)
    model = _MoE().eval()
    source = copy.deepcopy(model.state_dict())
    teacher = copy.deepcopy(model)
    data = [torch.randn(2, 16) for _ in range(2)]
    kwargs = {
        "recipe": _recipe(finalize, method),
        "data_loader": data,
        "mappings": _MAPPINGS,
        "layer_indices": [0, 1],
        "forward_step": lambda m, x: m(x),
        "forward_backward_step": lambda m, x: m(x).square().mean().backward(),
        "checkpoint": str(tmp_path / "search.pth"),
        "provenance": {"source": "tiny"},
    }
    ready = run_auto_quantize(model, **kwargs)
    assert ready == (finalize is None)
    if not ready:
        model = _MoE().eval()
        model.load_state_dict(source)
        assert run_auto_quantize(model, **kwargs)
    for layer in model.decoder.layers:
        choices = {
            getattr(e, fc).weight_quantizer.num_bits
            for e in layer.mlp.experts.local_experts
            for fc in ("linear_fc1", "linear_fc2")
        }
        assert len(choices) == 1 and choices <= {4, 8}
        assert all(
            getattr(e, fc).weight_quantizer.is_enabled
            for e in layer.mlp.experts.local_experts
            for fc in ("linear_fc1", "linear_fc2")
        )
    expected = model(data[0]).detach()
    path = tmp_path / "student.pth"
    mto.save(model, path)
    restored = mto.restore(_MoE().eval(), path)
    torch.testing.assert_close(restored(data[0]), expected, rtol=0, atol=0)
    optimizer = torch.optim.SGD(restored.parameters(), lr=0.01)
    before = (
        restored.decoder.layers[0].mlp.experts.local_experts[0].linear_fc1.weight.detach().clone()
    )
    optimizer.zero_grad()
    (restored(data[0]) - teacher(data[0]).detach()).square().mean().backward()
    optimizer.step()
    assert not torch.equal(
        before, restored.decoder.layers[0].mlp.experts.local_experts[0].linear_fc1.weight
    )

    fresh = _MoE()
    with pytest.raises(ValueError):
        run_auto_quantize(fresh, **{**kwargs, "provenance": {"source": "another model"}})
    assert not is_quantized(fresh)


@pytest.mark.parametrize("options", [{"pp_size": 2}, {"cp_size": 2}, {"compress": True}])
def test_unsupported_search_mode_is_refused(options):
    with pytest.raises(ValueError):
        validate_auto_quantize(_recipe(), **options)
