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

"""Tests for the vLLM fake-quant exporter's checkpoint-weight carry-over."""

from types import SimpleNamespace

import pytest
import torch

import modelopt.torch.quantization as mtq
from modelopt.torch.export.layerwise_export import assert_layerwise_export_supported
from modelopt.torch.export.plugins import vllm_fakequant_hf as vfq
from modelopt.torch.export.quant_utils import get_quantization_format, uses_prq_quantization
from modelopt.torch.export.unified_export_hf import (
    HAS_DIFFUSERS,
    _export_diffusers_checkpoint,
    _prepare_model_for_export,
)
from modelopt.torch.quantization.prq import pack_weight


def test_prq_is_fakequant_exportable_and_unpacking_exporters_refuse_it(tmp_path):
    """The fake-quant path takes PRQ; exporters that cannot pack PRQ weights refuse it."""
    model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 16))
    prq = {"num_bits": "prq3", "block_sizes": {-1: 16}, "backend": "prq"}
    cfg = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "0.weight_quantizer", "cfg": prq},
        ],
        "algorithm": None,
    }
    mtq.quantize(model, cfg)
    # The fake-quant path folds a pre_quant_scale; the packed export cannot record one.
    model[0].input_quantizer.pre_quant_scale = torch.ones(16)

    assert get_quantization_format(model) == "prq3"
    assert vfq._resmooth_experts_for_export(model, model.state_dict()) == ({}, set())
    assert uses_prq_quantization(model)
    packed_exports = [lambda: assert_layerwise_export_supported(model)]
    if HAS_DIFFUSERS:
        # Diffusers export, through the duck-typed LTX-2 pipeline it also accepts.
        packed_exports.append(
            lambda: _export_diffusers_checkpoint(
                SimpleNamespace(stage_1_model_ledger=SimpleNamespace(transformer=lambda: model)),
                None,
                tmp_path,
                None,
            )
        )
    for packed_export in packed_exports:
        with pytest.raises(NotImplementedError, match="does not pack PRQ weights"):
            packed_export()
    with pytest.raises(NotImplementedError, match="pre-scaled or rotated"):
        pack_weight(model[0].weight, model[0].weight_quantizer, model[0].input_quantizer)
    assert not any(tmp_path.iterdir())


_WEIGHT_ONLY = [{"quantizer_name": "*input_quantizer", "enable": False}]
_PRQ = {"num_bits": "prq3", "backend": "prq"}


@pytest.mark.parametrize(
    ("in_features", "block_size", "algorithm", "entries", "error", "match"),
    [
        (16, {-1: 16}, None, _WEIGHT_ONLY, NotImplementedError, "per-tensor amax"),
        (16, {-1: 16}, "max", _WEIGHT_ONLY, NotImplementedError, "per-tensor amax"),
        (
            16,
            {-1: 16, "type": "dynamic"},
            "max",
            [{"quantizer_name": "*input_quantizer", "cfg": [{"num_bits": 8, "axis": None}] * 2}],
            NotImplementedError,
            "weight-only",
        ),
        (
            16,
            {-1: 16, "type": "dynamic"},
            "max",
            [*_WEIGHT_ONLY, {"quantizer_name": "*output_quantizer", "cfg": {"num_bits": 8}}],
            NotImplementedError,
            "weight-only",
        ),
        (
            16,
            {-1: 16, "type": "dynamic"},
            "max",
            [*_WEIGHT_ONLY, {"quantizer_name": "*output_quantizer", "cfg": [{"num_bits": 8}] * 2}],
            NotImplementedError,
            "weight-only",
        ),
        (
            16,
            {-1: 16, "type": "dynamic"},
            "max",
            [
                *_WEIGHT_ONLY,
                {"quantizer_name": "*output_quantizer", "cfg": {"rotate": True}, "enable": False},
            ],
            NotImplementedError,
            "pre-scaled or rotated",
        ),
        (
            16,
            None,
            "max",
            [{"quantizer_name": "*input_quantizer", "cfg": {**_PRQ, "block_sizes": {-1: 16}}}],
            NotImplementedError,
            "only weight quantizers",
        ),
        (12, {-1: 4, "type": "dynamic"}, "max", _WEIGHT_ONLY, ValueError, "two per three bytes"),
        (24, {-1: 12, "type": "dynamic"}, "max", _WEIGHT_ONLY, ValueError, "divides 256"),
    ],
    ids=[
        "uncalibrated",
        "per-block-amax",
        "sequential-input-quantizer",
        "output-quantizer",
        "sequential-output-quantizer",
        "rotated-output",
        "prq-input-quantizer",
        "odd-12-bit-seed-count",
        "block-size-not-dividing-256",
    ],
)
def test_packed_prq_export_refuses_unpackable_layers_before_changing_the_model(
    in_features, block_size, algorithm, entries, error, match
):
    model = torch.nn.Sequential(torch.nn.Linear(in_features, 16))
    weight_entry = {
        "quantizer_name": "*weight_quantizer",
        "cfg": {**_PRQ, "block_sizes": block_size},
    }
    mtq.quantize(
        model,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                weight_entry
                if block_size
                else {"quantizer_name": "*weight_quantizer", "enable": False},
            ],
            "algorithm": algorithm,
        },
    )
    # After calibration: no forward needs to run through the activation quantizers.
    mtq.set_quantizer_by_cfg(model, entries)
    weight = model[0].weight.detach().clone()

    with pytest.raises(error, match=match):
        _prepare_model_for_export(model, None, False)
    assert torch.equal(model[0].weight, weight)


def test_resmooth_finds_awq_groups_behind_a_prq_layer():
    class SharedInputs(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(4, 16)
            self.first = torch.nn.Linear(16, 16, bias=False)
            self.left = torch.nn.Linear(16, 4, bias=False)
            self.right = torch.nn.Linear(16, 4, bias=False)

        def forward(self, ids):
            hidden = self.first(self.embed(ids))
            return self.left(hidden) + self.right(hidden)

    model = SharedInputs()
    awq = {"num_bits": 4, "block_sizes": {-1: 8}}
    mtq.quantize(
        model,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "first.weight_quantizer",
                    "cfg": {**_PRQ, "block_sizes": {-1: 16}},
                },
                *(
                    {"quantizer_name": f"{name}.{quantizer}", "cfg": cfg}
                    for name in ("left", "right")
                    for quantizer, cfg in [
                        ("weight_quantizer", awq),
                        ("input_quantizer", {"num_bits": 8, "axis": None}),
                    ]
                ),
            ],
            "algorithm": "max",
        },
        forward_loop=lambda m: m(torch.ones(1, 2, dtype=torch.long)),
    )
    model.left.input_quantizer.pre_quant_scale = torch.full((16,), 1.0)
    model.right.input_quantizer.pre_quant_scale = torch.full((16,), 3.0)

    assert get_quantization_format(model) == "prq3"
    overrides, changed = vfq._resmooth_experts_for_export(model, model.state_dict())

    assert changed == {"left.weight", "right.weight"}
    assert torch.equal(overrides["left.input_quantizer"][0], torch.full((16,), 2.0))
