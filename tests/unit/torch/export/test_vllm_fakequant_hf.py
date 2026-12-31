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

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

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


def test_carry_over_unplaced_weights_writes_extra_shard_and_reindexes(tmp_path, monkeypatch):
    """A single-file base checkpoint (the common, unindexed case) gains a shard and an index.

    export_hf_vllm_fq_checkpoint's inplace_mem_efficient path deliberately never passes an
    explicit state_dict= to save_pretrained (it would crash on meta tensors for offloaded
    params -- see the comment at its call site), so there is no state_dict to merge unplaced
    weights into the way export_hf_checkpoint does. _carry_over_unplaced_weights instead writes
    them as their own shard after save_pretrained has already run, and rebuilds the index from
    every shard on disk so a checkpoint that started as a single unindexed file still ends up
    correctly indexed once a second file exists.
    """
    save_file({"model.embed.weight": torch.zeros(4, 4)}, str(tmp_path / "model.safetensors"))
    assert not (tmp_path / "model.safetensors.index.json").exists()

    extra = {
        "mtp.eh_proj.weight": torch.full((2, 2), 3.0),
        "mtp.norm.weight": torch.full((2,), 5.0),
    }
    monkeypatch.setattr(vfq, "read_unplaced_weights", lambda model: extra)

    vfq._carry_over_unplaced_weights(tmp_path, model=torch.nn.Module())

    shard_path = tmp_path / "model-carried-over.safetensors"
    assert shard_path.exists()

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    assert weight_map == {
        "model.embed.weight": "model.safetensors",
        "mtp.eh_proj.weight": "model-carried-over.safetensors",
        "mtp.norm.weight": "model-carried-over.safetensors",
    }
    assert index["metadata"]["total_size"] > 0

    with safe_open(str(shard_path), framework="pt") as f:
        assert set(f.keys()) == set(extra)
        assert torch.equal(f.get_tensor("mtp.eh_proj.weight"), extra["mtp.eh_proj.weight"])


def test_carry_over_unplaced_weights_extends_an_existing_sharded_index(tmp_path, monkeypatch):
    """A checkpoint save_pretrained already sharded keeps its own entries after the extra shard lands."""
    save_file({"a.weight": torch.zeros(2)}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({"b.weight": torch.zeros(2)}, str(tmp_path / "model-00002-of-00002.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 16},
                "weight_map": {
                    "a.weight": "model-00001-of-00002.safetensors",
                    "b.weight": "model-00002-of-00002.safetensors",
                },
            }
        )
    )

    extra = {"mtp.eh_proj.weight": torch.full((2, 2), 3.0)}
    monkeypatch.setattr(vfq, "read_unplaced_weights", lambda model: extra)

    vfq._carry_over_unplaced_weights(tmp_path, model=torch.nn.Module())

    weight_map = json.loads((tmp_path / "model.safetensors.index.json").read_text())["weight_map"]
    assert weight_map["a.weight"] == "model-00001-of-00002.safetensors"
    assert weight_map["b.weight"] == "model-00002-of-00002.safetensors"
    assert weight_map["mtp.eh_proj.weight"] == "model-carried-over.safetensors"


def test_carry_over_unplaced_weights_is_a_true_noop_when_nothing_to_carry(tmp_path, monkeypatch):
    """No unplaced weights means the checkpoint on disk is untouched, not merely unchanged in content.

    Writing a same-content index anyway would still be a behavior change for the (common) case of
    a model with nothing to carry: every plain export would gain an index.json it did not have
    before.
    """
    save_file({"model.embed.weight": torch.zeros(4, 4)}, str(tmp_path / "model.safetensors"))
    monkeypatch.setattr(vfq, "read_unplaced_weights", lambda model: {})

    vfq._carry_over_unplaced_weights(tmp_path, model=torch.nn.Module())

    assert not (tmp_path / "model-carried-over.safetensors").exists()
    assert not (tmp_path / "model.safetensors.index.json").exists()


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


@pytest.mark.parametrize("is_moe_model", [False, True], ids=["dense", "fused_moe"])
@pytest.mark.parametrize("inplace_mem_efficient", [False, True], ids=["copy", "inplace"])
def test_export_hf_vllm_fq_checkpoint_sequential_weight_quantizers(
    tmp_path, is_moe_model, inplace_mem_efficient
):
    from copy import deepcopy

    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3MoeConfig

    from modelopt.torch.utils import safe_load

    def _seq_fq(seq_q, w):
        for stage in seq_q:
            w = stage(w.float()).to(w.dtype)
        return w

    torch.manual_seed(0)
    kw = {
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
    }
    cfg = (
        Qwen3MoeConfig(**kw, moe_intermediate_size=32, num_experts=2, num_experts_per_tok=1)
        if is_moe_model
        else LlamaConfig(**kw)
    )
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).eval()
    w4a8_cfg = deepcopy(mtq.W4A8_AWQ_BETA_CFG)
    w4a8_cfg["algorithm"] = "max"
    mtq.quantize(model, w4a8_cfg, lambda m: m(torch.ones(1, 4, dtype=torch.long)))

    attn = model.model.layers[0].self_attn
    for proj, scale in ((attn.q_proj, 1.0), (attn.k_proj, 3.0), (attn.v_proj, 2.0)):
        proj.input_quantizer.pre_quant_scale = torch.full((32,), scale, dtype=torch.bfloat16)
    raw_o = attn.o_proj.weight.detach().clone()
    exp_o = _seq_fq(attn.o_proj.weight_quantizer, raw_o)
    exp_q = vfq.requant_weights_for_export(
        attn.q_proj.weight_quantizer, (attn.q_proj.weight.detach().float() * 0.5).bfloat16()
    )
    if is_moe_model:
        experts = model.model.layers[0].mlp.experts
        exp_gu0 = _seq_fq(
            experts.gate_up_proj_weight_quantizers[0], experts.gate_up_proj[0].detach()
        )

    vfq.export_hf_vllm_fq_checkpoint(
        model, export_dir=tmp_path, inplace_mem_efficient=inplace_mem_efficient
    )
    exported_sd = load_file(str(tmp_path / "model.safetensors"))
    assert torch.equal(exported_sd["model.layers.0.self_attn.o_proj.weight"], exp_o)
    assert torch.equal(exported_sd["model.layers.0.self_attn.q_proj.weight"], exp_q)

    fq_weights = safe_load(tmp_path / "vllm_fq_modelopt_state.pth")["modelopt_state_weights"]
    assert not any("weight_quantizer" in k for k in fq_weights)
    assert torch.equal(
        fq_weights["model.layers.0.self_attn.q_proj.input_quantizer"]["_pre_quant_scale"],
        torch.full((32,), 2.0, dtype=torch.bfloat16),
    )

    wq_leaves = list(attn.o_proj.weight_quantizer)
    if is_moe_model:
        assert torch.equal(
            exported_sd["model.layers.0.mlp.experts.0.gate_proj.weight"], exp_gu0[:32]
        )
        wq_leaves += [
            sub
            for qlist in (
                experts.gate_up_proj_weight_quantizers,
                experts.down_proj_weight_quantizers,
            )
            for seq_q in qlist
            for sub in seq_q
        ]
    assert all((not q.is_enabled) if inplace_mem_efficient else q.is_enabled for q in wq_leaves)
    if not inplace_mem_efficient:
        assert torch.equal(attn.o_proj.weight, raw_o)
