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
import mmap
import shutil
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from _test_utils.examples.megatron_example_runner import _load_example_module
from _test_utils.torch.distributed.utils import bounded_collectives, spawn_multiprocess_job
from safetensors.torch import save_file
from torch import nn

import modelopt.torch.opt as mto
from modelopt.recipe import ModelOptAutoQuantizeRecipe
from modelopt.torch.quantization.hf_to_megatron import ModuleMapping
from modelopt.torch.quantization.utils import is_quantized
from modelopt.torch.utils import safe_load, safe_save

_autoquant = _load_example_module("megatron_autoquant.py", "megatron_bridge")
auto_quantize_provenance = _autoquant.auto_quantize_provenance
run_auto_quantize = _autoquant.run_auto_quantize
validate_auto_quantize = _autoquant.validate_auto_quantize


class _MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_moe_experts=2)
        self.proj = nn.Linear(16, 16, bias=False)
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
        return self.proj(x)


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
    ("method", "finalize", "resume"),
    [
        ("gradient", None, "replaced"),
        ("kl_div", None, "replaced"),
        ("kl_div", "max", "complete"),
        ("gradient", None, "calibration"),
        ("kl_div", None, "calibration"),
    ],
)
def test_search_checkpoint_trains_after_roundtrip(tmp_path, method, finalize, resume, monkeypatch):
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
    initial_output = model(data[0]).detach() if ready else None
    if resume == "calibration":
        path = Path(kwargs["checkpoint"]) / "rank0.pth"
        state = safe_load(path, weights_only=True)
        state["candidate_stats"].clear()
        safe_save(state, path)
    model = _MoE().eval()
    model.load_state_dict(source)
    if resume == "replaced":
        read_checkpoint = _autoquant._checkpoint_state

        def replace_after_validation(checkpoint, *args):
            state = read_checkpoint(checkpoint, *args)
            path = Path(checkpoint) / "rank0.pth"
            replacement = path.with_suffix(".replacement")
            replacement.write_bytes(b"Replaced after Bridge validated the original state.")
            replacement.replace(path)
            return state

        monkeypatch.setattr(_autoquant, "_checkpoint_state", replace_after_validation)
    # Check recovery even when the caller enables shared checkpoint mappings.
    with torch.serialization.set_default_mmap_options(mmap.MAP_SHARED):
        assert run_auto_quantize(model, **kwargs)
    if resume == "calibration":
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
    if initial_output is not None:
        torch.testing.assert_close(expected, initial_output, rtol=0, atol=0)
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


@pytest.mark.parametrize("change", ["model", "calibration", "revision"])
def test_checkpoint_refuses_changed_input_content(tmp_path, change):
    model_path = tmp_path / "source"
    model_path.mkdir()
    weights = model_path / "model.safetensors"
    save_file({"weight": torch.arange(16, dtype=torch.float32)}, weights)
    tokens = [{"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3)}]
    data = [torch.randn(2, 16)]
    kwargs = {
        "recipe": _recipe("max"),
        "data_loader": data,
        "mappings": _MAPPINGS,
        "layer_indices": [0, 1],
        "forward_step": lambda m, x: m(x),
        "checkpoint": str(model_path / "scores"),
    }
    provenance = auto_quantize_provenance(model_path, tokens)
    assert not run_auto_quantize(_MoE().eval(), **kwargs, provenance=provenance)
    assert auto_quantize_provenance(model_path, tokens) == provenance
    if change == "model":
        save_file({"weight": torch.arange(16, dtype=torch.float32) + 1}, weights)
    elif change == "calibration":
        tokens[0]["input_ids"][0, 1] = 7
    else:
        resolved_revision = tmp_path / "another_snapshot"
        shutil.copytree(model_path, resolved_revision)
        model_path = resolved_revision
    fresh = _MoE().eval()
    with pytest.raises(ValueError, match="another recipe, source or layout"):
        run_auto_quantize(fresh, **kwargs, provenance=auto_quantize_provenance(model_path, tokens))
    assert not is_quantized(fresh)


def test_distributed_checkpoint_refuses_legacy_single_file(tmp_path):
    """Even a one-rank process group used to activate the unvalidated single-file fallback."""
    checkpoint = tmp_path / "legacy.pth"
    safe_save({}, checkpoint)
    torch.distributed.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    fresh = _MoE().eval()
    try:
        with pytest.raises(ValueError, match="checkpoint directory"):
            run_auto_quantize(
                fresh,
                recipe=_recipe("max"),
                data_loader=[torch.randn(2, 16)],
                mappings=_MAPPINGS,
                layer_indices=[0, 1],
                forward_step=lambda m, x: m(x),
                checkpoint=str(checkpoint),
            )
        assert not is_quantized(fresh)
        assert not (tmp_path / "legacy0.pth.bridge.json").exists()
    finally:
        torch.distributed.destroy_process_group()


def _mixed_checkpoint_stages(root, rank, size):
    for finalize in (None, "max"):
        checkpoint = Path(root) / str(finalize)
        recipe = _recipe(finalize)
        data = [torch.randn(2, 16)]
        kwargs = {
            "mappings": _MAPPINGS,
            "layer_indices": [0, 1],
            "forward_step": lambda m, x: m(x),
            "checkpoint": str(checkpoint),
        }
        assert run_auto_quantize(_MoE().eval(), recipe, data, **kwargs) == (finalize is None)
        path = checkpoint / f"rank{rank}.pth"
        if rank == 0:
            state = safe_load(path, weights_only=True)
            state["candidate_stats"] = {}
            safe_save(state, path)
        else:
            path.unlink()
        torch.distributed.barrier()

        def refuse_forward(model, batch):
            raise ValueError("Incomplete checkpoints must be refused before forwarding.")

        model = _MoE().eval()
        with bounded_collectives(), pytest.raises(ValueError):
            run_auto_quantize(model, recipe, data, **{**kwargs, "forward_step": refuse_forward})
        assert not is_quantized(model)


@pytest.mark.timeout(90)
def test_distributed_checkpoint_refuses_mixed_calibration(tmp_path):
    spawn_multiprocess_job(2, partial(_mixed_checkpoint_stages, str(tmp_path)), backend="gloo")


@pytest.mark.parametrize("activation_only", [False, True])
def test_finalization_keeps_no_quant_and_disabled_modules_over_fixed_baseline(
    tmp_path, activation_only
):
    torch.manual_seed(1)
    model = _MoE().eval()
    model.output_layer = nn.Linear(16, 16)
    source = copy.deepcopy(model.state_dict())
    recipe = _recipe("max", "gradient")
    recipe.quantize = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        ]
    }
    if activation_only:
        recipe.quantize.quant_cfg = [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "proj.input_quantizer", "cfg": {"num_bits": 8, "axis": None}},
        ]
    recipe.auto_quantize.constraints.effective_bits = 16
    recipe.auto_quantize.module_search_spaces[0].allow_no_quant = True
    recipe.auto_quantize.disabled_layers = ["*lm_head"]
    kwargs = {
        "recipe": recipe,
        "data_loader": [torch.randn(2, 16) for _ in range(2)],
        "mappings": [*_MAPPINGS, ModuleMapping("output_layer", ("lm_head",))],
        "layer_indices": [0, 1],
        "forward_step": lambda m, x: m(x),
        # Keep this tiny model's sensitivity scores above the LP solver's feasibility tolerance.
        "forward_backward_step": lambda m, x: (1e5 * m(x).square().mean()).backward(),
        "checkpoint": str(tmp_path / "scores"),
    }
    assert not run_auto_quantize(model, **kwargs)
    fresh = _MoE().eval()
    fresh.output_layer = nn.Linear(16, 16)
    fresh.load_state_dict(source)
    assert run_auto_quantize(fresh, **kwargs)
    path = tmp_path / "student.pth"
    mto.save(fresh, path)
    restored = _MoE().eval()
    restored.output_layer = nn.Linear(16, 16)
    restored = mto.restore(restored, path)
    assert restored.proj.weight_quantizer.is_enabled != activation_only
    assert restored.proj.input_quantizer.is_enabled == activation_only
    fixed_quantizer = (
        restored.proj.input_quantizer if activation_only else restored.proj.weight_quantizer
    )
    assert fixed_quantizer.num_bits == 8
    assert all(
        not layer.weight_quantizer.is_enabled
        for name, layer in restored.named_modules()
        if hasattr(layer, "weight_quantizer") and name != "proj"
    )
