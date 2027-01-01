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

import argparse
import getpass
import importlib
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from _test_utils.mlflow import clean_env  # noqa: F401
from _test_utils.torch.transformers_models import (
    _TinyQwen35Tokenizer,
    create_tiny_qwen3_5_moe_vl_dir,
    create_tiny_qwen3_dir,
    get_tiny_qwen3,
    get_tiny_tokenizer,
)
from safetensors.torch import load_file, save_file
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    Qwen2VLImageProcessor,
    Qwen3_5MoeConfig,
    Qwen3MoeConfig,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.recipe import load_recipe
from modelopt.recipe.config import (
    AutoQuantizeConfig,
    AutoQuantizeConstraints,
    ModelOptAutoQuantizeRecipe,
)
from modelopt.recipe.presets import QUANT_CFG_CHOICES, RecipeSupersededAction
from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization.config import QuantizeConfig
from modelopt.torch.utils import mlflow as mlflow_lib
from modelopt.torch.utils import safe_load, safe_save
from modelopt.torch.utils.distributed import (
    DistributedState,
    DistributionPlan,
    set_distribution_plan,
)
from modelopt.torch.utils.mlflow import describe_run, run_tags
from modelopt.torch.utils.plugins.hf_checkpoint_utils import indexed_weight_map

_EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples" / "hf_ptq"


def _import_hf_ptq(monkeypatch):
    monkeypatch.syspath_prepend(str(_EXAMPLES_DIR))
    return importlib.import_module("hf_ptq")


@pytest.fixture
def example_utils(monkeypatch):
    """The MLflow wiring lives beside the other hf_ptq helpers."""
    monkeypatch.syspath_prepend(str(_EXAMPLES_DIR))
    return importlib.import_module("example_utils")


def _parse_hf_ptq_args(monkeypatch, *args):
    hf_ptq = _import_hf_ptq(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["hf_ptq.py", *args])
    parsed_args = hf_ptq.parse_args()
    parsed_args.dataset = (
        parsed_args.dataset.split(",")
        if isinstance(parsed_args.dataset, str)
        else parsed_args.dataset
    )
    parsed_args.calib_size = [int(num_sample) for num_sample in parsed_args.calib_size.split(",")]
    # As main() leaves a single-process run's args.
    parsed_args.dist_state = DistributedState(rank=0, world_size=1, device=torch.device("cpu"))
    return hf_ptq, parsed_args


def test_recipe_help_distinguishes_weight_and_kv_autoquant(monkeypatch, capsys):
    hf_ptq = _import_hf_ptq(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["hf_ptq.py", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        hf_ptq.parse_args()

    assert exc_info.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "weight AutoQuantize recipes use their kv_cache setting" in help_text
    assert "KV-cache AutoQuantize recipes select per-layer K/V formats" in help_text


@pytest.mark.parametrize(
    ("recipe", "batch_size", "expected"),
    [
        (None, 0, 4),
        ("general/ptq/nvfp4_default-kv_fp8_cast", 0, 4),
        ("general/auto_quantize/nvfp4_fp8_at_5p4bits", 0, 1),
        ("general/auto_quantize/kv_fp8_nvfp4_cast_kl_div_at_5p4bits", 0, 1),
        ("general/auto_quantize/nvfp4_fp8_gradient_then_kv_fp8_nvfp4_cast_kl_div_at_5p4bits", 0, 1),
        ("general/auto_quantize/kv_fp8_nvfp4_cast_kl_div_at_5p4bits", 2, 2),
    ],
)
@pytest.mark.parametrize("launch", ["use_fsdp2", "several_ranks"])
def test_distributed_default_batch_size_is_limited_to_autoquant(
    monkeypatch, launch, recipe, batch_size, expected
):
    """Under FSDP2 or on several ranks, AutoQuantize probes no batch size: a rank running out of
    memory while probing would leave the others in the probe's collectives."""
    monkeypatch.setenv("RANK", "0")
    cli = ["--pyt_ckpt_path", "/local/model", "--batch_size", str(batch_size)]
    if launch == "use_fsdp2":
        cli.append("--use_fsdp2")
    if recipe is not None:
        cli += ["--recipe", recipe]
    hf_ptq, args = _parse_hf_ptq_args(monkeypatch, *cli)
    if launch == "several_ranks":  # torchrun without FSDP2
        args.dist_state = DistributedState(rank=0, world_size=2, device=torch.device("cpu"))
    # GPU memory probing and dataset loading are unavailable in this offline argument test.
    monkeypatch.setattr(hf_ptq, "get_max_batch_size", lambda *_args, **_kwargs: 4)

    def stop_before_dataset_loading(*_args, **_kwargs):
        raise RuntimeError("batch size selected")

    monkeypatch.setattr(hf_ptq, "make_calib_dataloader", stop_before_dataset_loading)
    model = torch.nn.Module()
    with pytest.raises(RuntimeError, match="batch size selected"):
        hf_ptq.quantize_main(args, model, model, None, False, None, None, torch.device("cpu"))
    assert args.batch_size == expected


def test_hf_ptq_kv_autoquant_invokes_public_api(monkeypatch):
    """The HF entry point runs the real public KV AutoQuant path on an offline Qwen fixture."""
    hf_ptq = _import_hf_ptq(monkeypatch)
    monkeypatch.setattr(
        tensor_quant,
        "dynamic_block_quantize_op",
        lambda inputs, *_args, **_kwargs: torch.zeros_like(inputs),
    )
    model = get_tiny_qwen3(num_hidden_layers=1)
    aq = load_recipe("general/auto_quantize/kv_fp8_nvfp4_cast_kl_div_at_5p4bits").auto_quantize
    args = SimpleNamespace(
        qformat="fp8",
        calib_with_images=False,
        inference_pipeline_parallel=1,
        use_fsdp2=False,
        kv_cache_qformat="none",
        batch_size=1,
        auto_quantize_checkpoint=None,
        kv_auto_quantize_checkpoint=None,
    )
    data = [{"input_ids": torch.randint(0, model.config.vocab_size, (1, 8))}]

    hf_ptq.auto_quantize(args, model, data, aq, full_model=model)

    attention = model.model.layers[0].self_attn
    assert attention.k_bmm_quantizer.num_bits == (2, 1)
    assert attention.v_bmm_quantizer.num_bits == (2, 1)
    assert attention.k_bmm_quantizer.amax == 448.0
    assert attention.v_bmm_quantizer.amax == 448.0


def test_hf_ptq_runs_weight_then_kv_autoquantize_stages(monkeypatch):
    hf_ptq = _import_hf_ptq(monkeypatch)
    weight_aq = AutoQuantizeConfig(
        constraints=AutoQuantizeConstraints(effective_bits=8.0),
        candidate_formats=[QuantizeConfig(**QUANT_CFG_CHOICES["fp8"])],
    )
    kv_aq = AutoQuantizeConfig(
        constraints=AutoQuantizeConstraints(effective_bits=8.0, cost_model="kv_cache"),
        candidate_formats=[
            QuantizeConfig(
                quant_cfg=[
                    {
                        "quantizer_name": "*[kv]_bmm_quantizer",
                        "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
                    }
                ],
                algorithm=None,
                effective_bits=8.0,
            )
        ],
        auto_quantize_method="kl_div",
    )
    recipe = ModelOptAutoQuantizeRecipe(auto_quantize=weight_aq, kv_auto_quantize=kv_aq)
    calls = []
    monkeypatch.setattr(hf_ptq, "auto_quantize", lambda *_args, **kwargs: calls.append(kwargs))

    hf_ptq._run_auto_quantize_recipe(
        SimpleNamespace(
            auto_quantize_checkpoint="weight-search.pth",
            kv_auto_quantize_checkpoint="kv-search.pth",
        ),
        recipe,
        torch.nn.Module(),
        torch.nn.Module(),
        None,
        False,
        [],
        False,
    )

    assert [call["aq_config"] for call in calls] == [weight_aq, kv_aq]
    assert calls[0]["allow_uniform_kv"] is False
    assert calls[0]["checkpoint"] == "weight-search.pth"
    assert calls[1]["checkpoint"] == "kv-search.pth"


def test_hf_ptq_finalizes_searched_and_merged_scores(monkeypatch, tmp_path):
    """Directory checkpoints, as the searcher lays them out, reach the merge and the finalize."""
    hf_ptq = _import_hf_ptq(monkeypatch)
    monkeypatch.setattr(
        tensor_quant,
        "dynamic_block_quantize_op",
        lambda inputs, *_args, **_kwargs: torch.zeros_like(inputs),
    )
    recipe = ModelOptAutoQuantizeRecipe(
        auto_quantize=AutoQuantizeConfig(
            constraints=AutoQuantizeConstraints(effective_bits=6.0),
            candidate_formats=[
                QuantizeConfig(**QUANT_CFG_CHOICES["fp8"]),
                QuantizeConfig(**QUANT_CFG_CHOICES["nvfp4"]),
            ],
            finalize_algorithm="max",
            # A "*" entry, as a whole KV-only config starts, must not reset the frozen formats.
            kv_cache=QuantizeConfig(
                quant_cfg=[
                    {"quantizer_name": "*", "enable": False},
                    {
                        "quantizer_name": "*[kv]_bmm_quantizer",
                        "cfg": {"num_bits": (4, 3), "use_constant_amax": True},
                    },
                ]
            ),
        )
    )
    input_ids = torch.arange(8).unsqueeze(0)
    data = [{"input_ids": input_ids, "labels": input_ids.clone()}]

    def run(checkpoint, aq_recipe=recipe, **flags):
        model = get_tiny_qwen3(num_hidden_layers=1)
        args = SimpleNamespace(
            qformat="fp8",
            calib_with_images=False,
            inference_pipeline_parallel=1,
            use_fsdp2=False,
            kv_cache_qformat="none",
            batch_size=1,
            auto_quantize_checkpoint=str(tmp_path / checkpoint),
            kv_auto_quantize_checkpoint=None,
            auto_quantize_format_shard=None,
            auto_quantize_merge_shards=None,
            local_checkpoint_path="dummy",
            hub_model_id=None,
            cast_mxfp4_to_nvfp4=False,
            layerwise_export=False,
            specdec_offline_dataset=None,
        )
        vars(args).update(flags)
        ready = hf_ptq._run_auto_quantize_recipe(
            args, aq_recipe, model, model, None, False, data, False
        )
        return ready, model

    # Unsharded: the search saves the scores, and the rerun finalizes a fresh model.
    ready, model = run("search")
    assert not ready and not model.model.layers[0].self_attn.k_bmm_quantizer.is_enabled
    ready, model = run("search")
    assert ready
    assert model.model.layers[0].mlp.down_proj.weight_quantizer.is_enabled
    assert model.model.layers[0].self_attn.k_bmm_quantizer.is_enabled
    # An existing file without an extension is read as is, as the searcher loads it.
    (tmp_path / "legacy").write_bytes((tmp_path / "search" / "rank0.pth").read_bytes())
    assert run("legacy")[0]
    # Another method's scores are refused, as a resumed search refuses them.
    kl_div = ModelOptAutoQuantizeRecipe(
        auto_quantize=recipe.auto_quantize.model_copy(update={"auto_quantize_method": "kl_div"})
    )
    with pytest.raises(ValueError, match="gradient scores"):
        run("search", kl_div)
    # So are scores taken for other candidate formats.
    fp8_only = ModelOptAutoQuantizeRecipe(
        auto_quantize=recipe.auto_quantize.model_copy(
            update={"candidate_formats": [QuantizeConfig(**QUANT_CFG_CHOICES["fp8"])]}
        )
    )
    with pytest.raises(ValueError, match="quantization_formats do not match"):
        run("search", fp8_only)
    # So are another KL context's; a checkpoint that records none was scored without one.
    state = safe_load(tmp_path / "search" / "rank0.pth")
    state["method"] = "kl_div"
    del state["scoring_config"]
    safe_save(state, tmp_path / "kl_div.pth")
    lowest = ModelOptAutoQuantizeRecipe(
        auto_quantize=kl_div.auto_quantize.model_copy(
            update={"method_options": {"context_quant_level": "lowest"}}
        )
    )
    with pytest.raises(ValueError, match="scoring options"):
        run("kl_div.pth", lowest)
    assert run("kl_div.pth", kl_div)[0]
    # And Aumann-Shapley scores taken along other paths: 4 path nodes, where the recipe has 2.
    signature = {"version": 1, "path_variant": "module_output_replay_v1", "damage_link": "coverage"}
    state.update(method="aumann_shapley", scoring_signature={**signature, "num_path_nodes": 4})
    safe_save(state, tmp_path / "shapley.pth")
    shapley = ModelOptAutoQuantizeRecipe(
        auto_quantize=kl_div.auto_quantize.model_copy(
            update={"auto_quantize_method": "aumann_shapley"}
        )
    )
    with pytest.raises(ValueError, match="scoring signature"):
        run("shapley.pth", shapley)

    for index in range(2):
        assert not run(f"shard{index}", auto_quantize_format_shard=(index, 2))[0]
    shards = f"{tmp_path / 'shard0'},{tmp_path / 'shard1'}"
    assert run("merged", auto_quantize_merge_shards=shards)[0]
    assert (tmp_path / "merged" / "rank0.pth").is_file()


@pytest.mark.parametrize("refusal", ["kv_followup", "distributed"])
def test_hf_ptq_refuses_finalize_and_shards_before_searching(monkeypatch, refusal):
    hf_ptq = _import_hf_ptq(monkeypatch)
    recipe = load_recipe(
        "general/auto_quantize/nvfp4_fp8_gradient_then_kv_fp8_nvfp4_cast_kl_div_at_5p4bits"
        if refusal == "kv_followup"
        else "general/auto_quantize/nvfp4_fp8_at_5p4bits"
    )
    if refusal == "distributed":
        monkeypatch.setattr("modelopt.torch.utils.distributed.is_initialized", lambda: True)
    monkeypatch.setattr(hf_ptq, "auto_quantize", lambda *_args, **_kwargs: pytest.fail("searched"))
    args = SimpleNamespace(
        auto_quantize_checkpoint="search.pth",
        kv_auto_quantize_checkpoint=None,
        auto_quantize_format_shard=(0, 2),
        auto_quantize_merge_shards=None,
    )

    match = "without a KV-cache search" if refusal == "kv_followup" else "run in one process"
    with pytest.raises(ValueError, match=match):
        hf_ptq._run_auto_quantize_recipe(args, recipe, None, None, None, False, [], False)


def test_auto_quantize_format_shard_flags(monkeypatch):
    cli = [
        "--pyt_ckpt_path",
        "/models/Qwen3-0.6B",
        "--recipe",
        "general/auto_quantize/nvfp4_fp8_at_5p4bits",
        "--auto_quantize_checkpoint",
        "search.pth",
    ]
    shard = ["--auto_quantize_format_shard", "1/2", "--batch_size", "1"]
    _, args = _parse_hf_ptq_args(monkeypatch, *cli, *shard)
    assert args.auto_quantize_format_shard == (1, 2)

    for bad in (
        ["--auto_quantize_format_shard", "1-2", "--batch_size", "1"],
        ["--auto_quantize_format_shard", "2/2", "--batch_size", "1"],  # before loading the model
        ["--auto_quantize_format_shard", "1/2"],  # a probed batch size can differ per shard
        [*shard, "--save_pretrained_path", "out"],
        [*shard, "--auto_quantize_merge_shards", "s0.pth"],
    ):
        with pytest.raises(SystemExit):
            _parse_hf_ptq_args(monkeypatch, *cli, *bad)


def test_hf_ptq_runs_real_weight_then_kv_autoquantize_stages(monkeypatch):
    """Exercise the shipped gradient-weight -> KL-div KV composition without mocked stages."""
    hf_ptq = _import_hf_ptq(monkeypatch)
    monkeypatch.setattr(
        tensor_quant,
        "dynamic_block_quantize_op",
        lambda inputs, *_args, **_kwargs: torch.zeros_like(inputs),
    )
    recipe = load_recipe(
        "general/auto_quantize/nvfp4_fp8_gradient_then_kv_fp8_nvfp4_cast_kl_div_at_5p4bits"
    )
    model = get_tiny_qwen3(num_hidden_layers=1)
    input_ids = torch.arange(8).unsqueeze(0) % model.config.vocab_size
    data = [{"input_ids": input_ids, "labels": input_ids.clone()}]
    args = SimpleNamespace(
        qformat="fp8",
        calib_with_images=False,
        inference_pipeline_parallel=1,
        use_fsdp2=False,
        kv_cache_qformat="none",
        batch_size=1,
        auto_quantize_checkpoint=None,
        kv_auto_quantize_checkpoint=None,
    )

    hf_ptq._run_auto_quantize_recipe(args, recipe, model, model, None, False, data, False)

    enabled_weight_quantizers = [
        module
        for name, module in model.named_modules()
        if name.endswith("weight_quantizer") and getattr(module, "is_enabled", False)
    ]
    assert enabled_weight_quantizers
    assert all(module.num_bits in ((2, 1), (4, 3)) for module in enabled_weight_quantizers)
    attention = model.model.layers[0].self_attn
    assert attention.k_bmm_quantizer.is_enabled
    assert attention.v_bmm_quantizer.is_enabled
    assert attention.k_bmm_quantizer.num_bits in ((2, 1), (4, 3))
    assert attention.v_bmm_quantizer.num_bits in ((2, 1), (4, 3))


def test_hf_ptq_runs_fixed_ptq_before_kv_autoquantize(monkeypatch):
    hf_ptq = _import_hf_ptq(monkeypatch)
    monkeypatch.setattr(
        tensor_quant,
        "dynamic_block_quantize_op",
        lambda inputs, *_args, **_kwargs: torch.zeros_like(inputs),
    )
    recipe = load_recipe("general/auto_quantize/fp8_ptq_then_kv_fp8_nvfp4_cast_kl_div_at_5p4bits")
    model = get_tiny_qwen3(num_hidden_layers=1)
    data = [{"input_ids": torch.randint(0, model.config.vocab_size, (1, 8))}]
    args = SimpleNamespace(
        qformat="fp8",
        calib_with_images=False,
        inference_pipeline_parallel=1,
        use_fsdp2=False,
        batch_size=1,
        auto_quantize_checkpoint=None,
        kv_auto_quantize_checkpoint=None,
        local_checkpoint_path="dummy",
        hub_model_id=None,
        cast_mxfp4_to_nvfp4=False,
        layerwise_export=False,
        specdec_offline_dataset=None,
    )

    hf_ptq._run_auto_quantize_recipe(args, recipe, model, model, None, False, data, False)

    attention = model.model.layers[0].self_attn
    assert attention.q_proj.weight_quantizer.is_enabled
    assert attention.q_proj.weight_quantizer.num_bits == (4, 3)
    assert attention.k_bmm_quantizer.is_enabled
    assert attention.v_bmm_quantizer.is_enabled


def test_kv_autoquantize_checkpoint_uses_dedicated_flag_with_legacy_fallback(monkeypatch):
    hf_ptq = _import_hf_ptq(monkeypatch)
    args = SimpleNamespace(
        auto_quantize_checkpoint="legacy.pth",
        kv_auto_quantize_checkpoint="kv.pth",
    )

    assert hf_ptq._resolve_kv_auto_quantize_checkpoint(args) == "kv.pth"

    args.kv_auto_quantize_checkpoint = None
    with pytest.warns(FutureWarning, match="deprecated"):
        assert hf_ptq._resolve_kv_auto_quantize_checkpoint(args) == "legacy.pth"


def test_fixed_ptq_then_kv_rejects_explicit_kv_before_calibration(monkeypatch):
    hf_ptq = _import_hf_ptq(monkeypatch)
    fixed = QuantizeConfig(
        quant_cfg=[
            {"quantizer_name": "*", "enable": False},
            {
                "quantizer_name": "model.layers.*.self_attn.*[kv]_bmm_quantizer",
                "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
            },
        ],
        algorithm="max",
    )
    kv_aq = load_recipe("general/auto_quantize/kv_fp8_nvfp4_cast_kl_div_at_5p4bits").auto_quantize
    recipe = ModelOptAutoQuantizeRecipe(quantize=fixed, auto_quantize=kv_aq)
    args = SimpleNamespace(
        auto_quantize_checkpoint=None,
        kv_auto_quantize_checkpoint=None,
        local_checkpoint_path="dummy",
        hub_model_id=None,
        cast_mxfp4_to_nvfp4=False,
        layerwise_export=False,
    )
    monkeypatch.setattr(
        hf_ptq,
        "mono_quantize",
        lambda *_args, **_kwargs: pytest.fail("fixed PTQ must not start"),
    )

    with pytest.raises(ValueError, match="fixed quantize stage explicitly enables K/V"):
        hf_ptq._run_auto_quantize_recipe(
            args, recipe, torch.nn.Module(), torch.nn.Module(), None, False, [], False
        )


def test_weight_autoquant_then_kv_rejects_fixed_kv_before_weight_search(monkeypatch):
    hf_ptq = _import_hf_ptq(monkeypatch)
    fixed = QuantizeConfig(
        quant_cfg=[
            {"quantizer_name": "*", "enable": False},
            {
                "quantizer_name": "*self_attn.*",
                "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
            },
        ],
        algorithm="max",
    )
    weight_aq = AutoQuantizeConfig(
        constraints=AutoQuantizeConstraints(effective_bits=8.0),
        module_search_spaces=[
            {
                "module_name_patterns": ["*mlp*"],
                "candidate_formats": [QuantizeConfig(**QUANT_CFG_CHOICES["fp8"])],
            }
        ],
    )
    kv_aq = load_recipe("general/auto_quantize/kv_fp8_nvfp4_cast_kl_div_at_5p4bits").auto_quantize
    recipe = ModelOptAutoQuantizeRecipe(
        quantize=fixed, auto_quantize=weight_aq, kv_auto_quantize=kv_aq
    )
    monkeypatch.setattr(
        hf_ptq,
        "auto_quantize",
        lambda *_args, **_kwargs: pytest.fail("weight AutoQuantize must not start"),
    )

    with pytest.raises(ValueError, match="fixed quantize stage explicitly enables K/V"):
        hf_ptq._run_auto_quantize_recipe(
            SimpleNamespace(),
            recipe,
            torch.nn.Module(),
            torch.nn.Module(),
            None,
            False,
            [],
            False,
        )


def test_composed_kv_autoquant_rejects_enabled_actual_kv_quantizers(monkeypatch):
    hf_ptq = _import_hf_ptq(monkeypatch)
    model = get_tiny_qwen3(num_hidden_layers=1)
    hf_ptq.mtq.quantize(
        model,
        {
            "quant_cfg": [
                {
                    "quantizer_name": "*[kv]_bmm_quantizer",
                    "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
                }
            ],
            "algorithm": None,
        },
    )
    args = SimpleNamespace(
        calib_with_images=False,
        inference_pipeline_parallel=1,
        use_fsdp2=False,
        kv_cache_qformat="none",
        batch_size=1,
    )
    aq = load_recipe("general/auto_quantize/kv_fp8_nvfp4_cast_kl_div_at_5p4bits").auto_quantize

    with pytest.raises(ValueError, match="preceding quantization stage left K/V"):
        hf_ptq.auto_quantize(args, model, [], aq, full_model=model)


@pytest.mark.parametrize(
    "recipe",
    [
        "kv_fp8_nvfp4_cast_kl_div_at_5p4bits",
        "nvfp4_fp8_gradient_then_kv_fp8_nvfp4_cast_kl_div_at_5p4bits",
    ],
)
def test_fsdp2_kv_autoquant_reaches_distributed_model_load(monkeypatch, tmp_path, recipe):
    get_tiny_qwen3(num_hidden_layers=1).save_pretrained(tmp_path)
    monkeypatch.setenv("RANK", "0")
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        "--pyt_ckpt_path",
        str(tmp_path),
        "--use_fsdp2",
        "--recipe",
        "general/auto_quantize/" + recipe,
    )
    args.dist_state = SimpleNamespace(device="cpu", rank=0, world_size=1)
    args.hub_model_id, args.local_checkpoint_path = None, str(tmp_path)

    def distributed_load(checkpoint, *_args, **_kwargs):
        assert checkpoint == str(tmp_path)
        raise RuntimeError("distributed loader reached")

    # hf_ptq loads an FSDP2 plan through load_pretrained.
    monkeypatch.setattr(hf_ptq, "load_pretrained", distributed_load)

    with pytest.raises(RuntimeError, match="distributed loader reached"):
        hf_ptq.load_model(args)


@pytest.mark.parametrize(
    "config",
    [
        Qwen3MoeConfig(architectures=["Qwen3MoeForCausalLM"]),
        Qwen3_5MoeConfig(architectures=["Qwen3_5MoeForConditionalGeneration"]),
    ],
    ids=["causal-lm", "vlm"],
)
def test_fsdp2_load_builds_with_the_requested_experts_implementation(monkeypatch, tmp_path, config):
    """--experts_implementation reaches the config the FSDP2 load builds its meta model from, and
    the text config a VLM's experts dispatch on."""
    config.save_pretrained(tmp_path)
    monkeypatch.setenv("RANK", "0")
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        "--pyt_ckpt_path",
        str(tmp_path),
        "--use_fsdp2",
        "--experts_implementation",
        "eager",
    )
    args.dist_state = SimpleNamespace(device="cpu", rank=0, world_size=1)
    args.hub_model_id, args.local_checkpoint_path = None, str(tmp_path)

    def distributed_load(*_args, hf_config, **_kwargs):
        assert hf_config._experts_implementation == "eager"
        assert hf_config.get_text_config()._experts_implementation == "eager"
        raise RuntimeError("distributed loader reached")

    monkeypatch.setattr(hf_ptq, "load_pretrained", distributed_load)
    with pytest.raises(RuntimeError, match="distributed loader reached"):
        hf_ptq.load_model(args)


@pytest.mark.parametrize("has_mtp", [False, True])
@pytest.mark.parametrize("declared", [False, True])
def test_fsdp2_rejects_mtp_before_distributed_loading(monkeypatch, tmp_path, has_mtp, declared):
    """MTP tensors cannot reach FSDP2's unquantized-tail passthrough, even without metadata."""
    native = pytest.importorskip("transformers.models.nemotron_h.configuration_nemotron_h")
    native.NemotronHConfig(
        architectures=["NemotronHForCausalLM"],
        num_nextn_predict_layers=int(declared),
    ).save_pretrained(tmp_path)
    monkeypatch.setenv("RANK", "0")
    hf_ptq, args = _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", str(tmp_path), "--use_fsdp2")
    args.dist_state = SimpleNamespace(device="cpu", rank=0, world_size=1)
    args.hub_model_id, args.local_checkpoint_path = None, str(tmp_path)  # as main() sets them
    keys = ["mtp.layers.0.eh_proj.weight", "mtp.layers.1.final_layernorm.weight"] if has_mtp else []
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(keys, "model-00001.safetensors")})
    )

    def distributed_load(*args, **kwargs):
        raise RuntimeError("distributed loader reached")

    monkeypatch.setattr(hf_ptq, "load_pretrained", distributed_load)
    error, message = (
        (NotImplementedError, "MTP weights")
        if has_mtp
        else (RuntimeError, "distributed loader reached")
    )
    with pytest.raises(error, match=message):
        hf_ptq.load_model(args)


def test_mlflow_flag_defaults_the_experiment_name(monkeypatch):
    monkeypatch.setattr(getpass, "getuser", lambda: "tester")
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        "--pyt_ckpt_path",
        "/models/Qwen3-0.6B",
        "--recipe",
        "general/ptq/nvfp4_default-kv_fp8_cast",
        "--mlflow",
        "https://mlflow.example.com/",
    )

    assert args.mlflow == "https://mlflow.example.com"
    assert args.mlflow_experiment == "tester/hf_ptq/Qwen3-0.6B-nvfp4_default-kv_fp8_cast"
    assert args.mlflow_run_name is None


def test_mlflow_experiment_falls_back_to_qformat_without_a_recipe(monkeypatch):
    monkeypatch.setattr(getpass, "getuser", lambda: "tester")
    _, args = _parse_hf_ptq_args(
        monkeypatch,
        "--pyt_ckpt_path",
        "nvidia/Llama-3.3-70B-Instruct",
        "--qformat",
        "nvfp4",
        "--mlflow",
        "https://mlflow.example.com",
    )

    assert args.mlflow_experiment == "tester/hf_ptq/Llama-3.3-70B-Instruct-nvfp4"


def test_mlflow_is_off_by_default(monkeypatch):
    _, args = _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B")

    assert args.mlflow is None
    assert args.mlflow_experiment is None


@pytest.mark.parametrize(
    ("extra_args", "memory_fit", "expected"),
    [
        ((), 1000, 64),  # 32,768 tokens at --calib_seq 512
        ((), 5, 5),  # what fits a decoder layer's forward
        (("--calib_size", "4"), 1000, 4),  # never more than the samples
        (("--calib_seq", "65536"), 1000, 1),  # at least one sample
        (("--batch_size", "1"), 1000, 1),  # an explicit value is kept
    ],
    ids=["token_budget", "memory", "sample_cap", "long_sequence", "explicit"],
)
def test_layerwise_calibration_batch_reaches_the_dataloader(
    monkeypatch, extra_args, memory_fit, expected
):
    """A layerwise recipe sizes the default calibration batch by tokens and layer memory."""
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        "--pyt_ckpt_path",
        "/models/Qwen3-0.6B",
        "--recipe",
        "general/ptq/iq2_xxs",
        "--calib_size",
        "64",
        *extra_args,
    )

    class _DataloaderReachedError(Exception):
        pass

    batch_sizes = []

    def make_calib_dataloader(args, *_args, **_kwargs):
        batch_sizes.append(args.batch_size)
        raise _DataloaderReachedError

    monkeypatch.setattr(hf_ptq, "make_calib_dataloader", make_calib_dataloader)
    monkeypatch.setattr(
        hf_ptq,
        "get_max_layerwise_batch_size",
        lambda model, seq_len, max_batch_size, num_samples, device: min(max_batch_size, memory_fit),
    )
    with pytest.raises(_DataloaderReachedError):
        hf_ptq.quantize_main(args, None, None, None, False, None, None, torch.device("cpu"))
    assert batch_sizes == [expected]


@pytest.mark.parametrize("scored", [False, True], ids=["search", "finalize"])
def test_a_finalizing_run_sizes_its_batch_for_the_finalize_algorithm(monkeypatch, tmp_path, scored):
    """Once the scores are saved, the run only calibrates: one layer at a time, here."""
    checkpoint = tmp_path / "search.pth"
    if scored:
        safe_save({"method": "gradient", "candidate_stats": {"layer": {}}}, str(checkpoint))
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        *("--pyt_ckpt_path", "/models/Qwen3-0.6B"),
        *("--recipe", "general/auto_quantize/nvfp4_fp8_at_5p4bits"),
        *("--auto_quantize_checkpoint", str(checkpoint)),
    )
    searched = load_recipe("general/auto_quantize/nvfp4_fp8_at_5p4bits")
    layerwise_gptq = {"method": "gptq", "layerwise": {"enable": True}}
    recipe = searched.model_copy(
        update={
            "auto_quantize": searched.auto_quantize.model_copy(
                update={"finalize_algorithm": layerwise_gptq}
            )
        }
    )
    monkeypatch.setattr(hf_ptq, "load_recipe", lambda _recipe: recipe)
    monkeypatch.setattr(hf_ptq, "calibration_sample_input", lambda *_args: None)
    monkeypatch.setattr(hf_ptq, "get_max_batch_size", lambda *_args, **_kwargs: 3)
    monkeypatch.setattr(hf_ptq, "get_max_layerwise_batch_size", lambda *_args, **_kwargs: 7)

    class _DataloaderReachedError(Exception):
        pass

    batch_sizes = []

    def make_calib_dataloader(args, *_args, **_kwargs):
        batch_sizes.append(args.batch_size)
        raise _DataloaderReachedError

    monkeypatch.setattr(hf_ptq, "make_calib_dataloader", make_calib_dataloader)
    model = torch.nn.Module()
    with pytest.raises(_DataloaderReachedError):
        hf_ptq.quantize_main(args, model, model, None, False, None, None, torch.device("cpu"))
    assert batch_sizes == [7 if scored else 3]


def test_calib_seq_must_be_positive(monkeypatch):
    with pytest.raises(SystemExit):
        _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--calib_seq", "0")


@pytest.mark.parametrize(
    "flags",
    [
        ["--kld_top_k", "16"],  # a KLD option without --kld_eval
        ["--kld_eval", "--kld_num_examples", "0"],
        ["--kld_eval", "--kld_score_tokens", "-1"],
        ["--kld_eval", "--sparsity_fmt", "sparsegpt"],
        ["--kld_eval", "--low_memory_mode"],
    ],
)
def test_kld_eval_rejects_unusable_flags(monkeypatch, flags):
    with pytest.raises(SystemExit):
        _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", *flags)


@pytest.mark.parametrize("flags", [("--kld_eval",), ("--save_pretrained_path", "saved")])
@pytest.mark.parametrize("world_size", ["1", "2"])
def test_single_process_options_accept_a_one_rank_launch(monkeypatch, tmp_path, flags, world_size):
    # Slurm sets RANK and WORLD_SIZE even for a single process.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", world_size)
    args = ("--pyt_ckpt_path", "/models/Qwen3-0.6B", *flags)
    if world_size == "1":
        _parse_hf_ptq_args(monkeypatch, *args)
    else:
        with pytest.raises(SystemExit):
            _parse_hf_ptq_args(monkeypatch, *args)


@pytest.mark.parametrize(
    ("destination", "flags"),
    [
        ("source", []),
        ("saved", ["--export_path", "./saved"]),
        ("occupied", []),
        ("occupied/file", []),
        ("saved", ["--use_fsdp2"]),
        ("saved", ["--low_memory_mode"]),
        ("saved", ["--offload_folder", "offload"]),
        ("saved", ["--sparsity_fmt", "sparsegpt"]),
        ("saved", ["--specdec_offline_dataset", "data"]),
        ("saved", ["--auto_quantize_checkpoint", "saved/modelopt_state.pth"]),
        (None, ["--skip_export"]),
        ("saved", ["--skip_export", "--vllm_fakequant_export"]),
        ("saved", ["--skip_export", "--export_path", "other"]),
    ],
)
def test_save_pretrained_rejects_unusable_flags(monkeypatch, tmp_path, destination, flags):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RANK", "0")  # A valid --use_fsdp2 launch by itself.
    (tmp_path / "occupied").mkdir()
    (tmp_path / "occupied/file").touch()
    save = ["--save_pretrained_path", destination] if destination else []
    with pytest.raises(SystemExit):
        _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "source", *save, *flags)


@pytest.mark.usefixtures("clean_env")
@pytest.mark.parametrize(
    "unsupported",
    [
        "module_mtp",
        "custom_weights",
        "external_tokenizer",
        "no_tokenizer",
        "vlm_qformat",
        "vlm_wrapper",
        "quantized",
        "auto_quantize",
        "layerwise_export",
    ],
)
def test_save_pretrained_refuses_before_calibrating(monkeypatch, tmp_path, unsupported):
    source = create_tiny_qwen3_dir(tmp_path, with_tokenizer=unsupported != "no_tokenizer")
    saved = tmp_path / "saved"
    recipe = {
        "auto_quantize": "general/auto_quantize/nvfp4_fp8_at_5p4bits",
        "layerwise_export": "general/ptq/nvfp4_experts_only-kv_fp8_layerwise_export",
    }.get(unsupported, "general/ptq/fp8_default-kv_fp8_cast")
    quantization = ("--qformat", "fp8") if unsupported == "vlm_qformat" else ("--recipe", recipe)
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        *("--pyt_ckpt_path", str(source), *quantization, "--batch_size", "1"),
        *("--save_pretrained_path", str(saved)),
    )
    args.local_checkpoint_path = str(source)
    if unsupported == "custom_weights":
        config = source / "config.json"
        config.write_text(
            json.dumps(
                {**json.loads(config.read_text()), "transformers_weights": "custom.safetensors"}
            )
        )
        (source / "model.safetensors").rename(source / "custom.safetensors")
        with pytest.raises(ValueError):
            hf_ptq.load_model(args)
    elif unsupported == "module_mtp":
        native = pytest.importorskip("transformers.models.nemotron_h.configuration_nemotron_h")
        native.NemotronHConfig(architectures=["NemotronHForCausalLM"]).save_pretrained(source)
        save_file(
            {
                "mtp.layers.0.eh_proj.weight": torch.ones(1),
                "mtp.layers.1.final_layernorm.weight": torch.ones(1),
            },
            source / "model.safetensors",
        )
        monkeypatch.setattr(hf_ptq, "get_model", lambda *a, **kw: pytest.fail("loaded the model"))
        with pytest.raises(ValueError):
            hf_ptq.load_model(args)
    else:
        if unsupported == "external_tokenizer":
            asset = source / "tokenizer.json"
            asset.symlink_to(asset.rename(tmp_path / "tokenizer.json"))
        tokenizer = None if unsupported == "no_tokenizer" else hf_ptq.get_tokenizer(str(source))
        model = hf_ptq.load_pretrained(str(source))
        language_model = model
        model_type = "qwen3"
        if unsupported == "vlm_qformat":
            model.config.vision_config = {}
            language_model = model.model
        elif unsupported == "vlm_wrapper":
            model_type = "nemotron_parse"
        elif unsupported in ("quantized", "auto_quantize"):
            mtq.quantize(model, {**mtq.INT8_DEFAULT_CFG, "algorithm": None})
        monkeypatch.setattr(
            hf_ptq, "make_calib_dataloader", lambda *a, **kw: pytest.fail("requested data")
        )
        with pytest.raises(ValueError):
            hf_ptq.quantize_main(
                args, model, language_model, model_type, False, None, tokenizer, model.device
            )
    assert not saved.exists()


@pytest.mark.usefixtures("clean_env")
@pytest.mark.parametrize(
    "case", ["text", "vlm", "missing_processor", "missing_weight", "missing_file", "collision"]
)
def test_save_pretrained_preserves_unloaded_weights(monkeypatch, tmp_path, case):
    """An MTP tensor in a model shard and a separate weight file must both survive calibration."""
    if case in ("vlm", "missing_processor"):
        source = create_tiny_qwen3_5_moe_vl_dir(
            tmp_path,
            tokenizer=_TinyQwen35Tokenizer(),
            num_hidden_layers=1,
            layer_types=["full_attention"],
            use_cache=False,
        )
        tokenizer = get_tiny_tokenizer()
        if case == "missing_processor":
            tokenizer.save_pretrained(source)
        else:
            Qwen3VLProcessor(
                image_processor=Qwen2VLImageProcessor(patch_size=16),
                video_processor=Qwen3VLVideoProcessor(),
                tokenizer=tokenizer,
            ).save_pretrained(source)
    else:
        source = create_tiny_qwen3_dir(tmp_path, with_tokenizer=True)
    shard = source / "model.safetensors"
    key = (
        "model.layers.0.self_attn.q_proj.input_quantizer._amax"
        if case == "collision"
        else "mtp.eh_proj.weight"
    )
    mtp = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
    save_file({**load_file(shard), key: mtp}, shard)
    save_file({"mtp.fc.weight": torch.ones(2, 2)}, source / "mtp.safetensors")

    saved = tmp_path / "saved"
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        *("--pyt_ckpt_path", str(source), "--recipe", "general/ptq/fp8_default-kv_fp8_cast"),
        *("--save_pretrained_path", str(saved), "--batch_size", "1", "--skip_generate"),
        "--skip_export",
    )
    args.local_checkpoint_path = str(source)
    batch = {"input_ids": torch.tensor([[5, 6, 7, 8]])}

    def calibration_data(*args, **kwargs):
        if case == "missing_processor":
            pytest.fail("Requested calibration data for an incomplete VLM checkpoint")
        if case == "missing_weight":
            # The source became unavailable after preflight but before the weights were copied.
            shard.unlink()
        elif case == "missing_file":
            (source / "mtp.safetensors").unlink()
        return [batch], None

    monkeypatch.setattr(hf_ptq, "make_calib_dataloader", calibration_data)
    loaded = hf_ptq.load_model(args)
    if case == "missing_processor":
        with pytest.raises(ValueError):
            hf_ptq.quantize_main(args, *loaded)
        assert not saved.exists()
        return
    if case in ("missing_weight", "missing_file", "collision"):
        with pytest.raises(ValueError if case == "collision" else OSError):
            hf_ptq.quantize_main(args, *loaded)
        assert (saved / "config.json").exists()
        assert not (saved / "modelopt_state.pth").exists()
        return

    hf_ptq.quantize_main(args, *loaded)
    weights = indexed_weight_map(saved)
    assert torch.equal(load_file(saved / weights[key])[key], mtp)
    assert (saved / "mtp.safetensors").read_bytes() == (source / "mtp.safetensors").read_bytes()
    source.rename(tmp_path / "original_source")
    if case == "vlm":
        # Older Transformers saves the vision tower under model.language_model.visual.
        assert any(".visual." in name for name in weights)
        assert "lm_head.weight" in weights
        processor = AutoProcessor.from_pretrained(saved, local_files_only=True)
        assert processor.image_processor.patch_size == 16
    else:
        # Transformers must see the indexed MTP key even though Qwen3 has no MTP head.
        _, info = AutoModelForCausalLM.from_pretrained(
            saved, output_loading_info=True, local_files_only=True
        )
        assert key in info["unexpected_keys"]
        assert "mtp.fc.weight" not in info["unexpected_keys"]
    export = tmp_path / "export"
    _, retry = _parse_hf_ptq_args(
        monkeypatch,
        *("--pyt_ckpt_path", str(saved), "--recipe", args.recipe),
        *("--skip_generate", "--export_path", str(export)),
    )
    retry.local_checkpoint_path = str(saved)
    reloaded = hf_ptq.load_model(retry)
    model, restored = loaded[0], reloaded[0]
    assert mto.load_modelopt_state(saved / "modelopt_state.pth") == mto.modelopt_state(model)
    assert restored._modelopt_unplaced_source_keys == [key]
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(model(**batch).logits, restored(**batch).logits, rtol=0, atol=0)

    hf_ptq.quantize_main(retry, *reloaded)
    assert torch.equal(load_file(export / indexed_weight_map(export)[key])[key], mtp)
    assert (export / "mtp.safetensors").read_bytes() == (saved / "mtp.safetensors").read_bytes()


@pytest.mark.parametrize(
    ("skip_export", "generation"),
    [
        (False, {"do_sample": True, "top_p": 0.8}),
        (False, {"do_sample": False, "top_p": 0.8}),
        (False, {"do_sample": False, "penalty_alpha": 0.6, "top_k": 4}),
        (True, {"do_sample": False, "top_p": 0.8}),
        (True, {"do_sample": False, "num_beams": 1, "early_stopping": True}),
    ],
    ids=["sampling", "greedy", "contrastive", "save-only", "inactive-beam-option"],
)
def test_save_pretrained_before_export(monkeypatch, tmp_path, fake_mlflow, skip_export, generation):
    """The calibrated model retains its unrounded weights even when export packs them in place."""
    monkeypatch.chdir(tmp_path)
    source = create_tiny_qwen3_dir(tmp_path, with_tokenizer=True)
    assets = {
        "chat_templates/tool_use.jinja": "{{ messages }}",
        "additional_chat_templates/tools.jinja": "{{ tools }}",
        "custom_toolcall_parser_no_streaming.py": "# parser",
        "encoding/messages.py": "# encoder",
        "USE_POLICY.md": "# Policy",
    }
    for name, contents in assets.items():
        (source / name).parent.mkdir(exist_ok=True)
        (source / name).write_text(contents)
    saved = tmp_path / "saved"
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        *("--pyt_ckpt_path", str(source), "--recipe", "general/ptq/fp8_default-kv_fp8_cast"),
        *("--save_pretrained_path", str(saved), "--batch_size", "1", "--skip_generate"),
        *("--mlflow", "https://mlflow.example.com"),
        *(["--skip_export"] if skip_export else []),
    )
    args.local_checkpoint_path = str(source)
    model = hf_ptq.load_pretrained(str(source), dtype=torch.bfloat16)
    tokenizer = hf_ptq.get_tokenizer(str(source))
    model.generation_config.update(**generation)
    batch = {"input_ids": torch.tensor([[2, 3, 4, 5]])}
    monkeypatch.setattr(hf_ptq, "make_calib_dataloader", lambda *a, **kw: ([batch], None))
    with hf_ptq.mlflow_run(args):
        hf_ptq.quantize_main(args, model, model, "qwen3", False, None, tokenizer, model.device)

    assert (saved / "modelopt_state.pth").is_file()
    files = ("tokenizer.json", "tokenizer_config.json", *assets)
    for name in files:
        assert (saved / name).read_bytes() == (source / name).read_bytes()
    saved_tokenizer = hf_ptq.get_tokenizer(str(saved))
    assert saved_tokenizer.get_vocab() == tokenizer.get_vocab()
    assert saved_tokenizer.chat_template == tokenizer.chat_template
    restored = AutoModelForCausalLM.from_pretrained(saved, dtype=torch.bfloat16)
    for name, value in generation.items():
        assert getattr(model.generation_config, name) == value
        assert getattr(restored.generation_config, name) == value
    state = restored.state_dict()
    assert any(key.endswith("._amax") for key in state)
    for name, weight in load_file(source / "model.safetensors").items():
        torch.testing.assert_close(state[name], weight, rtol=0, atol=0)

    export = tmp_path / args.export_path
    if skip_export:
        assert not export.exists()
        assert mto.modelopt_state(model) == mto.modelopt_state(restored)
        torch.testing.assert_close(state, model.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(model(**batch).logits, restored(**batch).logits, rtol=0, atol=0)
    else:
        retry = tmp_path / "retry"
        # Re-export must work without access to the original checkpoint.
        source.rename(tmp_path / "original_source")
        _, retry_args = _parse_hf_ptq_args(
            monkeypatch,
            *("--pyt_ckpt_path", str(saved), "--recipe", args.recipe),
            *("--skip_generate", "--export_path", str(retry)),
        )
        retry_args.local_checkpoint_path = str(saved)

        def unexpected_calibration(*args, **kwargs):
            pytest.fail("Exporting a restored checkpoint should not require calibration data")

        monkeypatch.setattr(hf_ptq, "get_max_batch_size", unexpected_calibration)
        monkeypatch.setattr(hf_ptq, "make_calib_dataloader", unexpected_calibration)
        hf_ptq.quantize_main(
            retry_args, restored, restored, "qwen3", False, None, saved_tokenizer, restored.device
        )
        assert json.loads((retry / "config.json").read_text()) == json.loads(
            (export / "config.json").read_text()
        )
        saved_generation = json.loads((saved / "generation_config.json").read_text())
        for path in (export, retry):
            for name in files:
                assert (path / name).read_bytes() == (saved / name).read_bytes()
            assert json.loads((path / "generation_config.json").read_text()) == saved_generation
        expected = load_file(export / "model.safetensors")
        actual = load_file(retry / "model.safetensors")
        assert expected.keys() == actual.keys()
        for name, tensor in expected.items():
            assert actual[name].dtype == tensor.dtype and actual[name].shape == tensor.shape
            assert torch.equal(
                actual[name].reshape(-1).view(torch.uint8), tensor.reshape(-1).view(torch.uint8)
            ), name
    output = saved if skip_export else export
    assert fake_mlflow.tags["checkpoint_path"] == str(output)
    assert (output / ".experiment.json").is_file()
    assert (output / ".quant_summary.txt").is_file()


def _stubbed_kld_quantize_main(monkeypatch, capsys, qformat="int8"):
    """Parse a --kld_eval run, stub data and export, and return ``(hf_ptq, run, exports)``.

    ``run(model)`` calls ``quantize_main`` on a tiny Qwen3; ``exports`` collects what was printed
    before each export.
    """
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        *("--pyt_ckpt_path", "/models/Qwen3-0.6B", "--qformat", qformat, "--batch_size", "1"),
        *("--kld_eval", "--kld_max_new_tokens", "4", "--kld_top_k", "8", "--kld_score_tokens", "0"),
    )
    monkeypatch.setattr(hf_ptq, "make_calib_dataloader", lambda *a, **k: (None, None))
    monkeypatch.setattr(hf_ptq, "pre_quantize", lambda *a: (None, None, None))
    monkeypatch.setattr(hf_ptq.kld, "load_prompts", lambda *a: [[2, 3, 4, 5]])
    monkeypatch.setattr(
        hf_ptq,
        "mono_quantize",
        lambda args, cfg, full_model, *a: mtq.quantize(
            full_model, mtq.INT8_DEFAULT_CFG, lambda m: m(torch.tensor([[2, 3, 4, 5]]))
        ),
    )
    exports = []
    monkeypatch.setattr(hf_ptq, "post_quantize", lambda *a: exports.append(capsys.readouterr().out))
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1)

    def run(model):
        hf_ptq.quantize_main(
            args, model, model, "qwen3", False, None, tokenizer, torch.device("cpu")
        )

    return hf_ptq, run, exports


@pytest.mark.parametrize(
    ("qformat", "unsupported"),
    [
        ("iq2_s", None),  # a --qformat preset that calibrates layerwise
        ("int8", "encoder_decoder"),
        ("int8", "multimodal"),
        ("int8", "cannot_generate"),
    ],
)
def test_kld_eval_refuses_before_calibrating(monkeypatch, capsys, qformat, unsupported):
    hf_ptq, run, _ = _stubbed_kld_quantize_main(monkeypatch, capsys, qformat)
    model = get_tiny_qwen3().eval()
    if unsupported == "encoder_decoder":
        model.config.is_encoder_decoder = True
    elif unsupported == "multimodal":
        model.config.vision_config = {}
    elif unsupported == "cannot_generate":
        monkeypatch.setattr(model, "can_generate", lambda: False)

    def calibrate(*a, **k):
        raise AssertionError("refused too late: calibration data was requested")

    monkeypatch.setattr(hf_ptq, "make_calib_dataloader", calibrate)
    with pytest.raises(ValueError, match="--kld_eval does not support"):
        run(model)


def test_kld_eval_scores_the_quantized_model_before_export(monkeypatch, capsys):
    _, run, exports = _stubbed_kld_quantize_main(monkeypatch, capsys)

    run(get_tiny_qwen3().eval())

    prefix = "Conditional top-k KL: "
    (line,) = [x for x in exports[0].splitlines() if x.startswith(prefix)]
    assert float(line.removeprefix(prefix).split()[0]) > 0


def test_kld_eval_still_exports_when_scoring_fails(monkeypatch, capsys):
    hf_ptq, run, exports = _stubbed_kld_quantize_main(monkeypatch, capsys)

    def score(*a):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(hf_ptq.kld_eval, "score", score)
    # Even when warnings are errors, the export comes first.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="CUDA out of memory"):
            run(get_tiny_qwen3().eval())

    assert len(exports) == 1


def test_mlflow_rejects_a_bad_tracking_uri(monkeypatch):
    with pytest.raises(SystemExit):
        _parse_hf_ptq_args(
            monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--mlflow", "not-a-url"
        )


def test_mlflow_requires_a_value(monkeypatch):
    """The bare form meant "use $MLFLOW_TRACKING_URI", which is now what happens with no flag
    at all, so it is gone and argparse asks for the value."""
    with pytest.raises(SystemExit):
        _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--mlflow")


def test_the_environment_alone_enables_tracking(monkeypatch):
    """MLFLOW_TRACKING_URI is MLflow's own variable, so exporting it opts in on its own."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com/")
    monkeypatch.setattr(getpass, "getuser", lambda: "tester")
    _, args = _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B")

    assert args.mlflow == "https://mlflow.example.com"
    assert args.mlflow_required is False
    assert args.mlflow_experiment == "tester/hf_ptq/Qwen3-0.6B-fp8"


def test_an_explicit_flag_beats_the_environment(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://from-env.example.com/")
    _, args = _parse_hf_ptq_args(
        monkeypatch, "--pyt_ckpt_path", "/m/x", "--mlflow", "https://from-flag.example.com"
    )

    assert args.mlflow == "https://from-flag.example.com"
    assert args.mlflow_required is True


def test_an_unusable_environment_uri_warns_instead_of_failing(monkeypatch):
    """The variable is commonly exported for other tooling, so it must not fail a run --
    unlike an explicit --mlflow, which is an unambiguous request."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:///local/mlruns")

    with pytest.warns(UserWarning, match=r"Ignoring \$MLFLOW_TRACKING_URI"):
        _, args = _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B")

    assert args.mlflow is None

    with pytest.raises(SystemExit):  # the same value passed explicitly still fails
        _parse_hf_ptq_args(
            monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--mlflow", "file:///local/mlruns"
        )


def test_mlflow_provenance_is_not_logged_as_a_param(monkeypatch, example_utils):
    """mlflow_required describes the tracking setup, not the quantization."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com/")
    hf_ptq, args = _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B")
    args.dist_state = SimpleNamespace(is_main=True, world_size=1)

    params = describe_run(args, example_utils.HF_PTQ, args.dist_state.world_size)["params"]

    assert "mlflow_required" not in params


def test_mlflow_run_inputs_carry_the_resolved_recipe(monkeypatch, example_utils):
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        "--pyt_ckpt_path",
        "/models/Qwen3-0.6B",
        "--recipe",
        "general/ptq/nvfp4_default-kv_fp8_cast",
    )
    args.dist_state = SimpleNamespace(is_main=True, world_size=1)

    described = describe_run(args, example_utils.HF_PTQ, args.dist_state.world_size)
    params, texts = described["params"], described["texts"]

    assert params["pyt_ckpt_path"] == "/models/Qwen3-0.6B"
    assert params["recipe"] == "general/ptq/nvfp4_default-kv_fp8_cast"
    # $imports are expanded, so the artifact stands alone.
    recipe = yaml.safe_load(texts["recipe/resolved_recipe.yaml"])
    assert recipe["metadata"]["recipe_type"] == "ptq"
    assert recipe["quantize"]["quant_cfg"]


def test_mlflow_run_inputs_omit_the_recipe_when_unused(monkeypatch, example_utils):
    hf_ptq, args = _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B")
    args.dist_state = SimpleNamespace(is_main=True, world_size=1)

    described = describe_run(args, example_utils.HF_PTQ, args.dist_state.world_size)
    params, texts = described["params"], described["texts"]

    assert texts == {}
    assert params["recipe"] is None


def test_mlflow_run_outputs_name_the_summaries(monkeypatch, example_utils):
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--export_path", "/tmp/out"
    )

    files = example_utils.HF_PTQ.outputs(args)

    assert files["summary/quant_summary.txt"] == Path("/tmp/out/.quant_summary.txt")
    assert files["summary/moe.html"] == Path("/tmp/out/.moe.html")


def test_untracked_runs_do_not_gather_mlflow_inputs(monkeypatch, example_utils):
    """Without --mlflow the recipe must not be re-read: it is parsed again in quantize_main,
    and the extra load prints a second '[load_recipe] loading:' line on every default run."""
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        "--pyt_ckpt_path",
        "/models/Qwen3-0.6B",
        "--recipe",
        "general/ptq/nvfp4_default-kv_fp8_cast",
    )
    args.dist_state = SimpleNamespace(is_main=True, world_size=1)
    calls = []
    # Patched on the library, which is where tracked_run resolves it.
    monkeypatch.setattr(mlflow_lib, "describe_run", lambda a, t, w=1: calls.append(a) or {})

    with example_utils.mlflow_run(args):
        pass

    assert calls == []


def test_non_main_ranks_do_not_open_a_run(monkeypatch, example_utils):
    """Under torchrun only rank 0 uploads, so the other ranks must not touch the server."""
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        "--pyt_ckpt_path",
        "/models/Qwen3-0.6B",
        "--mlflow",
        "https://mlflow.example.com",
    )
    args.dist_state = SimpleNamespace(is_main=False, world_size=8)
    calls = []
    # Patched on the library, which is where tracked_run resolves it.
    monkeypatch.setattr(mlflow_lib, "describe_run", lambda a, t, w=1: calls.append(a) or {})

    with example_utils.mlflow_run(args):
        pass

    assert calls == []


def test_mlflow_params_track_every_cli_argument(monkeypatch, example_utils):
    """Params are derived from the parsed args, so a new flag needs no bookkeeping here."""
    hf_ptq, args = _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B")
    args.dist_state = SimpleNamespace(is_main=True, world_size=4)

    params = describe_run(args, example_utils.HF_PTQ, args.dist_state.world_size)["params"]

    tracked = (
        set(vars(args))
        - example_utils.HF_PTQ.non_params
        - {"mlflow", "mlflow_experiment", "mlflow_required", "mlflow_run_name"}
    )
    assert tracked <= set(params)
    # The tracking settings describe the destination, not the run, and dist_state is an object.
    assert not {"mlflow", "mlflow_experiment", "mlflow_run_name", "dist_state"} & set(params)
    assert params["world_size"] == 4
    # A flag added to the parser later is picked up without editing _mlflow_run_inputs.
    args.some_future_flag = "future"
    assert describe_run(args, example_utils.HF_PTQ)["params"]["some_future_flag"] == "future"


def test_mlflow_tags_identify_the_produced_checkpoint(monkeypatch, example_utils, tmp_path):
    """checkpoint_path must name what the run *writes*: an evaluation is pointed at the
    exported checkpoint, so tagging the input would never join the two."""
    export = tmp_path / "exports" / "Qwen3-0.6B-nvfp4"
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--export_path", str(export)
    )

    assert run_tags(args, example_utils.HF_PTQ) == {
        "model": "Qwen3-0.6B",
        "checkpoint_path": str(export),
        "source_checkpoint_path": "/models/Qwen3-0.6B",
    }


def test_mlflow_checkpoint_tag_is_absolute(monkeypatch, example_utils):
    """--export_path defaults to a relative path, which is useless as a join key."""
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--export_path", "exported_model"
    )

    assert Path(run_tags(args, example_utils.HF_PTQ)["checkpoint_path"]).is_absolute()


def _tracked_run(monkeypatch, export_path, *extra):
    """Args for a run that tracks to a fake server and exports to *export_path*."""
    monkeypatch.setattr(getpass, "getuser", lambda: "tester")
    _, args = _parse_hf_ptq_args(
        monkeypatch,
        "--pyt_ckpt_path",
        "/models/Qwen3-0.6B",
        "--export_path",
        str(export_path),
        "--mlflow",
        "https://mlflow.example.com",
        *extra,
    )
    args.dist_state = SimpleNamespace(is_main=True, world_size=1)
    return args


def _exported(args):
    """Stand in for export_quantized having written a checkpoint."""
    args.checkpoint_exported = True


def test_experiment_json_lands_in_the_checkpoint_and_on_the_server(
    monkeypatch, example_utils, fake_mlflow, tmp_path
):
    """The tags point run -> checkpoint; this file points checkpoint -> run."""
    args = _tracked_run(monkeypatch, tmp_path)

    with example_utils.mlflow_run(args):
        _exported(args)

    written = json.loads((tmp_path / ".experiment.json").read_text())
    assert written["experiment_name"] == "tester/hf_ptq/Qwen3-0.6B-fp8"
    assert written["run_id"] == "deadbeef"
    assert written["run_url"] == "https://mlflow.example.com/#/experiments/7/runs/deadbeef"
    # Uploaded without the leading dot, and while the run is still open.
    assert json.loads(fake_mlflow.texts["experiment.json"]) == written
    assert fake_mlflow.status == "FINISHED"


def test_experiment_json_is_written_when_a_run_fails_after_exporting(
    monkeypatch, example_utils, fake_mlflow, tmp_path
):
    """The checkpoint is on disk and this run wrote it, so it gets the pointer even though
    the run went on to fail."""
    args = _tracked_run(monkeypatch, tmp_path)

    with pytest.raises(RuntimeError), example_utils.mlflow_run(args):
        _exported(args)
        raise RuntimeError("crashed while cleaning up")

    assert json.loads((tmp_path / ".experiment.json").read_text())["run_id"] == "deadbeef"
    assert fake_mlflow.status == "FAILED"


def test_no_local_pointer_when_the_export_never_completed(
    monkeypatch, example_utils, fake_mlflow, tmp_path
):
    """print_quant_summary creates --export_path before quantization, and the directory may
    already hold a valid checkpoint from an earlier attempt. Neither is evidence that this
    run wrote the weights, so a run that fails before export must not claim them."""
    args = _tracked_run(monkeypatch, tmp_path)
    (tmp_path / ".quant_summary.txt").write_text("706 TensorQuantizers found in model\n")
    previous = tmp_path / ".experiment.json"
    previous.write_text('{"run_id": "the-run-that-really-wrote-this"}\n')

    with pytest.raises(RuntimeError), example_utils.mlflow_run(args):
        raise RuntimeError("OOM during calibration")

    assert json.loads(previous.read_text())["run_id"] == "the-run-that-really-wrote-this"
    # Still traceable from the server side: the run opened, it just produced no checkpoint.
    assert json.loads(fake_mlflow.texts["experiment.json"])["run_id"] == "deadbeef"
    assert fake_mlflow.status == "FAILED"


def test_a_completed_export_clears_the_pointer_when_optional_tracking_fails(
    monkeypatch, example_utils, fake_mlflow, tmp_path
):
    """A URI from $MLFLOW_TRACKING_URI is best-effort: an unreachable server disables
    tracking from inside the block. No contentless file is written -- but the export did
    complete, so a previous run's pointer in a reused --export_path must not survive next
    to weights it did not produce, exactly as on the untracked path."""
    monkeypatch.setattr(getpass, "getuser", lambda: "tester")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")

    def explode(name):
        raise ConnectionError("no route to host")

    fake_mlflow.set_experiment = explode
    _, args = _parse_hf_ptq_args(
        monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--export_path", str(tmp_path)
    )
    args.dist_state = SimpleNamespace(is_main=True, world_size=1)
    previous = tmp_path / ".experiment.json"
    previous.write_text('{"run_id": "from-an-earlier-run"}\n')

    with example_utils.mlflow_run(args):
        _exported(args)

    assert args.mlflow_required is False
    assert not previous.exists()
    assert "experiment.json" not in fake_mlflow.texts


def test_untracked_export_drops_a_pointer_it_would_otherwise_inherit(
    monkeypatch, example_utils, tmp_path
):
    """An untracked export into a reused path, or one quantized from a tracked source
    checkpoint, must not keep a pointer naming a run that did not write these weights."""
    _, args = _parse_hf_ptq_args(
        monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--export_path", str(tmp_path)
    )
    args.dist_state = SimpleNamespace(is_main=True, world_size=1)
    inherited = tmp_path / ".experiment.json"
    inherited.write_text('{"run_id": "a-run-that-quantized-something-else"}\n')

    with example_utils.mlflow_run(args):
        _exported(args)

    assert not inherited.exists()


def test_untracked_failure_leaves_an_existing_pointer_alone(monkeypatch, example_utils, tmp_path):
    """Nothing was rewritten, so the checkpoint already there keeps its provenance."""
    _, args = _parse_hf_ptq_args(
        monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--export_path", str(tmp_path)
    )
    args.dist_state = SimpleNamespace(is_main=True, world_size=1)
    previous = tmp_path / ".experiment.json"
    previous.write_text('{"run_id": "still-valid"}\n')

    with pytest.raises(RuntimeError), example_utils.mlflow_run(args):
        raise RuntimeError("died before export")

    assert json.loads(previous.read_text())["run_id"] == "still-valid"


def test_only_the_main_rank_clears_an_inherited_pointer(monkeypatch, example_utils, tmp_path):
    """Every rank runs the untracked path, so the unlink has to be rank-guarded like the
    other shared file writes."""
    _, args = _parse_hf_ptq_args(
        monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--export_path", str(tmp_path)
    )
    args.dist_state = SimpleNamespace(is_main=False, world_size=8)
    inherited = tmp_path / ".experiment.json"
    inherited.write_text('{"run_id": "a-run-that-quantized-something-else"}\n')

    with example_utils.mlflow_run(args):
        _exported(args)

    assert inherited.exists()


def test_untracked_runs_write_no_experiment_json(monkeypatch, example_utils, tmp_path):
    _, args = _parse_hf_ptq_args(
        monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", "--export_path", str(tmp_path)
    )
    args.dist_state = SimpleNamespace(is_main=True, world_size=1)

    with example_utils.mlflow_run(args):
        pass

    assert not (tmp_path / ".experiment.json").exists()


# --- flags that --recipe supersedes -------------------------------------------------------------


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--qformat", "nvfp4"), ("--kv_cache_qformat", "nvfp4")],
)
def test_recipe_superseded_flag_warns_when_passed(monkeypatch, flag, value):
    """Passing one of these must say so; they are slated for removal in favour of --recipe."""
    with pytest.warns(FutureWarning, match=f"{flag} is deprecated"):
        _, args = _parse_hf_ptq_args(
            monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B", flag, value
        )
    assert getattr(args, flag.lstrip("-")) == value


def test_recipe_superseded_flags_are_silent_when_defaulted(monkeypatch, recwarn):
    """The defaults quantize (--qformat fp8, --kv_cache_qformat fp8_cast), so warning on every
    run -- including runs that correctly pass --recipe -- would be pure noise. argparse only
    invokes an action for options actually present, which is what keeps this quiet."""
    _, args = _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "/models/Qwen3-0.6B")
    deprecations = [w for w in recwarn if issubclass(w.category, FutureWarning)]
    assert not [w for w in deprecations if "is deprecated" in str(w.message)]
    # and the defaults themselves are untouched by the deprecation wiring
    assert args.qformat == "fp8"
    assert args.kv_cache_qformat == "fp8_cast"


def test_recipe_superseded_action_is_wired_to_both_flags(monkeypatch):
    """Guards against a future edit dropping the action while leaving the help text.

    Introspects the parser hf_ptq actually builds rather than its source text, so reordering
    keyword arguments or reflowing the call does not fail the test while the wiring is intact.
    """
    hf_ptq = _import_hf_ptq(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["hf_ptq.py", "--pyt_ckpt_path", "/models/Qwen3-0.6B"])

    built = {}
    real_parse_args = argparse.ArgumentParser.parse_args

    def capture(self, *args, **kwargs):
        built.setdefault("parser", self)
        return real_parse_args(self, *args, **kwargs)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    hf_ptq.parse_args()

    by_dest = {action.dest: action for action in built["parser"]._actions}
    for dest in ("qformat", "kv_cache_qformat"):
        assert isinstance(by_dest[dest], RecipeSupersededAction), (
            f"--{dest} lost its deprecation action"
        )


# --- post-quantization sanity-check generate() must not block export ----------------------------


def test_post_quantize_export_survives_a_failed_sanity_generate(monkeypatch):
    """A device-placement issue (e.g. `device_map="auto"` offloading a layer to CPU on a
    unified-memory single-GPU host) can make the post-PTQ sanity `generate()` raise. That must
    not discard the completed calibration: export should still run. Regression test for
    NVBug 6752977."""
    hf_ptq = _import_hf_ptq(monkeypatch)

    class _FailingModel(torch.nn.Module):
        def generate(self, *args, **kwargs):
            raise RuntimeError("boom")

    full_model = _FailingModel()
    set_distribution_plan(full_model, DistributionPlan())
    export_calls = []
    monkeypatch.setattr(
        hf_ptq,
        "export_quantized",
        lambda *a, **k: export_calls.append((a, k)),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    args = SimpleNamespace(specdec_offline_dataset=None, verbose=False)

    with pytest.warns(UserWarning, match="Post-quantization generation sanity check failed"):
        hf_ptq.post_quantize(
            args=args,
            full_model=full_model,
            language_model=full_model,
            model_type="llama",
            tokenizer=None,
            processor=None,
            preview_input_ids=torch.zeros(1, 4, dtype=torch.long),
            preview_attention_mask=None,
            generated_ids_before_ptq=torch.zeros(1, 4, dtype=torch.long),
            vlm_wrapper=False,
            preview_input_text=None,
            calib_dataloader=None,
        )

    assert len(export_calls) == 1


def test_post_quantize_stops_the_run_when_a_sharded_models_preview_fails(monkeypatch):
    """A sharded model's ranks decode the preview in lockstep: a rank that skipped its failure would
    go on to the export's collectives while the others still wait in generate's."""
    hf_ptq = _import_hf_ptq(monkeypatch)

    class _FailingModel(torch.nn.Module):
        def generate(self, *args, **kwargs):
            raise RuntimeError("boom")

    full_model = _FailingModel()
    set_distribution_plan(full_model, DistributionPlan(2, dense="fsdp"))
    export_calls = []
    monkeypatch.setattr(hf_ptq, "export_quantized", lambda *a, **k: export_calls.append((a, k)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    ids = torch.zeros(1, 4, dtype=torch.long)
    args = SimpleNamespace(specdec_offline_dataset=None, verbose=False)

    with pytest.raises(RuntimeError, match="--skip_generate") as stopped:
        hf_ptq.post_quantize(
            args, full_model, full_model, "llama", None, None, ids, None, ids, False, None, None
        )

    assert str(stopped.value.__cause__) == "boom"
    assert export_calls == []


@pytest.mark.usefixtures("clean_env")
def test_main_makes_a_hub_checkpoint_local_before_loading(monkeypatch, tmp_path):
    """--pyt_ckpt_path keeps the Hub ID; the model loads from the local copy resolved first."""
    hf_ptq, args = _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", "org/model")
    calls = []

    def ensure_local_checkpoint(model_name_or_path):
        calls.append(("ensure_local_checkpoint", model_name_or_path))
        return "org/model", str(tmp_path)

    class _LoadReachedError(Exception):
        pass

    def load_model(args):
        calls.append(
            ("load_model", args.pyt_ckpt_path, args.hub_model_id, args.local_checkpoint_path)
        )
        raise _LoadReachedError

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.compiler, "set_stance", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_ptq, "launch_memory_monitor", lambda: None)
    monkeypatch.setattr(hf_ptq, "ensure_local_checkpoint", ensure_local_checkpoint)
    monkeypatch.setattr(hf_ptq, "load_model", load_model)

    with pytest.raises(_LoadReachedError):
        hf_ptq.main(args)

    assert calls == [
        ("ensure_local_checkpoint", "org/model"),
        ("load_model", "org/model", "org/model", str(tmp_path)),
    ]


@pytest.mark.parametrize(
    ("rank", "node_rank", "launches"),
    [(0, 0, True), (1, 1, False), (4, 0, True)],
    ids=["rank_0", "other_rank", "first_rank_of_another_node"],
)
def test_one_rank_per_node_runs_the_gpu_memory_monitor(
    monkeypatch, tmp_path, rank, node_rank, launches
):
    """The monitor reads every GPU on the node: one per rank would poll them all once per rank and
    print the same report once per rank, and one on rank 0 alone would report node 0 alone."""
    hf_ptq, args = _parse_hf_ptq_args(monkeypatch, "--pyt_ckpt_path", str(tmp_path))
    args.dist_state = SimpleNamespace(is_main=rank == 0, rank=rank, world_size=8)
    monkeypatch.setattr(hf_ptq, "local_rank", lambda: node_rank)
    launched = []

    class _LoadReachedError(Exception):
        pass

    def load_model(args):
        raise _LoadReachedError

    monkeypatch.setattr(torch.compiler, "set_stance", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_ptq, "launch_memory_monitor", lambda: launched.append(True))
    monkeypatch.setattr(hf_ptq, "ensure_local_checkpoint", lambda path: (None, path))
    monkeypatch.setattr(hf_ptq, "load_model", load_model)

    with pytest.raises(_LoadReachedError):
        hf_ptq._main_inner(args)

    assert len(launched) == launches


def test_tensorrt_llm_export_copies_non_model_files_from_the_local_copy(monkeypatch, tmp_path):
    """The deprecated TensorRT-LLM exporter does not copy them itself; hf_ptq does, from disk."""
    hf_ptq, args = _parse_hf_ptq_args(
        monkeypatch,
        "--pyt_ckpt_path",
        "org/model",
        "--export_path",
        str(tmp_path / "export"),
        "--sparsity_fmt",
        "sparsegpt",
    )
    args.hub_model_id, args.local_checkpoint_path = "org/model", str(tmp_path / "local")
    args.dist_state = SimpleNamespace(is_main=True)
    copies = []
    monkeypatch.setattr(hf_ptq, "has_spec_opt", lambda model: False)
    monkeypatch.setattr(hf_ptq, "is_multimodal_model", lambda model: False)
    monkeypatch.setattr(hf_ptq, "remove_hook_from_module", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_ptq, "export_tensorrt_llm_checkpoint", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_ptq, "copy_non_model_files", lambda *args: copies.append(args))

    model = torch.nn.Linear(1, 1)
    hf_ptq.export_quantized(args, model, model, "llama")

    assert copies == [(str(tmp_path / "local"), str(tmp_path / "export"))]
