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
"""Which exporter export_quantized_megatron_to_hf.py picks, alike on every rank."""

import argparse
import json
import os
import subprocess
import sys
import textwrap
from functools import partial
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from _test_utils.examples.megatron_example_runner import _load_example_module
from _test_utils.torch.distributed.utils import spawn_multiprocess_job
from _test_utils.torch.transformers_models import create_tiny_qwen3_5_moe_vl_dir, get_tiny_tokenizer
from transformers import PretrainedConfig

import modelopt.torch.quantization as mtq
from modelopt.torch.export.plugins.mcore_common import all_mcore_hf_export_mapping
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY
from modelopt.torch.quantization.ggml.common import pin_packed_weight, pinned_importance
from modelopt.torch.quantization.nn import TensorQuantizer


def _export_script():
    return _load_example_module("export_quantized_megatron_to_hf.py", "megatron_bridge")


def _args(**kwargs):
    defaults = {"modelopt_megatron_exporter": False, "export_extra_modules": False}
    return argparse.Namespace(**{**defaults, "tp_size": 1, "pp_size": 1, **kwargs})


class _Bridge:
    def __init__(self):
        self.hf_pretrained = SimpleNamespace(
            config=PretrainedConfig(architectures=["ToyForCausalLM"], num_nextn_predict_layers=3)
        )
        self._model_bridge = SimpleNamespace(build_modelopt_quantizer_recipe=lambda *args: {})

    def save_hf_pretrained_modelopt(self, *args, **kwargs):
        raise AssertionError("not reached")


def _int8_w8a8_linear():
    linear = torch.nn.Linear(16, 16)
    mtq.quantize(linear, mtq.INT8_DEFAULT_CFG, lambda m: m(torch.randn(2, 16)))
    return linear


def _int8_weight_only_linear():
    linear = torch.nn.Linear(16, 16)
    mtq.quantize(linear, mtq.INT8_WEIGHT_ONLY_CFG, lambda m: m(torch.randn(2, 16)))
    return linear


def _rank_1_only(case, rank, size):
    export = _export_script()
    # Imported in the worker, so the pytest process never loads Megatron-Bridge.
    modelopt_utils = import_module(export._bridge_module_name("conversion.modelopt_utils"))

    bridge, model = _Bridge(), torch.nn.Linear(4, 4)
    if rank == 1 and case == "no_writer":
        bridge = SimpleNamespace()
    if case == "unexportable_weight":
        # On every rank: calibration syncs ranges across ranks. Only rank 1 then holds it.
        int8_w8a8 = _int8_w8a8_linear()  # a format Bridge's writer can't pack
        model = int8_w8a8 if rank == 1 else model
    with patch.object(
        modelopt_utils,
        "check_exportable_quantizers",
        side_effect=AssertionError("entered Megatron-Bridge's preflight"),
    ):
        assert not export.use_bridge_export(bridge, [model], _args())


@pytest.mark.timeout(120)
@pytest.mark.parametrize("case", ["no_writer", "unexportable_weight"])
def test_one_rank_without_bridge_support_sends_every_rank_to_modelopt(case):
    """Rank 1 alone lacks Bridge support: every rank falls back before Bridge's preflight.

    Rank 1 lacks Megatron-Bridge's writer, or holds a weight it can't pack (INT8 W8A8).
    """
    spawn_multiprocess_job(2, partial(_rank_1_only, case))


def _int8_weight_only_to_bridge(rank, size):
    export = _export_script()
    # Imported in the worker, so the pytest process never loads Megatron-Bridge.
    modelopt_utils = import_module(export._bridge_module_name("conversion.modelopt_utils"))

    linear = torch.nn.Linear(16, 16)
    mtq.quantize(linear, mtq.INT8_WEIGHT_ONLY_CFG, lambda m: m(torch.randn(2, 16)))
    assert export.unexportable_weight([linear]) is None
    # Megatron-Bridge's own preflight passes.
    with patch.object(modelopt_utils, "check_exportable_quantizers"):
        assert export.use_bridge_export(_Bridge(), [linear], _args())


@pytest.mark.timeout(120)
def test_int8_weight_only_exports_through_bridge():
    """Megatron-Bridge's writer packs INT8 weight-only, so the example doesn't fall back for it."""
    spawn_multiprocess_job(1, _int8_weight_only_to_bridge)


def test_a_forced_modelopt_export_of_an_iq_checkpoint_needs_tp_and_pp_1():
    export = _export_script()
    args = _args(modelopt_megatron_exporter=True, tp_size=2, pp_size=2)
    with (
        patch.object(export, "uses_iq_quantization", return_value=True),
        pytest.raises(ValueError, match="--tp_size 1 --pp_size 1"),
    ):
        export.use_bridge_export(_Bridge(), [torch.nn.Linear(4, 4)], args)


@pytest.mark.parametrize(
    ("in_features", "uses_bridge"), [(512, True), (384, False)], ids=["aligned", "split_blocks"]
)
def test_an_iq_checkpoint_exports_with_bridge_unless_its_shards_split_blocks(
    in_features, uses_bridge
):
    """Megatron-Bridge packs GGML / IQ weights at any TP / PP whose shards hold whole blocks."""
    export = _export_script()
    # Imported here, so the pytest process loads Megatron-Bridge only for the tests that need it.
    modelopt_utils = import_module(export._bridge_module_name("conversion.modelopt_utils"))

    linear = torch.nn.Linear(in_features, 4)  # e.g. a row-parallel shard
    linear.weight_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(num_bits="iq2_s", block_sizes={-1: 256}, backend="ggml")
    )
    args = _args(tp_size=2, pp_size=2)
    with patch.object(modelopt_utils, "check_exportable_quantizers"):
        if uses_bridge:
            assert export.use_bridge_export(_Bridge(), [linear], args)
        else:
            with pytest.raises(ValueError, match=r"256-value blocks.*--tp_size 1 --pp_size 1"):
                export.use_bridge_export(_Bridge(), [linear], args)


def test_a_bridge_that_post_processes_exported_weights_falls_back_to_modelopt():
    """Megatron-Bridge rejects such bridges (e.g. Nemotron 3.5 Super VL's) only once exporting."""
    export = _export_script()

    class _PostProcessing:
        def postprocess_hf_export_weights(self, path):
            pass

    bridge = _Bridge()
    bridge._model_bridge = _PostProcessing()
    with (
        patch.object(export, "unexportable_weight", return_value=None),
        # The fallback exporter goes away in 0.51.0: users are told why it was picked.
        pytest.warns(FutureWarning, match=r"_PostProcessing.*removal in ModelOpt 0\.51\.0"),
    ):
        assert not export.use_bridge_export(bridge, [torch.nn.Linear(4, 4)], _args())


def _hybrid_qwen3_5(source, export_dir, rank, size):
    # Imported in the worker, so the pytest process never loads Megatron-Core or Megatron-Bridge.
    export = _export_script()
    modelopt_utils = import_module(export._bridge_module_name("conversion.modelopt_utils"))
    from _test_utils.torch.megatron.models import get_mcore_hybrid_model

    from modelopt.torch.export import export_mcore_gpt_to_hf

    model = get_mcore_hybrid_model(initialize_megatron=True, num_layers=2, skip_moe=True)
    with pytest.raises(NotImplementedError, match="save_hf_pretrained_modelopt"):
        export_mcore_gpt_to_hf(model, source, export_dir=str(export_dir))
    assert not export_dir.exists()

    bridge = _Bridge()
    bridge.hf_pretrained = SimpleNamespace(
        config=SimpleNamespace(architectures=["Qwen3_5MoeForConditionalGeneration"])
    )
    # Raised before the --tp_size 1 error, which a rerun at TP=1 would only get past to this.
    # Megatron-Bridge's own preflight passes.
    with (
        patch.object(modelopt_utils, "check_exportable_quantizers"),
        pytest.raises(NotImplementedError, match="drop --modelopt_megatron_exporter"),
    ):
        args = _args(tp_size=2, modelopt_megatron_exporter=True)
        _export_script().use_bridge_export(bridge, [model], args)


def test_a_hybrid_model_without_hybrid_rules_is_refused(tmp_path):
    """Megatron-Bridge 0.8 builds Qwen3.5 as a hybrid model, which only Megatron-Bridge exports."""
    source = create_tiny_qwen3_5_moe_vl_dir(tmp_path)
    spawn_multiprocess_job(
        1, partial(_hybrid_qwen3_5, str(source), tmp_path / "export"), backend="nccl"
    )


class _Vlm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = torch.nn.Linear(4, 4)


def _load_checkpoint(iterations, language_model_only, **arg_overrides):
    """Run load_quantized_checkpoint while the checkpoint root's latest iteration advances.

    Each resolution of the root takes the next of ``iterations``; an iteration in
    ``language_model_only`` holds the language model alone. Returns the iteration loaded and
    whether the HF weights were loaded first.
    """
    export = _export_script()
    root, latest, loaded, preloaded = "ckpt", iter(iterations), [], []

    def resolve(path, ckpt_step=None):
        return next(latest) if path == root else path

    def resolve_checkpoint(model, path):
        checkpoint = resolve(path)
        return checkpoint, checkpoint in language_model_only

    bridge = _Bridge()
    bridge.load_hf_weights = lambda model, hf_path: preloaded.append(hf_path)
    args = _args(
        megatron_path=root, local_checkpoint_path="hf", vllm_fakequant_export=False, **arg_overrides
    )
    with (
        patch.object(export, "resolve_megatron_moe_layout", lambda path: (resolve(path), None)),
        patch.object(export, "resolve_modelopt_megatron_checkpoint", resolve_checkpoint),
        # The real load resolves the path it gets, as here.
        patch.object(
            export, "load_modelopt_megatron_checkpoint", lambda m, p: loaded.append(resolve(p))
        ),
    ):
        path, _ = export.resolve_megatron_moe_layout(args.megatron_path)
        export.load_quantized_checkpoint(bridge, [_Vlm()], args, path)
    return loaded, bool(preloaded)


def test_the_checkpoint_iteration_is_resolved_once():
    """A language-model-only iteration published after the full VLM one was inspected isn't loaded."""
    loaded, preloaded = _load_checkpoint(["iter_1", "iter_2"], language_model_only={"iter_2"})
    assert loaded == ["iter_1"]
    assert not preloaded


@pytest.mark.parametrize(
    ("arg_overrides", "expect_preload"),
    [({}, True), ({"modelopt_megatron_exporter": True}, False)],
    ids=["bridge", "forced_modelopt"],
)
def test_a_language_model_only_checkpoint_loads_over_the_hf_weights_for_bridge_only(
    arg_overrides, expect_preload
):
    """ModelOpt's exporter copies the vision tower itself, so it needs no HF weight load."""
    loaded, preloaded = _load_checkpoint(
        ["iter_1"], language_model_only={"iter_1"}, **arg_overrides
    )
    assert loaded == ["iter_1"]
    assert preloaded == expect_preload


def test_checkpoint_load_restores_selected_checkpoint_once():
    export = _export_script()
    model = [torch.nn.Linear(4, 4)]
    loads = []
    args = _args(
        megatron_path="trained",
        local_checkpoint_path="hf",
        vllm_fakequant_export=False,
    )

    def load(chunks, path, **kwargs):
        assert chunks is model
        loads.append((path, kwargs))

    with (
        patch.object(
            export,
            "resolve_modelopt_megatron_checkpoint",
            side_effect=lambda chunks, path: (f"{path}/resolved", False),
        ),
        patch.object(export, "load_modelopt_megatron_checkpoint", side_effect=load),
    ):
        export.load_quantized_checkpoint(_Bridge(), model, args, args.megatron_path)

    assert loads == [("trained/resolved", {})]


@pytest.fixture
def native_policy(monkeypatch):
    monkeypatch.setitem(
        all_mcore_hf_export_mapping,
        "NativePolicyForCausalLM",
        {
            "main_model_only": True,
            "unsharded_weights_only": True,
            "sequential_experts_only": True,
            "require_empty_output": True,
            "per_layer_quantization_config": True,
            "preserve_parameter_dtype": True,
            "weight_only": True,
            "supported_weight_formats": ("iq2_xxs",),
            "quantized_module_patterns": (
                "*.mlp.experts.local_experts.*.linear_fc1",
                "*.mlp.experts.local_experts.*.linear_fc2",
            ),
        },
    )


def _export_args(tmp_path, source_config=None, **overrides):
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    (source / "config.json").write_text(
        json.dumps(
            source_config
            or {"architectures": ["NativePolicyForCausalLM"], "num_local_experts": 256}
        )
    )
    return _args(
        **{
            "hf_model_name_or_path": str(source),
            "local_checkpoint_path": str(source),
            "megatron_path": "trained/iter_0000500",
            "export_unified_hf_path": str(tmp_path / "export"),
            "trust_remote_code": False,
            "checkpoint_exported": False,
            "exclude_mtp": True,
            "no_moe_grouped_gemm": True,
            "ep_size": 8,
            "vllm_fakequant_export": False,
            "num_layers_in_first_pipeline_stage": None,
            "num_layers_in_last_pipeline_stage": None,
            **overrides,
        }
    )


def _iq2_routed_model():
    torch.manual_seed(1234)
    linear = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
    inputs = torch.randn(2, 256, dtype=torch.bfloat16)
    mtq.quantize(
        linear,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": "iq2_xxs", "backend": "ggml"},
                    "enable": True,
                },
            ],
            "algorithm": "max",
        },
        forward_loop=lambda model: model(inputs),
    )
    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Module()])
    model.decoder.layers[1].inner_layer = torch.nn.Module()
    mlp = torch.nn.Module()
    model.decoder.layers[1].inner_layer.mlp = mlp
    mlp.experts = torch.nn.Module()
    mlp.experts.local_experts = torch.nn.ModuleList([torch.nn.Module()])
    mlp.experts.local_experts[0].linear_fc1 = linear
    return model, linear, inputs


def test_native_mapping_accepts_explicit_main_model_topology(tmp_path, native_policy):
    export = _export_script()
    args = _export_args(tmp_path)
    assert export.validate_export_request(
        args, {"architectures": ["NativePolicyForCausalLM"], "num_local_experts": 256}, native=True
    )


@pytest.mark.parametrize(
    "override",
    [
        "num_layers_in_first_pipeline_stage",
        "num_layers_in_last_pipeline_stage",
        "no_moe_grouped_gemm",
    ],
)
def test_preflight_rejects_model_layout_disagreement(tmp_path, override):
    export = _export_script()
    args = _export_args(
        tmp_path,
        source_config={"architectures": ["ToyForCausalLM"]},
        pp_size=2,
        exclude_mtp=False,
    )

    def disagree(_label, inspect, combine):
        first = inspect()
        assert combine([first, first]) == first[0]
        setattr(args, override, False if override == "no_moe_grouped_gemm" else 2)
        return combine([first, inspect()])

    with (
        patch.object(export.dist, "all_reduce", side_effect=disagree),
        pytest.raises(ValueError, match="parallelism differs across ranks"),
    ):
        export.preflight_export(args)


@pytest.mark.parametrize(
    "invalid",
    [
        {"tp_size": 2},
        {"tp_size": 2, "source_config": {"architectures": ["ToyForCausalLM"]}},
        {"pp_size": 2},
        {"ep_size": 0},
        {"ep_size": 3},
        {"exclude_mtp": False},
        {"no_moe_grouped_gemm": False},
        {"nonempty_output": True},
    ],
    ids=["tp", "native-tp", "pp", "ep", "ep-divisor", "mtp", "grouped", "nonempty-output"],
)
def test_native_mapping_rejects_invalid_request_before_model_load(tmp_path, invalid, native_policy):
    export = _export_script()
    overrides = {key: value for key, value in invalid.items() if key != "nonempty_output"}
    args = _export_args(tmp_path, modelopt_megatron_exporter=True, **overrides)
    if invalid.get("nonempty_output"):
        output = tmp_path / "export"
        output.mkdir()
        (output / "existing.safetensors").write_bytes(b"existing checkpoint")

    with (
        patch.object(
            export, "ensure_local_checkpoint", return_value=(None, args.local_checkpoint_path)
        ),
        patch.object(export, "is_safe_repo", return_value=False),
        patch.object(export, "load_mbridge_model_from_hf") as load,
        pytest.raises(ValueError),
    ):
        export.main(args)
    load.assert_not_called()


def test_state_export_removes_packed_weight_metadata(tmp_path):
    export = _export_script()
    bridge = _Bridge()
    config = {"hidden_size": 16, "text_config": {"num_hidden_layers": 2}}
    packed = {"quant_method": "modelopt", "quant_algo": "NVFP4"}

    def save_artifacts(path):
        stale = {
            "quantization_config": packed,
            **config,
            "text_config": {**config["text_config"], "quantization_config": packed},
        }
        (path / "config.json").write_text(json.dumps(stale))
        (path / "hf_quant_config.json").write_text(json.dumps(packed))

    bridge.hf_pretrained.save_artifacts = save_artifacts
    model = torch.nn.ModuleDict({name: torch.nn.Linear(16, 16) for name in ("mlp", "out_norm")})
    model.to(torch.bfloat16)
    dtypes = {}
    bridge.save_hf_weights = lambda chunks, path: dtypes.update(
        {name: layer.weight.dtype for name, layer in chunks[0].items()}
    )
    layer = SimpleNamespace(out_norm=model["out_norm"])
    with patch.object(export, "get_linear_attention_layers", return_value=[layer]):
        export.export_linear_attention_state(
            bridge, model, tmp_path, "state-only", kimi_linear=False
        )
    # Only the zero-centered norm needs FP32: converting the whole model doubles its size.
    assert dtypes == {"mlp": torch.bfloat16, "out_norm": torch.float32}
    assert json.loads((tmp_path / "config.json").read_text()) == config
    assert not (tmp_path / "hf_quant_config.json").exists()
    assert (tmp_path / "linear_attention_recipe.yaml").read_text() == "state-only"
    with pytest.raises(ValueError, match="fresh export directory"):
        export.export_linear_attention_state(bridge, model, tmp_path, "other", kimi_linear=False)


def test_fake_export_requires_quantizer_sidecar_support_before_folding(tmp_path):
    export = _export_script()
    model, linear, _ = _iq2_routed_model()
    original = linear.weight.detach().clone()
    bridge = _Bridge()
    bridge._model_bridge = SimpleNamespace()
    bridge.save_hf_pretrained = lambda chunks, destination: pytest.fail("Bridge must be refused")
    with pytest.raises(RuntimeError, match="quantizer sidecars"):
        export.export_vllm_fakequant(bridge, [model], str(tmp_path / "export"))
    assert linear.weight_quantizer.is_enabled
    torch.testing.assert_close(linear.weight, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    "declaration",
    [
        {"quantization_config": {"quant_method": "fp8"}},
        {"dtype": "fp8"},
        {"expert_dtype": "fp4"},
        {"torch_dtype": "torch.float8_e4m3fn"},
        {"text_config": {"dtype": "int8"}},
        {"dtype": "bfloat16", "expert_dtype": "nvfp4"},
        {"dtype": "bfloat16", "quantization_config": {"quant_method": "awq"}},
    ],
)
def test_encoded_fake_export_requires_dtype_preserving_bridge_before_loading(tmp_path, declaration):
    export = _export_script()

    class LegacyBridge:
        # An existing cast argument does not imply support for the new string modes.
        def save_hf_pretrained(self, chunks, path, *, weight_dtype=None):
            pytest.fail("Bridge must be refused before model loading")

    args = _export_args(
        tmp_path,
        source_config={"architectures": ["ToyForCausalLM"], **declaration},
        vllm_fakequant_export=True,
    )
    with (
        patch.object(export, "load_mbridge_model_from_hf") as load,
        patch.object(export.mtq, "fold_weight") as fold,
        patch.object(
            export,
            "_bridge_preserves_parameter_dtype",
            partial(export._bridge_preserves_parameter_dtype, LegacyBridge),
        ),
        pytest.raises(RuntimeError),
    ):
        export.main(args)
    load.assert_not_called()
    fold.assert_not_called()


@pytest.mark.parametrize("alias", ["same-path", "symlink"])
def test_fake_export_rejects_destination_alias_before_loading(tmp_path, alias):
    export = _export_script()
    args = _export_args(
        tmp_path,
        source_config={
            "model_type": "deepseek_v4",
            "architectures": ["DeepseekV4ForCausalLM"],
            "dtype": "bfloat16",
            "expert_dtype": "fp4",
            "quantization_config": {"quant_method": "fp8"},
        },
        vllm_fakequant_export=True,
    )
    source = Path(args.local_checkpoint_path)
    destination = source
    if alias == "symlink":
        destination = tmp_path / "source-alias"
        destination.symlink_to(source, target_is_directory=True)
    args.export_unified_hf_path = str(destination)
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    with (
        patch.object(export, "load_mbridge_model_from_hf") as load,
        patch.object(export.mtq, "fold_weight") as fold,
        pytest.raises(ValueError),
    ):
        export.main(args)
    load.assert_not_called()
    fold.assert_not_called()
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before


@pytest.mark.parametrize("native_option", ["modelopt_megatron_exporter", "export_extra_modules"])
def test_fake_export_rejects_explicit_native_writer_before_loading(tmp_path, native_option):
    export = _export_script()
    args = _export_args(tmp_path, vllm_fakequant_export=True, **{native_option: True})
    with (
        patch.object(export, "load_mbridge_model_from_hf") as load,
        patch.object(export, "_native_exporter") as native,
        pytest.raises(ValueError, match="--vllm_fakequant_export"),
    ):
        export.main(args)
    load.assert_not_called()
    native.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError("Missing dependency", name="megatron.core"),
        ImportError("Incompatible API"),
    ],
)
def test_native_exporter_preserves_dependency_import_errors(error):
    export = _export_script()
    with (
        patch.object(export, "import_module", side_effect=error),
        pytest.raises(type(error)) as raised,
    ):
        export._native_exporter()
    assert raised.value is error


@pytest.mark.parametrize("case", ["weight-only", "activation", "main-only", "mapped-main-only"])
@pytest.mark.parametrize(
    "preserve_dtype", [False, True], ids=["legacy-float-reference", "dtype-api"]
)
def test_main_routes_fake_export_through_dtype_preserving_bridge(tmp_path, case, preserve_dtype):
    export = _export_script()
    linear = _int8_w8a8_linear() if case == "activation" else _int8_weight_only_linear()
    model = torch.nn.Sequential(linear)
    args = _export_args(
        tmp_path,
        source_config={
            "architectures": ["ToyForCausalLM"],
            "num_experts": 8,
            "dtype": "float32",
        },
        vllm_fakequant_export=True,
        exclude_mtp=case.endswith("main-only"),
        tp_size=2,
        pp_size=2,
    )
    capabilities = (
        {"preserve_parameter_dtype": True, "weight_only": True, "unsharded_weights_only": True}
        if case == "mapped-main-only"
        else {}
    )
    model.register_parameter("retained", torch.nn.Parameter(torch.tensor([1.23456789])))
    model.register_buffer("routing_table", torch.tensor([2**40 + 1], dtype=torch.int64))
    retained = model.retained.detach().clone()
    routing_table = model.routing_table.clone()
    expected = linear.weight_quantizer(linear.weight).detach().clone()
    saved = []

    def save(chunks, destination, *, weight_dtype=None):
        assert weight_dtype == ("megatron" if preserve_dtype else None)
        assert chunks == [model]
        assert destination == args.export_unified_hf_path
        torch.testing.assert_close(linear.weight, expected, rtol=0, atol=0)
        assert not linear.weight_quantizer.is_enabled
        assert model.retained.dtype == torch.float32
        assert model.routing_table.dtype == torch.int64
        torch.testing.assert_close(model.retained, retained, rtol=0, atol=0)
        torch.testing.assert_close(model.routing_table, routing_table, rtol=0, atol=0)
        saved.append(destination)
        output = Path(destination)
        output.mkdir()
        (output / "config.json").write_text(json.dumps({"quantization_config": {"old": True}}))
        (output / "hf_quant_config.json").write_text("{}")
        # Left by an earlier state export into the same directory.
        (output / "linear_attention_recipe.yaml").write_text("stale")

    bridge = _Bridge()
    bridge.save_hf_pretrained = save
    if preserve_dtype:
        bridge.SUPPORTED_WEIGHT_DTYPE_MODES = frozenset({"source", "megatron"})
    with (
        patch.dict(all_mcore_hf_export_mapping, {"ToyForCausalLM": capabilities}),
        patch.object(
            export, "ensure_local_checkpoint", return_value=(None, args.local_checkpoint_path)
        ),
        patch.object(export, "is_safe_repo", return_value=False),
        patch.object(export, "is_vlm_config", return_value=False),
        patch.object(export, "resolve_megatron_moe_layout", return_value=("trained", None)),
        patch.object(export, "use_moe_grouped_gemm", return_value=False),
        patch.object(
            export,
            "load_mbridge_model_from_hf",
            return_value=(bridge, None, [model], model, None),
        ) as build,
        patch.object(export, "unwrap_model", side_effect=lambda chunk: chunk),
        patch.object(export, "load_quantized_checkpoint"),
        patch.object(export, "_native_exporter") as native,
    ):
        export.main(args)
    assert build.call_args.kwargs["provider_overrides"].get("mtp_num_layers") == (
        0 if args.exclude_mtp else None
    )
    assert bridge.hf_pretrained.config.num_nextn_predict_layers == (0 if args.exclude_mtp else 3)
    assert saved == [args.export_unified_hf_path]
    native.assert_not_called()
    assert not args.modelopt_megatron_exporter
    assert args.checkpoint_exported
    assert linear.input_quantizer.is_enabled == (case == "activation")
    assert "quantization_config" not in json.loads((Path(saved[0]) / "config.json").read_text())
    assert not (Path(saved[0]) / "hf_quant_config.json").exists()
    assert not (Path(saved[0]) / "linear_attention_recipe.yaml").exists()


@pytest.mark.parametrize(
    "route", ["bridge", "state", "draft-only", "native-fallback", "invalid-native-fallback"]
)
def test_main_prefers_bridge_for_packed_main_model_export(tmp_path, native_policy, route):
    export = _export_script()
    source_config = {
        "architectures": ["NativePolicyForCausalLM"],
        "num_local_experts": 256,
        "num_hidden_layers": 43,
        "num_nextn_predict_layers": 3,
    }
    bridge_route = route == "bridge"
    args = _export_args(
        tmp_path,
        source_config=source_config,
        tp_size=1 if route == "native-fallback" else 2,
        pp_size=1 if route == "native-fallback" else 2,
        no_moe_grouped_gemm=route not in ("bridge", "state"),
        export_extra_modules=route == "draft-only",
        vllm_fakequant_export=route == "state",
    )
    bridge = _Bridge()
    bridge.hf_pretrained.config = SimpleNamespace(**source_config)
    model = torch.nn.Sequential(_int8_weight_only_linear())
    model.config = SimpleNamespace(num_layers=86)
    draft = model.eagle_module = torch.nn.Linear(2, 2)
    exported = []

    def packed_save(chunks, destination, *, source_path):
        assert chunks == [model]
        # The base exporters have no mapping for the draft.
        assert not hasattr(model, "eagle_module")
        exported.append("base")
        assert destination == args.export_unified_hf_path
        assert source_path == args.local_checkpoint_path
        assert bridge.hf_pretrained.config.num_nextn_predict_layers == 0
        assert bridge.hf_pretrained.config.num_hidden_layers == 43

    def scan_state(base, *, kimi_linear):
        # Quantizers of the draft must not count as the base model's.
        assert route == "draft-only" or not hasattr(base, "eagle_module")
        return "state-only" if route == "state" else None

    def state_save(_bridge, base, *_args, **_kwargs):
        assert not hasattr(base, "eagle_module")
        exported.append("state")

    with (
        patch.object(
            export, "ensure_local_checkpoint", return_value=(None, args.local_checkpoint_path)
        ),
        patch.object(export, "is_safe_repo", return_value=False),
        patch.object(export, "is_vlm_config", return_value=False),
        patch.object(export, "resolve_megatron_moe_layout", return_value=("trained", None)),
        patch.object(export, "use_moe_grouped_gemm", return_value=False),
        patch.object(
            export,
            "load_mbridge_model_from_hf",
            return_value=(bridge, None, [model], model, None),
        ) as build,
        patch.object(export, "unwrap_model", side_effect=lambda chunk: chunk),
        patch.object(export, "load_quantized_checkpoint"),
        patch.object(export, "get_state_export_recipe", side_effect=scan_state) as state_recipe,
        patch.object(export, "export_linear_attention_state", side_effect=state_save),
        patch.object(export, "use_bridge_export", return_value=bridge_route) as choose,
        patch.object(bridge, "save_hf_pretrained_modelopt", side_effect=packed_save) as packed,
        patch.object(export, "export_unified_hf") as native,
        patch.object(export, "copy_non_model_files"),
        patch.object(
            export,
            "export_megatron_speculative_draft",
            side_effect=lambda *args, **kwargs: exported.append((args, kwargs)),
        ),
    ):
        if route == "invalid-native-fallback":
            with pytest.raises(ValueError, match="native writer"):
                export.main(args)
        else:
            export.main(args)
    assert build.call_args.kwargs["provider_overrides"]["mtp_num_layers"] == 0
    assert not args.modelopt_megatron_exporter
    assert packed.call_count == int(bridge_route)
    assert native.call_count == int(route == "native-fallback")
    assert args.checkpoint_exported == (route != "invalid-native-fallback")
    assert model.eagle_module is draft
    # The draft alone, at any parallelism.
    assert choose.call_count == int(route not in ("draft-only", "state"))
    assert ("state" in exported) == (route == "state")
    if route == "draft-only":
        state_recipe.assert_not_called()
        assert exported == [((model, args.export_unified_hf_path), {})]
    assert json.loads((tmp_path / "source" / "config.json").read_text()) == source_config


def test_weight_only_fake_export_folds_current_trained_iq_codes(tmp_path):
    export = _export_script()
    model, linear, inputs = _iq2_routed_model()
    codec = GGML_FORMAT_REGISTRY["iq2_xxs"]
    quantizer = linear.weight_quantizer
    packed_before = codec.pack(linear.weight, quantizer).clone()
    importance = torch.linspace(0.5, 1.5, 256)
    pin_packed_weight(
        quantizer, "iq2_xxs", packed_before, importance=importance, source=linear.weight
    )
    # Initialize once before the simulated QAD update, then leave the last forward's cache behind.
    mtq.initialize_qdq_weights(model)
    linear(inputs)
    with torch.no_grad():
        linear.weight.add_(0.125)

    refreshed = codec.pack(linear.weight, quantizer)
    assert not torch.equal(refreshed, packed_before)
    torch.testing.assert_close(
        codec.payload_scales(refreshed.reshape(-1, codec.block_bytes)),
        codec.payload_scales(packed_before.reshape(-1, codec.block_bytes)),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(pinned_importance(quantizer, "iq2_xxs"), importance, rtol=0, atol=0)
    expected = codec.dequantize(refreshed, torch.tensor(linear.weight.shape), dtype=torch.bfloat16)

    bridge = _Bridge()

    def save(chunks, destination, *, weight_dtype=None):
        assert weight_dtype == "megatron"
        assert chunks == [model]
        torch.testing.assert_close(linear.weight, expected, rtol=0, atol=0)
        assert not linear.weight_quantizer.is_enabled
        Path(destination).mkdir()
        (Path(destination) / "config.json").write_text("{}")

    bridge.save_hf_pretrained = save
    bridge.SUPPORTED_WEIGHT_DTYPE_MODES = frozenset({"source", "megatron"})
    with (
        patch.object(export, "unwrap_model", side_effect=lambda chunk: chunk),
        patch.object(export, "_native_exporter") as native,
        patch.object(
            export.mtq, "initialize_qdq_weights", side_effect=AssertionError("QAD reinitialized")
        ),
    ):
        export.export_vllm_fakequant(bridge, [model], str(tmp_path / "export"))
    native.assert_not_called()


@pytest.mark.timeout(150)
def test_fake_export_works_without_native_export_modules(tmp_path):
    script = textwrap.dedent(
        """
        import importlib.abc
        import json
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        removed = {
            "modelopt.torch.export.unified_export_megatron",
            "modelopt.torch.export.plugins.mcore_common",
            "modelopt.torch.export.plugins.vllm_fakequant_megatron",
        }

        class RemovedNativeBackend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname in removed:
                    raise ModuleNotFoundError("Native exporter removed", name=fullname)
                return None

        sys.meta_path.insert(0, RemovedNativeBackend())
        import torch
        import modelopt.torch.quantization as mtq
        from safetensors.torch import load_file, save_file
        from transformers import PretrainedConfig
        from _test_utils.examples.megatron_example_runner import _load_example_module

        export = _load_example_module("export_quantized_megatron_to_hf.py", "megatron_bridge")
        root = Path(sys.argv[1])
        source, output = root / "source", root / "output"
        source.mkdir()
        (source / "config.json").write_text(json.dumps({
            "architectures": ["DeepseekV4ForCausalLM"],
            "num_hidden_layers": 43,
            "num_nextn_predict_layers": 3,
        }))
        linear = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
        inputs = torch.randn(2, 256, dtype=torch.bfloat16)
        mtq.quantize(linear, {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {"quantizer_name": "*weight_quantizer", "enable": True,
                 "cfg": {"num_bits": "iq2_xxs", "backend": "ggml"}},
            ],
            "algorithm": "max",
        }, lambda model: model(inputs))
        expected = linear.weight_quantizer(linear.weight).detach().clone()
        model = torch.nn.Sequential(linear)
        model.register_parameter("retained", torch.nn.Parameter(torch.tensor([1.23456789])))
        model.register_buffer("route", torch.tensor([2**40 + 1], dtype=torch.int64))
        retained, route = model.retained.detach().clone(), model.route.clone()
        config = PretrainedConfig(num_hidden_layers=43, num_nextn_predict_layers=3)

        class Bridge:
            hf_pretrained = SimpleNamespace(config=config)
            _model_bridge = SimpleNamespace(build_modelopt_quantizer_recipe=lambda *args: {})
            SUPPORTED_WEIGHT_DTYPE_MODES = frozenset({"source", "megatron"})

            def save_hf_pretrained(self, chunks, path, *, weight_dtype=None):
                assert weight_dtype == "megatron"
                assert chunks == [model]
                assert self.hf_pretrained.config.num_hidden_layers == 43
                assert self.hf_pretrained.config.num_nextn_predict_layers == 0
                output.mkdir()
                save_file({"weight": linear.weight, "retained": model.retained,
                           "route": model.route}, output / "model.safetensors")
                (output / "config.json").write_text("{}")

        bridge = Bridge()
        args = SimpleNamespace(
            hf_model_name_or_path=str(source), local_checkpoint_path=str(source),
            megatron_path="trained", export_unified_hf_path=str(output),
            modelopt_megatron_exporter=False, export_extra_modules=False,
            vllm_fakequant_export=True, exclude_mtp=True, trust_remote_code=False,
            tp_size=2, pp_size=2, ep_size=1, no_moe_grouped_gemm=True,
            num_layers_in_first_pipeline_stage=None, num_layers_in_last_pipeline_stage=None,
        )
        with (
            patch.object(export, "ensure_local_checkpoint", return_value=(None, str(source))),
            patch.object(export, "is_safe_repo", return_value=False),
            patch.object(export, "is_vlm_config", return_value=False),
            patch.object(export, "resolve_megatron_moe_layout", return_value=("trained", None)),
            patch.object(export, "use_moe_grouped_gemm", return_value=False),
            patch.object(export, "load_mbridge_model_from_hf",
                         return_value=(bridge, None, [model], model, None)),
            patch.object(export, "unwrap_model", side_effect=lambda chunk: chunk),
            patch.object(export, "load_quantized_checkpoint"),
        ):
            export.main(args)
        saved = load_file(output / "model.safetensors")
        for name, reference in {"weight": expected, "retained": retained, "route": route}.items():
            assert saved[name].dtype == reference.dtype
            torch.testing.assert_close(saved[name], reference, rtol=0, atol=0)
        assert args.checkpoint_exported
        assert removed.isdisjoint(sys.modules)
        try:
            export._native_exporter()
        except RuntimeError as error:
            assert "unavailable" in str(error)
        else:
            raise AssertionError("Missing native fallback must be reported clearly")
        """
    )
    repo = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(repo), str(repo / "tests"), env.get("PYTHONPATH", "")))
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("source_format", ["floating", "mxfp4", "deepseek-v3-fp8"])
@pytest.mark.parametrize("omit_hc", [False, True], ids=["exact-live-tensors", "strict-missing-hc"])
def test_bridge_dtype_api_streams_trained_values_from_encoded_reference(
    tmp_path, monkeypatch, omit_hc, source_format
):
    """Exercise Bridge's real dtype-preserving conversion stream, strict keys, and shard writer."""
    from unittest.mock import PropertyMock

    # Bridge consolidated these modules into Megatron-LM; retain the standalone test route.
    try:
        conversion = import_module("megatron.bridge.conversion.model_bridge")
        bridge_root, deepseek_root = "megatron.bridge", "megatron.bridge.models.deepseek"
        deepseek_v4_bridge = import_module(deepseek_root + ".deepseek_v4.deepseek_v4_bridge")
        v3_module = deepseek_root + ".deepseek_v3.deepseek_v3_bridge"
    except ModuleNotFoundError as error:
        if error.name not in {
            "megatron.bridge.conversion",
            "megatron.bridge.conversion.model_bridge",
        }:
            raise
        conversion = import_module("megatron.bridge.models.conversion.model_bridge")
        bridge_root, deepseek_root = "megatron.bridge.models", "megatron.bridge.models.deepseek"
        deepseek_v4_bridge = import_module(deepseek_root + ".deepseek_v4_bridge")
        v3_module = deepseek_root + ".deepseek_v3_bridge"
    auto_bridge = import_module(conversion.__package__ + ".auto_bridge")
    mapping_registry = import_module(conversion.__package__ + ".mapping_registry")
    param_mapping = import_module(conversion.__package__ + ".param_mapping")
    deepseek_v3_bridge = import_module(v3_module)
    hf_state = import_module(bridge_root + ".hf_pretrained.state")
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoTokenizer

    export = _export_script()
    preserves_dtype = export._bridge_preserves_parameter_dtype(auto_bridge.AutoBridge)
    if source_format != "floating" and not preserves_dtype:
        pytest.skip("Megatron-Bridge dtype-preserving export API is unavailable")
    torch.manual_seed(42)
    model = torch.nn.Module()
    model.linear = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
    model.dense = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
    model.hc = torch.nn.Parameter(torch.tensor([0.123456789, 1.000000119]))
    model.learned_weight = torch.nn.Parameter(torch.tensor([0.123456789], dtype=torch.float32))
    model.learned_scale = torch.nn.Parameter(torch.tensor([0.987654321], dtype=torch.float32))
    model.register_buffer("routing", torch.tensor([2**40 + 1, 17], dtype=torch.int64))
    model.config = SimpleNamespace(
        mtp_num_layers=0, num_moe_experts=0, share_embeddings_and_output_weights=False
    )
    model.pg_collection = SimpleNamespace(pp=SimpleNamespace(size=lambda: 1, rank=lambda: 0))
    mtq.quantize(
        model.linear,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": "iq2_xxs", "backend": "ggml"},
                    "enable": True,
                },
            ],
            "algorithm": "max",
        },
        lambda linear: linear(torch.ones(1, 256, dtype=torch.bfloat16)),
    )
    names = {
        "linear.weight": "layers.0.ffn.experts.0.w2.weight",
        "dense.weight": "layers.0.attn.wq_a.weight",
        "hc": "layers.0.hc_ffn_scale",
        "routing": "layers.0.ffn.gate.tid2eid",
        "learned_weight": "layers.0.learned.weight",
        # DSV4 reserves `.scale` for encoding metadata; learned HC scales use underscores.
        "learned_scale": "layers.0.hc_attn_scale",
    }
    v3 = source_format == "deepseek-v3-fp8"
    if v3:
        names = {
            "linear.weight": "model.layers.0.mlp.experts.0.down_proj.weight",
            "dense.weight": "model.layers.0.self_attn.q_a_proj.weight",
            "hc": "model.layers.0.post_attention_layernorm.weight",
            "learned_weight": "model.layers.0.learned.weight",
            "learned_scale": "model.layers.0.learned.scale",
        }
    values = {
        "linear.weight": model.linear.weight,
        "dense.weight": model.dense.weight,
        "hc": model.hc,
        "routing": model.routing,
        "learned_weight": model.learned_weight,
        "learned_scale": model.learned_scale,
    }
    values = {name: tensor for name, tensor in values.items() if name in names}
    expected = {names[name]: tensor.detach().clone() for name, tensor in values.items()}
    expected[names["linear.weight"]] = (
        model.linear.weight_quantizer(model.linear.weight).detach().clone()
    )
    reference = {name: torch.full_like(tensor, 3) for name, tensor in expected.items()}
    config = AutoConfig.for_model(
        "deepseek_v3" if v3 else "deepseek_v4",
        num_hidden_layers=1,
        num_nextn_predict_layers=0,
        architectures=["DeepseekV3ForCausalLM" if v3 else "DeepseekV4ForCausalLM"],
        dtype="bfloat16",
        expert_dtype="bf16",
    )
    if source_format == "mxfp4":
        config.quantization_config = {"quant_method": "fp8"}
        config.expert_dtype = "fp4"
        reference[names["linear.weight"]] = torch.zeros((2, 128), dtype=torch.uint8)
        reference["layers.0.ffn.experts.0.w2.scale"] = torch.ones((2, 8))
        reference[names["dense.weight"]] = torch.full((2, 256), 0.5, dtype=torch.float8_e4m3fn)
        reference["layers.0.attn.wq_a.scale"] = torch.ones((1, 2))
    elif v3:
        config.quantization_config = {"quant_method": "fp8"}
        for name in (names["linear.weight"], names["dense.weight"]):
            reference[name] = torch.full((2, 256), 0.5, dtype=torch.float8_e4m3fn)
            reference[name + "_scale_inv"] = torch.ones((1, 2))
    assert (
        export.validate_export_request(
            SimpleNamespace(
                ep_size=1,
                vllm_fakequant_export=True,
                local_checkpoint_path=None,
                export_unified_hf_path=None,
            ),
            config.to_dict(),
        )
        == {}
    )
    if not v3:
        reference["mtp.0.e_proj.weight"] = torch.ones((2, 256), dtype=torch.bfloat16)
    source_dir, output = tmp_path / "official-reference", tmp_path / "new-export"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(json.dumps(config.to_dict()))
    save_file(reference, source_dir / "model.safetensors")
    (source_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(reference, "model.safetensors")})
    )
    tokenizer = get_tiny_tokenizer()
    tokenizer.save_pretrained(source_dir)
    source_files = {p.name: p.read_bytes() for p in source_dir.iterdir()}
    auto = auto_bridge.AutoBridge.from_hf_pretrained(source_dir, local_files_only=True)
    hf_pretrained = auto.hf_pretrained
    source = hf_pretrained.state.source
    config = hf_pretrained.config
    original_config = config.to_dict()

    class TinyNativeDiscovery(
        deepseek_v3_bridge.DeepSeekV3Bridge if v3 else deepseek_v4_bridge.DeepSeekV4Bridge
    ):
        # Native GPU module discovery is the only conversion boundary replaced on CPU.
        def mapping_registry(self):
            return mapping_registry.MegatronMappingRegistry()

        def build_conversion_tasks(self, hf_pretrained, models, weight_dtype=None):
            self.hf_pretrained = hf_pretrained
            self.hf_config = hf_pretrained.config
            group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
            tasks = []
            for name, tensor in values.items():
                if omit_hc and name == "hc":
                    continue
                mapping = param_mapping.DirectMapping(name, names[name])
                mapping.set_process_groups_from_pg_collection(SimpleNamespace(pp=group))
                tasks.append(
                    conversion.WeightConversionTask(
                        param_name=name,
                        global_param_name=name,
                        mapping=mapping,
                        megatron_module=model,
                        param_weight=tensor,
                        weight_dtype=weight_dtype,
                    )
                )
            return tasks

    native_bridge = TinyNativeDiscovery()
    native_bridge._cached_param_objects_adapter = []
    monkeypatch.setattr(conversion, "unwrap_model", lambda models: models)
    monkeypatch.setattr(export, "unwrap_model", lambda chunk: chunk)
    utils = deepseek_v4_bridge.quantization_utils
    with (
        patch.object(
            auto_bridge.AutoBridge,
            "_model_bridge",
            new_callable=PropertyMock,
            return_value=native_bridge,
        ),
        patch.object(
            utils, "quantize_fp8_e4m3fn_like_scale", wraps=utils.quantize_fp8_e4m3fn_like_scale
        ) as fp8,
        patch.object(
            utils, "quantize_mxfp4_e2m1_like_scale", wraps=utils.quantize_mxfp4_e2m1_like_scale
        ) as fp4,
        patch.object(
            source,
            "load_tensors",
            wraps=source.load_tensors,
            side_effect=(
                AssertionError("Source payload must not be read") if preserves_dtype else None
            ),
        ),
    ):
        if omit_hc:
            with pytest.raises(
                RuntimeError, match="tensors from the original checkpoint were not written"
            ):
                export.export_vllm_fakequant(auto, [model], str(output))
        else:
            export.export_vllm_fakequant(auto, [model], str(output))
        fp8.assert_not_called()
        fp4.assert_not_called()
    assert auto.hf_pretrained is hf_pretrained
    assert auto.hf_pretrained.state.source is source
    assert config.to_dict() == original_config
    assert {path.name for path in tmp_path.iterdir()} == {source_dir.name, output.name}
    assert {p.name: p.read_bytes() for p in source_dir.iterdir()} == source_files
    if omit_hc:
        return
    actual_source = hf_state.SafeTensorsStateSource(output)
    actual = actual_source.load_tensors(actual_source.get_all_keys())
    assert set(actual) == set(expected)
    for name, tensor in expected.items():
        assert actual[name].dtype == tensor.dtype
        assert torch.equal(actual[name].view(torch.uint8), tensor.view(torch.uint8))
        assert (
            actual[name].dtype != reference[name].dtype
            or actual[name].shape != reference[name].shape
            or not torch.equal(actual[name].view(torch.uint8), reference[name].view(torch.uint8))
        )
    assert not model.linear.weight_quantizer.is_enabled
    assert not (output / "quantizer_state.pth").exists()
    assert not (output / "quant_recipe.yaml").exists()
    saved_config = json.loads((output / "config.json").read_text())
    assert "quantization_config" not in saved_config
    assert saved_config.get("expert_dtype", "bf16") == "bf16"
    assert saved_config["num_nextn_predict_layers"] == 0
    for field in ("layer_types", "compress_ratios"):
        if field in original_config:
            assert saved_config[field] == original_config[field]
    reloaded_config = AutoConfig.from_pretrained(output, local_files_only=True)
    reloaded_tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True)
    assert reloaded_config.num_nextn_predict_layers == 0
    assert reloaded_tokenizer.get_vocab() == tokenizer.get_vocab()
    assert reloaded_tokenizer.encode("hello world") == tokenizer.encode("hello world")
    unchanged = source.load_tensors(source.get_all_keys())
    assert all(
        torch.equal(unchanged[name].view(torch.uint8), tensor.view(torch.uint8))
        for name, tensor in reference.items()
    )
