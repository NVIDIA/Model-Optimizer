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
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from _test_utils.examples.megatron_example_runner import _load_example_module
from _test_utils.torch.distributed.utils import spawn_multiprocess_job
from _test_utils.torch.transformers_models import create_tiny_qwen3_5_moe_vl_dir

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
            config=SimpleNamespace(architectures=["ToyForCausalLM"], num_nextn_predict_layers=3)
        )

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
    import megatron.bridge.models.conversion.modelopt_utils as modelopt_utils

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
    import megatron.bridge.models.conversion.modelopt_utils as modelopt_utils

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
    import megatron.bridge.models.conversion.modelopt_utils as modelopt_utils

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
    with patch.object(export, "unexportable_weight", return_value=None):
        assert not export.use_bridge_export(bridge, [torch.nn.Linear(4, 4)], _args())


def _hybrid_qwen3_5(source, export_dir, rank, size):
    # Imported in the worker, so the pytest process never loads Megatron-Core or Megatron-Bridge.
    import megatron.bridge.models.conversion.modelopt_utils as modelopt_utils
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
    forced = {"modelopt_megatron_exporter": True}
    for overrides, refusal in [
        (forced, "drop --modelopt_megatron_exporter"),
        ({**forced, "export_extra_modules": True}, r"Neither .*\(--export_extra_modules\)"),
    ]:
        # Raised before the --tp_size 1 error, which a rerun at TP=1 would only get past to this.
        # Megatron-Bridge's own preflight passes.
        with (
            patch.object(modelopt_utils, "check_exportable_quantizers"),
            pytest.raises(NotImplementedError, match=refusal),
        ):
            _export_script().use_bridge_export(bridge, [model], _args(tp_size=2, **overrides))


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
    # Imported here, so the pytest process loads Megatron-Bridge only for these tests.
    import modelopt.torch.utils.plugins.mbridge as mbridge

    root, latest, loaded, preloaded = "ckpt", iter(iterations), [], []

    def resolve(path, ckpt_step=None):
        return next(latest) if path == root else path

    def keys(path):
        return ["decoder.weight"] if path in language_model_only else ["language_model.weight"]

    bridge = _Bridge()
    bridge.load_hf_weights = lambda model, hf_path: preloaded.append(hf_path)
    args = _args(
        megatron_path=root, local_checkpoint_path="hf", vllm_fakequant_export=False, **arg_overrides
    )
    with (
        patch.object(mbridge, "_get_modelopt_checkpoint_path", resolve),
        patch.object(mbridge, "_checkpoint_keys", keys),
        # The real load resolves the path it gets, as here.
        patch.object(
            export, "load_modelopt_megatron_checkpoint", lambda m, p: loaded.append(resolve(p))
        ),
    ):
        export.load_quantized_checkpoint(bridge, [_Vlm()], args)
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
        export.load_quantized_checkpoint(_Bridge(), model, args)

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
            "export_capabilities": {"supported_weight_formats": ("iq2_xxs",)},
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
    "override", ["num_layers_in_first_pipeline_stage", "num_layers_in_last_pipeline_stage"]
)
def test_preflight_rejects_pipeline_layer_placement_disagreement(tmp_path, override):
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
        setattr(args, override, 2)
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


@pytest.mark.parametrize("invalid", ["activation", "format", "module"])
def test_weight_only_fake_export_validates_before_folding(tmp_path, invalid):
    export = _export_script()
    model, linear, _ = _iq2_routed_model()
    args = _export_args(tmp_path)
    if invalid == "activation":
        linear.input_quantizer.enable()
    elif invalid == "format":
        args.export_capabilities["supported_weight_formats"] = ("nvfp4",)
    else:
        args.export_capabilities["quantized_module_patterns"] = ("other_projection",)
    with (
        patch.object(export.mtq, "fold_weight") as fold,
        patch.object(export, "export_unified_hf") as write,
        pytest.raises(ValueError),
    ):
        export.export_weight_only_fakequant([model], args, False)
    fold.assert_not_called()
    write.assert_not_called()


@pytest.mark.parametrize("case", ["weight-only", "native-main-only", "bridge", "bridge-main-only"])
def test_main_routes_fake_export_by_writer_option(tmp_path, case):
    export = _export_script()
    linear = _int8_weight_only_linear()
    model = torch.nn.Sequential(linear)
    args = _export_args(
        tmp_path,
        source_config={"architectures": ["ToyForCausalLM"], "num_experts": 8},
        vllm_fakequant_export=True,
        exclude_mtp=case.endswith("main-only"),
        modelopt_megatron_exporter=case == "weight-only",
    )
    architecture = "ToyForCausalLM"
    bridge_route = case.startswith("bridge")
    capabilities = {"preserve_parameter_dtype": not bridge_route, "weight_only": not bridge_route}
    if case == "native-main-only":
        capabilities["main_model_only"] = True
    if bridge_route:
        linear.input_quantizer.enable()
    model.register_parameter("retained", torch.nn.Parameter(torch.tensor([0.125])))
    retained = model.retained.detach().clone()
    expected = linear.weight_quantizer(linear.weight).detach().clone()

    def write(exported_model, source, **options):
        assert exported_model is model
        assert source == args.local_checkpoint_path
        assert options.get("export_mtp", True) == (not args.exclude_mtp)
        torch.testing.assert_close(linear.weight, expected, rtol=0, atol=0)
        torch.testing.assert_close(model.retained, retained, rtol=0, atol=0)
        assert model.retained.dtype == torch.float32
        assert not linear.weight_quantizer.is_enabled

    bridge = _Bridge()
    with (
        patch.dict(
            export.all_mcore_hf_export_mapping,
            {architecture: capabilities},
        ),
        patch.object(
            export, "ensure_local_checkpoint", return_value=(None, args.local_checkpoint_path)
        ),
        patch.object(export, "is_safe_repo", return_value=False),
        patch.object(export, "is_vlm_config", return_value=False),
        patch.object(export, "use_moe_grouped_gemm", return_value=False),
        patch.object(
            export,
            "load_mbridge_model_from_hf",
            return_value=(bridge, None, [model], model, None),
        ) as build,
        patch.object(export, "unwrap_model", side_effect=lambda model: model),
        patch.object(export, "load_quantized_checkpoint"),
        patch.object(export, "export_vllm_fakequant") as bridge_export,
        patch.object(export, "export_mcore_gpt_to_hf", side_effect=write) as mcore_export,
    ):
        export.main(args)
    assert build.call_args.kwargs["provider_overrides"].get("mtp_num_layers") == (
        0 if args.exclude_mtp else None
    )
    assert bridge.hf_pretrained.config.num_nextn_predict_layers == (0 if args.exclude_mtp else 3)
    if bridge_route:
        bridge_export.assert_called_once_with(bridge, [model], args.export_unified_hf_path)
        mcore_export.assert_not_called()
        assert linear.weight_quantizer.is_enabled and linear.input_quantizer.is_enabled
    else:
        bridge_export.assert_not_called()
        mcore_export.assert_called_once()
        assert mcore_export.call_args.args[0] is model
    assert args.modelopt_megatron_exporter == (case == "weight-only")
    assert args.checkpoint_exported


@pytest.mark.parametrize("route", ["bridge", "native-fallback", "invalid-native-fallback"])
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
        no_moe_grouped_gemm=not bridge_route,
    )
    bridge = _Bridge()
    bridge.hf_pretrained.config = SimpleNamespace(**source_config)
    model = torch.nn.Sequential(_int8_weight_only_linear())
    model.config = SimpleNamespace(num_layers=86)

    def packed_save(chunks, destination, *, source_path):
        assert chunks == [model]
        assert destination == args.export_unified_hf_path
        assert source_path == args.local_checkpoint_path
        assert bridge.hf_pretrained.config.num_nextn_predict_layers == 0
        assert bridge.hf_pretrained.config.num_hidden_layers == 43

    with (
        patch.object(
            export, "ensure_local_checkpoint", return_value=(None, args.local_checkpoint_path)
        ),
        patch.object(export, "is_safe_repo", return_value=False),
        patch.object(export, "is_vlm_config", return_value=False),
        patch.object(export, "use_moe_grouped_gemm", return_value=False),
        patch.object(
            export,
            "load_mbridge_model_from_hf",
            return_value=(bridge, None, [model], model, None),
        ) as build,
        patch.object(export, "unwrap_model", side_effect=lambda chunk: chunk),
        patch.object(export, "load_quantized_checkpoint"),
        patch.object(export, "use_bridge_export", return_value=bridge_route),
        patch.object(bridge, "save_hf_pretrained_modelopt", side_effect=packed_save) as packed,
        patch.object(export, "export_unified_hf") as native,
        patch.object(export, "copy_non_model_files"),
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

    def write(exported_model, args, trust_remote_code):
        assert exported_model is model
        torch.testing.assert_close(linear.weight, expected, rtol=0, atol=0)
        assert not linear.weight_quantizer.is_enabled

    with (
        patch.object(export, "export_unified_hf", side_effect=write) as mcore_export,
        patch.object(
            export.mtq, "initialize_qdq_weights", side_effect=AssertionError("QAD reinitialized")
        ),
    ):
        export.export_weight_only_fakequant([model], _export_args(tmp_path), False)
    mcore_export.assert_called_once()
