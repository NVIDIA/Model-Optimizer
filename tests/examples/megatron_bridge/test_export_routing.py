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
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from _test_utils.examples.megatron_example_runner import _load_example_module
from _test_utils.torch.distributed.utils import spawn_multiprocess_job
from _test_utils.torch.transformers_models import create_tiny_qwen3_5_moe_vl_dir

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer


def _export_script():
    return _load_example_module("export_quantized_megatron_to_hf.py", "megatron_bridge")


def _args(**kwargs):
    defaults = {"modelopt_megatron_exporter": False, "export_extra_modules": False}
    return argparse.Namespace(**{**defaults, "tp_size": 1, "pp_size": 1, **kwargs})


class _Bridge:
    def save_hf_pretrained_modelopt(self, *args, **kwargs):
        raise AssertionError("not reached")


def _int8_w8a8_linear():
    linear = torch.nn.Linear(16, 16)
    mtq.quantize(linear, mtq.INT8_DEFAULT_CFG, lambda m: m(torch.randn(2, 16)))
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
    with (
        patch.object(export, "unexportable_weight", return_value=None),
        # The fallback exporter goes away in 0.51.0: users are told why it was picked.
        pytest.warns(FutureWarning, match=r"_PostProcessing.*removal in ModelOpt 0\.51\.0"),
    ):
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
