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

"""Tests for the export converter of a custom quantization backend."""

import faulthandler
import json
from functools import partial
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn as nn
from _test_utils.torch.distributed.utils import bounded_collectives
from _test_utils.torch.transformers_models import get_tiny_llama
from safetensors.torch import load_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from transformers import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint
from modelopt.torch.export.layerwise_export import assert_layerwise_export_supported
from modelopt.torch.export.unified_export_hf import (
    _agree_on_fused_expert_quantization,
    _convert_custom_backends,
    _export_transformers_checkpoint,
)
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import (
    TensorQuantizer,
    register_quant_backend,
    unregister_quant_backend,
)
from modelopt.torch.quantization.nn.modules.tensor_quantizer import _QUANT_BACKEND_EXPORT_CONVERTERS
from modelopt.torch.utils.distributed import DistributionPlan, set_distribution_plan

# Converters run in the order of their backend names: BACKEND's first.
BACKEND = "toy_backend"
OTHER_BACKEND = "toy_backend_2"
TOY_CFG = {"num_bits": 8, "axis": None, "backend": BACKEND}
FP8_CFG = next(
    entry["cfg"]
    for entry in mtq.FP8_DEFAULT_CFG["quant_cfg"]
    if entry["quantizer_name"] == "*weight_quantizer"
)


def _toy_fake_quant(inputs: torch.Tensor, quantizer) -> torch.Tensor:
    """The toy backends' fake quantization: round to a multiple of 1/64."""
    return torch.round(inputs * 64) / 64


def _quantize(model, cfg=TOY_CFG, algorithm=None):
    """Quantize the MLP weights of ``model`` with the quantizer attributes ``cfg``."""
    quant_cfg = [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*mlp*weight_quantizer", "cfg": cfg},
    ]

    def forward_loop(model):
        model(torch.randint(model.config.vocab_size, (2, 8)))

    return mtq.quantize(
        model, {"quant_cfg": quant_cfg, "algorithm": algorithm}, forward_loop if algorithm else None
    )


def _convert_to_fp8(model, backends=(BACKEND,)):
    """Replace each weight quantizer of ``backends`` with a built-in per-tensor FP8 one."""
    for module in model.modules():
        quantizer = getattr(module, "weight_quantizer", None)
        if isinstance(quantizer, TensorQuantizer) and quantizer.backend in backends:
            fp8 = TensorQuantizer(QuantizerAttributeConfig(**FP8_CFG))
            fp8.amax = module.weight.detach().abs().amax().float()
            module.weight_quantizer = fp8


@pytest.fixture
def converter():
    """Register the toy backends, the first with a converter to FP8; unregister them after."""
    converter = mock.Mock(side_effect=_convert_to_fp8)
    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=converter)
    register_quant_backend(OTHER_BACKEND, _toy_fake_quant)
    yield converter
    unregister_quant_backend(BACKEND)
    unregister_quant_backend(OTHER_BACKEND)


def test_the_export_writes_the_quantizers_that_the_converter_makes(converter):
    model = _quantize(get_tiny_llama())
    # The same model, converted by hand: a model with built-in FP8 weight quantizers.
    by_hand = _quantize(get_tiny_llama())
    _convert_to_fp8(by_hand)

    state_dict, quant_config = _export_transformers_checkpoint(model)
    expected_state_dict, expected_quant_config = _export_transformers_checkpoint(by_hand)

    converter.assert_called_once_with(model)
    assert quant_config == expected_quant_config
    assert quant_config["quantization"]["quant_algo"] == "FP8"
    assert state_dict.keys() == expected_state_dict.keys()
    for key, tensor in expected_state_dict.items():
        assert torch.equal(state_dict[key], tensor), key


def test_export_hf_checkpoint_converts_the_quantizers(converter, tmp_path):
    model = _quantize(get_tiny_llama())

    export_hf_checkpoint(model, export_dir=tmp_path)

    converter.assert_called_once_with(model)
    config = json.loads((tmp_path / "config.json").read_text())["quantization_config"]
    assert config["quant_algo"] == "FP8"


def test_no_converter_runs_for_a_model_whose_quantizers_do_not_use_its_backend(converter):
    other = mock.Mock()
    register_quant_backend(OTHER_BACKEND, _toy_fake_quant, export_converter=other)
    model = _quantize(get_tiny_llama(), FP8_CFG, algorithm="max")
    # A disabled quantizer of the backend does not count.
    disabled = model.model.layers[0].mlp.up_proj.weight_quantizer
    disabled.backend = BACKEND
    disabled.disable()

    _export_transformers_checkpoint(model)

    converter.assert_not_called()
    other.assert_not_called()


@torch.no_grad()
def _round_and_convert_to_fp8(module):
    """Round each weight of the toy backend in place, as its fake quantization does, and replace its
    quantizer with a built-in FP8 one of scale 1/64, which holds the rounded weight exactly."""
    for submodule in module.modules():
        quantizer = getattr(submodule, "weight_quantizer", None)
        if isinstance(quantizer, TensorQuantizer) and quantizer.backend == BACKEND:
            submodule.weight.copy_(_toy_fake_quant(submodule.weight, quantizer))
            fp8 = TensorQuantizer(QuantizerAttributeConfig(**FP8_CFG))
            fp8.amax = torch.tensor(448.0 / 64)
            submodule.weight_quantizer = fp8


def _convert_an_fsdp2_model_on_two_ranks(rank, size, export_dir):
    # A rank left waiting in a collective exits with its stack instead of hanging the run. The
    # workers are reused, so the timer and the backend are undone in ``finally``.
    faulthandler.dump_traceback_later(45, exit=True)
    seen = []  # per call of the converter: the module, and its weight's type and shape

    def convert(module):
        weight = getattr(module, "weight", None)
        seen.append((module, type(weight), None if weight is None else tuple(weight.shape)))
        _round_and_convert_to_fp8(module)

    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=convert)
    try:
        # A single process's export of the same model, on every rank.
        expected, _ = _export_transformers_checkpoint(
            _quantize(get_tiny_llama(dtype=torch.float32))
        )
        seen.clear()
        model = get_tiny_llama(dtype=torch.float32)
        mesh = init_device_mesh("cpu", (size,))
        for layer in model.model.layers:
            fully_shard(layer, mesh=mesh, reshard_after_forward=False)
        fully_shard(model, mesh=mesh)
        model = _quantize(model)
        set_distribution_plan(model, DistributionPlan(size, dense="fsdp"))
        with torch.no_grad():  # as a calibration does, which leaves every unit unsharded here
            model(torch.randint(model.config.vocab_size, (2, 8)))

        with bounded_collectives():
            export_hf_checkpoint(model, export_dir=export_dir)

        # Called with each quantized linear, its weight gathered whole, and not with the model.
        assert seen == [
            (linear, nn.Parameter, (linear.out_features, linear.in_features))
            for layer in model.model.layers
            for linear in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
        ], seen
    finally:
        unregister_quant_backend(BACKEND)
        faulthandler.cancel_dump_traceback_later()
    if rank != 0:
        return
    # The rounding each converter made in its window reached the shards, which the export writes.
    exported = {
        key: tensor
        for path in sorted(Path(export_dir).glob("*.safetensors"))
        for key, tensor in load_file(path).items()
    }
    assert exported.keys() == expected.keys()
    for key, tensor in expected.items():
        assert torch.equal(exported[key], tensor), key
    config = json.loads((Path(export_dir) / "hf_quant_config.json").read_text())
    assert config["quantization"]["quant_algo"] == "FP8"


def test_each_fsdp2_rank_converts_the_weights_gathered_whole_and_writes_back_the_shards(
    tmp_path, cpu_dist_workers
):
    """Under FSDP2, every rank calls the converter with each module whose weight FSDP2 shards, in
    the window that gathers it, and the weight it rounds in place is written back to the shards,
    though a forward left the units unsharded: the export is the single process's."""
    cpu_dist_workers.run(_convert_an_fsdp2_model_on_two_ranks, export_dir=str(tmp_path))


def _export_a_model_without_a_plan_on_two_ranks(rank, size):
    faulthandler.dump_traceback_later(45, exit=True)
    converter = mock.Mock(side_effect=_convert_to_fp8)
    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=converter)
    try:
        model = _quantize(get_tiny_llama(dtype=torch.float32), cfg=FP8_CFG, algorithm="max")
        with bounded_collectives():
            _, quant_config = _export_transformers_checkpoint(model)
        converter.assert_not_called()
        assert quant_config["quantization"]["quant_algo"] == "FP8"
    finally:
        unregister_quant_backend(BACKEND)
        faulthandler.cancel_dump_traceback_later()


def test_a_registered_converter_does_not_need_a_plan_for_a_model_that_does_not_use_it(
    cpu_dist_workers,
):
    """A run of two ranks that records no distribution plan still exports a model none of whose
    quantizers uses a backend with a converter, though such a backend is registered."""
    cpu_dist_workers.run(_export_a_model_without_a_plan_on_two_ranks)


def _one_fsdp2_rank_fails_to_convert_the_attention_job(rank, size, recorded_plan):
    faulthandler.dump_traceback_later(45, exit=True)
    failure = ValueError("this attention cannot be converted")
    calls = []

    def convert(module):
        calls.append(module)
        if rank == 1:
            raise failure
        for quantizer in module.modules():
            if isinstance(quantizer, TensorQuantizer) and quantizer.backend == BACKEND:
                quantizer.disable()

    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=convert)
    try:
        model = get_tiny_llama(dtype=torch.float32)
        mesh = init_device_mesh("cpu", (size,))
        for layer in model.model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        quant_cfg = [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*[kv]_bmm_quantizer", "cfg": TOY_CFG},
        ]
        model = mtq.quantize(model, {"quant_cfg": quant_cfg, "algorithm": None})
        if recorded_plan:  # as hf_ptq --use_fsdp2 records it; a direct caller's model has none
            set_distribution_plan(model, DistributionPlan(size, dense="fsdp"))

        raised = None
        with bounded_collectives():
            # Not pytest.raises, as in the expert-parallel case below.
            try:
                _convert_custom_backends(model)
            except (ValueError, RuntimeError) as e:
                raised = e

        # The attention owns no sharded weight, so no window converts its quantizers: the
        # converter gets the model, outside any window, on each rank alone.
        assert calls == [model], calls
        if rank == 1:
            assert raised is failure, raised
        else:
            assert isinstance(raised, RuntimeError), raised
            assert "rank 1 failed" in str(raised) and str(failure) in str(raised), raised
    finally:
        unregister_quant_backend(BACKEND)
        faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("recorded_plan", [False, True], ids=["no-plan", "fsdp-plan"])
def test_a_converter_failing_on_one_fsdp2_rank_outside_the_windows_fails_every_rank(
    cpu_dist_workers, recorded_plan
):
    """Under FSDP2, a converter that fails on one rank outside the windows, where it converts the
    quantizers of a module that owns no sharded weight, fails every rank before any of them goes
    on to the export's next collective, whether or not the model records its plan."""
    cpu_dist_workers.run(
        _one_fsdp2_rank_fails_to_convert_the_attention_job, recorded_plan=recorded_plan
    )


def _one_fsdp2_rank_fails_in_a_window_job(rank, size, exits):
    faulthandler.dump_traceback_later(45, exit=True)
    failure = SystemExit(3) if exits else ValueError("this projection cannot be converted")
    calls = []

    def convert(module):
        calls.append(module)
        if rank == 1:
            raise failure
        _round_and_convert_to_fp8(module)

    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=convert)
    try:
        model = get_tiny_llama(dtype=torch.float32)
        mesh = init_device_mesh("cpu", (size,))
        for layer in model.model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        model = _quantize(model)

        raised = None
        with bounded_collectives():
            # Not pytest.raises, as in the expert-parallel case below.
            try:
                _convert_custom_backends(model)
            except (ValueError, RuntimeError, SystemExit) as e:
                raised = e

        # The first window, that of the first quantized projection, is the last.
        assert calls == [model.model.layers[0].mlp.gate_proj], calls
        if rank == 1:
            assert raised is failure, raised
        elif exits:
            assert isinstance(raised, SystemExit) and raised.code == 3, raised
        else:
            assert isinstance(raised, RuntimeError), raised
            assert "rank 1 failed" in str(raised) and str(failure) in str(raised), raised
            assert "model.layers.0.mlp.gate_proj" in str(raised), raised
    finally:
        unregister_quant_backend(BACKEND)
        faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("exits", [False, True], ids=["error", "exit"])
def test_a_converter_failing_on_one_fsdp2_rank_in_a_window_fails_every_rank(
    cpu_dist_workers, exits
):
    """Under FSDP2, a converter that fails on one rank in a window, where it converts a module that
    owns a sharded weight, fails every rank: the others raise an error that names that rank, the
    module and the error, or all exit if the converter exited."""
    cpu_dist_workers.run(_one_fsdp2_rank_fails_in_a_window_job, exits=exits)


def _weight_to_buffer(module):
    """Replace ``module``'s weight with a buffer of the same name, which the window's restored
    weight would hide."""
    weight = module.weight * 2
    del module.weight
    module.register_buffer("weight", weight)


# How a converter can rebind a square weight its window gathered, or change its layout: the
# transposes and the views keep the weight's storage, and so its data pointer. "second-name"
# rebinds it under the name a submodule shares it by, which named_parameters() leaves out.
_REBINDINGS = {
    "new-tensor": lambda module: setattr(module, "weight", nn.Parameter(module.weight * 2)),
    "transpose": lambda module: setattr(module, "weight", nn.Parameter(module.weight.T)),
    "transpose-data": lambda module: setattr(module.weight, "data", module.weight.T),
    "reshape-data": lambda module: setattr(module.weight, "data", module.weight.view(-1)),
    "dtype-data": lambda module: setattr(module.weight, "data", module.weight.view(torch.int32)),
    "buffer": _weight_to_buffer,
    "second-name": lambda module: setattr(
        module.alias, "weight", nn.Parameter(module.alias.weight * 2)
    ),
}


def _rebinding_converter_job(rank, size, rebinding):
    faulthandler.dump_traceback_later(45, exit=True)
    calls = []

    @torch.no_grad()
    def convert(module):
        calls.append(module)
        _round_and_convert_to_fp8(module)
        _REBINDINGS[rebinding](module)

    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=convert)
    try:
        # No weight requires a gradient, so that one's data can be set to an int32 view.
        model = get_tiny_llama(dtype=torch.float32).requires_grad_(False)
        name = "weight"
        if rebinding == "second-name":
            # A submodule shares the weight, which FSDP2 and the window then hold under both names.
            gate_proj = model.model.layers[0].mlp.gate_proj
            gate_proj.alias = nn.Module()
            gate_proj.alias.weight = gate_proj.weight
            name = "alias.weight"
        mesh = init_device_mesh("cpu", (size,))
        for layer in model.model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        model = _quantize(model)
        gate_proj = model.model.layers[0].mlp.gate_proj
        weight, shard = gate_proj.weight, gate_proj.weight.to_local().clone()
        if rebinding == "second-name":
            assert gate_proj.alias.weight is weight

        raised = None
        with bounded_collectives():
            # Not pytest.raises, as in the expert-parallel case below.
            try:
                _convert_custom_backends(model)
            except RuntimeError as e:
                raised = e

        # Every rank refuses in the first window, whose rollback leaves the shards as they were.
        assert calls == [gate_proj], calls
        assert f"rebound ['{name}'] of model.layers.0.mlp.gate_proj" in str(raised), raised
        assert gate_proj.weight is weight
        if rebinding == "second-name":
            assert gate_proj.alias.weight is weight
        assert torch.equal(weight.to_local(), shard)
    finally:
        unregister_quant_backend(BACKEND)
        faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("rebinding", list(_REBINDINGS))
def test_a_converter_that_rebinds_a_gathered_weight_or_changes_its_layout_is_refused(
    cpu_dist_workers, rebinding
):
    """Under FSDP2, the window writes back the weights it gathered: a converter that rebinds one,
    even to a view of the same storage, changes its view through ``.data``, or replaces it with a
    buffer, would lose its change, so every rank refuses it instead."""
    cpu_dist_workers.run(_rebinding_converter_job, rebinding=rebinding)


def _quantized_with_learned_scales():
    """A tiny llama whose MLP weight quantizers each hold a learned scale, as for QAT."""
    model = _quantize(get_tiny_llama(dtype=torch.float32))
    for module in model.modules():
        quantizer = getattr(module, "weight_quantizer", None)
        if isinstance(quantizer, TensorQuantizer) and quantizer.is_enabled:
            scale = nn.Parameter(torch.ones(module.out_features))
            quantizer.register_parameter("learned_scale", scale)
    return model


def _replace_quantizers_with_sharded_scales_job(rank, size, export_dir):
    faulthandler.dump_traceback_later(45, exit=True)
    calls = []

    def convert(module):
        calls.append(module)
        _round_and_convert_to_fp8(module)

    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=convert)
    try:
        # A single process's export of the same model, on every rank: the converter replaces each
        # quantizer, and its learned scale goes with it.
        expected, _ = _export_transformers_checkpoint(_quantized_with_learned_scales())
        calls.clear()
        # Quantized before fully_shard, so FSDP2 shards each learned scale with its weight.
        model = _quantized_with_learned_scales()
        mesh = init_device_mesh("cpu", (size,))
        for layer in model.model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        set_distribution_plan(model, DistributionPlan(size, dense="fsdp"))
        linears = [
            linear
            for layer in model.model.layers
            for linear in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
        ]
        scales = [
            (linear.weight_quantizer, linear.weight_quantizer.learned_scale) for linear in linears
        ]
        assert all(isinstance(scale, DTensor) for _, scale in scales)

        # No forward first: FSDP2 then sets itself up in the export's own forward, after the
        # windows, from the parameters of the modules it tracks.
        with bounded_collectives():
            export_hf_checkpoint(model, export_dir=export_dir)

        # Each window gathered the scale with the weight and gave it back to the quantizer that
        # held it, which FSDP2 tracks, not to the converter's replacement.
        assert calls == linears, calls
        for linear, (quantizer, scale) in zip(linears, scales):
            assert quantizer._parameters["learned_scale"] is scale
            assert "learned_scale" not in linear.weight_quantizer._parameters
    finally:
        unregister_quant_backend(BACKEND)
        faulthandler.cancel_dump_traceback_later()
    if rank != 0:
        return
    exported = {
        key: tensor
        for path in sorted(Path(export_dir).glob("*.safetensors"))
        for key, tensor in load_file(path).items()
    }
    assert exported.keys() == expected.keys()
    for key, tensor in expected.items():
        assert torch.equal(exported[key], tensor), key


def test_a_converter_may_replace_a_quantizer_whose_learned_scale_fsdp2_shards(
    tmp_path, cpu_dist_workers
):
    """Under FSDP2, a quantizer that holds a learned scale before ``fully_shard`` has it gathered
    in the window with the weight. A converter may replace the quantizer: the window gives the scale
    back to the replaced one, which FSDP2 tracks, and the export is the single process's."""
    cpu_dist_workers.run(_replace_quantizers_with_sharded_scales_job, export_dir=str(tmp_path))


# Fused experts, sharded over the ranks by expert parallelism.
_EXPERTS, _HIDDEN = 4, 8
_PROJECTIONS = ("gate_up_proj", "down_proj")


def _ep_model(size, fsdp2_dense=False):
    """A model whose fused experts are sharded over the ranks, and the same experts whole.

    The experts are sharded as transformers' expert parallelism shards them (``MoEParamShard``): a
    DTensor ``Shard(0)`` over the experts, ``num_experts`` set to the local count. With
    ``fsdp2_dense``, they sit in a layer with a dense ``nn.Linear`` that FSDP2 shards, the experts
    left out (``ignored_params``), as a dense-sharded expert-parallel load places them.
    """
    config = Qwen3MoeConfig(
        hidden_size=_HIDDEN,
        moe_intermediate_size=2 * _HIDDEN,
        intermediate_size=4 * _HIDDEN,
        num_experts=_EXPERTS,
        num_experts_per_tok=2,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
    )
    whole = Qwen3MoeExperts(config)
    torch.manual_seed(0)  # the same experts on every rank
    with torch.no_grad():
        for name in _PROJECTIONS:
            getattr(whole, name).normal_()
    experts = Qwen3MoeExperts(config)
    experts.num_experts = _EXPERTS // size
    ep_mesh = init_device_mesh("cpu", (size,), mesh_dim_names=("ep",))
    for name in _PROJECTIONS:
        full = getattr(whole, name).detach().clone()
        experts._parameters[name] = nn.Parameter(distribute_tensor(full, ep_mesh, [Shard(0)]))
    layer = nn.Module()
    layer.experts = experts
    if fsdp2_dense:
        layer.dense = nn.Linear(_HIDDEN, _HIDDEN)
        dp_mesh = init_device_mesh("cpu", (size,), mesh_dim_names=("dp",))
        fully_shard(layer, mesh=dp_mesh, ignored_params=set(experts.parameters()))
    model = nn.Module()
    model.layer = layer
    return model, whole


def _quantize_ep_model(model, quantizer_name, plan):
    """Quantize the weights ``quantizer_name`` matches by the toy backend; record ``plan``."""
    quant_cfg = [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": quantizer_name, "cfg": TOY_CFG},
    ]
    mtq.quantize(model, {"quant_cfg": quant_cfg, "algorithm": None})
    set_distribution_plan(model, plan)


def _local_experts_converter(seen):
    """A converter that disables the toy backend's weight quantizers, recording in ``seen`` the
    weight each quantizes: a fused expert's by projection and local index, a linear's as
    ``"dense"``. It doubles the linear's weight in place."""

    @torch.no_grad()
    def convert(model):
        for module in model.modules():
            quantizer = getattr(module, "weight_quantizer", None)
            if (
                isinstance(quantizer, TensorQuantizer)
                and quantizer.is_enabled
                and quantizer.backend == BACKEND
            ):
                seen["dense"] = module.weight.detach().clone()
                module.weight.mul_(2)
                quantizer.disable()
            for name in _PROJECTIONS:
                for i, quantizer in enumerate(getattr(module, f"{name}_weight_quantizers", ())):
                    if quantizer.is_enabled and quantizer.backend == BACKEND:
                        seen[name, i] = module.get_expert_weight(name, i)
                        quantizer.disable()

    return mock.Mock(side_effect=convert)


def _convert_local_experts_on_two_ranks(rank, size, fsdp2_dense):
    faulthandler.dump_traceback_later(45, exit=True)
    seen = {}
    converter = _local_experts_converter(seen)
    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=converter)
    try:
        model, whole = _ep_model(size, fsdp2_dense)
        dense = "fsdp" if fsdp2_dense else "replicate"
        plan = DistributionPlan(size, ep_size=size, dense=dense)
        # With the dense part FSDP2-sharded, its weight through the backend too.
        quantizer_name = "*weight_quantizer" if fsdp2_dense else "*experts*weight_quantizer"
        _quantize_ep_model(model, quantizer_name, plan)
        if fsdp2_dense:
            dense_weight = model.layer.dense.weight.full_tensor()

        with bounded_collectives():
            _convert_custom_backends(model)
            if fsdp2_dense:
                doubled = model.layer.dense.weight.full_tensor()

        n_local = _EXPERTS // size
        experts = {(name, i) for name in _PROJECTIONS for i in range(n_local)}
        if fsdp2_dense:
            # First in the window of the weight FSDP2 shards, which it got whole and doubled there,
            # on every rank; then with the model, for the rank's experts.
            assert converter.call_args_list == [mock.call(model.layer.dense), mock.call(model)]
            assert set(seen) == {*experts, "dense"}, seen
            torch.testing.assert_close(seen.pop("dense").cpu(), dense_weight, atol=0, rtol=0)
            torch.testing.assert_close(doubled, 2 * dense_weight, atol=0, rtol=0)
        else:
            converter.assert_called_once_with(model)
        assert set(seen) == experts, seen
        for (name, i), weight in seen.items():
            assert not isinstance(weight, DTensor), (name, i)
            expected = getattr(whole, name)[rank * n_local + i].detach()
            torch.testing.assert_close(weight, expected, atol=0, rtol=0, msg=f"{name}[{i}]")
    finally:
        unregister_quant_backend(BACKEND)
        faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("fsdp2_dense", [False, True], ids=["ep", "ep-fsdp2-dense"])
def test_each_expert_parallel_rank_converts_its_own_experts(cpu_dist_workers, fsdp2_dense):
    """Every rank runs the converter, whose fused experts hold the rank's own experts, indexed by
    local expert. With the dense part FSDP2-sharded around them, the converter gets a dense weight
    whole first, in its window, and what it writes in place there reaches the shards."""
    cpu_dist_workers.run(_convert_local_experts_on_two_ranks, fsdp2_dense=fsdp2_dense)


def _one_rank_fails_to_convert_job(rank, size):
    faulthandler.dump_traceback_later(45, exit=True)
    failure = ValueError("these experts cannot be converted")
    converter = _local_experts_converter({})
    if rank == 1:
        converter.side_effect = failure
    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=converter)
    try:
        model, _ = _ep_model(size)
        plan = DistributionPlan(size, ep_size=size)
        _quantize_ep_model(model, "*experts*weight_quantizer", plan)

        raised = None
        with bounded_collectives():
            # Not pytest.raises: when nothing is raised it fails with a BaseException, which would
            # take the shared worker down instead of failing this test alone.
            try:
                _convert_custom_backends(model)
            except (ValueError, RuntimeError) as e:
                raised = e

        converter.assert_called_once_with(model)
        # Rank 1 raises its own error, and rank 0 one that names rank 1.
        if rank == 1:
            assert raised is failure, raised
        else:
            assert isinstance(raised, RuntimeError), raised
            assert "rank 1 failed" in str(raised) and str(failure) in str(raised), raised
    finally:
        unregister_quant_backend(BACKEND)
        faulthandler.cancel_dump_traceback_later()


def test_a_converter_failing_on_one_expert_parallel_rank_fails_every_rank(cpu_dist_workers):
    """The ranks hold different experts, so a converter can fail on one rank alone; the others
    must not go on to the export's next collective without it."""
    cpu_dist_workers.run(_one_rank_fails_to_convert_job)


def _disagree_after_converting_job(change, rank, size):
    faulthandler.dump_traceback_later(45, exit=True)

    def convert(model):
        # Each quantizer of the backend becomes a built-in INT8 one, but rank 1 disables its first
        # expert's gate_up_proj quantizer instead, or makes its down_proj ones FP8.
        for module in model.modules():
            for name in _PROJECTIONS:
                for i, quantizer in enumerate(getattr(module, f"{name}_weight_quantizers", ())):
                    if quantizer.is_enabled and quantizer.backend == BACKEND:
                        if rank == 1 and change == "disable" and name == "gate_up_proj" and i == 0:
                            quantizer.disable()
                        else:
                            quantizer.backend = None
                            if rank == 1 and change == "fp8" and name == "down_proj":
                                quantizer.num_bits = (4, 3)

    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=convert)
    try:
        model, _ = _ep_model(size)
        plan = DistributionPlan(size, ep_size=size)
        _quantize_ep_model(model, "*experts*weight_quantizer", plan)

        raised = None
        with bounded_collectives():
            # Not pytest.raises, as above.
            try:
                _convert_custom_backends(model)
            except (NotImplementedError, RuntimeError) as e:
                raised = e

        assert isinstance(raised, NotImplementedError), raised
        if change == "disable":
            assert "gate_up_proj (rank 0: quantized as int8" in str(raised), raised
            assert "rank 1: mixed)" in str(raised), raised
            # The disabled quantizer keeps its backend; down_proj is INT8 on both ranks.
            assert "down_proj" not in str(raised), raised
        else:
            assert "down_proj (rank 0: quantized as int8" in str(raised), raised
            assert "rank 1: quantized as fp8" in str(raised), raised
    finally:
        unregister_quant_backend(BACKEND)
        faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("change", ["disable", "fp8"])
def test_experts_a_converter_leaves_mixed_on_one_rank_are_refused_on_every_rank(
    cpu_dist_workers, change
):
    """A converter may disable or change quantizers, and does so on its own rank: if it leaves a
    fused-experts projection quantized for some experts and not others, or in another format than
    on other ranks, every rank refuses the export, which writes the projection as one tensor and
    describes it with one format."""
    cpu_dist_workers.run(partial(_disagree_after_converting_job, change))


def _converted_on_one_rank_only_job(rank, size):
    faulthandler.dump_traceback_later(45, exit=True)

    def convert(model):
        # Each quantizer of the backend becomes a built-in INT8 one.
        for quantizer in model.modules():
            if isinstance(quantizer, TensorQuantizer) and quantizer.backend == BACKEND:
                quantizer.backend = None

    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=convert)
    try:
        model, _ = _ep_model(size)
        _quantize_ep_model(model, "*experts*weight_quantizer", DistributionPlan(size, ep_size=size))
        if rank == 1:
            convert(model)
        with bounded_collectives():
            # As export_hf_checkpoint does: the ranks agree before converting, then after.
            _agree_on_fused_expert_quantization(model)
            _convert_custom_backends(model)
    finally:
        unregister_quant_backend(BACKEND)
        faulthandler.cancel_dump_traceback_later()


def test_experts_still_to_convert_agree_with_ones_already_in_that_format(cpu_dist_workers):
    """Before the converters run, experts a converter will make INT8 on one rank agree with experts
    already INT8 on another; the ranks compare formats once converted."""
    cpu_dist_workers.run(_converted_on_one_rank_only_job)


def test_an_offloaded_model_is_refused_before_any_converter_runs(converter, monkeypatch, tmp_path):
    # A model with offload hooks; export_hf_checkpoint takes the offloaded export for it.
    monkeypatch.setattr(
        "modelopt.torch.export.unified_export_hf.has_accelerate_offload",
        lambda model, **kwargs: True,
    )
    model = _quantize(get_tiny_llama())
    quantizers = {
        name: owner for name, owner in model.named_modules() if isinstance(owner, TensorQuantizer)
    }

    with pytest.raises(NotImplementedError, match="offloaded"):
        _export_transformers_checkpoint(model)
    with (
        pytest.warns(UserWarning, match="Cannot export model"),
        pytest.raises(NotImplementedError, match="offloaded"),
    ):
        export_hf_checkpoint(model, export_dir=tmp_path)

    assert all(model.get_submodule(name) is owner for name, owner in quantizers.items())
    converter.assert_not_called()
    assert not any(tmp_path.iterdir())


def test_the_layerwise_export_refuses_a_model_that_needs_a_converter(converter):
    model = _quantize(get_tiny_llama())

    with pytest.raises(NotImplementedError, match="layerwise export does not run"):
        assert_layerwise_export_supported(model)

    converter.assert_not_called()


def test_the_export_raises_if_a_converter_leaves_a_quantizer_of_its_backend(converter):
    model = _quantize(get_tiny_llama())
    up_proj = model.model.layers[0].mlp.up_proj
    left = up_proj.weight_quantizer

    def convert_all_but_one(model):
        _convert_to_fp8(model)
        up_proj.weight_quantizer = left

    converter.side_effect = convert_all_but_one

    with pytest.raises(RuntimeError, match=rf"backends \['{BACKEND}'\] are left"):
        _export_transformers_checkpoint(model)

    converter.assert_called_once_with(model)


def test_the_export_raises_if_a_later_converter_brings_back_a_converted_backend(converter):
    model = _quantize(get_tiny_llama())
    quantizer = model.model.layers[0].mlp.up_proj.weight_quantizer
    quantizer.backend = OTHER_BACKEND
    # The converter of OTHER_BACKEND, which runs after BACKEND's, gives the quantizer BACKEND.
    other = mock.Mock(side_effect=lambda model: setattr(quantizer, "backend", BACKEND))
    register_quant_backend(OTHER_BACKEND, _toy_fake_quant, export_converter=other)

    with pytest.raises(RuntimeError, match=rf"backends \['{BACKEND}'\] are left"):
        _export_transformers_checkpoint(model)

    converter.assert_called_once_with(model)
    other.assert_called_once_with(model)


def test_a_converter_that_also_converts_another_backend_leaves_nothing_for_its_converter(
    converter,
):
    other = mock.Mock()
    register_quant_backend(OTHER_BACKEND, _toy_fake_quant, export_converter=other)
    converter.side_effect = lambda model: _convert_to_fp8(model, (BACKEND, OTHER_BACKEND))
    model = _quantize(get_tiny_llama(), {**TOY_CFG, "backend": OTHER_BACKEND})
    model.model.layers[0].mlp.up_proj.weight_quantizer.backend = BACKEND

    _export_transformers_checkpoint(model)

    converter.assert_called_once_with(model)
    other.assert_not_called()


def test_registering_a_backend_again_or_unregistering_it_drops_its_converter(converter):
    with pytest.warns(UserWarning, match="Overwriting existing backend"):
        register_quant_backend(BACKEND, _toy_fake_quant)
    assert BACKEND not in _QUANT_BACKEND_EXPORT_CONVERTERS

    with pytest.warns(UserWarning, match="Overwriting existing backend"):
        register_quant_backend(BACKEND, _toy_fake_quant, export_converter=converter)
    unregister_quant_backend(BACKEND)
    assert BACKEND not in _QUANT_BACKEND_EXPORT_CONVERTERS


def test_an_export_converter_must_be_callable():
    with pytest.raises(TypeError, match="Export converter must be callable"):
        register_quant_backend(BACKEND, _toy_fake_quant, export_converter="not callable")
    assert BACKEND not in _QUANT_BACKEND_EXPORT_CONVERTERS
