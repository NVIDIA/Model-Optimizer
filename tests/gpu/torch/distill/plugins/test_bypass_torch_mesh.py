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

"""Raw Torch mesh provenance and collective preflight on two CPU/Gloo ranks."""

import copy
from datetime import timedelta
from functools import cache
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from _test_utils.torch.distributed.utils import bounded_collectives
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.distill._bypass_parallel import prepare_quantizer_partitions
from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter
from modelopt.torch.distill.plugins.transformers.bypass import _require_transformers
from modelopt.torch.distill.plugins.transformers.parallel import validate_hf_tensor_parallelism
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import (
    SequentialQuantizer,
    StaticBlockScaleQuantizer,
    TensorQuantizer,
)
from modelopt.torch.quantization.qtensor import FP8QTensor, QTensorWrapper
from modelopt.torch.quantization.utils.native_weight import pin_native_weight
from modelopt.torch.quantization.utils.shared_input import (
    SharedWeightGlobalAmaxState,
    iter_shared_quant_states,
)

try:
    _require_transformers()
except ImportError as exc:
    pytest.skip(str(exc), allow_module_level=True)


def _tiny_model(num_hidden_layers=1, *, experts=False):
    # Transformers is optional, and the workers import this module before the test's skip check.
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    config_type, model_type = (
        (Qwen3MoeConfig, Qwen3MoeForCausalLM) if experts else (LlamaConfig, LlamaForCausalLM)
    )
    config = config_type(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_cache=False,
        **(
            {"num_experts": 4, "num_experts_per_tok": 1, "moe_intermediate_size": 16}
            if experts
            else {}
        ),
    )
    config._attn_implementation = config._experts_implementation = "eager"
    return model_type(config).eval()


def _snapshot(model):
    tensors = {
        **dict(model.named_parameters(remove_duplicate=False)),
        **dict(model.named_buffers(remove_duplicate=False)),
    }
    values = {
        name: (value.to_local() if isinstance(value, DTensor) else value).detach().clone()
        for name, value in tensors.items()
    }
    hooks = [
        (
            module,
            {
                # Ordered pairs: a refusal must not reorder hooks it removed and reinserted.
                name: list(value.items())
                for name, value in vars(module).items()
                if "_hook" in name and isinstance(value, dict)
            },
        )
        for module in model.modules()
    ]
    forwards = [(module, module.forward) for module in model.modules()]
    markers = {
        name: (name in model.__dict__, getattr(model, name, None))
        for name in (
            "_modelopt_bypass_torch_mesh",
            "_modelopt_bypass_torch_metadata",
            "_modelopt_bypass_placement",
            "_mesh_manager",
            "_device_mesh",
            "_tp_size",
            "_fsdp_size",
            "_is_distributed_loading_by_transformers",
            "_tp_plan",
            "_ep_plan",
            "_fsdp_plan",
        )
    }
    config = getattr(model.config, "distributed_config", None)
    config_state = (
        "distributed_config" in vars(model.config),
        config,
        copy.deepcopy(vars(config)) if config is not None else None,
    )
    containers = [
        (module, name, getattr(module, name), tuple(getattr(module, name)))
        for module in model.modules()
        if hasattr(module, "_first_proj_weight_quantizers_attr")
        for name in (module._first_proj_weight_quantizers_attr, "down_proj_weight_quantizers")
    ]
    native_meta = [
        (module, copy.deepcopy(module._native_weight_meta))
        for module in model.modules()
        if getattr(module, "_native_weight_meta", None) is not None
    ]
    activation_state = [
        (
            module,
            {
                name: (hasattr(module, name), getattr(module, name, None))
                for name in (
                    # Packed staging journals these policy fields and must restore them.
                    "_fake_quant",
                    "_enable_pre_quant_scale",
                    "_rotate",
                    "_native_tp_activation_layout",
                    "_native_tp_activation_fields",
                    "_native_tp_activation_checkpoint",
                    "_quantizer_cache",
                    "_block_reshape_size",
                    "_original_shape",
                    "_padding",
                    "_slices",
                )
            },
        )
        for module in model.modules()
        if isinstance(module, TensorQuantizer)
    ]
    return (
        tensors,
        values,
        hooks,
        forwards,
        markers,
        config_state,
        containers,
        native_meta,
        activation_state,
        dict(model.named_modules(remove_duplicate=False)),
        {
            name: copy.deepcopy(marker)
            for name, (_, marker) in markers.items()
            if isinstance(marker, dict)
        },
        [
            (module, copy.deepcopy(module._native_tp_activation_checkpoint))
            for module in model.modules()
            if hasattr(module, "_native_tp_activation_checkpoint")
        ],
    )


def _assert_unchanged(model, snapshot):
    (
        tensors,
        values,
        hooks,
        forwards,
        markers,
        config_state,
        containers,
        native_meta,
        activation_state,
        modules,
        marker_values,
        checkpoint_values,
    ) = snapshot
    for name, original in marker_values.items():
        assert getattr(model, name) == original
    for module, original in checkpoint_values:
        assert module._native_tp_activation_checkpoint == original
    current_modules = dict(model.named_modules(remove_duplicate=False))
    assert current_modules.keys() == modules.keys()
    assert all(current_modules[name] is module for name, module in modules.items())
    for module, state in activation_state:
        for name, (present, value) in state.items():
            assert hasattr(module, name) == present
            assert getattr(module, name, None) is value
    for module, name, container, members in containers:
        assert getattr(module, name) is container
        assert tuple(container) == members
    current = {
        **dict(model.named_parameters(remove_duplicate=False)),
        **dict(model.named_buffers(remove_duplicate=False)),
    }
    assert current.keys() == tensors.keys()
    replaced = [name for name, tensor in current.items() if tensor is not tensors[name]]
    assert not replaced, f"Parameters/buffers replaced before refusal: {replaced}"
    for name, tensor in current.items():
        local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
        if isinstance(tensor, QTensorWrapper):
            assert torch.equal(local.view(torch.uint8), values[name].view(torch.uint8))
        else:
            torch.testing.assert_close(local, values[name], rtol=0, atol=0)
    for module, original in hooks:
        current_hooks = {
            name: list(value.items())
            for name, value in vars(module).items()
            if "_hook" in name and isinstance(value, dict)
        }
        assert current_hooks == original
    for module, forward in forwards:
        assert module.forward == forward
    for name, (present, marker) in markers.items():
        assert (name in model.__dict__) == present
        assert getattr(model, name, None) is marker

    present, config, config_values = config_state
    assert ("distributed_config" in vars(model.config)) == present
    assert getattr(model.config, "distributed_config", None) is config
    if config is not None:
        assert vars(config) == config_values
    for module, metadata in native_meta:
        assert module._native_weight_meta == metadata


@cache
def _mesh_group():
    # Mesh caches retain group names; keep the bounded group until worker teardown.
    return dist.new_group(timeout=timedelta(seconds=10))


@cache
def _native_mesh(expert_parallel=False, fsdp=False, reversed_order=False):
    # Keep native TP on the same bounded group for the persistent workers' lifetime.
    from transformers.distributed.utils import TransformersDeviceMesh

    group = _mesh_group()
    singletons = [dist.new_group([rank], timeout=timedelta(seconds=10)) for rank in range(2)]
    local = singletons[dist.get_rank()]
    ranks = torch.tensor([1, 0]) if reversed_order else torch.arange(2)
    return TransformersDeviceMesh(
        DeviceMesh.from_group(
            [local, local, group, local] if fsdp else [local, local, local, group],
            "cpu",
            ranks.reshape(1, 1, 2, 1) if fsdp else ranks.reshape(1, 1, 1, 2),
            mesh_dim_names=("pp", "dp_replicate", "fsdp", "tp"),
        ),
        DeviceMesh.from_group(
            [local, local, local, group] if expert_parallel else [local, local, group, local],
            "cpu",
            ranks.reshape(1, 1, 1, 2) if expert_parallel else ranks.reshape(1, 1, 2, 1),
            mesh_dim_names=("pp", "dp_replicate", "efsdp", "ep"),
        ),
    )


def _torch_mesh_state_worker(rank, size, route, state):

    # The optional HF config is imported after the module version gate.
    from transformers.distributed.configuration_utils import DistributedConfig

    assert size == 2
    if state in ("callback_peer", "fsdp_mixed_precision", "fsdp_cpu_offload", "mesh_order"):
        manager = _native_mesh(fsdp=state.startswith("fsdp_"), reversed_order=state == "mesh_order")
        model = _tiny_model()
        if state.startswith("fsdp_"):
            model.config.distributed_config = DistributedConfig(
                tp_size=1, fsdp_size=2, **{state: rank == 0}
            )
        adapter = TransformersBypassAdapter(manager)
        snapshot = _snapshot(model)
        error = None
        with bounded_collectives(10):
            try:
                adapter.parallelize(
                    model,
                    initialize=(lambda model: None)
                    if state == "callback_peer" and rank == 0
                    else None,
                )
            except Exception as exc:
                error = (type(exc).__name__, str(exc))
        errors = [None] * size
        dist.all_gather_object(errors, error)
        assert all(item is not None and item[0] == "ValueError" for item in errors), errors
        assert errors[0] == errors[1], errors
        _assert_unchanged(model, snapshot)
        return
    fields = state.startswith("adopt_fields")
    experts = state in ("adopt_fields_experts", "ep_tied", "ep_dispatch_peer", "ep_rowwise_down")
    mesh = (
        DeviceMesh.from_group(_mesh_group(), "cpu", mesh_dim_names=("tp",))
        if route == "raw"
        else _native_mesh(expert_parallel=experts)
    )
    model = _tiny_model(num_hidden_layers=2 if state == "ep_tied" else 1, experts=experts)
    if state == "assign_plain":
        # A checkpoint callback may not replace placed DTensors with unsharded tensors.
        full = {name: value.clone() for name, value in model.state_dict().items()}
        with bounded_collectives(10), pytest.raises(ValueError, match="placement") as refusal:
            TransformersBypassAdapter(mesh).parallelize(
                model, initialize=lambda m: m.load_state_dict(full, assign=True)
            )
        errors = [None] * size
        dist.all_gather_object(errors, str(refusal.value))
        assert errors[0] == errors[1]
        assert "_modelopt_bypass_placement" not in model.__dict__
        return
    if state in (
        "plan_peer",
        "replica_size",
        "stage_peer",
        "empty_plan",
        "hook_target",
        "ep_tied",
        "ep_dispatch_peer",
        "ep_rowwise_down",
    ):
        # HF configuration and a packed owner on an unplanned module exercise
        # refusal before HF installs any parameters or hooks.
        if state == "stage_peer":
            model = mtq.quantize(
                model, {"quant_cfg": [{"quantizer_name": "*", "enable": False}], "algorithm": None}
            )
            layer = model.lm_head
            model._tp_plan = {k: v for k, v in model.tp_plan.items() if not k.startswith("lm_head")}
            native, scale = FP8QTensor.quantize(layer.weight.detach(), axis=0)
            layer.weight_quantizer.set_from_attribute_config(
                QuantizerAttributeConfig(num_bits=(4, 3), axis=0, fake_quant=False, enable=True)
            )
            layer.weight_quantizer._set_buffer("_scale", scale)
            layer.weight = QTensorWrapper(native)
            layer.weight_quantizer._pass_through_bwd = rank == 0
            diagnostic = "backward policy"
        elif state in (
            "empty_plan",
            "hook_target",
            "ep_tied",
            "ep_dispatch_peer",
            "ep_rowwise_down",
        ):
            overrides = {
                # HF would shard earlier projections before rejecting a parameterless hook.
                "hook_target": {"tp_plan": {"model.layers.*.mlp.act_fn": "colwise"}},
                # Partial expert widths cannot meet the whole-expert gate/up projection.
                "ep_rowwise_down": {"ep_plan": {"model.layers.*.mlp.experts.down_proj": "rowwise"}},
            }.get(state, {})
            if state == "empty_plan":
                model._tp_plan = {}
            elif state == "ep_tied":
                layers = model.model.layers
                layers[1].mlp.experts.gate_up_proj = layers[0].mlp.experts.gate_up_proj
            elif state == "ep_dispatch_peer" and rank == 0:

                class Dispatcher:
                    def install_forward(self, module, **kwargs):
                        pass

                model.model.layers[0].mlp.experts._modelopt_ep_dispatch = Dispatcher()
            if route == "native" or overrides:
                model.config.distributed_config = DistributedConfig(
                    tp_size=2, fsdp_size=1, ep_size=2 if experts else 1, **overrides
                )
            diagnostic = {
                "empty_plan": "nonempty",
                "hook_target": "out_features",
                "ep_tied": "tied",
                "ep_dispatch_peer": "agree",
                "ep_rowwise_down": "whole-expert",
            }[state]
        else:
            model.config.distributed_config = DistributedConfig(
                tp_size=2,
                dp_replicate_size=2 if state == "replica_size" else 1,
                tp_plan={
                    "model.layers.*.self_attn.q_proj": "rowwise_rep" if rank == 1 else "colwise"
                },
            )
            diagnostic = "config sizes" if state == "replica_size" else "agree"
        snapshot = _snapshot(model)
        adapter = TransformersBypassAdapter(mesh)
        with bounded_collectives(10), pytest.raises(ValueError, match=diagnostic) as refusal:
            adapter.parallelize(model)
        errors = [None] * size
        dist.all_gather_object(errors, str(refusal.value))
        assert errors[0] == errors[1]
        _assert_unchanged(model, snapshot)
        return
    original_containers = []
    if fields or state == "packed_override":
        model = mtq.quantize(
            model,
            {"quant_cfg": [{"quantizer_name": "*", "enable": False}], "algorithm": None},
        )
        original_containers = [
            (module, name, getattr(module, name))
            for module in model.modules()
            if hasattr(module, "_first_proj_weight_quantizers_attr")
            for name in (module._first_proj_weight_quantizers_attr, "down_proj_weight_quantizers")
        ]
    if state == "packed_override":
        model.config.distributed_config = DistributedConfig(
            tp_size=2, tp_plan={"model.layers.*.self_attn.q_proj": "rowwise_rep"}
        )
        layer = model.model.layers[0].self_attn.q_proj
        native, scale = FP8QTensor.quantize(layer.weight.detach(), axis=0)
        layer.weight_quantizer.set_from_attribute_config(
            QuantizerAttributeConfig(num_bits=(4, 3), axis=0, fake_quant=False, enable=True)
        )
        layer.weight_quantizer._set_buffer("_scale", scale)
        layer.weight = QTensorWrapper(native)
    if experts:
        assert len(original_containers) == 2
        assert all(len(container) == 4 for _, _, container in original_containers)
    adapter = TransformersBypassAdapter(mesh)
    with bounded_collectives(10):
        assert adapter.parallelize(model) is model
    assert isinstance(model.model.layers[0].self_attn.q_proj.weight, DTensor)
    if state == "packed_override":
        assert tuple(layer.weight.to_local().shape) == (32, 16)
        # The override must also shard the pinned FP8 codes, not only the logical master.
        codes = native._quantized_data.view(torch.uint8)[:, rank * 16 : (rank + 1) * 16]
        assert torch.equal(layer.weight_quantizer._native_weight_codes.flatten(), codes.flatten())
        saved = adapter.context.parallel_metadata[id(model)]["packed"]
        assert saved["model.layers.0.self_attn.q_proj"]["fake_quant"] is False
        adapter = TransformersBypassAdapter(mesh)
        adapter.parallelize(model)
        assert adapter.context.parallel_metadata[id(model)]["packed"] is saved
        return
    if fields:
        del model._modelopt_bypass_placement
        for module, name, container in original_containers:
            assert isinstance(module.gate_up_proj, DTensor)
            assert module.gate_up_proj.to_local().shape[0] == 2
            setattr(module, name, container)
        layer = model.model.layers[0].self_attn.q_proj
        quantizer = layer.weight_quantizer
        quantizer.set_from_attribute_config(
            QuantizerAttributeConfig(num_bits=(4, 3), axis=0, enable=True)
        )
        local = layer.weight.to_local()
        native, scale = FP8QTensor.quantize(local.detach(), axis=0)
        quantizer._set_buffer("_scale", scale)
        pin_native_weight(quantizer, native, local)
        valid_metadata = copy.deepcopy(quantizer._native_weight_meta)
        if state == "adopt_fields" or rank == 1:
            quantizer._native_weight_meta["source_shape"] = (30, 32)
        if state == "adopt_fields":
            del model.config.distributed_config
        else:
            model.config.distributed_config = DistributedConfig(
                tp_size=2,
                fsdp_size=1,
                ep_size=2 if experts else 1,
                tp_plan={"model.layers.*.self_attn.q_proj": "colwise"},
            )
    if state in ("adopt_plan", "adopt_style", "adopt_same_plan"):
        del model._modelopt_bypass_placement
        model.config.distributed_config = DistributedConfig(
            tp_size=2,
            tp_plan={
                "model.layers.*.self_attn.q_proj": {
                    "adopt_plan": "rowwise_rep",
                    "adopt_style": "colwise_rep",
                    "adopt_same_plan": "colwise",
                }[state]
            },
        )
    if state == "adopt_plan":
        model._tp_plan = model.tp_plan | {"model.layers.*.self_attn.q_proj": "rowwise_rep"}
    if state == "adopt_missing" and rank == 1:
        delattr(model, "_mesh_manager" if route == "native" else "_modelopt_bypass_torch_mesh")
    elif state == "adopt_wrong_mesh":
        other = DeviceMesh.from_group(_mesh_group(), "cpu", mesh_dim_names=("tp",))
        if rank == 1:
            model._modelopt_bypass_torch_mesh = other
    elif state == "adopt_fresh" or (state == "prepared_fresh" and rank == 1):
        model = _tiny_model()
    elif state == "marker_loss" and rank == 1:
        del model._modelopt_bypass_placement
    elif state == "adopted_fresh":
        del model._modelopt_bypass_placement
        if rank == 1:
            model = _tiny_model()
    elif state == "axis_names" and rank == 1:
        model._modelopt_bypass_placement["dense_axes"] = ("cp",)
    elif state == "mesh_policy":
        if route == "raw":
            other = DeviceMesh.from_group(_mesh_group(), "cpu", mesh_dim_names=("tp",))
            adapter = TransformersBypassAdapter(other if rank == 0 else mesh)
        elif rank == 0:
            # A saved ordering can be stale on just one rank.
            model._modelopt_bypass_placement["dense_ranks"] = []
    # A new adapter exposes any context writes made before collective refusal.
    if route == "native":
        adapter = TransformersBypassAdapter(mesh)
    if state == "adopt_same_plan":
        layer = model.model.layers[0].self_attn.q_proj
        weight, value = layer.weight, layer.weight.to_local().detach().clone()
        with bounded_collectives(10):
            adapter.adopt(model)
        assert layer.weight is weight
        torch.testing.assert_close(layer.weight.to_local(), value, rtol=0, atol=0)
        assert (
            adapter.context.parallel_metadata[id(model)]["plans"]["tp"][
                "model.layers.0.self_attn.q_proj.weight"
            ]
            == "colwise"
        )
        return
    context_state = None
    if fields:
        adapter.context.parallel_metadata[id(model)] = {"previous": "original"}
        adapter.context.tp_quantizer_layouts[id(model)] = {"previous": "original"}
        context_state = [
            (mapping, dict(mapping))
            for mapping in (adapter.context.parallel_metadata, adapter.context.tp_quantizer_layouts)
        ]
    snapshot = _snapshot(model)
    error = None
    with bounded_collectives(10):
        try:
            if state.startswith("adopt_"):
                assert adapter.adopt(model) is None
                if state == "adopt_reentry":
                    assert adapter.adopt(model) is None
            else:
                assert (
                    adapter.parallelize(
                        model, initialize=(lambda m: None) if state == "saved_callback" else None
                    )
                    is model
                )
        except Exception as exc:
            error = (type(exc).__name__, str(exc))
    # Keep result collection independent of a failed placement/validation subgroup.
    errors = [None] * size
    dist.all_gather_object(errors, error)
    if fields:
        assert all(item is not None and item[0] == "ValueError" for item in errors), errors
        assert errors[0] == errors[1], errors
    if state in ("adopt_plan", "adopt_style"):
        assert error is not None and error[0] == "ValueError", error
    _assert_unchanged(model, snapshot)
    if state in ("reentry", "adopt_reentry"):
        assert errors == [None, None], errors
        if route == "native":
            assert id(model) in adapter.context.parallel_metadata
    else:
        assert all(item is not None and item[0] == "ValueError" for item in errors), errors
        assert errors[0] == errors[1], errors
        if route == "native":
            if fields:
                for mapping, previous in context_state:
                    assert all(
                        value.get("previous") == "original"
                        for value in previous.values()
                        if isinstance(value, dict) and value is not None
                    )
                    assert mapping.keys() == previous.keys()
                    assert all(mapping[key] is value for key, value in previous.items())
                assert adapter.context.parallel_metadata is context_state[0][0]
                assert adapter.context.tp_quantizer_layouts is context_state[1][0]
            else:
                assert not adapter.context.parallel_metadata
                assert not adapter.context.tp_quantizer_layouts
    if fields:
        # A refused adoption is retryable before and after correcting the peer's fields.
        with bounded_collectives(10), pytest.raises(ValueError) as retry:
            adapter.adopt(model)
        assert str(retry.value) == errors[rank][1]
        _assert_unchanged(model, snapshot)
        for mapping, previous in context_state:
            assert mapping.keys() == previous.keys()
            assert all(mapping[key] is value for key, value in previous.items())
        assert adapter.context.parallel_metadata is context_state[0][0]
        assert adapter.context.tp_quantizer_layouts is context_state[1][0]
        quantizer._native_weight_meta = valid_metadata
        with bounded_collectives(10):
            adapter.adopt(model)
        for module, name, container in original_containers:
            assert tuple(getattr(module, name)) == tuple(container[rank * 2 : (rank + 1) * 2])
        placed = _snapshot(model)
        with bounded_collectives(10):
            adapter.adopt(model)
        _assert_unchanged(model, placed)


@pytest.mark.parametrize(
    ("route", "state"),
    [
        (route, state)
        for route in ("raw", "native")
        for state in ("prepared_fresh", "reentry", "mesh_policy")
    ]
    + [
        ("raw", "packed_override"),
        ("raw", "plan_peer"),
        ("raw", "empty_plan"),
        ("raw", "hook_target"),
        ("native", "hook_target"),
        ("native", "ep_tied"),
        ("native", "ep_dispatch_peer"),
        ("native", "ep_rowwise_down"),
        ("native", "assign_plain"),
        ("native", "plan_peer"),
        ("native", "replica_size"),
        ("raw", "stage_peer"),
        ("native", "stage_peer"),
        ("native", "saved_callback"),
        ("native", "callback_peer"),
        ("native", "fsdp_mixed_precision"),
        ("native", "fsdp_cpu_offload"),
        ("native", "mesh_order"),
        ("native", "adopt_plan"),
        ("native", "adopt_style"),
        ("native", "adopt_same_plan"),
        ("native", "axis_names"),
        ("native", "marker_loss"),
        ("native", "adopted_fresh"),
    ]
    + [
        (route, state)
        for route in ("raw", "native")
        for state in ("adopt_missing", "adopt_reentry")
    ]
    + [("raw", "adopt_wrong_mesh"), ("native", "adopt_fresh")]
    + [
        ("native", state) for state in ("adopt_fields", "adopt_fields_peer", "adopt_fields_experts")
    ],
)
@pytest.mark.timeout(180)
def test_torch_mesh_placement_state_is_collective(bypass_cpu_workers, route, state):
    timeout, grace = bypass_cpu_workers.job_timeout, bypass_cpu_workers.failure_grace
    try:
        if state in (
            "callback_peer",
            "fsdp_mixed_precision",
            "fsdp_cpu_offload",
            "mesh_order",
            "adopt_plan",
            "adopt_style",
            "adopt_same_plan",
        ):
            bypass_cpu_workers.job_timeout = 60
            bypass_cpu_workers.failure_grace = 2
        bypass_cpu_workers.run(_torch_mesh_state_worker, route, state)
    finally:
        bypass_cpu_workers.job_timeout, bypass_cpu_workers.failure_grace = timeout, grace


def _torch_mesh_validation_worker(rank, size, failure):

    assert size == 2
    group = _mesh_group()
    mesh = DeviceMesh.from_group(group, "cpu", mesh_dim_names=("tp",))
    model = mtq.quantize(
        _tiny_model(),
        {"quant_cfg": [{"quantizer_name": "*", "enable": False}], "algorithm": None},
    )
    layer = (
        model.model.layers[0].self_attn.o_proj
        if failure == "biased_rotation"
        else model.model.layers[0].self_attn.q_proj
    )
    quantizer = layer.weight_quantizer
    quantizer.set_from_attribute_config(
        QuantizerAttributeConfig(num_bits=(4, 3), axis=0, enable=True)
    )
    native, scale = FP8QTensor.quantize(layer.weight.detach(), axis=0)
    quantizer._set_buffer("_scale", scale)
    with torch.no_grad():
        layer.weight.copy_(native.dequantize(scale=scale))
    pin_native_weight(quantizer, native, layer.weight)
    if failure == "biased_rotation":
        layer.bias = torch.nn.Parameter(torch.arange(32.0))
        if rank == 0:
            layer.output_quantizer.set_from_attribute_config(
                QuantizerAttributeConfig(
                    enable=False,
                    rotate={"enable": True, "block_size": 32},
                )
            )
    if rank == 0 and failure not in ("biased_rotation", "changing_plan"):
        if failure == "stale_pin":
            with torch.no_grad():
                layer.weight.add_(1)
        elif failure == "wrong_shape":
            quantizer._native_weight_meta["source_shape"] = (30, 32)
        else:
            del quantizer._native_weight_codes
    snapshot = _snapshot(model)
    metadata = copy.deepcopy(quantizer._native_weight_meta)
    error = None
    expansions = []
    original_expand = model._expand_parallel_plan

    def expand(rules):
        plan = original_expand(rules)
        if failure == "changing_plan" and rank == 0 and not expansions:
            plan["model.layers.0.self_attn.q_proj.weight"] = "bypass_unregistered_style"
        expansions.append(plan)
        return plan

    with bounded_collectives(10), patch.object(model, "_expand_parallel_plan", expand):
        try:
            TransformersBypassAdapter(mesh).parallelize(model)
        except Exception as exc:
            error = (type(exc).__name__, str(exc))
    # Use the healthy default group after a possible bounded placement failure.
    errors = [None] * size
    dist.all_gather_object(errors, error)
    assert all(item is not None and item[0] == "ValueError" for item in errors), errors
    assert errors[0] == errors[1], errors
    diagnostic = {
        "biased_rotation": "after bias addition",
        "changing_plan": "Unregistered native TP style",
        "stale_pin": "source changed",
        "wrong_shape": "does not match its physical weight geometry",
        "missing_codes": "missing its code buffer",
    }[failure]
    assert diagnostic in errors[0][1]
    if failure == "changing_plan":
        assert len(expansions) == 1

    assert not hasattr(model, "_modelopt_bypass_torch_mesh")
    assert quantizer._native_weight_meta == metadata
    _assert_unchanged(model, snapshot)


@pytest.mark.parametrize(
    "failure", ["wrong_shape", "missing_codes", "biased_rotation", "stale_pin", "changing_plan"]
)
@pytest.mark.timeout(180)
def test_raw_torch_mesh_validation_is_collective(bypass_cpu_workers, failure):
    bypass_cpu_workers.run(_torch_mesh_validation_worker, failure)


def _input_alias_case(rank, size, route, sharing, mesh):

    sequential = "sequential" in sharing
    colwise = sharing in ("input_sequential_colwise", "input_sequential_colwise_shared")
    geometry = sharing == "input_geometry"
    legacy = sharing == "input_legacy_reentry"
    prepared = sharing == "input_prepared_unplanned" or legacy
    retained = sharing in ("input_disabled_amax", "input_disabled_amax_single")
    unplanned = sharing in (
        "input_unplanned",
        "input_unplanned_compatible",
        "input_unplanned_output",
    )
    compatible = sharing in ("input_compatible", "input_field_compatible", "input_geometry")
    disabled = sharing in (
        "input_sequential_disabled",
        "input_sequential_disabled_scale",
        "input_disabled_scale",
        "input_disabled_amax",
        "input_disabled_amax_single",
    )
    accept = (
        compatible
        or (colwise and sharing != "input_sequential_colwise_shared")
        or sharing
        in (
            "input_sequential_disabled",
            "input_unplanned_compatible",
            "input_disabled_amax_single",
            "input_legacy_reentry",
        )
    )
    tokens = torch.tensor([[1, 3, 5, 7]])
    first_name = "model.layers.0.self_attn.q_proj"
    second_name = (
        "model.layers.0.self_attn.k_proj"
        if geometry
        else "model.layers.1.self_attn.o_proj"
        if compatible
        else "model.layers.0.self_attn.o_proj"
    )
    if (compatible and not geometry) or prepared:
        first_name = "model.layers.0.self_attn.o_proj"
    if prepared:
        second_name = "model.layers.1.self_attn.o_proj"
    if unplanned:
        first_name = "lm_head"
        if sharing == "input_unplanned_compatible":
            second_name = "model.layers.0.self_attn.q_proj"
    target = first_name if colwise else second_name
    model = mtq.quantize(
        _tiny_model(num_hidden_layers=2),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                *(
                    [
                        {
                            "quantizer_name": f"{target}.input_quantizer",
                            "cfg": [{"num_bits": 8, "axis": -1}, {"num_bits": 8, "axis": -1}],
                        }
                    ]
                    if sequential
                    else [
                        {
                            "quantizer_name": f"{name}.input_quantizer",
                            "cfg": {
                                "num_bits": 8,
                                "axis": -1 if retained else None,
                                "enable": True,
                            },
                        }
                        for name in (first_name, second_name)
                    ]
                ),
            ],
            "algorithm": "max",
        },
        lambda m: m(tokens),
    )
    first, second = model.get_submodule(first_name), model.get_submodule(second_name)
    if geometry:
        assert first.weight.shape == (32, 32) and second.weight.shape == (16, 32)
        model._tp_plan = dict(model.tp_plan)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            model._tp_plan[f"model.layers.*.self_attn.{name}"] = "rowwise_rep"
    if unplanned or sharing == "input_prepared_unplanned":
        model._tp_plan = {
            name: style for name, style in model.tp_plan.items() if not name.startswith("lm_head")
        }
        assert "lm_head.weight" not in model._expand_parallel_plan(model.tp_plan)
    if retained:
        assert first.input_quantizer._amax.shape == (1, 1, 32)
    if not sequential and not retained:
        assert first.input_quantizer._amax.numel() == 1
        first.input_quantizer.pre_quant_scale = torch.linspace(0.75, 1.25, 32)
        second.input_quantizer.pre_quant_scale = torch.linspace(0.75, 1.25, 32)
    if sequential:
        chain = model.get_submodule(target).input_quantizer
        assert isinstance(chain, SequentialQuantizer)
        assert all(member._amax.shape == (1, 1, 32) for member in chain)
        if sharing == "input_sequential_disabled_scale":
            chain[0].pre_quant_scale = torch.linspace(0.75, 1.25, 32)
    if disabled:
        for module in (first, second):
            module.input_quantizer.disable()
    with torch.no_grad():
        assert model(tokens).logits.shape == (1, 4, 32)
    if route == "native_adopt" and not prepared:
        # Simulate external native placement retaining full calibrated input fields.
        original_inputs = [(module, module.input_quantizer) for module in (first, second)]
        for module, _ in original_inputs:
            module.input_quantizer = copy.deepcopy(module.weight_quantizer)
        with bounded_collectives(10):
            TransformersBypassAdapter(mesh).parallelize(model)
        del model._modelopt_bypass_placement
        for module, quantizer in original_inputs:
            module.input_quantizer = quantizer
    if (
        not sequential
        and not legacy
        and sharing != "input_disabled_amax_single"
        and (sharing != "input_peer" or rank == 1)
    ):
        if sharing.startswith("input_field"):
            second.input_quantizer._set_buffer(
                "_pre_quant_scale", first.input_quantizer.pre_quant_scale
            )
            assert first.input_quantizer is not second.input_quantizer
        else:
            second.input_quantizer = first.input_quantizer
    if sharing == "input_unplanned_output":
        first.output_quantizer = second.input_quantizer
        first.input_quantizer = copy.deepcopy(second.input_quantizer)
        first.output_quantizer.disable()
    if sharing == "input_sequential_colwise_shared":
        second.input_quantizer = first.input_quantizer[0]
    if sequential and sharing == "input_sequential_peer" and rank == 0:
        second.input_quantizer.disable()
    if route != "native_adopt":
        with torch.no_grad():
            assert model(tokens).logits.shape == (1, 4, 32)
    if prepared:
        with bounded_collectives(10):
            TransformersBypassAdapter(mesh).parallelize(model)
        with torch.no_grad():
            assert model(tokens).logits.shape == (1, 4, 32)
        assert first.input_quantizer.pre_quant_scale.shape == (16,)
        if legacy:
            for module in (first, second):
                del module.input_quantizer._native_tp_activation_fields
        else:
            assert not isinstance(model.lm_head.weight, DTensor)
            original_head_input = model.lm_head.input_quantizer
            model.lm_head.input_quantizer = first.input_quantizer
        del model._modelopt_bypass_placement
    original_scale = getattr(first.input_quantizer, "pre_quant_scale", None)
    snapshot = _snapshot(model)
    inputs = [(module, module.input_quantizer) for module in (first, second)]
    adapter = TransformersBypassAdapter(mesh)
    adapter.context.parallel_metadata[id(model)] = {"previous": "original"}
    adapter.context.tp_quantizer_layouts[id(model)] = {"previous": "original"}
    context_state = [
        (name, getattr(adapter.context, name), dict(getattr(adapter.context, name)))
        for name in ("parallel_metadata", "tp_quantizer_layouts")
    ]
    error = None
    with bounded_collectives(10):
        try:
            if route == "native_adopt":
                adapter.adopt(model)
            else:
                adapter.parallelize(model)
        except Exception as exc:
            error = (type(exc).__name__, str(exc))
    errors = [None] * size
    dist.all_gather_object(errors, error)
    if accept:
        assert errors == [None, None], errors
        if unplanned:
            assert not isinstance(model.lm_head.weight, DTensor)
        if legacy:
            current = dict(model.named_parameters(remove_duplicate=False))
            current.update(model.named_buffers(remove_duplicate=False))
            assert all(current[name] is tensor for name, tensor in snapshot[0].items())
            assert all(module.forward == forward for module, forward in snapshot[3])
            assert not hasattr(first.input_quantizer, "_native_tp_activation_fields")
            for name in (first_name, second_name):
                key = name + ".input_quantizer._pre_quant_scale"
                torch.testing.assert_close(current[key], snapshot[1][key], rtol=0, atol=0)
        if compatible:
            for module in (first, second):
                assert isinstance(module.weight, DTensor)
                assert tuple(module.weight.to_local().shape) == (module.weight.shape[0], 16)
            assert first.input_quantizer.pre_quant_scale is second.input_quantizer.pre_quant_scale
            torch.testing.assert_close(
                first.input_quantizer.pre_quant_scale,
                original_scale.narrow(0, rank * 16, 16),
                rtol=0,
                atol=0,
            )
        with torch.no_grad():
            assert model(tokens).logits.shape == (1, 4, 32)
    else:
        assert all(item is not None and item[0] == "ValueError" for item in errors), errors
        assert errors[0] == errors[1], errors
        _assert_unchanged(model, snapshot)
        for module, quantizer in inputs:
            assert module.input_quantizer is quantizer
        for name, mapping, previous in context_state:
            assert getattr(adapter.context, name) is mapping
            assert mapping.keys() == previous.keys()
            assert all(mapping[key] is value for key, value in previous.items())
            assert mapping[id(model)] == {"previous": "original"}
        if sharing == "input_prepared_unplanned":
            model.lm_head.input_quantizer = original_head_input
            assert first.input_quantizer is second.input_quantizer
            with bounded_collectives(10):
                adapter.adopt(model)
            assert first.input_quantizer is second.input_quantizer
            with torch.no_grad():
                assert model(tokens).logits.shape == (1, 4, 32)


def _torch_mesh_alias_worker(rank, size, route, sharing):
    # Native HF is optional; exercise its actual mesh manager and placement implementation.

    assert size == 2
    planned_module = sharing in ("shared_module", "shared_module_peer", "shared_module_override")
    mesh = (
        _native_mesh()
        if route in ("native", "native_adopt")
        else DeviceMesh.from_group(_mesh_group(), "cpu", mesh_dim_names=("tp",))
    )
    if sharing.startswith("input_"):
        return _input_alias_case(rank, size, route, sharing, mesh)
    model = mtq.quantize(
        _tiny_model(num_hidden_layers=2),
        {"quant_cfg": [{"quantizer_name": "*", "enable": False}], "algorithm": None},
    )
    first = model.model.layers[0].self_attn.q_proj
    second = (
        model.model.layers[1].self_attn.q_proj
        if sharing in ("compatible", "tied_compatible")
        else model.model.layers[0].self_attn.o_proj
    )
    assert first.weight.shape == second.weight.shape == (32, 32)
    if sharing in ("tied_parameter", "tied_compatible"):
        second.weight = first.weight
        assert first is not second
        assert second.weight is first.weight
    elif sharing == "module_alias" or (
        planned_module and (sharing != "shared_module_peer" or rank == 1)
    ):
        model.model.layers[0].self_attn.o_proj = first
        second = model.model.layers[0].self_attn.o_proj
        assert second is first
        assert second.weight is first.weight
    if sharing in ("tied_parameter", "tied_compatible", "module_alias") or (
        planned_module and (sharing != "shared_module_peer" or rank == 1)
    ):
        second_name = (
            "model.layers.1.self_attn.q_proj.weight"
            if sharing == "tied_compatible"
            else "model.layers.0.self_attn.o_proj.weight"
        )
        assert second_name not in dict(model.named_parameters())
        assert dict(model.named_parameters(remove_duplicate=False))[second_name] is first.weight
        if sharing in ("tied_parameter", "tied_compatible"):
            assert second_name in model._expand_parallel_plan(model.tp_plan)
        else:
            assert "model.layers.0.self_attn.o_proj" not in dict(model.named_modules())
    if sharing == "compatible":
        model.unplanned_alias = first
        assert model.unplanned_alias is first
        assert not any(
            name.startswith("unplanned_alias")
            for name in model._expand_parallel_plan(model.tp_plan)
        )
    for layer in (first, second):
        layer.weight_quantizer.set_from_attribute_config(
            QuantizerAttributeConfig(num_bits=8, axis=0, enable=True)
        )
        # Real calibrated per-output geometry; values are distinct across output rows.
        layer.weight_quantizer._set_buffer(
            "_amax", layer.weight.detach().abs().amax(dim=1, keepdim=True)
        )
    shared = first.weight_quantizer._amax
    assert shared.shape == (32, 1)
    if sharing != "shared_module_peer" and (sharing != "rank_local" or rank == 0):
        second.weight_quantizer._set_buffer("_amax", shared)
    if sharing == "shared_module_override":
        # The optional HF override config is used only in this worker case.
        from transformers.distributed.configuration_utils import DistributedConfig

        model.config.distributed_config = DistributedConfig(
            tp_size=2,
            tp_plan={"model.layers.*.self_attn.o_proj": "colwise"},
        )
    if planned_module:
        # The ordinary unplaced graph works; refusal must precede native parameter replacement.
        with torch.no_grad():
            assert model(torch.tensor([[1, 3, 5, 7]])).logits.shape == (1, 4, 32)
    snapshot = _snapshot(model)
    error = None
    adapter = TransformersBypassAdapter(mesh)
    context_state = [
        (name, getattr(adapter.context, name), dict(getattr(adapter.context, name)))
        for name in ("parallel_metadata", "tp_quantizer_layouts")
    ]
    with bounded_collectives(10):
        try:
            if route == "explicit_plan":
                # HF expansion drops shared modules; an explicit plan must still resolve every owner.
                plan = {"model.layers.0.self_attn.q_proj.weight": "colwise"}
                if sharing in ("canonical_module", "unknown_key"):
                    key = (
                        "model.layers.0.self_attn.q_proj"
                        if sharing == "canonical_module"
                        else "missing.weight"
                    )
                    plan = {key: "colwise"}
                elif sharing == "expanded_parameter":
                    # Both consumers of the shared axis-0 threshold must share one layout.
                    plan["model.layers.0.self_attn.o_proj.weight"] = "colwise"
                elif sharing == "module_alias":
                    plan["model.layers.0.self_attn.o_proj"] = "colwise"
                else:
                    plan["model.layers.0.self_attn.o_proj.weight"] = "rowwise"
                validate_hf_tensor_parallelism(model, mesh, plan)
            else:
                adapter.parallelize(model)
        except Exception as exc:
            error = (type(exc).__name__, str(exc))
    errors = [None] * size
    dist.all_gather_object(errors, error)
    if sharing == "expanded_parameter":
        assert errors == [None, None], errors
        _assert_unchanged(model, snapshot)
    elif sharing == "compatible":
        assert errors == [None, None], errors
        for layer in (first, second):
            assert isinstance(layer.weight, DTensor)
            assert tuple(layer.weight.to_local().shape) == (16, 32)
        assert first.weight_quantizer._amax is second.weight_quantizer._amax
        torch.testing.assert_close(
            first.weight_quantizer._amax, shared.narrow(0, rank * 16, 16), rtol=0, atol=0
        )
        placed = _snapshot(model)
        with bounded_collectives(10):
            adapter.parallelize(model)
        _assert_unchanged(model, placed)
    else:
        assert all(item is not None and item[0] == "ValueError" for item in errors), errors
        assert errors[0] == errors[1], errors
        _assert_unchanged(model, snapshot)
        for name, mapping, previous in context_state:
            assert getattr(adapter.context, name) is mapping
            assert mapping.keys() == previous.keys()
            assert all(mapping[key] is value for key, value in previous.items())
        if sharing in ("tied_compatible", "module_alias") or (
            planned_module and route != "explicit_plan"
        ):
            assert "alias" in errors[0][1], errors
            assert (
                "model.layers.1.self_attn.q_proj.weight"
                if sharing == "tied_compatible"
                else "model.layers.0.self_attn.o_proj"
            ) in errors[0][1], errors
        elif sharing in ("canonical_module", "unknown_key"):
            assert key in errors[0][1], errors
        else:
            assert "incompatible TP layouts" in errors[0][1], errors


@pytest.mark.parametrize(
    ("route", "sharing"),
    [
        (route, sharing)
        for route in ("raw", "native")
        for sharing in (
            "incompatible",
            "rank_local",
            "compatible",
            "tied_parameter",
            "tied_compatible",
            "shared_module",
            "shared_module_peer",
        )
    ]
    + [
        (route, sharing)
        for route in ("raw", "native")
        for sharing in (
            "input_incompatible",
            "input_peer",
            "input_field",
            "input_compatible",
            "input_field_compatible",
            "input_geometry",
            "input_sequential",
            "input_sequential_peer",
            "input_sequential_colwise",
            "input_sequential_colwise_shared",
            "input_sequential_disabled",
            "input_sequential_disabled_scale",
            "input_disabled_scale",
            "input_unplanned",
            "input_unplanned_output",
            "input_unplanned_compatible",
        )
    ]
    + [
        ("native_adopt", sharing)
        for sharing in (
            "input_incompatible",
            "input_peer",
            "input_field",
            "input_sequential",
            "input_unplanned",
            "input_prepared_unplanned",
            "input_legacy_reentry",
        )
    ]
    + [("native", "input_disabled_amax"), ("native", "input_disabled_amax_single")]
    + [("native", "shared_module_override")]
    + [
        ("explicit_plan", sharing)
        for sharing in (
            "shared_module",
            "module_alias",
            "canonical_module",
            "unknown_key",
            "expanded_parameter",
        )
    ],
)
@pytest.mark.timeout(180)
def test_shared_quantizer_fields_preflight(bypass_cpu_workers, route, sharing):
    bypass_cpu_workers.run(_torch_mesh_alias_worker, route, sharing)


def _tied_static_weight_worker(rank, size, route, changed):

    assert size == 2
    mesh = (
        DeviceMesh.from_group(_mesh_group(), "cpu", mesh_dim_names=("tp",))
        if route == "raw"
        else _native_mesh()
    )
    tokens = torch.tensor([[1, 3, 5, 7]])
    model = mtq.quantize(
        _tiny_model(),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                *[
                    {
                        "quantizer_name": f"*{name}.weight_quantizer",
                        "cfg": {
                            "num_bits": (2, 1),
                            "block_sizes": {-1: 16, "type": "static", "scale_bits": (4, 3)},
                            "enable": True,
                        },
                    }
                    for name in ("gate_proj", "up_proj")
                ],
            ],
            "algorithm": "max",
        },
        lambda m: m(tokens),
    )
    mlp = model.model.layers[0].mlp
    first, second = mlp.gate_proj.weight_quantizer, mlp.up_proj.weight_quantizer
    (owner,) = iter_shared_quant_states(model, SharedWeightGlobalAmaxState)
    assert all(isinstance(q, StaticBlockScaleQuantizer) and q.is_enabled for q in (first, second))
    assert first._global_amax is second._global_amax is owner.global_amax
    assert all("_global_amax" in q._shared_quant_tied_attrs for q in (first, second))
    scalar = owner.global_amax
    if changed and rank == 1:
        # Unsupported owner metadata must refuse before any physical placement.
        owner.global_amax = owner.global_amax.expand(64, 1).clone()
        owner.tie_member_quantizers()
    canonical = owner.global_amax
    snapshot = _snapshot(model)
    adapter = TransformersBypassAdapter(mesh)
    with bounded_collectives(10):
        if changed:
            with pytest.raises(ValueError, match="_global_amax") as refusal:
                adapter.parallelize(model)
            errors = [None] * size
            dist.all_gather_object(errors, str(refusal.value))
            assert errors[0] == errors[1]
            _assert_unchanged(model, snapshot)
        else:
            adapter.parallelize(model)
            assert isinstance(mlp.gate_proj.weight, DTensor)
            assert first._amax.numel() == second._amax.numel() == 64
            prepare_quantizer_partitions(model, adapter.context)
    assert first._global_amax is second._global_amax is owner.global_amax is canonical
    if changed:
        owner.global_amax = scalar
        owner.tie_member_quantizers()
        with bounded_collectives(10):
            adapter.parallelize(model)
        if rank == 1:
            owner.global_amax = scalar.expand(64, 1).clone()
            owner.tie_member_quantizers()
        placed = _snapshot(model)
        with bounded_collectives(10), pytest.raises(ValueError, match="_global_amax") as refusal:
            prepare_quantizer_partitions(model, adapter.context)
        errors = [None] * size
        dist.all_gather_object(errors, str(refusal.value))
        assert errors[0] == errors[1]
        _assert_unchanged(model, placed)


@pytest.mark.parametrize("route", ["raw", "native"])
@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.timeout(180)
def test_tied_static_weight_placement(bypass_cpu_workers, route, changed):
    bypass_cpu_workers.run(_tied_static_weight_worker, route, changed)


def _activation_state_resume_worker(rank, size, static):

    assert size == 2
    mesh = _native_mesh()
    tokens = torch.tensor([[1, 3, 5, 7]])
    model = mtq.quantize(
        _tiny_model(),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*o_proj.input_quantizer",
                    "cfg": {
                        "num_bits": 8,
                        **({"block_sizes": {-1: 16, "type": "static"}} if static else {"axis": -1}),
                        "enable": True,
                    },
                },
            ],
            "algorithm": "max",
        },
        lambda m: m(tokens),
    )
    quantizer = model.model.layers[0].self_attn.o_proj.input_quantizer
    quantizer.pre_quant_scale = torch.linspace(0.75, 1.25, 32)
    with bounded_collectives(10), torch.no_grad():
        TransformersBypassAdapter(mesh).parallelize(model)
        expected = model(tokens).logits
    fields = {name: getattr(quantizer, name).clone() for name in ("_amax", "_pre_quant_scale")}
    assert fields["_amax"].shape == ((4, 1) if static else (1, 1, 16))
    assert quantizer._native_tp_activation_layout == (32, rank, 2, 1)
    state = mto.modelopt_state(model)
    mode = next(
        mode
        for _, mode in reversed(state["modelopt_state_dict"])
        if "quantizer_state" in mode["metadata"]
    )
    descriptor = mode["metadata"]["quantizer_state"][
        "model.layers.0.self_attn.o_proj.input_quantizer"
    ]["_native_tp_activation_checkpoint"]
    descriptors = [None] * size
    dist.all_gather_object(descriptors, descriptor)
    assert descriptors[0] == descriptors[1]
    shared = [state if rank == 0 else None]
    dist.broadcast_object_list(shared, src=0)
    resumed = mto.restore_from_modelopt_state(_tiny_model(), shared[0])
    restored = resumed.model.layers[0].self_attn.o_proj.input_quantizer
    # Rank-local tensor checkpoints accompany one shared modelopt property blob.
    local_state = model.state_dict()
    with bounded_collectives(10), torch.no_grad():
        adapter = TransformersBypassAdapter(mesh)
        adapter.parallelize(
            resumed, initialize=lambda m: m.load_state_dict(local_state, assign=True)
        )
        del resumed._modelopt_bypass_placement
        adapter.adopt(resumed)
        torch.testing.assert_close(resumed(tokens).logits, expected, rtol=0, atol=0)
        placed = _snapshot(resumed)
        adapter.parallelize(resumed)
        _assert_unchanged(resumed, placed)
    for name, value in fields.items():
        torch.testing.assert_close(getattr(restored, name), value, rtol=0, atol=0)
    assert restored._native_tp_activation_layout == (32, rank, 2, 1)
    assert set(restored._native_tp_activation_fields) == set(fields)
    mode = next(
        mode
        for _, mode in reversed(shared[0]["modelopt_state_dict"])
        if "quantizer_state" in mode["metadata"]
    )
    state = mode["metadata"]["quantizer_state"]["model.layers.0.self_attn.o_proj.input_quantizer"]
    assert "_native_tp_activation_layout" not in state
    assert "_native_tp_activation_fields" not in state
    descriptor = state["_native_tp_activation_checkpoint"]
    assert descriptor["layout"] == (32, 2, 1)
    assert descriptor["fields"] == {name: tuple(value.shape) for name, value in fields.items()}

    if static:
        for failure in ("legacy", "malformed"):
            candidate = mto.restore_from_modelopt_state(_tiny_model(), copy.deepcopy(shared[0]))
            quantizer = candidate.model.layers[0].self_attn.o_proj.input_quantizer
            quantizer.load_state_dict(restored.state_dict())
            if rank == 1:
                if failure == "legacy":
                    del quantizer._native_tp_activation_checkpoint
                else:
                    quantizer._native_tp_activation_checkpoint["fields"]["_amax"] = (2, 1)
            snapshot = _snapshot(candidate)
            adapter = TransformersBypassAdapter(mesh)
            adapter.context.parallel_metadata[id(candidate)] = {"previous": "original"}
            adapter.context.tp_quantizer_layouts[id(candidate)] = {"previous": "original"}
            context = [
                (name, getattr(adapter.context, name), dict(getattr(adapter.context, name)))
                for name in ("parallel_metadata", "tp_quantizer_layouts")
            ]
            diagnostic = (
                "Ambiguous static activation blocks"
                if failure == "legacy"
                else "checkpoint fields do not match their shapes"
            )
            with bounded_collectives(10), pytest.raises(ValueError, match=diagnostic) as refusal:
                adapter.parallelize(candidate)
            errors = [None] * size
            dist.all_gather_object(errors, str(refusal.value))
            assert errors[0] == errors[1]
            _assert_unchanged(candidate, snapshot)
            for name, mapping, previous in context:
                assert getattr(adapter.context, name) is mapping
                assert mapping == previous
                assert mapping[id(candidate)] == {"previous": "original"}


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.timeout(180)
def test_activation_runtime_state_resume(bypass_cpu_workers, static):
    bypass_cpu_workers.run(_activation_state_resume_worker, static)


def _singleton_mesh_adoption_worker(rank, size):
    # Transformers is optional and workers import this module before the test's skip check.

    groups = [dist.new_group([i], timeout=timedelta(seconds=10)) for i in range(size)]
    mesh = DeviceMesh.from_group(groups[rank], "cpu", mesh_dim_names=("tp",))
    other = DeviceMesh.from_group(groups[rank], "cpu", mesh_dim_names=("tp",))
    assert mesh is not other
    adapter, different = TransformersBypassAdapter(mesh), TransformersBypassAdapter(other)
    model = torch.nn.Linear(2, 2)
    expected = model(torch.ones(1, 2)).detach()
    assert different.adopt(model) is None
    assert not hasattr(model, "_modelopt_bypass_torch_mesh")
    adapter.parallelize(model)
    assert adapter.adopt(model) is None
    with pytest.raises(ValueError, match="exact caller-owned mesh"):
        different.adopt(model)
    assert model._modelopt_bypass_torch_mesh is mesh
    torch.testing.assert_close(model(torch.ones(1, 2)), expected, rtol=0, atol=0)


@pytest.mark.timeout(60)
def test_singleton_mesh_adoption_requires_exact_prepared_mesh(bypass_cpu_workers):
    bypass_cpu_workers.run(_singleton_mesh_adoption_worker)
