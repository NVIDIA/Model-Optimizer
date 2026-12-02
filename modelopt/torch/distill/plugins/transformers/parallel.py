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

"""Validate native tensor-parallel geometry before placing quantizer fields."""

import copy

import torch
from torch.distributed.tensor import DTensor, Replicate

from modelopt.torch.quantization.nn import SequentialQuantizer, TensorQuantizer
from modelopt.torch.quantization.qtensor import QTensorWrapper
from modelopt.torch.quantization.repair_partition import (
    native_tp_weight_view,
    native_weight_partition,
    quantized_weight_bindings,
    validate_native_weight_partition,
    validate_tp_output_quantizer,
)
from modelopt.torch.quantization.utils.native_weight import get_pinned_native_weight

from ..._bypass_parallel import (
    _size,
    plan_tp_input_quantizer_fields,
    validate_tp_quantizer_aliases,
    validate_tp_replicated_inputs,
)

__all__ = []


def _validate_axis_order(mesh):
    if _size(mesh) > 1 and mesh.get_coordinate()[0] != torch.distributed.get_rank(mesh.get_group()):
        raise ValueError("Native mesh coordinates must match process-group rank order")


def apply_hf_tensor_parallelism(model, mesh, plan=None):
    """Apply the exact stable-5.23 native TP interface."""
    from transformers.distributed.tensor_parallel import apply_tensor_parallelism

    plan = model._expand_parallel_plan(model.tp_plan) if plan is None else plan
    return apply_tensor_parallelism(model, mesh, plan)


def validate_hf_tensor_parallelism(model, mesh, plan=None):
    """Validate resolved HF physical ownership before packed staging or native hooks."""
    from transformers.distributed.tensor_parallel import ALL_PARALLEL_STYLES

    _validate_axis_order(mesh)
    modules = dict(model.named_modules(remove_duplicate=False))
    expanded = plan is None
    rules = None
    if expanded:
        rules = model.tp_plan
        config = getattr(model.config, "distributed_config", None)
        override = getattr(config, "tp_plan", None)
        if isinstance(override, dict):
            rules = rules | override if override else {}
            if not rules:
                raise ValueError("Requested tensor parallelism requires a nonempty TP plan.")
            unmatched = set(override) - set(model.tp_plan)
            for rule in unmatched:
                if not model._expand_parallel_plan({rule: override[rule]}):
                    raise ValueError(f"Unknown TP override {rule!r}")
        plan = model._expand_parallel_plan(rules)
    parameters = dict(model.named_parameters(remove_duplicate=False))
    aliases, placed_inputs = {}, set()
    for full, style in plan.items():
        if full in parameters:
            owner, _, name = full.rpartition(".")
            _validate_parameter_geometry(
                modules[owner],
                name,
                ALL_PARALLEL_STYLES[style],
                mesh,
                full,
                aliases,
                placed_inputs=placed_inputs,
            )
    validate_tp_replicated_inputs(model, placed_inputs, aliases, metadata_only=True)
    _validate_hf_plan_aliases(model, plan, modules, parameters, rules=rules)
    for name in plan:
        if name in parameters:
            continue
        # Expanded plans include forward hooks after their physical parameter entries.
        if name in modules:
            owned_parameters = [
                f"{name}.{parameter}" if name else parameter
                for parameter, _ in modules[name].named_parameters(recurse=False)
            ]
            if (expanded or owned_parameters) and all(key in plan for key in owned_parameters):
                continue
        raise ValueError(
            f"Native HF TP requires expanded parameter-key plans; unsupported key {name!r}."
        )

    return plan


def _validate_hf_plan_aliases(model, plan, modules, parameters, *, rules=None):
    """Refuse planned owner aliases that HF's deduplicated placement cannot resolve."""
    from transformers.distributed.parallel_utils import _get_parameter_plan

    canonical = {name for name, _ in model.named_modules()}
    canonical.update(name for name, _ in model.named_parameters())
    for owners, is_weight in ((modules, False), (parameters, True)):
        for name in owners:
            if name not in canonical and (
                name in plan
                or (
                    rules is not None
                    and _get_parameter_plan(name, rules, is_weight=is_weight) is not None
                )
            ):
                raise ValueError(
                    f"Native HF TP does not support placing tied/shared owner alias {name!r}."
                )

    placed = {id(parameters[name]): name for name in plan if name in parameters}
    for name, value in parameters.items():
        primary = placed.get(id(value))
        if primary is not None and name not in plan:
            owner, _, slot = name.rpartition(".")
            planned_owner, _, planned_slot = primary.rpartition(".")
            if modules[owner] is not modules[planned_owner] or slot != planned_slot:
                raise ValueError(f"Native HF TP cannot split tied parameter alias {name!r}.")


@torch.inference_mode(False)
def _validate_parameter_geometry(
    module,
    name,
    style,
    mesh,
    full_name,
    aliases=None,
    *,
    allow_expert_axis=False,
    placed_inputs=None,
    check_installed=False,
):
    """Resolve the installed HF style on a storage-free logical parameter."""
    parameter = module._parameters[name]
    native = parameter.get_qtensor() if isinstance(parameter, QTensorWrapper) else None
    if native is not None:
        from modelopt.torch.quantization.repair_partition import _NATIVE_TP_CODECS

        if type(native) not in _NATIVE_TP_CODECS:
            raise ValueError("This packed codec needs its own native TP partitioner")
    shape = native.metadata["shape"] if native is not None else parameter.shape
    dtype = native.metadata["dtype"] if native is not None else parameter.dtype
    probe = copy.copy(module)
    probe._parameters = dict(module._parameters)
    probe._buffers = dict(module._buffers)
    probe._modules = dict(module._modules)
    probe._parameters[name] = torch.nn.Parameter(
        torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False
    )
    style.validate_param(probe, name, mesh, parameter_name=full_name)
    style.shard_param(probe, name, mesh)
    sharded = probe._parameters[name]
    if check_installed:
        expected = sharded.placements[0] if isinstance(sharded, DTensor) else Replicate()
        actual = Replicate()
        if isinstance(parameter, DTensor):
            axis = mesh.mesh_dim_names[0]
            if axis in (parameter.device_mesh.mesh_dim_names or ()):
                installed_mesh = parameter.device_mesh[axis]
                _validate_axis_order(installed_mesh)
                actual = parameter.placements[parameter.device_mesh.mesh_dim_names.index(axis)]
                if not torch.equal(installed_mesh.mesh, mesh.mesh):
                    raise ValueError("Adopted parameter mesh differs from its resolved plan")
        if actual != expected:
            raise ValueError(
                f"Resolved plan disagrees with installed TP/EP placement for {full_name}"
            )
        return
    if not isinstance(sharded, DTensor):
        return
    bindings = {
        weight: (quantizers, inputs)
        for weight, quantizers, inputs in quantized_weight_bindings(module)
    }
    if name not in bindings:
        return
    view = native_tp_weight_view(
        name, shape, sharded.placements[0], mesh, allow_expert_axis=allow_expert_axis
    )
    if view is None:
        return
    validate_tp_output_quantizer(
        getattr(module, "output_quantizer", None),
        view,
        has_bias=getattr(module, "bias", None) is not None,
    )
    quantizers_name, input_name = bindings[name]
    container = getattr(module, quantizers_name)
    members = (
        list(container)
        if isinstance(container, (SequentialQuantizer, torch.nn.ModuleList))
        else [container]
    )
    for index, quantizer in enumerate(members):
        if not isinstance(quantizer, TensorQuantizer):
            raise ValueError("Composite TP weights require an explicit physical-view adapter.")
        if not quantizer.is_enabled and (
            quantizer.pre_quant_scale is not None
            or quantizer.rotate_is_enabled
            or quantizer.rotate_back_is_enabled
        ):
            raise ValueError(
                "Disabled TP weights with active transforms require a physical-view adapter."
            )
        if quantizer.is_enabled:
            if quantizer.backend not in (None, "ggml"):
                raise ValueError(f"Backend {quantizer.backend!r} requires a native TP partitioner.")
            validate_native_weight_partition(quantizer, view, packed=native is not None)
            if (
                getattr(quantizer, "_native_weight_meta", None) is not None
                and native is None
                and not parameter.is_meta
                and not isinstance(parameter, DTensor)
            ):
                source = parameter[index] if parameter.ndim == 3 and name != "weight" else parameter
                if get_pinned_native_weight(quantizer, source) is None:
                    raise ValueError("Pinned native source changed before partitioning.")
                native_weight_partition(quantizer, view, view.select(source))
            if aliases is not None:
                validate_tp_quantizer_aliases(quantizer, view, aliases, packed=native is not None)
    activation = getattr(module, input_name, None)
    plan_tp_input_quantizer_fields(
        activation, view, {} if aliases is None else aliases, metadata_only=True
    )
    if placed_inputs is not None:
        placed_inputs.add((id(module), input_name))
