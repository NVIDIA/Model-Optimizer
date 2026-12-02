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

"""Internal native IQ repair adapters for :func:`modelopt.torch.distill.bypass`."""

import traceback
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import chain, islice
from types import MethodType

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from .ggml.registry import IQ_FORMAT_REGISTRY
from .nn import QuantModule, SequentialQuantizer, TensorQuantizer
from .repair_formats import IQScaleState
from .utils.core_utils import (
    _fsdp2_persistent_parameters,
    _storage_byte_span,
    _storage_overlap,
    _weight_quantizer_owners,
    has_accelerate_offload,
)

__all__: list[str] = []


@dataclass(frozen=True)
class _WeightBinding:
    module: QuantModule
    index: int
    quantizer: TensorQuantizer
    name: str


@dataclass(frozen=True)
class IQRepairPlan:
    """Internal lazy bindings and caller flags; inspection does not slice FSDP parameters."""

    units: tuple[nn.Module, ...]
    bindings: tuple[tuple[_WeightBinding, ...], ...]
    parameter_flags: tuple[tuple[tuple[nn.Module, str, nn.Parameter, bool], ...], ...]
    calibration_flags: dict[TensorQuantizer, bool]
    gemm_flags: dict[nn.Module, tuple[bool, bool]]
    roots: tuple[nn.Module, ...]
    _layouts: dict = field(default_factory=dict, repr=False, compare=False)
    _users: dict = field(default_factory=dict, repr=False, compare=False)


def _resolved_weights(bindings, *, materialize=True):
    """Inspect all uses of written parameters inside the caller's native access scope."""
    modules = {}
    for binding in bindings:
        modules.setdefault(binding.module, {})[binding.index] = binding
    for module, selected in modules.items():
        containers = tuple(module.iter_weight_quantizers_for_calibration())
        owners = _weight_quantizer_owners(
            module, {id(b.quantizer) for b in selected.values()} | {id(q) for q in containers}
        )
        written = {owners[id(b.quantizer)] for b in selected.values()}
        relevant = {i for i, q in enumerate(containers) if owners[id(q)] in written}
        view_ranges = {}
        for name in written:
            parameter = module._parameters[name]
            if (
                isinstance(parameter, DTensor)
                and parameter.ndim > 2
                and parameter.shape[0] == getattr(module, "num_experts", None)
                and any(
                    placement.is_shard()
                    and placement.dim % parameter.ndim == 0
                    and parameter.device_mesh.size(mesh_dim) > 1
                    for mesh_dim, placement in enumerate(parameter.placements)
                )
            ):
                raise ValueError("Materialize globally indexed expert shards before IQ repair")
        remaining = relevant.copy()
        weights = (
            module.iter_weights_for_calibration()
            if materialize
            else ((None, q) for q in containers)
        )
        for index, (weight, container) in enumerate(islice(weights, max(relevant) + 1)):
            if container is not containers[index]:
                raise ValueError("The module's calibrated quantizers changed during IQ repair")
            remaining.discard(index)
            if index in selected:
                if _iq_quantizer(container) is not selected[index].quantizer:
                    raise ValueError(
                        f"The weight quantizer for {selected[index].name} changed after IQ repair planning"
                    )
            if materialize and index in relevant:
                weight = weight.to_local() if isinstance(weight, DTensor) else weight
                if weight.numel():
                    parameter = module._parameters[owners[id(container)]]
                    parameter = (
                        parameter.to_local() if isinstance(parameter, DTensor) else parameter
                    )
                    if weight.layout != torch.strided or parameter.layout != torch.strided:
                        raise ValueError("IQ repair requires strided views of written parameters")
                    span, backing = _storage_span(weight), _storage_span(parameter)
                    if (
                        not _is_dense(parameter)
                        or (index in selected and not _is_dense(weight))
                        or span is None
                        or backing is None
                        or span[0] != backing[0]
                        or not backing[1] <= span[1] <= span[2] <= backing[2]
                    ):
                        raise ValueError(
                            "IQ repair needs inspectable write-through views for all uses of "
                            f"{next(iter(selected.values())).name}"
                        )
                    view_ranges.setdefault(span[0], []).append((*span[1:], index in selected))
            if index in selected:
                yield selected[index], weight
        if remaining:
            raise ValueError("The module's calibrated weights changed after IQ repair planning")
        _validate_storage_ranges(view_ranges)


def _iq_quantizer(container):
    if isinstance(container, SequentialQuantizer):
        enabled = [q for q in container if q.is_enabled and q._if_quant]
        iq = [q for q in enabled if q.backend == "ggml" and q.num_bits in IQ_FORMAT_REGISTRY]
        if iq and (
            len(enabled) != 1
            or any(
                q.pre_quant_scale is not None or q.rotate_is_enabled
                for q in container
                if q is not iq[0]
            )
        ):
            raise ValueError("IQ Bypass requires an unambiguous native weight quantizer")
        return iq[0] if iq else None
    return (
        container
        if isinstance(container, TensorQuantizer)
        and container.is_enabled
        and container._if_quant
        and container.backend == "ggml"
        and container.num_bits in IQ_FORMAT_REGISTRY
        else None
    )


def _router_modules(root):
    # A feed-forward gate projection belongs to an expert; routing gates belong
    # directly to an MoE owner. Treat only the latter as frozen routers.
    return {
        child
        for module in root.modules()
        if any(hasattr(module, attr) for attr in ("experts", "routed_experts"))
        for name in ("router", "gate", "shared_expert_gate", "shared_experts_gate")
        if (router := module._modules.get(name)) is not None
        for child in router.modules()
    }


def _validate_quantizer(quantizer):
    if (
        not quantizer.fake_quant
        or getattr(quantizer, "_lsq", False)
        or quantizer.rotate_back_is_enabled
    ):
        raise ValueError("Finalize LSQ/rotate-back or compressed IQ state before Bypass")


def _storage_span(tensor):
    """Local storage interval; metadata inspection never gathers a DTensor."""
    if isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    try:
        return _storage_byte_span(tensor)
    except NotImplementedError as exc:
        # Sparse and other storage-less layouts: refuse rather than guess their ownership.
        raise ValueError("IQ repair cannot inspect physical storage for this layout") from exc


def _storage_spans(tensor):
    """Storage intervals of ``tensor``: at most one, since storage-less layouts are refused."""
    if (span := _storage_span(tensor)) is not None:
        yield span


def _is_dense(tensor):
    expected = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape, strict=True)):
        if size > 1:
            if stride != expected:
                return False
            expected *= size
    return True


def _validate_storage_ranges(storage_ranges):
    if _storage_overlap(storage_ranges) is not None:
        raise ValueError("Selected Bypass weights overlap physical storage")


def _validate_ownership(units, plans, *, write_units=None):
    publication_modules = {
        child
        for unit in (units if write_units is None else write_units)
        for child in unit.modules()
    }
    selected = {}
    for bindings in plans:
        for binding in bindings:
            selected.setdefault(binding.module, set()).add(id(binding.quantizer))
    seen_tensors, seen_slots = {}, {}
    quantizers = {identity for identities in selected.values() for identity in identities}
    seen_quantizers = set()
    storage_ranges = {}
    seen_modules = set()
    for unit in units:
        backings, slots = {}, {}
        if has_accelerate_offload(unit, include_suspended=True):
            # Import the optional adapter only for an initialized offload backing owner.
            from .plugins.accelerate import _offloaded_tensor_backings

            backings, slots = _offloaded_tensor_backings(unit)
        for _, module in unit.named_modules(remove_duplicate=False):
            seen_modules.add(module)
            if id(module) in quantizers:
                if id(module) in seen_quantizers:
                    raise ValueError("Selected Bypass quantizers are shared with another owner")
                seen_quantizers.add(id(module))
            owners = (
                set(_weight_quantizer_owners(module, selected[module]).values())
                if module in selected
                else set()
            )
            for name, tensor in chain(module._parameters.items(), module._buffers.items()):
                if tensor is None:
                    continue
                owner = (module, name)
                write = name in module._parameters and name in owners
                publishes = module in publication_modules
                for slot in slots.get(owner, ()):
                    previous = seen_slots.get(slot)
                    if previous is not None and previous[0] != owner and (publishes or previous[1]):
                        raise ValueError("Selected Bypass owners share an offload publication slot")
                    seen_slots[slot] = (owner, publishes or (previous is not None and previous[1]))
                # A resident execution value and its retained backing are one logical owner.
                # Inspect both, merging their intervals before comparing with other owners.
                representations = {
                    id(value): value for value in (tensor, backings.get(owner)) if value is not None
                }
                local_ranges = {}
                for identity, value in representations.items():
                    if identity in seen_tensors and (write or seen_tensors[identity]):
                        raise ValueError(
                            "Selected Bypass boundaries share physical weight ownership"
                        )
                    seen_tensors[identity] = write
                    for key, start, stop in _storage_spans(value):
                        local_ranges.setdefault(key, []).append((start, stop))
                for key, ranges in local_ranges.items():
                    merged = []
                    for start, stop in sorted(ranges):
                        if merged and start <= merged[-1][1]:
                            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
                        else:
                            merged.append((start, stop))
                    storage_ranges.setdefault(key, []).extend(
                        (start, stop, write) for start, stop in merged
                    )
    if selected.keys() - seen_modules:
        raise ValueError("The ownership root does not contain all selected Bypass modules")
    _validate_storage_ranges(storage_ranges)


def plan_iq_repair(units, *, root_model=None):
    """Plan units against every owner in the fixed logical ``root_model``.

    Native access may rematerialize views; callers must not change logical ownership.
    Include offload ancestors in ``root_model`` when access publishes their backing maps.
    """
    units = tuple(units)
    plans, seen_quantizers = [], set()
    roots = (root_model,) if root_model is not None else units
    routers = {module for root in roots for module in _router_modules(root)}
    for unit_index, unit in enumerate(units):
        bindings = []
        for path, module in unit.named_modules(remove_duplicate=False):
            eligible = isinstance(module, QuantModule) and module not in routers
            containers = module.iter_weight_quantizers_for_calibration() if eligible else ()
            for index, container in enumerate(containers):
                quantizer = _iq_quantizer(container)
                if quantizer is None:
                    continue
                if id(quantizer) in seen_quantizers:
                    raise ValueError("Selected Bypass boundaries share a weight quantizer")
                _validate_quantizer(quantizer)
                if hasattr(quantizer, "_local_repair_state"):
                    raise ValueError("An IQ repair operation is already active")
                seen_quantizers.add(id(quantizer))
                bindings.append(
                    _WeightBinding(module, index, quantizer, f"{unit_index}.{path}.{index}")
                )
        if not bindings:
            raise ValueError("A selected Bypass boundary has no enabled native IQ weights")
        plans.append(tuple(bindings))
    if not plans:
        raise ValueError("Bypass requires at least one eligible boundary")
    _validate_ownership(roots, plans, write_units=units)
    parameter_owners = {
        key: parameter
        for root in roots
        for key, parameter in _fsdp2_persistent_parameters(root).items()
    }
    flags = []
    for unit in units:
        unit_flags = []
        for module in unit.modules():
            for name, parameter in module.named_parameters(recurse=False, remove_duplicate=False):
                owner = parameter_owners.get((module, name), parameter)
                unit_flags.append((module, name, owner, owner.requires_grad))
        flags.append(tuple(unit_flags))
    # A frozen module may occur in several units with separate policies. Capture
    # its caller flags before any policy can replace them with temporary values.
    calibration_flags = {
        module: module._if_calib
        for unit in units
        for module in unit.modules()
        if isinstance(module, TensorQuantizer)
    }
    gemm_flags = {
        module: ("allow_real_quant_gemm" in module.__dict__, module.allow_real_quant_gemm)
        for unit in units
        for module in unit.modules()
        if hasattr(module, "allow_real_quant_gemm")
    }
    return IQRepairPlan(units, tuple(plans), tuple(flags), calibration_flags, gemm_flags, roots)


def _repair_fake_quantize(quantizer, inputs):
    return quantizer._local_repair_state(inputs)


def _describe_error(error):
    try:
        return f"{type(error).__name__}: {error}"
    except BaseException:
        # A user-defined exception cannot prevent its rank from entering the collective.
        return "IQ repair exception with unavailable diagnostic"


def _agree_on_error(error, synchronize_error):
    if synchronize_error is not None:
        try:
            synchronize_error(None if error is None else _describe_error(error))
        except BaseException as peer_error:
            if error is None:
                return peer_error
            if peer_error is not error:
                error.add_note(f"IQ repair failed across ranks: {_describe_error(peer_error)}")
    return error


class IQRepairPolicy:
    """Internal IQ adapter for one serial Bypass run over fixed logical model state.

    The runner owns the units until close; logical weights and quantizer settings
    must stay fixed. Native weight-access contexts may replace temporary views.
    Masters stay outside model checkpoints; Bypass checkpoints own training state.
    Packed payloads and scale masters stay on their preparation device. A commit
    retains host rollback weights for this policy's selected boundary until success.
    """

    def __init__(self):
        """Initialize an inactive, model-independent repair policy."""
        self.adapters = []
        self._flags = {}
        self._calibration_flags = {}
        self._gemm_flags = {}
        self._layouts = {}
        self._units = {}
        self._resources = {}
        self._pending_rollback: tuple | None = None

    def prepare(self, unit):
        """Prepare a standalone boundary; multiple boundaries must share one repair plan."""
        return self.prepare_plan(plan_iq_repair([unit]), 0)

    def prepare_plan(self, plan, index):
        """Materialize one unit and return only its masters inside its owner's onload scope."""
        unit = plan.units[index]
        bindings = plan.bindings[index]
        if any(hasattr(binding.quantizer, "_local_repair_state") for binding in bindings):
            raise ValueError("An IQ repair operation is already active")
        list(_resolved_weights(bindings, materialize=False))
        for binding in bindings:
            _validate_quantizer(binding.quantizer)
        _validate_ownership((unit,), (bindings,))
        fields = []
        try:
            self._units[unit] = None
            for resource in chain(
                unit.modules(), (parameter for _, _, parameter, _ in plan.parameter_flags[index])
            ):
                if resource not in self._resources:
                    plan._users.setdefault(resource, set()).add(self)
                    self._resources[resource] = plan
            for module, name, parameter, flag in plan.parameter_flags[index]:
                self._flags.setdefault((module, name), (parameter, flag))
                parameter.requires_grad_(False)
            unit.requires_grad_(False)
            for module in unit.modules():
                if isinstance(module, TensorQuantizer):
                    self._calibration_flags.setdefault(module, plan.calibration_flags[module])
                    self._layouts.setdefault(
                        module,
                        plan._layouts.setdefault(
                            module,
                            (
                                module._axis,
                                module._block_sizes,
                                getattr(module, "_consumed_block_sizes", None),
                                getattr(module._calibrator, "_axis", None),
                                {
                                    name: (hasattr(module, name), getattr(module, name, None))
                                    for name in (
                                        "_original_shape",
                                        "_block_reshape_size",
                                        "_padding",
                                        "_slices",
                                        "_amax_shape_for_export",
                                    )
                                },
                            ),
                        ),
                    )
                    module._local_repair_open = True
                    module._if_calib = False
                if hasattr(module, "allow_real_quant_gemm"):
                    self._gemm_flags.setdefault(module, plan.gemm_flags[module])
                    # Some packed forwards have no matching quantized-weight input backward.
                    # Native decode + differentiable linear retains the exact frozen operator.
                    module.allow_real_quant_gemm = False
            for binding, weight in _resolved_weights(bindings):
                quantizer = binding.quantizer
                had_override = "_fake_quantize" in quantizer.__dict__
                previous = quantizer.__dict__.get("_fake_quantize")
                captured = []

                def capture_prepared(inputs):
                    captured.append(inputs.detach())
                    return inputs

                quantizer._fake_quantize = capture_prepared
                try:
                    with torch.no_grad():
                        quantizer(weight)
                finally:
                    if had_override:
                        quantizer._fake_quantize = previous
                    else:
                        delattr(quantizer, "_fake_quantize")
                if len(captured) != 1:
                    raise ValueError("Close quantization cache scopes before preparing IQ Bypass")
                if captured[0].dtype != weight.dtype:
                    raise ValueError(
                        f"IQ preprocessing changes the weight dtype for {binding.name}; "
                        "native publication must preserve its dtype"
                    )
                state = IQScaleState(quantizer, captured[0], weight.shape)
                object.__setattr__(quantizer, "_local_repair_state", state)
                quantizer._local_repair_active = True
                quantizer._fake_quantize = MethodType(_repair_fake_quantize, quantizer)
                self.adapters.append((binding, state, had_override, previous))
                fields.extend(state.parameters())
        except BaseException:
            self.close()
            raise
        return fields

    @torch.no_grad()
    def project_(self):
        """Project prepared native fields after an optimizer update."""
        for _, state, _, _ in self.adapters:
            state.project_()

    @torch.no_grad()
    def finalize_(self, *, weight_access=None, synchronize_error=None):
        """Commit through the owner's context factory, restoring a failed writeback for retry.

        ``weight_access`` accepts ``writeback`` and ``rollback``. Every owner recovers tensor
        values by replaying this policy's CPU backups through a fresh writeback window.
        Synchronized recovery after failed entry may retain CPU copies of every managed
        disk-offloaded tensor in the owner's window, even without local backups. All
        ranks still enter matching recovery windows to preserve peer collective ordering.
        ``synchronize_error`` must raise on every rank if any rank reports an error. Owners
        must coordinate recoverable entry/staging failures before issuing more collectives.
        Coordination-resource allocation or backend collective failures invalidate this retry
        protocol: the owner factory must terminate the distributed job.
        If recovery itself fails, retry ``finalize_`` with the same owner before closing;
        the policy retains the originals and refuses to close until recovery succeeds.
        """
        access = (lambda **kwargs: nullcontext()) if weight_access is None else weight_access
        if self._pending_rollback is not None:
            self._restore_publication(access, synchronize_error)
        states = {binding: state for binding, state, _, _ in self.adapters}
        originals = {
            binding.quantizer: (
                binding.quantizer._buffers.copy(),
                binding.quantizer._non_persistent_buffers_set.copy(),
                binding.quantizer._quantizer_cache,
                binding.quantizer._enable_pre_quant_scale,
                binding.quantizer._rotate,
                {},
            )
            for binding in states
        }
        backups = {}
        offload_slots = {}
        native = {}
        error = None
        try:
            with access(writeback=True, rollback=True):
                buffer_maps = {quantizer: [] for quantizer in originals}
                roots = dict.fromkeys(
                    root for plan in self._resources.values() for root in plan.roots
                )
                for unit in roots:
                    if has_accelerate_offload(unit, include_suspended=True):
                        # Optional offload integration; retain key presence, never tensor copies.
                        from .plugins.accelerate import _offloaded_tensor_backings

                        _offloaded_tensor_backings(unit, buffer_maps=buffer_maps)
                for entries in buffer_maps.values():
                    for mapping, prefix in entries:
                        if id(mapping) not in offload_slots:
                            offload_slots[id(mapping)] = mapping, set(mapping), set()
                        offload_slots[id(mapping)][2].add(prefix)
                buffer_maps.clear()

                for binding, state in states.items():
                    _validate_quantizer(binding.quantizer)
                    if binding.quantizer.num_bits != state.name:
                        raise ValueError("The native IQ format changed during repair")
                _validate_ownership(self._units, (states,))
                # Onload replaces meta placeholders; retain those buffer values for replay.
                # Resident buffers remain available by reference; DTensors stay local to this rank.
                for quantizer, (original_buffers, *_, values) in originals.items():
                    values.update(
                        {
                            name: (buffer.to_local() if isinstance(buffer, DTensor) else buffer)
                            .detach()
                            .cpu()
                            for name, buffer in quantizer._buffers.items()
                            if buffer is not None
                            and not buffer.is_meta
                            and (original := original_buffers.get(name)) is not None
                            and original.is_meta
                        }
                    )
                native = {binding: state.native_payload() for binding, state in states.items()}
                # Validate custom expert slices before the first write; retain no views.
                for _, weight in _resolved_weights(states):
                    del weight
                for binding, weight in _resolved_weights(states):
                    try:
                        # Keep rollback weights on the host, never retain onloaded tensors.
                        backups[binding] = weight.to(device="cpu", copy=True)
                        states[binding].finalize_(binding.quantizer, weight, native=native[binding])
                    finally:
                        del weight
        except BaseException as exc:
            error = exc
            traceback.clear_frames(exc.__traceback__)
        error = _agree_on_error(error, synchronize_error)
        if error is None:
            self.close()
            return
        traceback.clear_frames(error.__traceback__)
        native.clear()
        self._pending_rollback = backups, originals, offload_slots
        try:
            self._restore_publication(access, synchronize_error)
        except BaseException as exc:
            error.add_note(f"IQ publication rollback failed: {_describe_error(exc)}")
            traceback.clear_frames(exc.__traceback__)
        states.clear()
        state = None
        raise error

    def _restore_publication(self, access, synchronize_error):
        assert self._pending_rollback is not None
        backups, originals, offload_slots = self._pending_rollback
        rollback_error = None
        for quantizer, (buffers, nonpersistent, cache, pre_scale, rotate, _) in originals.items():
            # Owner recovery can mutate live registrations before another transient failure.
            quantizer._buffers = buffers.copy()
            quantizer._non_persistent_buffers_set = nonpersistent.copy()
            quantizer._quantizer_cache = cache
            quantizer._enable_pre_quant_scale = pre_scale
            quantizer._rotate = rotate
        if backups or synchronize_error is not None:
            try:
                # Peers without a backup still enter the same owner collectives.
                with access(writeback=True, rollback=True):
                    # Native onload reads the last published maps, so restore buffers after it.
                    for quantizer, (*_, values) in originals.items():
                        for name, original in values.items():
                            target = quantizer._buffers[name]
                            try:
                                if target is None or target.is_meta:
                                    raise ValueError(
                                        "Recovery requires materialized quantizer buffers"
                                    )
                                if isinstance(target, DTensor):
                                    target = target.to_local()
                                target.copy_(original)
                            finally:
                                del target
                    for binding, weight in _resolved_weights(backups):
                        try:
                            weight.copy_(backups[binding])
                        finally:
                            del weight
                # A successful first publication may have added pin/source keys. Removing
                # their registrations alone does not remove those resident backing slots.
                for mapping, original_keys, prefixes in offload_slots.values():
                    for key in set(mapping) - original_keys:
                        if any(key.startswith(prefix) for prefix in prefixes):
                            del mapping[key]
            except BaseException as exc:
                rollback_error = exc
                traceback.clear_frames(exc.__traceback__)
        rollback_error = _agree_on_error(rollback_error, synchronize_error)
        if rollback_error is not None:
            traceback.clear_frames(rollback_error.__traceback__)
            raise rollback_error
        # Retain snapshots across failed recoveries, release only after every rank recovers.
        backups.clear()
        originals.clear()
        offload_slots.clear()
        self._pending_rollback = None

    def close(self):
        """Idempotently restore quantizers and caller gradient/calibration/GEMM flags."""
        if self._pending_rollback is not None:
            raise RuntimeError("Retry IQ finalization recovery before closing the policy")
        active = set()
        for resource, plan in self._resources.items():
            users = plan._users[resource]
            users.remove(self)
            if users:
                active.add(resource)
            else:
                del plan._users[resource]
        self._resources.clear()
        for binding, _, had_override, previous in self.adapters:
            quantizer = binding.quantizer
            if had_override:
                quantizer._fake_quantize = previous
            else:
                delattr(quantizer, "_fake_quantize")
            delattr(quantizer, "_local_repair_state")
            delattr(quantizer, "_local_repair_active")
        self.adapters.clear()
        for quantizer, flag in self._calibration_flags.items():
            if quantizer not in active:
                quantizer._if_calib = flag
        self._calibration_flags.clear()
        for module, (had_override, value) in self._gemm_flags.items():
            if module in active:
                continue
            if had_override or isinstance(
                getattr(type(module), "allow_real_quant_gemm", None), property
            ):
                module.allow_real_quant_gemm = value
            elif "allow_real_quant_gemm" in module.__dict__:
                delattr(module, "allow_real_quant_gemm")
        self._gemm_flags.clear()
        for quantizer, (axis, blocks, consumed, calibrator_axis, metadata) in self._layouts.items():
            if quantizer in active:
                continue
            quantizer._axis, quantizer._block_sizes = axis, blocks
            quantizer._consumed_block_sizes = consumed
            if quantizer._calibrator is not None:
                quantizer._calibrator._axis = calibrator_axis
            for name, (existed, value) in metadata.items():
                if existed:
                    setattr(quantizer, name, value)
                elif hasattr(quantizer, name):
                    delattr(quantizer, name)
            if "_local_repair_open" in quantizer.__dict__:
                delattr(quantizer, "_local_repair_open")
        self._layouts.clear()
        for (module, name), (original, flag) in self._flags.items():
            if original not in active:
                original.requires_grad_(flag)
                if (parameter := module._parameters.get(name)) is not None:
                    parameter.requires_grad_(flag)
        self._flags.clear()
        self._units.clear()
