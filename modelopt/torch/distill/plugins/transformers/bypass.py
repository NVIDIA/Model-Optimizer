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

"""ModelSpec-driven text-only Bypass on stable Transformers 5.23.x."""

import importlib
import inspect
import sys
import weakref
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version
from torch import nn

from modelopt.torch.models.specs import BypassSpec, get_spec
from modelopt.torch.quantization.nn import QuantModule, TensorQuantizer

from ..._bypass_capture import (
    BypassUnit,
    ModuleBypassAdapter,
    _valid_token_mask,
    has_iq_weights,
    validate_unit_ownership,
)
from .output_head import calibrating_head
from .packing import batch_documents, document_batches, empty_document_batch

__all__ = ["TransformersBypassAdapter"]


def _require_transformers():
    try:
        installed = Version(version("transformers"))
    except PackageNotFoundError as exc:
        raise ImportError("Transformers Bypass requires transformers~=5.23.0") from exc
    if installed.release[:2] != (5, 23) or installed.is_prerelease or installed.is_devrelease:
        raise ImportError(f"Transformers Bypass requires stable 5.23.x; found {installed}")


def _model_spec(model):
    config = getattr(model, "config", None)
    candidates = [getattr(config, "model_type", None)]
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        candidates.append(getattr(getter(), "model_type", None))
    for name in candidates:
        spec = get_spec(name) if isinstance(name, str) else None
        if spec is not None and spec.bypass_spec is not None:
            return spec.bypass_spec
    return BypassSpec()


def _dynamic_rope_prefixes(module):
    rope_type = getattr(module, "rope_type", None)
    items = rope_type.items() if isinstance(rope_type, dict) else [(None, rope_type)]
    return tuple(
        "" if layer_type is None else f"{layer_type}_"
        for layer_type, value in items
        if isinstance(value, str) and "dynamic" in value
    )


def _reset_dynamic_rope(modules):
    """Start each independent teacher forward from HF's initial dynamic-RoPE cache.

    HF grows dynamic frequencies past the cached length but keeps them for shorter
    sequences above the original limit, which would make targets depend on replay order.
    """
    for module in modules:
        for prefix in _dynamic_rope_prefixes(module):
            original = getattr(module, f"{prefix}original_inv_freq", None)
            limit = getattr(module, "original_max_seq_len", None)
            if original is None or getattr(module, f"{prefix}max_seq_len_cached", None) == limit:
                continue
            device = getattr(module, f"{prefix}inv_freq").device
            module.register_buffer(f"{prefix}inv_freq", original.to(device), persistent=False)
            setattr(module, f"{prefix}max_seq_len_cached", limit)


@contextmanager
def _independent_rope_deltas(model):
    """Hide mRoPE deltas that HF wrappers cache from an earlier multimodal forward.

    Without positions, an embeddings-only forward otherwise offsets text positions by
    another batch's deltas, which may not even match this batch size.
    """
    cached = [m for m in model.modules() if m.__dict__.get("rope_deltas") is not None]
    deltas = [m.rope_deltas for m in cached]
    for module in cached:
        module.rope_deltas = None
    try:
        yield
    finally:
        for module, value in zip(cached, deltas):
            module.rope_deltas = value


def _document_dependent_positions(model):
    config = getattr(model, "config", None)
    getter = getattr(config, "get_text_config", None)
    config = getter() if callable(getter) else config
    pending = [getattr(config, name, None) for name in ("rope_scaling", "rope_parameters")]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if value.get("rope_type", value.get("type")) in ("dynamic", "longrope"):
                return True
            pending.extend(value.values())
    return False


def _accepts_logits_to_keep(model):
    parameters = inspect.signature(model.forward).parameters
    if "logits_to_keep" in parameters:
        return True
    # Multimodal wrappers forward extra keyword arguments to their text task.
    inner = getattr(model, "language_model", None)
    return (
        isinstance(inner, nn.Module)
        and any(p.kind is p.VAR_KEYWORD for p in parameters.values())
        and _accepts_logits_to_keep(inner)
    )


class TransformersBypassAdapter(ModuleBypassAdapter):
    """Adopt native text decoders and caller-owned placement, without a family registry."""

    _checkpoint_dependencies = ("transformers",)

    def __init__(self, device_mesh=None):
        """Require the tested integration version only when this adapter is used."""
        _require_transformers()
        self.device_mesh = device_mesh
        self.context = None
        if device_mesh is not None:
            from ..._bypass_parallel import torch_mesh_context
            from .parallel import native_mesh_context

            self.context = (
                native_mesh_context(device_mesh)
                if callable(getattr(device_mesh, "get_mesh", None))
                else torch_mesh_context(device_mesh)
            )
        self.student = None
        self._native_context = False
        self._providers = weakref.WeakKeyDictionary()

    def _remember_tp_outputs(self, model, plan=None):
        if (
            self.context is None
            or self.context.tensor_mesh is None
            or self.context.tensor_mesh.size() == 1
        ):
            return
        from .parallel import _tp_output_layouts

        metadata = self.context.parallel_metadata.get(id(model))
        if metadata is None:
            metadata = getattr(model, "_modelopt_bypass_placement", {})
        if "tp_outputs" in metadata:
            return
        outputs = getattr(model, "_modelopt_bypass_tp_outputs", None)
        if outputs is None:
            if plan is None:
                plan = metadata.get("plans", {}).get("tp")
            if plan is None:
                if hasattr(model, "_modelopt_bypass_torch_mesh"):
                    raise ValueError(
                        "Prepared native HF model lacks retained TP output declarations"
                    )
                return  # Unplaced teachers have no applied native output declaration.
            outputs = _tp_output_layouts(model, plan)
        # Runtime-only facts describe the applied plan, never subsequently edited rules.
        self.context.parallel_metadata[id(model)] = {**metadata, "tp_outputs": outputs}
        model._modelopt_bypass_tp_outputs = outputs

    def parallelize(self, model, *, initialize=None):
        """Stage native fields before caller-owned HF TP/EP/FSDP, or validate adoption.

        ``initialize`` loads weights after native placement. If it fails or changes a placed
        parameter, every rank refuses; rebuild the model before retrying.
        """
        if self.context is None:
            raise ValueError("parallelize requires the caller's actual device_mesh")
        if self.context.mesh_manager is not None:
            from .parallel import parallelize_native_transformers

            parallelize_native_transformers(model, self.context, initialize=initialize)
            self._remember_tp_outputs(model)
            return model
        from ..._bypass_parallel import _size, prepare_quantizer_partitions
        from .parallel import (
            _synchronize_placement_state,
            _synchronize_validation,
            apply_hf_tensor_parallelism,
            validate_hf_tensor_parallelism,
        )

        prepared = hasattr(model, "_modelopt_bypass_torch_mesh")
        _synchronize_placement_state(self.context, prepared)
        error, tp_plan = None, None
        try:
            if initialize is not None:
                raise ValueError("Native initialization callbacks require TransformersDeviceMesh")
            if prepared and model._modelopt_bypass_torch_mesh is not self.device_mesh:
                raise ValueError("Prepared Torch models must use their exact caller-owned mesh")
            if _size(self.context.pipeline_mesh) > 1:
                raise ValueError("Native PP requires a validated family transport")
            if _size(self.context.tensor_mesh) > 1:
                if prepared:
                    if not hasattr(model, "_modelopt_bypass_tp_outputs"):
                        raise ValueError(
                            "Prepared native HF model lacks retained TP output declarations"
                        )
                else:
                    tp_plan = validate_hf_tensor_parallelism(model, self.context.tensor_mesh)

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        _synchronize_validation(self.context, error)
        if _size(self.context.tensor_mesh) > 1 and not prepared:
            assert tp_plan is not None
            from modelopt.torch.quantization.repair_partition import prepare_packed_weights_for_tp

            _synchronize_placement_state(self.context, tuple(tp_plan.items()))
            packed = prepare_packed_weights_for_tp(
                model, synchronize=lambda error: _synchronize_validation(self.context, error)
            )
            apply_hf_tensor_parallelism(model, self.context.tensor_mesh, tp_plan)

            prepare_quantizer_partitions(model, self.context)
            model._modelopt_bypass_torch_metadata = {"packed": packed, "plans": {"tp": tp_plan}}
        if hasattr(model, "_modelopt_bypass_torch_metadata"):
            self.context.parallel_metadata[id(model)] = model._modelopt_bypass_torch_metadata
        model._modelopt_bypass_torch_mesh = self.device_mesh
        self._remember_tp_outputs(model, tp_plan)
        from .functional_fsdp import install_functional_fsdp_calls

        install_functional_fsdp_calls(
            model, synchronize=lambda error: _synchronize_validation(self.context, error)
        )
        return model

    def adopt(self, model):
        """Collectively validate realized placement without installing another set of hooks."""
        if self.context is None:
            return
        from .parallel import _synchronize_validation

        error = None
        if self.context.mesh_manager is not None:
            if not getattr(model, "_mesh_manager", None) and self.context.device_mesh.size() > 1:
                error = "Prepare IQ placement with TransformersBypassAdapter.parallelize first"
        elif getattr(model, "_modelopt_bypass_torch_mesh", None) is not self.device_mesh and (
            hasattr(model, "_modelopt_bypass_torch_mesh") or self.context.device_mesh.size() > 1
        ):
            error = "Already placed Torch models must use their exact caller-owned mesh"
        _synchronize_validation(self.context, error)
        if self.context.mesh_manager is not None:
            self.parallelize(model)
        else:
            from .functional_fsdp import install_functional_fsdp_calls

            install_functional_fsdp_calls(
                model, synchronize=lambda error: _synchronize_validation(self.context, error)
            )

    def _provider(self, model):
        spec = _model_spec(model)
        if spec.adapter_path is None:
            return None
        if model not in self._providers:
            module, _, attribute = spec.adapter_path.rpartition(".")
            self._providers[model] = getattr(importlib.import_module(module), attribute)()
        return self._providers[model]

    def _decoder(self, model):
        """Follow HF ``get_decoder()`` to the text decoder that owns the layer container."""
        decoder = model
        while not isinstance(getattr(decoder, "layers", None), (nn.ModuleList, nn.ModuleDict)):
            getter = getattr(decoder, "get_decoder", None)
            inner = getter() if callable(getter) else None
            if not isinstance(inner, nn.Module) or inner is decoder:
                raise ValueError("No text decoder found; select exact Bypass modules")
            decoder = inner
        return decoder

    def _decoder_layers(self, model):
        return self._decoder(model).layers

    def _layers(self, model):
        layers = self._decoder_layers(model)
        names = {id(module): name for name, module in model.named_modules()}
        items = layers.items() if isinstance(layers, nn.ModuleDict) else enumerate(layers)
        return [(int(index), names[id(module)], module) for index, module in items]

    def _selected_paths(self, model, config, *, quantized_only=True):
        try:
            layers = self._layers(model)
        except ValueError:
            if config.modules is None or config.layer_indices is not None:
                raise
            layers = None
        selected = config.layer_indices
        if selected is not None:
            available = {index for index, _, _ in layers}
            if (
                not selected
                or len(selected) != len(set(selected))
                or not set(selected).issubset(available)
            ):
                raise ValueError(
                    "layer_indices must select distinct existing logical decoder positions"
                )
        paths = config.modules
        if paths is None:
            roles, provider = _model_spec(model).feedforward_names, self._provider(model)
            paths = []
            for index, path, block in layers:
                if selected is not None and index not in selected:
                    continue
                attributes = (
                    provider.unit_attributes(block)
                    if provider is not None and hasattr(provider, "unit_attributes")
                    else roles
                )
                for name in attributes:
                    child = block._modules.get(name)
                    if child is not None and (not quantized_only or has_iq_weights(child)):
                        paths.append(path + "." + name)
            paths = [
                path
                for path in paths
                if not any(path.startswith(parent + ".") for parent in paths if parent != path)
            ]
        elif selected is not None:
            for path in paths:
                model.get_submodule(path)
            positions = {
                path: next(
                    (
                        index
                        for index, block, _ in layers
                        if path == block or path.startswith(block + ".")
                    ),
                    None,
                )
                for path in paths
            }
            paths = [path for path in paths if positions[path] in selected]
        if not paths:
            raise ValueError("Bypass selectors produced no eligible text boundaries")
        return layers, paths

    def weight_patterns(self, model, config=None):
        """Derive ordinary ModelOpt PTQ weight globs from the same selected boundaries.

        Call before PTQ to configure the weights that Bypass will later repair.
        ``config`` accepts the same module/layer selectors as :func:`bypass`;
        routing gates are excluded and weights need not already be quantized.
        Each returned glob can be used as a ``quantizer_name`` in the ordinary
        ModelOpt ``quant_cfg`` list. The stacked tutorial uses this contract.
        """
        from modelopt.torch.quantization.repair import _router_modules

        from ...config import BypassConfig

        config = config if isinstance(config, BypassConfig) else BypassConfig(**(config or {}))
        _, paths = self._selected_paths(model, config, quantized_only=False)
        patterns = []
        root_routers = _router_modules(model)
        for path in paths:
            owner = model.get_submodule(path)
            if owner in root_routers:
                continue
            routers = {
                relative for relative, child in owner.named_modules() if child in root_routers
            }
            # fnmatch's '*' crosses module separators; ancestor globs can re-enable routers.
            for relative, module in owner.named_modules():
                if any(
                    not relative
                    or relative == router
                    or relative.startswith(router + ".")
                    or router.startswith(relative + ".")
                    for router in routers
                ):
                    continue
                if any(parameter.ndim >= 2 for parameter in module.parameters(recurse=False)):
                    patterns.append(".".join(filter(None, (path, relative, "*weight_quantizer*"))))
        return list(dict.fromkeys(patterns))

    def resolve_units(self, student, teacher, config):
        """Select dense/MoE owners and map their exact logical positions to the teacher."""
        for model in (student, teacher):
            self._remember_tp_outputs(model)
        self.student = student
        layers, paths = self._selected_paths(student, config)
        positions = {
            path: next(
                (
                    (index, block)
                    for index, block, _ in layers or ()
                    if path == block or path.startswith(block + ".")
                ),
                None,
            )
            for path in paths
        }
        targets = {}
        # Paths outside decoder layers, such as an untied head, keep their own name.
        if any(positions.values()):
            for index, path, _ in self._layers(teacher):
                if index in targets:
                    raise ValueError("Teacher decoder layers map to duplicate logical positions")
                targets[index] = path
        units = []
        for path in paths:
            target, position = path, positions[path]
            if position is not None:
                index, block = position
                if index not in targets:
                    raise ValueError("Teacher is missing a selected logical decoder position")
                target = targets[index] + path[len(block) :]
            units.append(BypassUnit(path, path, target))
        validate_unit_ownership(student, teacher, units)
        return units

    def _batch_with_validity(self, batch):
        documents = batch.get("_packed_seq_ids") if isinstance(batch, dict) else None
        if documents is None:
            return batch
        tokens = batch.get("input_ids")
        if (
            not isinstance(documents, torch.Tensor)
            or not isinstance(tokens, torch.Tensor)
            or documents.shape != tokens.shape
            or documents.ndim != 2
            or documents.is_floating_point()
            or documents.is_complex()
            or bool((documents < 0).any())
        ):
            raise ValueError("Packed document IDs must be nonnegative integers matching input_ids")
        if batch.get("valid_mask") is not None or batch.get("loss_mask") is not None:
            return batch
        # This HF-owned convention defines zero as padding, independently of 4D attention;
        # a 2D attention mask still marks padding inside documents.
        valid = documents.ne(0)
        attention = batch.get("attention_mask")
        if isinstance(attention, torch.Tensor) and attention.ndim == 2:
            valid = valid & attention.bool()
        return {**batch, "valid_mask": valid}

    def validate_batch(self, batch, config):
        """Establish HF-owned packed validity before generic budget/mask preflight."""
        if not isinstance(batch, dict):
            raise ValueError("Transformers Bypass requires dict batches")
        self._validate_text_batch(batch)
        super().validate_batch(self._batch_with_validity(batch), config)
        positions = batch.get("position_ids")
        if isinstance(positions, torch.Tensor) and positions.ndim == 3:
            inputs = batch.get("input_ids")
            if inputs is None:
                inputs = batch.get("inputs_embeds")
            if (
                not isinstance(inputs, torch.Tensor)
                or positions.shape[1] not in (1, inputs.shape[0])
                or positions.shape[2] != inputs.shape[1]
            ):
                raise ValueError("mRoPE positions must have [axes,batch|1,sequence] shape")

    def microbatches(self, batch, size):
        """Preserve [RoPE axes,batch,sequence] wrapper positions when slicing samples."""
        batch = self._batch_with_validity(batch)
        positions = batch.get("position_ids") if isinstance(batch, dict) else None
        if not isinstance(positions, torch.Tensor) or positions.ndim != 3:
            yield from super().microbatches(batch, size)
            return
        inputs = batch.get("input_ids")
        if inputs is None:
            inputs = batch.get("inputs_embeds")
        if (
            not isinstance(inputs, torch.Tensor)
            or positions.shape[1] not in (1, inputs.shape[0])
            or positions.shape[2] != inputs.shape[1]
        ):
            raise ValueError("mRoPE positions must have [axes,batch|1,sequence] shape")
        rest = {k: v for k, v in batch.items() if k != "position_ids"}
        for index, microbatch in enumerate(super().microbatches(rest, size)):
            # A singleton batch row is shared by every sample, as in HF broadcasting.
            yield {
                **microbatch,
                "position_ids": positions
                if positions.shape[1] == 1
                else positions[:, index * size : (index + 1) * size],
            }

    def capture(self, unit, args, kwargs, output, batch):
        """Align token masks for a native expert container that flattens token axes."""
        record = super().capture(unit, args, kwargs, output, batch)
        mask = record.valid_mask
        if mask is not None and record.target.ndim == 2 and record.target.shape[0] == mask.numel():
            record = replace(record, valid_mask=mask.flatten(), token_shape=tuple(mask.shape))
        return record

    def _validate_text_batch(self, batch):
        attention = batch.get("attention_mask")
        if (
            isinstance(attention, torch.Tensor)
            and attention.ndim == 2
            and attention.is_floating_point()
        ):
            raise ValueError(
                "A 2D attention mask must be Boolean or integer; use 4D for floating additive bias."
            )
        if any(
            batch.get(name) is not None
            for name in ("past_key_values", "past_key_value", "cache_params")
        ):
            raise ValueError("Independent Bypass batches cannot consume generation caches")
        if any(
            batch.get(name) is not None
            for name in ("pixel_values", "pixel_values_videos", "input_features", "audio_values")
        ) or batch.get("mm_encoder_outputs"):
            raise ValueError("Transformers Bypass currently supports text-only inputs")

    def prepare_batch(self, model, batch):
        """Convert compact document IDs into an HF block-causal attention mask."""
        self._validate_text_batch(batch)
        result = {
            key: value
            for key, value in batch.items()
            if key
            not in (
                "valid_mask",
                "_packed_seq_ids",
                "labels",
                "loss_mask",
                "sample_ids",
                "document_ids",
            )
        }
        attention = result.get("attention_mask")
        if (
            isinstance(attention, torch.Tensor)
            and attention.ndim == 4
            and not (attention.dtype == torch.bool or attention.is_floating_point())
        ):
            raise ValueError("A 4D attention mask must be Boolean or floating additive bias.")
        config = getattr(model, "config", None)
        if config is not None and callable(getattr(config, "get_text_config", None)):
            config = config.get_text_config()
        if (
            isinstance(attention, torch.Tensor)
            and attention.ndim == 4
            and attention.dtype == torch.bool
            and getattr(config, "_attn_implementation", None) == "eager"
        ):
            if not bool(attention.any(dim=-1).all()):
                raise ValueError(
                    "Fully masked Boolean query rows require an SDPA attention backend."
                )
            dtype = next(model.parameters()).dtype
            dtype = dtype if dtype.is_floating_point else torch.float32
            attention = torch.zeros_like(attention, dtype=dtype).masked_fill_(
                ~attention, torch.finfo(dtype).min
            )
            result["attention_mask"] = attention
        documents = batch.get("_packed_seq_ids")
        if isinstance(documents, torch.Tensor):
            if documents.ndim != 2 or documents.shape != batch["input_ids"].shape:
                raise ValueError("Packed document IDs must match [batch, sequence] token IDs.")
            attention = result.get("attention_mask")
            if bool((documents > 1).any()) or (
                isinstance(attention, torch.Tensor) and attention.ndim == 4
            ):
                if getattr(config, "_attn_implementation", None) not in (None, "eager", "sdpa"):
                    raise ValueError("This attention backend cannot consume packed block masks.")
                allowed = documents[:, None, :, None] == documents[:, None, None, :]
                allowed.tril_()
                allowed.logical_and_(documents[:, None, :, None].gt(0))
                if isinstance(attention, torch.Tensor):
                    if attention.ndim == 2:
                        allowed.logical_and_(attention[:, None, None, :].bool())
                    elif attention.ndim == 4 and attention.dtype == torch.bool:
                        if torch.broadcast_shapes(allowed.shape, attention.shape) == allowed.shape:
                            allowed.logical_and_(attention)
                        else:
                            allowed = allowed & attention
                    elif attention.ndim != 4:
                        raise ValueError("Packed attention masks must have two or four dimensions.")
                # HF eager attention adds its mask to scores; a Boolean mask
                # would add zeros/ones rather than exclude document boundaries.
                if (
                    isinstance(attention, torch.Tensor)
                    and attention.ndim == 4
                    and attention.is_floating_point()
                ):
                    shape = torch.broadcast_shapes(attention.shape, allowed.shape)
                    additive = attention.expand(shape).clone()
                    disallowed = (
                        allowed.logical_not_() if shape == allowed.shape else ~allowed.expand(shape)
                    )
                    # Retain stronger -inf masks and NaN propagation from the supplied bias.
                    disallowed.logical_and_(additive >= torch.finfo(additive.dtype).min)
                else:
                    dtype = next(model.parameters()).dtype
                    dtype = dtype if dtype.is_floating_point else torch.float32
                    additive = torch.zeros(allowed.shape, device=documents.device, dtype=dtype)
                    # Caller-masked keys use the same finite minimum: an all -inf padded row
                    # can make SDPA kernels emit NaN that zero weights do not remove.
                    disallowed = allowed.logical_not_()
                result["attention_mask"] = additive.masked_fill_(
                    disallowed, torch.finfo(additive.dtype).min
                )
                # Both backends add the bias to scores: a valid query left without any key
                # after the document intersection would attend to forbidden future tokens.
                if (
                    isinstance(attention, torch.Tensor)
                    and attention.ndim == 4
                    and bool(
                        additive.gt(torch.finfo(additive.dtype).min)
                        .any(dim=-1)
                        .logical_not_()
                        .logical_and_(documents[:, None, :].gt(0))
                        .any()
                    )
                ):
                    raise ValueError("Packed attention leaves a valid query without keys")
            else:
                result["attention_mask"] = documents.ne(0) & (
                    attention.bool() if isinstance(attention, torch.Tensor) else True
                )
        return result

    def _batch_documents(self, model):
        if model is None or not _model_spec(model).batch_packed_documents:
            return False
        # Unknown activation transforms or dynamic position scaling may couple rows.
        # PTQ converts modules in place; inspect live quantizer state on every owner.
        owners = tuple(model.modules())
        quantizers = {
            id(module): module for module in owners if isinstance(module, TensorQuantizer)
        }
        weights = set()
        for module in owners:
            if isinstance(module, QuantModule):
                weights.update(
                    id(quantizer)
                    for container in module.iter_weight_quantizers_for_calibration()
                    for quantizer in container.modules()
                )
                quantizers.update(
                    (id(child), child)
                    for child in module.modules()
                    if isinstance(child, TensorQuantizer)
                )
        if any(
            identity not in weights and quantizer.is_enabled
            for identity, quantizer in quantizers.items()
        ):
            return False
        return not _document_dependent_positions(model)

    def forward_teacher(self, teacher, args, kwargs):
        """Run the native text task, retaining outer hooks for wrapped text models."""
        target = getattr(teacher, "thinker", teacher)
        if target is teacher:
            return super().forward_teacher(teacher, args, kwargs)
        # Accelerate's instance wrapper calls `_old_forward`; redirect that to keep its hooks.
        name = (
            "_old_forward"
            if hasattr(teacher, "_hf_hook") and "_old_forward" in teacher.__dict__
            else "forward"
        )
        had_override, previous = name in teacher.__dict__, teacher.__dict__.get(name)
        if "use_cache" in inspect.signature(target.forward).parameters:
            kwargs = {**kwargs, "use_cache": False}
        setattr(teacher, name, lambda *args, **kwargs: target(*args, **kwargs))
        try:
            return super().forward_teacher(teacher, args, kwargs)
        finally:
            if had_override:
                setattr(teacher, name, previous)
            else:
                delattr(teacher, name)

    def _logits_to_keep(self, teacher, units):
        """Skip unused vocabulary logits unless a selected boundary observes the task head."""
        if not _accepts_logits_to_keep(getattr(teacher, "thinker", teacher)) or (
            # A unit-free forward may be a PTQ loop that calibrates the head on every token.
            not units and calibrating_head(teacher)
        ):
            return {}
        try:
            inside = {id(module) for module in self._decoder(teacher).modules()}
        except ValueError:
            # Without a decoder no boundary is provably decoder-only: keep every token's logits.
            return {"logits_to_keep": 0}
        # An observed head needs every token's logits, whatever the batch requested.
        if any(id(teacher.get_submodule(unit.teacher_path)) not in inside for unit in units):
            return {"logits_to_keep": 0}
        return {"logits_to_keep": 1}

    def _synchronize_error(self, error):
        from ..._bypass_parallel import _synchronize_error

        _synchronize_error(self.context, error)

    def _attentions(self, model):
        """Each decoder block's ``self_attn`` child for native CP, or ``()`` if one is missing."""
        if not _model_spec(model).causal_context_parallel:
            return ()
        try:
            layers = self._decoder_layers(model)
        except ValueError:
            return ()
        blocks = layers.values() if isinstance(layers, nn.ModuleDict) else layers
        children = tuple(block._modules.get("self_attn") for block in blocks)
        return children if children and all(isinstance(c, nn.Module) for c in children) else ()

    def _cp_inputs(self, teacher, batch):
        # Generic adapter imports must remain usable without the optional HF extra.
        from torch.nn.attention import SDPBackend

        from modelopt.torch.quantization.plugins import huggingface as hf_quantization
        from modelopt.torch.quantization.repair_partition import requires_full_context_activations

        from .context_parallel import _ring_sdpa_backends

        backends = _ring_sdpa_backends()
        models = [model for model in (teacher, self.student) if model is not None]
        for model in models:
            attentions = self._attentions(model)
            if not attentions:
                raise ValueError(
                    "Native CP requires self_attn on every declared text decoder block"
                )
            config = model.config.get_text_config()
            if (
                inspect.getattr_static(model, "supports_context_parallel", None) is None
                or not model.supports_context_parallel
                or config._attn_implementation != "sdpa"
                or not getattr(config, "is_causal", True)
                or any(not getattr(attention, "is_causal", True) for attention in attentions)
                or not backends
                # Ring scopes disable math; FlashAttention alone cannot run heads above 256.
                or (
                    backends == [SDPBackend.FLASH_ATTENTION]
                    and (
                        getattr(config, "head_dim", None)
                        or config.hidden_size // config.num_attention_heads
                    )
                    > 256
                )
                or any(
                    parameter.dtype not in (torch.float16, torch.bfloat16)
                    for attention in attentions
                    for parameter in attention.parameters()
                    if parameter.is_floating_point()
                )
                or requires_full_context_activations(model)
                or _document_dependent_positions(model)
                # Fused P-QDQ attention bypasses the SDPA interface intercepted by native CP.
                or any(
                    isinstance(module, hf_quantization._QuantAttention)
                    and module.p_bmm_quantizer.is_enabled
                    and module.p_bmm_quantizer._if_quant
                    and (
                        module._p_qdq_mode() is not None
                        or module.use_kitchen
                        or (
                            getattr(hf_quantization, "kitchen", None) is not None
                            and module.kitchen_attn_fn is None
                        )
                    )
                    for module in attentions
                )
            ):
                raise ValueError("This model requires faithful full-context execution")
        supported = {
            "input_ids",
            "attention_mask",
            "position_ids",
            "valid_mask",
            "_packed_seq_ids",
            "use_cache",
            "labels",
            "loss_mask",
            "sample_ids",
            "document_ids",
        }
        if any(key not in supported and value is not None for key, value in batch.items()):
            raise ValueError("Native CP cannot discard model-specific inputs")
        if batch.get("use_cache"):
            # The sharded forward never builds a cache; the replicated route honors the request.
            raise ValueError("Native CP cannot run with a KV cache")
        tokens = batch["input_ids"]
        if tokens.ndim != 2:
            raise ValueError("Native CP needs [batch, sequence] tokens")
        positions = batch.get("position_ids")
        for name in ("attention_mask", "valid_mask", "_packed_seq_ids"):
            value = batch.get(name)
            if value is not None and (
                not isinstance(value, torch.Tensor)
                or value.shape != tokens.shape
                or not bool(value.eq(1).all())
            ):
                raise ValueError("Native CP requires unpadded single-document causal rows")
        if batch.get("loss_mask") is not None:
            validity = _valid_token_mask(batch)
            if validity.shape != tokens.shape or not bool(validity.all()):
                raise ValueError("Native CP requires all-valid loss tokens")
        if positions is not None and (
            positions.shape != tokens.shape
            or bool((positions[:, 1:] - positions[:, :-1] != 1).any())
        ):
            raise ValueError("Native CP cannot discard position resets or mRoPE axes")
        if positions is None:
            positions = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
        return tokens, positions

    @staticmethod
    def _causal_attention(module, args, kwargs):
        return args, {**kwargs, "attention_mask": None, "is_causal": True}

    @contextmanager
    def _native_attention_stack(self):
        stack = ExitStack()
        try:
            yield stack
        finally:
            primary = sys.exc_info()
            error = None
            try:
                stack.__exit__(*primary)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            try:
                self._synchronize_error(error)
            except ValueError as exc:
                if primary[1] is None:
                    raise
                primary[1].add_note(f"Native CP teardown also failed: {exc}")

    def _document_teacher(self, teacher, units, document, consume, logits=None):
        from ..._bypass_parallel import _all_rank_max, _size
        from .context_parallel import (
            CPSequenceLayout,
            _native_attention_api,
            _NativeCPUnavailableError,
        )

        cp = None if self.context is None else self.context.context_mesh
        native, inputs, error = False, None, None
        if _size(cp) > 1:
            try:
                _native_attention_api()
                inputs = self._cp_inputs(teacher, document)
                native = True
            except (ValueError, _NativeCPUnavailableError):
                pass
            except Exception as exc:
                if self.context.device_mesh.size() == 1:
                    raise
                error = f"{type(exc).__name__}: {exc}"
            failed, replicated = _all_rank_max(self.context, [int(error is not None), -int(native)])
            if failed:
                self._synchronize_error(error)
            native = replicated == -1
        if not native:
            prepared, error = None, None
            try:
                prepared = {
                    **self.prepare_batch(teacher, document),
                    **(self._logits_to_keep(teacher, units) if logits is None else logits),
                    "valid_mask": _valid_token_mask(document),
                }
            except Exception as exc:
                if self.context is None or self.context.device_mesh.size() == 1:
                    raise
                error = f"{type(exc).__name__}: {exc}"
            self._synchronize_error(error)
            return super().teacher_microbatch(teacher, units, prepared, consume)
        assert inputs is not None
        tokens, positions = inputs
        with self._native_attention_stack() as stack:
            error = None
            try:
                layout = CPSequenceLayout(cp, tokens.shape[1], device=tokens.device)
                batch = {
                    "input_ids": layout.shard(tokens, 1),
                    "position_ids": layout.shard(positions, 1),
                    "valid_mask": layout.shard(torch.ones_like(tokens, dtype=torch.bool), 1),
                    "use_cache": False,
                    **(self._logits_to_keep(teacher, units) if logits is None else logits),
                }
                # Head-tail positions contain gaps that HF otherwise mistakes for
                # packed documents, allocating a dense mask before native CP discards it.
                batch["attention_mask"] = torch.ones_like(batch["input_ids"], dtype=torch.bool)
                for model in (teacher, self.student):
                    if model is not None:
                        for attention in self._attentions(model):
                            handle = attention.register_forward_pre_hook(
                                self._causal_attention, with_kwargs=True
                            )
                            stack.callback(handle.remove)
                stack.enter_context(layout.attention())
            except Exception as exc:
                if self.context.device_mesh.size() == 1:
                    raise
                error = f"{type(exc).__name__}: {exc}"
            self._synchronize_error(error)
            self._native_context = True
            try:
                return super().teacher_microbatch(teacher, units, batch, consume)
            finally:
                self._native_context = False

    def teacher_microbatch(self, teacher, units, batch, consume):
        """Keep document recurrence faithful and match every rank's forward schedule."""
        from ..._bypass_parallel import _all_rank_max

        documents, rope, logits, error = [], [], {}, None
        try:
            batch = self._batch_with_validity(batch)
            self._validate_text_batch(batch)
            documents = document_batches(batch)
            if isinstance(batch.get("input_ids"), torch.Tensor) and all(
                self._batch_documents(model) for model in (teacher, self.student)
            ):
                documents = batch_documents(documents, batch["input_ids"].numel())
            rope = [module for module in teacher.modules() if _dynamic_rope_prefixes(module)]
            logits = self._logits_to_keep(teacher, units)
        except Exception as exc:
            if self.context is None or self.context.device_mesh.size() == 1:
                raise
            error = f"{type(exc).__name__}: {exc}"
        self._synchronize_error(error)
        slots = _all_rank_max(self.context, len(documents))
        with _independent_rope_deltas(teacher):
            for index in range(slots):
                document, error = None, None
                try:
                    document = (
                        documents[index]
                        if index < len(documents)
                        else empty_document_batch(documents[0] if documents else batch)
                    )
                    _reset_dynamic_rope(rope)
                except Exception as exc:
                    if self.context is None or self.context.device_mesh.size() == 1:
                        raise
                    error = f"{type(exc).__name__}: {exc}"
                self._synchronize_error(error)
                self._document_teacher(teacher, units, document, consume, logits)
