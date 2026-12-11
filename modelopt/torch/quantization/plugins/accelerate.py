# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Quantization support for accelerate modified models."""

import inspect
import os
import warnings
from collections import OrderedDict, UserDict
from contextlib import contextmanager
from itertools import chain
from typing import TYPE_CHECKING, Any

import torch
import transformers
from accelerate import init_empty_weights, load_checkpoint_and_dispatch
from accelerate.utils import get_max_memory, infer_auto_device_map
from accelerate.utils.dataclasses import CustomDtype
from accelerate.utils.offload import OffloadedWeightsLoader, PrefixedDataset

import modelopt.torch.quantization as mtq

from ..nn import TensorQuantizer
from ..utils.core_utils import _iter_accelerate_offload_hooks

if TYPE_CHECKING:
    from accelerate.hooks import AlignDevicesHook

__all__ = ["init_quantized_weights"]


def _weights_map_and_prefix(align_hook):
    weights_map = align_hook.weights_map
    prefix = ""
    while type(weights_map) is PrefixedDataset:
        prefix = weights_map.prefix + prefix
        weights_map = weights_map.dataset
    return weights_map, prefix


def _resident_weights_map(weights_map):
    if type(weights_map) is OffloadedWeightsLoader:
        weights_map = weights_map.state_dict
    if type(weights_map) is UserDict:
        weights_map = weights_map.data
    if type(weights_map) not in (dict, OrderedDict):
        raise ValueError("Accelerate weight access cannot safely inspect this offload mapping")
    return weights_map


def _managed_tensors(module, recurse=False):
    """Inspect persistence at each registering owner, without Accelerate 1.6's set mutation."""
    yield from module.named_parameters(recurse=recurse, remove_duplicate=False)
    for name, tensor in module.named_buffers(recurse=recurse, remove_duplicate=False):
        path, _, local_name = name.rpartition(".")
        owner = module.get_submodule(path)
        if local_name not in owner._non_persistent_buffers_set:
            yield name, tensor


def _offloaded_tensor_backings(module):
    """Inspect retained backings and publication slots for meta or resident registrations."""
    backings, slots = {}, {}
    for owner in module.modules():
        for hook in _iter_accelerate_offload_hooks(
            getattr(owner, "_hf_hook", None), include_suspended=True
        ):
            weights_map, prefix = _weights_map_and_prefix(hook)
            resident = None
            # Writeback publishes the complete state_dict, including resident descendants.
            children = owner.named_modules(remove_duplicate=False)
            for path, child in children:
                for name, tensor in chain(
                    child._parameters.items(),
                    child._buffers.items(),
                ):
                    if tensor is None or name in child._non_persistent_buffers_set:
                        continue
                    if resident is None:
                        resident = _resident_weights_map(weights_map)
                    key = prefix + (f"{path}." if path else "") + name
                    slots.setdefault((child, name), set()).add((id(resident), key))
                    tensor = resident.get(key)
                    if isinstance(tensor, torch.Tensor) and not tensor.is_meta:
                        if backings.setdefault((child, name), tensor) is not tensor:
                            raise ValueError(
                                "Accelerate hooks have conflicting backings for one tensor"
                            )
    return backings, slots


def _needs_materialize(module, hook):
    tensors = list(module.parameters(recurse=hook.place_submodules))
    if hook.offload_buffers:
        tensors = [tensor for _, tensor in _managed_tensors(module, recurse=hook.place_submodules)]
    # Native pre_forward reloads every managed slot, including resident caller replacements.
    if any(tensor.is_meta for tensor in tensors) and not all(tensor.is_meta for tensor in tensors):
        raise ValueError("Offload weight access cannot onload partly resident tensors")
    return any(tensor.is_meta for tensor in tensors)


def _weight_writeback_entries(module, align_hook):
    """Prepare native writeback entries from one state-dict enumeration."""
    # Only registrations native onload manages can gain a backing slot.
    buffer_names = {name for name, _ in module.named_buffers(recurse=align_hook.place_submodules)}
    dataset, prefix = _weights_map_and_prefix(align_hook)
    w_map = _resident_weights_map(dataset)
    for name, tensor in module.state_dict(keep_vars=True).items():
        # get_extra_state() can contribute non-tensor entries, which have no backing slot.
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device.type == "meta"
            or torch.nn.parameter.is_lazy(tensor)
        ):
            continue
        key = prefix + name
        if key in w_map:
            value = tensor.detach().to(w_map[key].device, dtype=w_map[key].dtype)
        elif isinstance(dataset, OffloadedWeightsLoader) and key in dataset.index:
            # Disk-offloaded weight: promote into state_dict so the next
            # pre_forward picks up the modified tensor instead of the stale
            # on-disk version.  OffloadedWeightsLoader.__getitem__ gives
            # state_dict priority over index, so this is sufficient.
            value = tensor.detach().cpu()
            warnings.warn(
                "Accelerate disk-offload writeback is currently kept in CPU state_dict; "
                "writing updates back to disk offload files is TODO.",
                RuntimeWarning,
                stacklevel=2,
            )
        elif align_hook.offload_buffers and name in buffer_names:
            # A buffer first registered inside the context, such as a GPTQ payload pin: without a
            # backing value the hook cannot reload it after offloading the module again.
            value = tensor.detach().cpu()
        else:
            continue
        yield w_map, key, value, tensor


def _own_quantizers(module):
    """Quantizers whose state belongs with ``module``'s weights, not with a hooked descendant's."""
    for child in module.children():
        if isinstance(child, TensorQuantizer):
            yield child
        elif not hasattr(child, "_hf_hook"):
            yield from _own_quantizers(child)


# A quantizer's calibrators: its amax calibrator, and its bias calibrator under static bias.
_CALIBRATORS = ("_calibrator", "_bias_calibrator")


def _quantizer_tensors(module):
    """``(key, tensor, registry)`` for the state of ``module``'s own quantizers and their calibrators."""
    for quantizer in _own_quantizers(module):
        sources = {"_parameters": quantizer._parameters, "_buffers": quantizer._buffers}
        for source in _CALIBRATORS:
            calibrator = getattr(quantizer, source, None)
            sources[source] = vars(calibrator) if calibrator is not None else {}
        for source, tensors in sources.items():
            for name, tensor in tensors.items():
                if isinstance(tensor, torch.Tensor):
                    yield (id(quantizer), source, name), tensor, tensors


@contextmanager
def _offload_buffer_persistence(module, hook):
    """Give recursive native hooks qualified exclusions without changing caller metadata."""
    if not (hook.offload and hook.offload_buffers and hook.place_submodules):
        yield
        return
    modules = list(module.named_modules())
    original = [(owner, owner._non_persistent_buffers_set) for _, owner in modules]
    names = {
        f"{path}.{name}" if path else name
        for path, owner in modules
        for name in owner._non_persistent_buffers_set
    }
    if not names:
        yield
        return
    try:
        for owner, _ in original:
            owner._non_persistent_buffers_set = set()
        module._non_persistent_buffers_set = names
        yield
    finally:
        for owner, saved in original:
            owner._non_persistent_buffers_set = saved


def _carry_quantizers_with_offload(hook):
    """Make an offload ``hook`` move its module's quantizer state on and off the GPU with the weights.

    Accelerate only manages the tensors a module had when it was dispatched, so calibration state
    such as NVFP4's per-block ``_amax``, and its calibrator's copy, stayed on the execution device
    for every offloaded layer and added up over the model. The CPU tensors stay the master copy:
    a forward gets GPU copies, and after it the CPU tensors come back. A quantizer's own tensors
    are always copied back, since its setters write through ``.data``, which leaves ``_version``
    unchanged; a calibrator's tensor is copied back only if the forward replaced or modified it.
    The packed-weight cache is keyed to the weight just released, so it is dropped.
    """
    if getattr(hook, "_modelopt_carries_quantizers", False):
        return
    pre_forward, post_forward = hook.pre_forward, hook.post_forward
    onloaded = {}
    resident_keys = set()
    aborted = False

    def abort_carried(module):
        nonlocal aborted
        aborted = True
        for key, (tensor, master, _, _, registry) in onloaded.items():
            tensor.data = master
            registry[key[-1]] = tensor
        onloaded.clear()
        for key, tensor, _ in _quantizer_tensors(module):
            if key not in resident_keys and tensor.device.type not in ("cpu", "meta"):
                tensor.data = tensor.data.cpu()
        for quantizer in _own_quantizers(module):
            quantizer._quantizer_cache = None

    def carrying_pre_forward(module, *args, **kwargs):
        nonlocal aborted
        if hook.offload:
            aborted = False
            resident_keys.clear()
            resident_keys.update(
                key
                for key, tensor, _ in _quantizer_tensors(module)
                if tensor.device.type not in ("cpu", "meta")
            )
        with _offload_buffer_persistence(module, hook):
            result = pre_forward(module, *args, **kwargs)
        if hook.offload:
            for key, tensor, registry in _quantizer_tensors(module):
                if tensor.device.type == "cpu":
                    master = tensor.data
                    tensor.data = master.to(hook.execution_device)
                    if tensor.device != master.device:
                        # Holding the onloaded view keeps its storage from being reused.
                        onloaded[key] = (tensor, master, tensor._version, tensor.data, registry)
        return result

    def carrying_post_forward(module, output):
        try:
            with _offload_buffer_persistence(module, hook):
                output = post_forward(module, output)
            if hook.offload and not aborted:
                for key, tensor, _ in _quantizer_tensors(module):
                    # meta: a hook that places submodules offloaded it already.
                    if tensor.device.type in ("cpu", "meta"):
                        continue
                    entry = onloaded.get(key)
                    if entry is None or entry[0] is not tensor:
                        if entry is not None:
                            entry[0].data = entry[1]
                        tensor.data = tensor.data.cpu()
                        onloaded.pop(key, None)
                        continue
                    master, onloaded_view = entry[1], entry[3]
                    # ``.data`` rebinding keeps ``_version``, so compare the whole view too.
                    if (
                        key[1] not in _CALIBRATORS
                        or entry[2] != tensor._version
                        or tensor.untyped_storage().data_ptr()
                        != onloaded_view.untyped_storage().data_ptr()
                        or tensor.storage_offset() != onloaded_view.storage_offset()
                        or tensor.stride() != onloaded_view.stride()
                        or tensor.shape != onloaded_view.shape
                        or tensor.dtype != onloaded_view.dtype
                    ):
                        if master.shape != tensor.shape or master.dtype != tensor.dtype:
                            tensor.data = tensor.data.cpu()
                            onloaded.pop(key, None)
                            continue
                        # Into the existing master: a new CPU tensor costs 8x as much in page faults.
                        master.copy_(tensor.data)
                    tensor.data = master
                    onloaded.pop(key, None)
                for key, (tensor, master, _, _, registry) in onloaded.items():
                    if registry.get(key[-1]) is not tensor:
                        tensor.data = master
                onloaded.clear()
                for quantizer in _own_quantizers(module):
                    quantizer._quantizer_cache = None
            return output
        except BaseException as exc:
            # A retained error keeps this frame; don't let it pin an onloaded CUDA view.
            entry = onloaded_view = tensor = None
            if hook.offload:
                try:
                    abort_carried(module)
                except BaseException as cleanup_error:
                    exc.add_note(
                        f"Carried quantizer cleanup failed: {type(cleanup_error).__name__}"
                    )
            raise

    hook.pre_forward, hook.post_forward = carrying_pre_forward, carrying_post_forward
    hook._modelopt_abort_carried_quantizers = abort_carried
    hook._modelopt_carries_quantizers = True


@contextmanager
def weight_access_and_writeback_context(module, writeback: bool = True):
    """Materialize offloaded owners, including descendants of composite modules.

    On failure, restore backing maps and pre-window registrations and skip writeback.
    Callers restore in-place or already-published values from their own backups.
    Windows over distinct owners may nest; a nested window must not onload or publish
    slots that an open outer window owns.
    """
    assert any(hasattr(child, "_hf_hook") for child in module.modules())

    materialized: list[tuple[torch.nn.Module, AlignDevicesHook, bool]] = []
    for mod in module.modules():
        if not hasattr(mod, "_hf_hook"):
            continue
        hooks = list(_iter_accelerate_offload_hooks(mod._hf_hook, include_suspended=True))
        if not hooks:
            continue
        if len(hooks) > 1:
            raise ValueError("Weight access does not support multiple offload hooks on one owner")
        materialized.append((mod, hooks[0], False))

    for _, hook, _ in materialized:
        if writeback and hook.offload:
            _resident_weights_map(_weights_map_and_prefix(hook)[0])
        assert len(hook.weights_map) > 0

    materialized = [
        (mod, hook, hook.offload and _needs_materialize(mod, hook)) for mod, hook, _ in materialized
    ]

    entered = []
    ready = False
    error = None
    propagating = False
    journal = []
    registrations = [
        (
            mod,
            mod._parameters,
            mod._parameters.copy(),
            mod._buffers,
            mod._buffers.copy(),
            mod._non_persistent_buffers_set,
            mod._non_persistent_buffers_set.copy(),
        )
        for mod in module.modules()
    ]
    originals = {
        id(tensor): (tensor, tensor.data)
        for _, _, parameters, _, buffers, _, _ in registrations
        for tensor in chain(parameters.values(), buffers.values())
        # Unmanaged lazy children may initialize in the body; replaying empty storage corrupts them.
        if tensor is not None and not torch.nn.parameter.is_lazy(tensor)
    }
    ties = {
        id(hook.tied_params_map): (
            hook.tied_params_map,
            {pointer: values.copy() for pointer, values in hook.tied_params_map.items()},
        )
        for _, hook, _ in materialized
        if hook.tied_params_map is not None
    }

    def restore():
        rollback_error = None

        def attempt(action, *args):
            nonlocal rollback_error
            try:
                action(*args)
            except BaseException as exc:
                if rollback_error is None:
                    rollback_error = exc
                else:
                    rollback_error.add_note(f"Accelerate weight-access rollback failed: {exc!r}")

        for weights_map, key, original in reversed(journal):
            if original is None:
                attempt(weights_map.pop, key, None)
            else:
                attempt(weights_map.__setitem__, key, original)
        with torch.no_grad():
            for tensor, data in originals.values():
                attempt(setattr, tensor, "data", data)
        for (
            mod,
            registry,
            parameters,
            buffer_registry,
            buffers,
            nonpersistent,
            exclusions,
        ) in registrations:
            # Bypass custom setters while restoring the original registry and its metadata.
            for target, values in ((registry, parameters), (buffer_registry, buffers)):
                for name in values:
                    mod.__dict__.pop(name, None)
                if isinstance(target, OrderedDict):
                    OrderedDict.clear(target)
                    for name, value in values.items():
                        OrderedDict.__setitem__(target, name, value)
                else:
                    dict.clear(target)
                    dict.update(target, values)
            mod._parameters = registry
            mod._buffers = buffer_registry
            set.clear(nonpersistent)
            set.update(nonpersistent, exclusions)
            mod._non_persistent_buffers_set = nonpersistent
        for mapping, values in ties.values():
            mapping.clear()
            mapping.update({pointer: entries.copy() for pointer, entries in values.items()})
        if rollback_error is not None:
            raise rollback_error

    try:
        for mod, hook, needs_materialize in materialized:
            if not hook.offload:
                continue
            if needs_materialize or (hook.offload_buffers and hook.place_submodules):
                _carry_quantizers_with_offload(hook)
            # An enclosing hook may already have loaded this owner's parameters.
            loads = _needs_materialize(mod, hook)
            # pre_forward can fail after loading only part of this owner's tensors.
            entered.append((mod, hook, loads))
            if loads:
                hook.pre_forward(mod)
                # CPU onload can install a backing buffer itself; keep its view for rollback.
                for tensor in mod.buffers(recurse=hook.place_submodules):
                    if not torch.nn.parameter.is_lazy(tensor):
                        originals.setdefault(id(tensor), (tensor, tensor.data))
            hook.offload = False
        ready = True
        yield
    except BaseException as exc:
        error = exc
        propagating = True
        raise
    finally:
        if ready and writeback and error is None:
            # Validate the actual state-dict keys before any map publication or native offload.
            publication = []
            for mod, hook, _ in reversed(entered):
                try:
                    publication.extend(_weight_writeback_entries(mod, hook))
                except BaseException as exc:
                    if error is None:
                        error = exc
                    else:
                        error.add_note(f"Accelerate weight-access cleanup failed: {exc!r}")
            if error is None:
                try:
                    sources = {}
                    for mapping, key, value, source in publication:
                        previous = sources.setdefault((id(mapping), key), source)
                        if previous is not source:
                            raise ValueError(
                                "Offload writeback has conflicting sources for one backing slot"
                            )
                    for mapping, key, value, source in publication:
                        journal.append((mapping, key, mapping.get(key)))
                        mapping[key] = value
                except BaseException as exc:
                    error = exc
            # A raised error's traceback keeps this frame: drop the live onloaded sources now.
            publication = sources = source = previous = value = None
        tensor = None
        for mod, hook, was_materialized in reversed(entered):
            hook.offload = True
            try:
                if was_materialized:
                    if error is not None and hasattr(hook, "_modelopt_abort_carried_quantizers"):
                        hook._modelopt_abort_carried_quantizers(mod)
                    hook.post_forward(mod, None)
            except BaseException as exc:
                if error is None:
                    error = exc
                else:
                    error.add_note(f"Accelerate weight-access cleanup failed: {exc!r}")
        if error is not None:
            try:
                restore()
            except BaseException as exc:
                error.add_note(f"Accelerate weight-access rollback failed: {exc!r}")
            # Recovery needs none of the saved views; don't let the error pin onloaded storage.
            originals.clear()
            journal.clear()
        if error is not None and not propagating:
            raise error


@contextmanager
def init_quantized_weights(
    quant_cfg: dict[str, Any], gpu_mem_percentage: float = 0.8, quant_gemm: bool = False
):
    """Context manager for initializing and loading HuggingFace models with quantized and compressed weights.

    This context manager patches `from_pretrained` to automatically:
    1. Initialize the model with an empty config
    2. Apply quantization configuration
    3. Compress the weights
    4. Load and dispatch the model to appropriate devices

    Args:
        quant_cfg: The quantization config to apply to the model
        gpu_mem_percentage: Percentage of GPU memory to use (0.0-1.0)
        quant_gemm: Whether to enable quantized GEMM

    Example:
        ```python
        from transformers import AutoModelForCausalLM
        from modelopt.torch.quantization.plugins.huggingface import init_quantized_weights
        import modelopt.torch as mtq

        # Load quantized and compressed model in one step
        with init_quantized_weights(mtq.NVFP4_DEFAULT_CFG):
            model = AutoModelForCausalLM.from_pretrained("/path/to/Llama-2-70b-hf")


        # The model is already quantized, compressed, and loaded to appropriate devices

        # calibrate model
        mtq.calibrate(model, "max", forward_loop)
        ```
    """

    def get_no_split_module_classes(model):
        """Get no-split module classes for device mapping."""
        no_split_classes = set()

        # Get all named modules
        for name, module in model.named_modules():
            # Look for first layer patterns
            if name.endswith((".layers.0", ".layer.0", ".h.0", ".blocks.0")):
                no_split_classes.add(module.__class__.__name__)

        return list(no_split_classes)

    def get_model_device_map(model, gpu_mem_percentage):
        """Create optimized device map for the quantized and compressed model."""
        # Get compression ratio to adjust memory usage
        max_memory = get_max_memory()
        no_split_classes = get_no_split_module_classes(model)
        if len(no_split_classes) == 0:
            warnings.warn(
                "No no-split module classes found for the model. Default device map might be incorrect."
            )
        max_memory = {k: v * gpu_mem_percentage for k, v in max_memory.items()}

        def _get_special_dtype_map(model):
            special_dtype_map = {}

            def _get_byte_size(module):
                weight_num_bit = module.weight_quantizer.num_bits
                if isinstance(weight_num_bit, tuple):
                    assert len(weight_num_bit) == 2, (
                        "Weight num bit must be a tuple of two integers."
                    )
                    weight_num_bit = weight_num_bit[0] + weight_num_bit[1] + 1
                if weight_num_bit == 8:
                    return CustomDtype.FP8
                elif weight_num_bit == 4:
                    return CustomDtype.INT4
                else:
                    raise ValueError(f"Unsupported weight num bit: {weight_num_bit}")

            for name, module in model.named_modules():
                if (
                    hasattr(module, "weight")
                    and hasattr(module, "weight_quantizer")
                    and not module.weight_quantizer.fake_quant
                ):
                    special_dtype_map[name + ".weight"] = _get_byte_size(module)
            return special_dtype_map

        special_dtype_map = _get_special_dtype_map(model)
        inferred_device_map = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=no_split_classes,
            special_dtypes=special_dtype_map,
        )
        return inferred_device_map

    # Store original from_pretrained methods that we'll override
    original_auto_causal_lm_from_pretrained = transformers.AutoModelForCausalLM.from_pretrained

    # Create patched from_pretrained that applies quantization and compression
    def patched_from_pretrained(cls, /, pretrained_model_name_or_path, *args, **kwargs):
        """Patched from_pretrained that handles quantization, compression and device mapping."""
        # This loader quantizes with quant_cfg and places the model itself.
        if kwargs.pop("quantization_config", None) is not None:
            raise ValueError(
                "init_quantized_weights() quantizes with quant_cfg; drop quantization_config."
            )
        if kwargs.pop("device_map", None) is not None:
            raise ValueError(
                "init_quantized_weights() computes the device map; drop device_map and set "
                "gpu_mem_percentage instead."
            )
        # As in load_pretrained(), the subfolder is part of the checkpoint path: the config and
        # the weights are both read from it.
        subfolder = kwargs.pop("subfolder", None)
        if subfolder:
            pretrained_model_name_or_path = os.path.join(pretrained_model_name_or_path, subfolder)
        # load_checkpoint_and_dispatch() reads the weights from a local path only. Refuse a Hub ID
        # here, before its config and any code it ships are fetched.
        if not os.path.exists(pretrained_model_name_or_path):
            raise ValueError(
                f"init_quantized_weights() loads a local checkpoint, and "
                f"{pretrained_model_name_or_path!r} is not a local path; download it first, as "
                "load_pretrained() does."
            )
        # Initialize with empty config first to avoid loading weights twice
        config = kwargs.pop("config", None)
        trust_remote_code = kwargs.pop("trust_remote_code", False)
        # Popped before the config load, which would consume it: it pins the model's code too.
        code_revision = kwargs.pop("code_revision", None)
        legacy_dtype = kwargs.pop("torch_dtype", None)
        if kwargs.get("dtype") is None and legacy_dtype is not None:
            kwargs["dtype"] = legacy_dtype
        # "auto" asks for the checkpoint's dtype, which the fallback below reads from its config.
        if kwargs.get("dtype") == "auto":
            del kwargs["dtype"]
        # load_checkpoint_and_dispatch() gets only the kwargs it takes; the rest build the model.
        dispatch_params = inspect.signature(load_checkpoint_and_dispatch).parameters
        dispatch_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in dispatch_params}
        if config is None:
            # Get config from pretrained model
            from transformers import AutoConfig

            # As in from_pretrained(), the config load takes the Hub options (revision, token, ...)
            # and any of the config's own attributes; the weights are still read from the path.
            config, kwargs = AutoConfig.from_pretrained(
                pretrained_model_name_or_path,
                trust_remote_code=trust_remote_code,
                code_revision=code_revision,
                return_unused_kwargs=True,
                **kwargs,
            )

        # from_config() takes code_revision only where it fetches the class auto_map names. With no
        # class mapped for the config it fetches or refuses, also when trust_remote_code is None and
        # it asks on a terminal. It replaces a library class only if trusted, and builds a class an
        # earlier load registered with every kwarg it is given.
        class_ref = (getattr(config, "auto_map", None) or {}).get(cls.__name__)
        if code_revision is not None and class_ref:
            from transformers.models.auto.auto_factory import _get_model_class

            mapping = cls._model_mapping
            if type(config) not in mapping or (
                trust_remote_code
                and _get_model_class(config, mapping).__module__.startswith("transformers.")
            ):
                kwargs["code_revision"] = code_revision

        with init_empty_weights():
            # config.dtype is None, not absent, when unset, so a getattr default never applies.
            dtype = dispatch_kwargs.get("dtype") or getattr(config, "dtype", None) or torch.float16
            # from_config() raises on any kwarg the model doesn't take.
            model = cls.from_config(
                config, dtype=dtype, trust_remote_code=trust_remote_code, **kwargs
            )
        # init_empty_weights re-wraps every registered parameter, so the tie made inside
        # from_config is lost; without it the absent tied checkpoint key (e.g. lm_head) stays meta.
        model.tie_weights()

        mtq.quantize(model, quant_cfg)
        mtq.compress(model, config=mtq.CompressConfig(quant_gemm=quant_gemm))
        _device_map = get_model_device_map(model, gpu_mem_percentage)

        return load_checkpoint_and_dispatch(
            model,
            checkpoint=pretrained_model_name_or_path,
            device_map=_device_map,
            *args,
            **dispatch_kwargs,
        )

    # A sharded load_pretrained builds the model without from_pretrained, so it reads this mark.
    patched_from_pretrained._modelopt_init_quantized_weights = True  # type: ignore[attr-defined]
    try:
        # Apply our patches
        transformers.AutoModelForCausalLM.from_pretrained = classmethod(patched_from_pretrained)
        yield
    finally:
        # Restore original methods
        transformers.AutoModelForCausalLM.from_pretrained = original_auto_causal_lm_from_pretrained
