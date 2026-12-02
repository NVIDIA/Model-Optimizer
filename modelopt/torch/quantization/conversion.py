# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Quantization conversion/restore utilities."""

import fnmatch
import os
import re
import sys
import warnings
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from types import FunctionType, ModuleType
from typing import Any, TypeGuard, cast

import torch
import torch.nn as nn

from modelopt.torch.opt.config import ModeloptBaseConfig
from modelopt.torch.opt.conversion import ApplyModeError, ModelLikeModule, ModeloptStateManager
from modelopt.torch.opt.dynamic import _DMRegistryCls
from modelopt.torch.opt.mode import ConvertReturnType, MetadataDict
from modelopt.torch.utils import get_unwrapped_name

from .config import (
    QuantizeConfig,
    QuantizerAttributeConfig,
    QuantizerCfgEntry,
    RawQuantizeQuantCfgType,
    _QuantizeExportConfig,
    normalize_quant_cfg_list,
)
from .nn import (
    QuantModule,
    QuantModuleRegistry,
    SequentialQuantizer,
    StaticBlockScaleQuantizer,
    SVDQuantLinear,
    TensorQuantizer,
)
from .utils import is_quantized, is_quantized_linear
from .utils.shared_input import DOWN_PROJ_PATTERNS, SharedWeightGlobalAmaxState

__all__ = [
    "preserve_quantizer_attributes_context",
    "register",
    "replace_quant_module",
    "set_quantizer_attribute",
    "set_quantizer_attributes_full",
    "set_quantizer_attributes_partial",
    "set_quantizer_by_cfg",
    "set_quantizer_by_cfg_context",
    "unregister",
]


def convert_to_quantized_model(model: ModelLikeModule, config: QuantizeConfig) -> ConvertReturnType:
    """Convert the model to a quantized one as per `config`."""
    # initialize the true module if necessary
    model = model.init_modellike() if isinstance(model, ModelLikeModule) else model

    replace_quant_module(model, version=ModeloptStateManager(model).state_version)
    set_quantizer_by_cfg(model, config.get("quant_cfg", []))
    _validate_linear_attention_quantizers(model)

    metadata = {}
    update_quantize_metadata(model, config, metadata)

    return model, metadata


def convert_to_quantized_model_svdquant(
    model: ModelLikeModule, config: QuantizeConfig
) -> ConvertReturnType:
    """Convert the model to a quantized one as per `config`."""
    # initialize the true module if necessary
    model = model.init_modellike() if isinstance(model, ModelLikeModule) else model

    create_and_replace_svdquant_linear_on_the_fly(model)
    set_quantizer_by_cfg(model, config.get("quant_cfg", []))

    metadata = {}
    update_quantize_metadata(model, config, metadata)

    return model, metadata


def restore_quantized_model(
    model: ModelLikeModule, config: QuantizeConfig, metadata: MetadataDict
) -> nn.Module:
    """Insert quantizers to the model and restore the quantizer states from the given state dict."""
    # initialize the true module if necessary
    convert_to_quantized_model(model, config)

    return restore_quantizer_state(model, config, metadata)


def maybe_promote_nvfp4_static_quantizer(module: nn.Module, quantizer_state: dict) -> None:
    if (
        quantizer_state.get("_is_static_block_scale_quantizer")
        or quantizer_state.get("_is_nvfp4_static_quantizer")
    ) and not isinstance(module, StaticBlockScaleQuantizer):
        StaticBlockScaleQuantizer.from_tensor_quantizer(module)


def _restore_shared_quant_state_aliases(
    model: nn.Module, config: QuantizeConfig, metadata: MetadataDict
) -> None:
    """Rebuild shared-state ties before checkpoint tensor values are loaded."""
    if not metadata.get("shared_quant_states"):
        return
    patterns = metadata.get("shared_quant_patterns")
    if patterns is None:
        # Saved before the patterns were recorded, when the MLA down projections were not grouped:
        # tying them now would load both members' ranges into one buffer.
        patterns = [
            pattern
            for pattern in SharedWeightGlobalAmaxState.resolve_patterns(
                shared_states=getattr(config, "shared_states", None)
            )
            if pattern not in DOWN_PROJ_PATTERNS
        ]
    SharedWeightGlobalAmaxState.restore(model, patterns=patterns)


def restore_quantizer_state(model: nn.Module, config: QuantizeConfig, metadata: MetadataDict):
    """Restore the quantizer states from the given state dict.

    For MCore sharded checkpoint (torch-dist), quantizer_state is removed from the
    metadata and stored with the main checkpoint as extra_state (similar to TransformerEngine).
    This is because quantizer_state's keys also need to be sharded/remapped during resuming.
    The restore of the quantizer_state is moved to QuantModule.set_extra_state when
    load_state_dict is called.

    Here we detect whether quantizer_state exists in the metadata. The model already has
    QuantModule replaced but without quantizer_state nor any buffer attached. For more
    details regarding how MCore sharded checkpoint is restored,
    see modelopt.torch.opt.plugins.mcore_dist_checkpointing.restore_sharded_modelopt_state.
    """
    if "quantizer_state" not in metadata:
        # MCore sharded checkpoint (`torch-dist`) has its quantizer_state stored as the
        # extra_state of `QuantModule`. The quantizer_state is resumed with
        # QuantModule.set_extra_state().
        return model

    quantizer_state_dict = dict(metadata["quantizer_state"])
    # Older checkpoints predate these disabled handles; preserve their baseline path.
    for name, module in _linear_attention_modules(model).items():
        for handle in ("gdn_state_quantizer", "gdn_w_quantizer"):
            key = f"{name}.{handle}" if name else handle
            quantizer = getattr(module, handle)
            if key not in quantizer_state_dict and not quantizer.is_enabled:
                quantizer_state_dict[key] = quantizer.get_modelopt_state()
    unmatched_keys = quantizer_state_dict.keys() - quantizer_state(model).keys()
    extra_keys = quantizer_state(model).keys() - quantizer_state_dict.keys()

    if unmatched_keys:
        raise ApplyModeError(f"Unmatched keys in quantizer state_dict: {unmatched_keys}")
    if extra_keys:
        raise ApplyModeError(f"Extra keys in quantizer state_dict: {extra_keys}")

    for name, module in model.named_modules():
        if isinstance(module, TensorQuantizer):
            name = get_unwrapped_name(name, model)
            state = quantizer_state_dict[name]
            # TODO: Add a registry for TensorQuantizers and avoid this manual conversion.
            maybe_promote_nvfp4_static_quantizer(module, state)
            module.set_from_modelopt_state(state)

    for name, module in model.named_modules():
        if isinstance(module, QuantModule):
            name = get_unwrapped_name(name, model)
            module.modelopt_post_restore(name)

    _restore_shared_quant_state_aliases(model, config, metadata)

    return model


SVDQuantModuleRegistry = _DMRegistryCls("SVDQuant")


def create_and_replace_svdquant_linear_on_the_fly(model):
    for name, module in model.named_modules():
        if is_quantized_linear(module) and type(module) not in SVDQuantModuleRegistry:
            SVDQuantModuleRegistry.register({type(module): module.__class__.__name__})(
                SVDQuantLinear
            )
    print("Replacing instances of QuantLinear with SVDQuantLinear.")
    _replace_quant_module(
        model, version=ModeloptStateManager(model).state_version, registry=SVDQuantModuleRegistry
    )


def restore_svdquant_model(model: nn.Module, config: QuantizeConfig, metadata: MetadataDict):
    """Restore the svdquant states from the given state dict."""
    create_and_replace_svdquant_linear_on_the_fly(model)
    restore_quantizer_state(model, config, metadata)
    return model


def update_quantize_metadata(
    model: nn.Module, config: QuantizeConfig, metadata: MetadataDict
) -> None:
    """Update the quantizer state in the metadata dict."""
    metadata["quantizer_state"] = quantizer_state(model)
    if shared_state_metadata := SharedWeightGlobalAmaxState.metadata(model):
        metadata["shared_quant_states"] = shared_state_metadata
        # Record the patterns calibration grouped with, so restore ties the same groups; ``config``
        # need not be the calibration algorithm's (e.g. LoRA and AutoQuantize pass a default one).
        metadata["shared_quant_patterns"] = SharedWeightGlobalAmaxState.grouping_patterns(model)
    else:
        metadata.pop("shared_quant_states", None)
        metadata.pop("shared_quant_patterns", None)


def _linear_attention_modules(model):
    # Optional framework plugins import conversion; defer this import to avoid that cycle.
    from .plugins.gated_delta_net import GatedDeltaNetStateQuantMixin

    return {
        get_unwrapped_name(name, model): module
        for name, module in model.named_modules()
        if isinstance(module, GatedDeltaNetStateQuantMixin)
    }


def _validate_linear_attention_quantizers(model):
    for module in _linear_attention_modules(model).values():
        module.validate_linear_attention()


def quantizer_state(model: nn.Module) -> dict[str, Any]:
    """Returns the quantizer state dict describing the quantizer states in the model."""
    return {
        get_unwrapped_name(n, model): m.get_modelopt_state()
        for n, m in model.named_modules()
        if isinstance(m, (TensorQuantizer, SequentialQuantizer))
    }


def replace_quant_module(model: nn.Module, version=None, registry=QuantModuleRegistry):
    """Recursively replace the module with quantized module."""
    from .plugins.custom import (
        register_custom_model_plugins_on_the_fly,
        register_custom_post_conversion_plugins,
    )

    assert not is_quantized(model), "Model must not be quantized!"
    register_custom_model_plugins_on_the_fly(model)

    if type(model) in registry:
        model = registry.convert(model)

    _replace_quant_module(model, version=version, registry=registry)
    register_custom_post_conversion_plugins(model)
    replaced_modules = sum(isinstance(m, TensorQuantizer) for _, m in model.named_modules())
    print(f"Inserted {replaced_modules} quantizers")


def _replace_quant_module(model: nn.Module, version=None, registry=QuantModuleRegistry):
    """Helper function of replace_quant_module."""
    for name, child in model.named_children():
        if type(child) in registry:
            # REPLACE on the parent (model), not on child
            quantized = registry.convert(child)
            setattr(model, name, quantized)

        # now recurse into whichever module is now at `model.name`
        _replace_quant_module(getattr(model, name), version=version, registry=registry)


_WILDCARD_RE = re.compile(r"[*?[]")
# fnmatch compares names after os.path.normcase, which ignores case on Windows.
_CASE_SENSITIVE_NAMES = os.path.normcase("A") == "A"
_SINGULAR_QUANTIZER_ATOM_RE = re.compile(r"(?:weight|input)_quantizer$")
# The classes, by id so that checking a value never hashes its class, of values whose use runs no
# other code. Not a weak reference: calling one, as a calibrator's constructor, follows it, and so
# does formatting one, as a warning formats a quantizer's backend arguments.
_PLAIN_TYPE_IDS = frozenset(map(id, (type(None), bool, int, float, str, torch.dtype, torch.device)))
# A torch.Size is a tuple, whose items can be symbolic integers that hold the caller's objects.
_CONTAINER_TYPES = frozenset({dict, list, tuple, set, frozenset, slice, torch.Size})
_CONTAINER_TYPE_IDS = frozenset(map(id, _CONTAINER_TYPES))
# A modelopt config's metaclass, pydantic's, whose classes the scan can hash and read without running
# other code, as it can those of type.
_CONFIG_METACLASS = type(ModeloptBaseConfig)
# A class's own namespace and name, and a module's or other object's instance dict, read without
# running a metaclass's, a class's or a module's own code.
_CLASS_DICT: Any = type.__dict__["__dict__"]
_CLASS_MRO: Any = type.__dict__["__mro__"]
_CLASS_NAME: Any = type.__dict__["__qualname__"]
_MODULE_NAMESPACE: Any = vars(ModuleType)["__dict__"]
_MODULE_DICT: Any = nn.Module.__dict__["__dict__"]
_STR_ONLY = frozenset({id(str)})
# What named_modules compares and hashes a module with, the walks look its attributes and children
# up with, and isinstance reads its class with: a module class other than nn.Module defining one of
# these runs its own code there.
_LOOKUP_NAMES = ("__eq__", "__hash__", "__getattribute__", "__class__", "_modules", "named_modules")
# Quantizer state the check skips: nn.Module's hook registries and the forward wrapper and hook
# that accelerate's offloading installs, which configuring a quantizer never runs, its children,
# which the walk checks in turn, and its calibrator, which configuring it replaces or sets the axis
# of, so that the calibrator's class, dict and what it holds are checked apart. And a custom
# backend's cache, such as GGML's packed weights and its weak reference to the weight, which
# configuring never reads, formats or drops.
_UNSCANNED_QUANTIZER_STATE = frozenset(k for k in vars(nn.Module()) if "hook" in k) | {
    "_modules",
    "forward",
    "_old_forward",
    "_hf_hook",
    "_calibrator",
    "_quantizer_cache",
}
# How much deeper than the check the walks of a call can start: the check walks the model whole
# from that much deeper.
_RECURSION_MARGIN = 8
# A call checks the model, before any entry applies, only when it holds this many exact entries:
# on a model of mostly quantizers the check costs about a dozen walks, more where quantizers hold
# more state.
_EXACT_ENTRIES_FOR_CHECK = 64
# The names of the state the scan reads, for each modelopt class it met.
_MODELOPT_STATE_NAMES: dict[type, tuple[str, ...]] = {}


def _str_keyed(kind: type) -> bool:
    # Whether a class and its bases keep only str keys in their namespaces: looking a name up there
    # compares the keys of equal hash, which runs a str subclass's own equality.
    return all(
        _STR_ONLY.issuperset(map(id, map(type, _CLASS_DICT.__get__(c))))
        for c in _CLASS_MRO.__get__(kind)
    )


def _is_plain_calibrator_class(kind: type) -> bool:
    # Configuring a quantizer sets its calibrator's axis, which runs the calibrator class's own
    # __setattr__.
    return (
        _str_keyed(kind)
        and _of_modelopt(kind)
        and not any("__setattr__" in _CLASS_DICT.__get__(c) for c in _CLASS_MRO.__get__(kind)[:-1])
    )


def _of_modelopt(kind: type) -> bool:
    # A class modelopt defines: the loaded modelopt module that its __module__ names, which any
    # class can set, binds its name to it.
    module_name = _CLASS_DICT.__get__(kind).get("__module__")
    if type(module_name) is not str or module_name.partition(".")[0] != "modelopt":
        return False
    module, name = sys.modules.get(module_name), _CLASS_NAME.__get__(kind)
    return (
        type(module) is ModuleType
        and type(name) is str
        and _MODULE_NAMESPACE.__get__(module).get(name) is kind
    )


def _modelopt_state_names(kind: type) -> tuple[str, ...] | None:
    # A modelopt object's __dict__ and slots, pydantic's per-instance state among them.
    names = _MODELOPT_STATE_NAMES.get(kind)
    if names is None and _str_keyed(kind) and _of_modelopt(kind):
        slots = (_CLASS_DICT.__get__(c).get("__slots__", ()) for c in _CLASS_MRO.__get__(kind))
        found = {"__dict__"}.union(*(((s,) if isinstance(s, str) else s) for s in slots))
        names = _MODELOPT_STATE_NAMES[kind] = tuple(found - {"__weakref__"})
    return names


def _is_exact(quantizer_name: Any) -> bool:
    return type(quantizer_name) is str and not _WILDCARD_RE.search(quantizer_name)


def _names_one_quantizer(entry: Any) -> bool:
    # Only the names modelopt's own entries store in a plain dict count: reading an entry of the
    # caller's class, or state of a dict subclass, can run its code, and reading a missing name
    # raises, which must happen in order, after the entries before it have applied. A function, so
    # that counting holds no entry's state while the entries apply: replacing it there drops it.
    if type(entry) is not QuantizerCfgEntry:
        return False
    state = vars(entry)
    return _is_plain_state(state) and _is_exact(state.get("quantizer_name"))


def _is_plain_state(state: Any) -> bool:
    # A dict with only str keys: looking a key up, or setting one, compares the keys whose hash
    # matches, which runs a str subclass's own equality, and a dict subclass runs its own methods.
    return type(state) is dict and _STR_ONLY.issuperset(map(id, map(type, state)))


def _slot(obj: Any, name: str) -> Any:
    # Without falling back to the class's __getattr__, such as pydantic's.
    try:
        return object.__getattribute__(obj, name)
    except AttributeError:
        return None


def _dropping_runs_code(values: list[Any]) -> bool:
    """Whether reading or dropping ``values``, and what only they hold, can run code.

    Dropping an object runs a finalizer that a weak reference to it keeps, or its destructor. So the
    values must hold only plain values and builtin containers, none of them weakly referenced.
    Anything else counts as running code: a function or an object of the caller's class, such as an
    MSE calibrator's ``quant_func``, and a tensor or a NumPy array, which can hold the caller's
    objects where no scan reaches, as on its storage, in its autograd state or in its dtype's
    metadata. A quantizer and its calibrator hold tensors once they calibrate, so configuring a
    calibrated model walks it whole; a checkpoint restore and AutoQuantize's finalize replay
    configure their quantizers before calibration. Classes are compared by id, since hashing one can
    run its metaclass's code.
    """
    stack, seen = list(values), set()
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if weakref.getweakrefcount(obj):
            return True
        kind = type(obj)
        if id(kind) in _PLAIN_TYPE_IDS:
            continue
        if kind is dict:
            stack.extend(obj.keys())
            stack.extend(obj.values())
        elif id(kind) in _CONTAINER_TYPE_IDS:
            stack.extend((obj.start, obj.stop, obj.step) if kind is slice else obj)
        else:
            return True
    return False


def _runs_callers_code(obj: Any) -> bool:
    """Whether ``set_quantizer_by_cfg`` can run the caller's code as it uses ``obj``.

    Applying an entry, and configuring a quantizer, copies, compares, reads and replaces config
    values and quantizer state, which runs the code of anything within them but plain values,
    builtin containers and modelopt's configs: a class or function, an object of the caller's class
    or of a PyTorch one, such as a tensor, which converting to a number can warn about, running the
    warning handlers, or of a class with a metaclass of its own, which hashing or reading the class
    runs, or a builtin wrapper such as a mapping proxy over the caller's mapping. Any other object
    counts too, modelopt's own among them: a module, which setting it as a quantizer's setting
    registers as the quantizer's child, changing the paths named_modules lists. What a modelopt
    config holds, in its attributes and slots (pydantic's state among them), counts too. What the
    scan has found clean it keeps by id, and alive so that its id stays unique, until it returns:
    holding it longer would delay a finalizer that dropping it runs, after the call falls back to
    the full walk.
    """
    stack, seen = [obj], {}
    while stack:
        obj = stack.pop()
        kind: type = type(obj)
        if id(kind) in _PLAIN_TYPE_IDS or id(obj) in seen:
            continue
        metaclass = type(kind)
        if metaclass is not type and metaclass is not _CONFIG_METACLASS:
            return True
        seen[id(obj)] = obj
        if kind in _CONTAINER_TYPES:
            if kind is dict:
                stack.extend(obj.keys())
                stack.extend(obj.values())
            else:
                stack.extend((obj.start, obj.stop, obj.step) if kind is slice else obj)
        else:
            names = _modelopt_state_names(kind) if metaclass is _CONFIG_METACLASS else None
            if names is None:
                return True
            stack.extend(_slot(obj, name) for name in names)
    return False


def _allows_subtree_walk(model: nn.Module) -> bool:
    """Whether a subtree walk of ``model`` finds what ``named_modules()`` lists, entry after entry.

    It does where each module is registered once, under a nonempty plain-string name with no dot or
    final newline, in a dict, and keeps ``nn.Module``'s lookups (``named_modules``, ``_modules``)
    and ``object``'s attribute lookup, ``__class__``, equality and hash, which then list exactly the
    paths a subtree walk follows, and where every quantizer is a modelopt quantizer, holding only
    such quantizers or state that cannot run the caller's code. And where the full walk finishes:
    ``named_modules()`` recurses once a level, so on a deep tree, or from a deep stack, it raises
    ``RecursionError`` partway through, which a subtree walk can miss. Once the rest has passed,
    the check walks the model whole, as the full walk would, from a few frames deeper than any walk
    of the call, so that what the stack holds, C frames included, counts. The check itself runs no
    code of the model's, nor of what it holds.
    """
    seen = set()
    # For each class, by id so that no metaclass hashes it: the class, whether it redefines a lookup,
    # and whether it is modelopt's.
    classes: dict[int, tuple[type, bool, bool]] = {}
    calibrator_classes: dict[int, tuple[type, bool]] = {}  # the same, whether a plain calibrator's
    # The dicts that list modules' children, and those configuring a quantizer writes into: its
    # state, buffers and parameters, and its calibrator's state. One that is both would change, as
    # configuring writes it, the paths named_modules lists, or give it a child it raises on.
    children_dicts: set[int] = set()
    written_dicts: set[int] = set()
    stack = [model]
    while stack:
        module = stack.pop()
        kind = type(module)
        if id(kind) not in classes:
            str_keyed = _str_keyed(kind)
            classes[id(kind)] = (
                kind,
                not str_keyed
                or any(
                    name in _CLASS_DICT.__get__(c)
                    for c in _CLASS_MRO.__get__(kind)
                    if c is not nn.Module and c is not object
                    for name in _LOOKUP_NAMES
                ),
                str_keyed and _of_modelopt(kind),
            )
        _, redefines_lookups, of_modelopt = classes[id(kind)]
        # named_modules skips a module equal to one it has listed, as a set does, which a class's
        # own equality or hash can base on state the entries change; a class's own lookups run as
        # the walks look modules up, and its or the instance's named_modules can list other paths.
        # Looking a key up in its dict compares the keys whose hash matches, which runs a str
        # subclass's own equality.
        if redefines_lookups:
            return False
        state = _MODULE_DICT.__get__(module)
        if not _is_plain_state(state) or "named_modules" in state or module in seen:
            return False
        # TorchScript's module dict has no get(), and a dict subclass's runs its own code, as does a
        # str subclass's hash. setattr, unlike add_module, registers any name, which named_modules
        # joins as is, and the name regexes' $ also matches before a final "\n".
        children = state.get("_modules")
        if type(children) is not dict or any(
            type(name) is not str or not name or "." in name or name.endswith("\n")
            for name in children
        ):
            return False
        children_dicts.add(id(children))
        if isinstance(module, (TensorQuantizer, SequentialQuantizer)):
            if not of_modelopt:
                return False
            calibrator = state.get("_calibrator")
            if calibrator is not None:
                calibrator_kind = type(calibrator)
                if id(calibrator_kind) not in calibrator_classes:
                    calibrator_classes[id(calibrator_kind)] = (
                        calibrator_kind,
                        _is_plain_calibrator_class(calibrator_kind),
                    )
                # Its class first, since reading its state runs a class's own __dict__. Setting
                # the calibrator's axis stores it in that state, and replacing the calibrator can
                # drop it and what it holds, which runs a finalizer that a weak reference to any of
                # them keeps.
                if not calibrator_classes[id(calibrator_kind)][1]:
                    return False
                calibrator_state = _slot(calibrator, "__dict__")
                if (
                    not _is_plain_state(calibrator_state)
                    or weakref.getweakrefcount(calibrator)
                    or _dropping_runs_code([calibrator_state])
                ):
                    return False
                written_dicts.add(id(calibrator_state))
            written_dicts.update(map(id, (state, state.get("_buffers"), state.get("_parameters"))))
            if (
                # Configuring it reads its state and overwrites settings, which drops their old
                # values, as well as a buffer or parameter registered under a setting's name, or an
                # amax a static block-scale quantizer recasts as it pins amax.
                _dropping_runs_code(
                    [v for k, v in state.items() if k not in _UNSCANNED_QUANTIZER_STATE]
                )
                # A SequentialQuantizer configures its members, which it lists by index: a member
                # under a setting's name would be dropped as configuring overwrites the setting.
                or not all(
                    member is None
                    or issubclass(type(member), (TensorQuantizer, SequentialQuantizer))
                    for member in children.values()
                )
                or not all(name.isdigit() for name in children)
            ):
                return False
        seen.add(module)
        stack.extend(child for child in children.values() if child is not None)
    if not children_dicts.isdisjoint(written_dicts):
        return False
    _walk_whole(model, _RECURSION_MARGIN)  # raises where the full walk would
    return True


def _walk_whole(model: nn.Module, frames: int) -> None:
    # Walks the model as named_modules() lists it, from ``frames`` frames deeper than this call.
    if frames:
        _walk_whole(model, frames - 1)
        return
    for _ in model.named_modules():
        pass


def _runs_global_hooks() -> bool:
    # A replaced quantizer, or one given a buffer or parameter, runs PyTorch's global registration
    # hooks, and a quantizer's tensor operations run the active torch function and dispatch modes,
    # PyTorch's own among them, which can call back into the caller's code, and the Python
    # dispatcher's kernels. A device context only sets where new tensors go. And a wrap of
    # nn.Module.named_modules itself, which an integration can install, lists other paths.
    # PyTorch's private mode stacks, imported here so that a release without them only loses the
    # shortcut: the caller walks the model whole when this raises.
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._device import DeviceContext
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    modes = (*_get_current_function_mode_stack(), *_get_current_dispatch_mode_stack())
    named_modules = _CLASS_DICT.__get__(nn.Module).get("named_modules")
    return (
        type(named_modules) is not FunctionType
        or named_modules.__code__.co_filename != nn.modules.module.__file__
        or any(
            getattr(nn.modules.module, f"_global_{kind}_registration_hooks", None)
            for kind in ("module", "parameter", "buffer")
        )
        or any(type(mode) is not DeviceContext for mode in modes)
        or torch._C._dispatch_tls_is_dispatch_key_included(torch._C.DispatchKey.PythonDispatcher)
    )


def _replaces_or_warns(
    quant_model: nn.Module,
    name: str,
    attributes: QuantizerAttributeConfig | list[QuantizerAttributeConfig],
    parent_class: type[nn.Module] | None,
) -> bool:
    # A list replaces a TensorQuantizer with a SequentialQuantizer, and a single config the reverse;
    # a list of another length than a SequentialQuantizer warns.
    return any(
        isinstance(module, SequentialQuantizer) != isinstance(attributes, list)
        or (isinstance(attributes, list) and len(attributes) != len(module))
        for module_name, module in _subtree_modules(quant_model, name)
        if _match_quantizer(name, module_name, module, parent_class, quant_model)
    )


def _walks_subtree(wildcard_or_filter_func: str | Callable, subtree: bool) -> TypeGuard[str]:
    # Whether a setter walks only the subtree of a wildcard-free name. Otherwise it calls the
    # model's named_modules() itself, as it did: at the same depth, which a named_modules() that
    # walks the whole model as it is called needs near the recursion limit, and iterating its
    # iterator directly, which leaves it to its owner when configuring a match raises.
    name = wildcard_or_filter_func
    return subtree and isinstance(name, str) and bool(name) and not _WILDCARD_RE.search(name)


def _subtree_modules(quant_model: nn.Module, name: str):
    """The modules below the atom of wildcard-free ``name`` that can hold its matches.

    Each per-module entry of a finalized AutoQuantize search names one quantizer, and on a large MoE
    there are tens of thousands of them, so walking the whole model for each costs hours.
    Normalizing a fused-experts name only singularizes a ``*_quantizer[s]`` atom and drops the index
    after it, so a quantizer matching ``name`` has its atoms up to the first ``*_quantizer`` one and
    lies below that atom or its plural. The path is looked up live, so replaced quantizers count.
    That walks the whole container named by that atom: an indexed name under a singular container,
    such as one expert of Transformer Engine's grouped ``weight_quantizer``, also matches the stage of
    that index in every other expert, so one such entry per expert costs the experts squared. Where
    a parent registers both the atom and its plural, they are offered in registration order, which
    reads all the parent's children: a parent registering many such pairs costs its children for
    each entry naming one of them.
    """
    atoms = name.split(".")
    head = next(
        (i for i, atom in enumerate(atoms) if _SINGULAR_QUANTIZER_ATOM_RE.search(atom)),
        len(atoms) - 1,
    )
    parent = quant_model
    for atom in atoms[:head]:
        parent = parent._modules.get(atom)
        if parent is None:
            return
    names = (atoms[head], atoms[head] + "s")
    if all(child_name in parent._modules for child_name in names):
        # Both registered: offer them in registration order, as the full walk lists them.
        names = tuple(child_name for child_name in parent._modules if child_name in names)
    for child_name in names:
        child = parent._modules.get(child_name)
        if child is not None:
            yield from child.named_modules(prefix=".".join([*atoms[:head], child_name]))


def set_quantizer_by_cfg(quant_model: nn.Module, quant_cfg: RawQuantizeQuantCfgType):
    """Apply a quantization config list to the quantizers in ``quant_model``.

    ``quant_cfg`` is an **ordered list** of :class:`QuantizerCfgEntry <.config.QuantizerCfgEntry>`
    dicts. Each entry has the following fields:

    - ``quantizer_name`` *(required)*: wildcard matched against quantizer module names via
      :func:`fnmatch`.
    - ``cfg`` *(optional)*: a dict of :class:`QuantizerAttributeConfig <.config.QuantizerAttributeConfig>`
      fields, or a list of such dicts for sequential quantization.
    - ``enable`` *(optional)*: ``True`` or ``False`` to toggle matched quantizers on or off.
      When omitted but ``cfg`` is present, defaults to ``True``.  Every entry must specify at
      least one of ``cfg`` or ``enable`` — an entry with only ``quantizer_name`` is invalid.
    - ``parent_class`` *(optional)*: restricts matching to quantizers whose immediate parent
      module is of this PyTorch class name.

    **Ordering and atomicity:** entries are applied in list order; later entries override earlier
    ones for any quantizer they match. Each entry with a ``cfg`` is a **complete replacement** —
    unspecified attributes revert to their defaults rather than inheriting from a prior entry.
    The typical pattern is to deny all first (``{"quantizer_name": "*", "enable": False}``), then
    selectively enable and configure target quantizers in subsequent entries.

    **``enable`` and ``cfg`` are independent:**

    - An entry with ``cfg`` (and optionally ``enable``) fully replaces the matched quantizer's
      attributes. If ``enable`` is omitted, the quantizer is implicitly enabled.
    - ``{"enable": False}`` without ``cfg`` **only** toggles the matched quantizers off, leaving
      all other attributes unchanged.
    - ``{"enable": True}`` without ``cfg`` **only** toggles the matched quantizers on, using
      whatever attributes they currently have (or their defaults if never configured).

    See :ref:`quant-cfg` for the full format reference and common patterns.
    """
    quant_cfg = normalize_quant_cfg_list(quant_cfg)
    # Whether wildcard-free names walk only their subtree, which follows the model's _modules,
    # decided once, before any entry applies, for a call with enough of them: not where fnmatch
    # ignores case, nor where named_modules can list other paths or the model can run the caller's
    # code, nor while PyTorch's global registration hooks, a mode other than a device context, or
    # the Python dispatcher are set: configuring a quantizer runs them, and they can rewire the
    # model mid-call. Code run from elsewhere, such as a warnings or logging handler, a finalizer,
    # another thread, a trace or profile function, a patched function or a custom op kernel, must
    # not rewire the model or raise. Checking before any entry applies keeps the caller's code out
    # of the entries that walk the whole model ahead of the first name too, where it could leave a
    # value whose release rewires the model after a later check.
    exact_entries = sum(map(_names_one_quantizer, quant_cfg))
    subtree = False
    if exact_entries >= _EXACT_ENTRIES_FOR_CHECK:
        try:
            subtree = (
                _CASE_SENSITIVE_NAMES
                and not _runs_global_hooks()
                and _allows_subtree_walk(quant_model)
            )
        except Exception:
            # A model the check cannot read, such as one holding a non-module child, or that the
            # full walk raises on, as on a tree too deep for named_modules, is walked whole, which
            # raises as it reaches that point, as it did.
            subtree = False
    for entry in quant_cfg:
        # Each entry is scanned before its fields are read: reading them, as in testing its
        # parent_class for truth, can run the caller's code. An entry holding the caller's code runs
        # it as it applies, between its matches too, and can leave what the loop releases only as
        # the next entry rebinds what it read, which can run it again: either can rewire the model,
        # so the call walks it whole from such an entry on.
        if subtree:
            # The checks of an entry, which only the shortcut makes, run deeper than the full walk
            # and can run out of stack where it would not: the model is then walked whole.
            try:
                subtree = not _runs_callers_code(entry)
            except RecursionError:
                subtree = False
        quantizer_name: str = entry["quantizer_name"]
        cfg = entry["cfg"]  # None, dict, or list — always explicit after normalization
        enable: bool = entry["enable"]  # always explicit after normalization
        parent_class_name = entry.get("parent_class")
        if parent_class_name:
            # Matching a parent_class entry runs the __getattr__ of the modules on a match's path,
            # such as a DynamicModule's, which can rewire the model too.
            subtree = False
            try:
                parent_class = QuantModuleRegistry[parent_class_name]
            except KeyError:
                raise ValueError(
                    f"parent_class {parent_class_name!r} not found in QuantModuleRegistry. "
                    "Make sure the class has a registered quantized equivalent."
                ) from None
        else:
            parent_class = None
        exact = _is_exact(quantizer_name)

        if cfg is None:
            # No cfg: only toggle the enable state, leave all other attributes unchanged.
            set_quantizer_attributes_partial(
                quant_model,
                quantizer_name,
                {"enable": enable},
                parent_class,
                _subtree=bool(subtree),
            )
        else:
            # Has cfg: apply full replacement with the explicit enable value.
            if isinstance(cfg, QuantizerAttributeConfig):
                attributes = cfg.model_copy(update={"enable": enable})
            elif isinstance(cfg, dict):
                attributes = QuantizerAttributeConfig(**cfg, enable=enable)
            else:
                attributes = [
                    c.model_copy(update={"enable": enable})
                    if isinstance(c, QuantizerAttributeConfig)
                    else QuantizerAttributeConfig(**c, enable=enable)
                    for c in cfg
                ]
            # Replacing a quantizer runs its parent's __setattr__, such as a DynamicModule's, and a
            # warning runs the warning or logging handlers, which can rewire the model too: found
            # before an exact entry applies, which then walks the model whole, and as a wildcard
            # entry, which walks it whole anyway, applies.
            if subtree and exact:
                try:
                    subtree = not _replaces_or_warns(
                        quant_model, quantizer_name, attributes, parent_class
                    )
                except RecursionError:  # it matches, compiling the pattern, deeper than a setter
                    subtree = False
            # Pinning amax builds a tensor and stores it, the only tensor operations configuring runs,
            # and building one can warn, as under torch.jit.trace: the rest of the call walks the
            # model whole.
            if subtree and any(
                getattr(a, "constant_amax", None) is not None
                for a in (attributes if isinstance(attributes, list) else [attributes])
            ):
                subtree = False
            if set_quantizer_attributes_full(
                quant_model, quantizer_name, attributes, parent_class, _subtree=bool(subtree)
            ):
                subtree = False


_FUSED_EXPERTS_QUANTIZER_LIST_RE = re.compile(
    r"(weight_quantizers?|input_quantizers?)\.\d+(?=$|\.)"
)


def _normalize_fused_experts_quantizer_name(name: str) -> str:
    """Strip the per-expert index from per-expert quantizer ModuleList names.

    Fused-experts modules register per-expert weight/input quantizers in a
    ``nn.ModuleList``; its children surface as dotted names like
    ``...gate_up_proj_weight_quantizers.0`` (plural) or — if a variant uses
    singular naming — ``...gate_up_proj_weight_quantizer.0``. Neither matches
    the singular-suffix wildcards (``*weight_quantizer``) used in the stock
    configs, so the experts stay at their defaults.

    Return a normalized name where either ``weight_quantizer[s]?.N`` or
    ``input_quantizer[s]?.N`` collapses to the singular form without the index
    so the standard wildcards match.
    """

    def _repl(m: re.Match) -> str:
        base = m.group(1)
        return base.removesuffix("s")

    return _FUSED_EXPERTS_QUANTIZER_LIST_RE.sub(_repl, name)


def _match_quantizer(
    wildcard_or_filter_func: str | Callable,
    name: str,
    module: nn.Module,
    parent_class: type[nn.Module] | None,
    full_model: nn.Module,
):
    if not isinstance(module, (TensorQuantizer, SequentialQuantizer)):
        return False
    if isinstance(wildcard_or_filter_func, str):
        normalized = _normalize_fused_experts_quantizer_name(name)
        if not (
            fnmatch.fnmatch(name, wildcard_or_filter_func)
            or (normalized != name and fnmatch.fnmatch(normalized, wildcard_or_filter_func))
        ):
            return False
    elif callable(wildcard_or_filter_func):
        if not wildcard_or_filter_func(name):
            return False
    else:
        raise NotImplementedError(f"Unsupported type {type(wildcard_or_filter_func)}")

    # Get the parent module of this quantizer. When name has no dots (root-level quantizer),
    # ".".join([]) == "" and get_submodule("") returns the model itself (PyTorch convention).
    return parent_class is None or isinstance(
        full_model.get_submodule(".".join(name.split(".")[:-1])), parent_class
    )


def set_quantizer_attributes_full(
    quant_model: nn.Module,
    wildcard_or_filter_func: str | Callable,
    attributes: QuantizerAttributeConfig | list[QuantizerAttributeConfig],
    parent_class: type[nn.Module] | None = None,
    *,
    _subtree: bool = False,
) -> bool | None:
    """Set quantizer attributes by wildcard or filter function, fully overwriting existing attributes.

    Unlike :func:`set_quantizer_attributes_partial`, this function requires a complete
    :class:`QuantizerAttributeConfig <.config.QuantizerAttributeConfig>` and **replaces** the
    matched quantizer's attributes entirely rather than merging with existing ones.

    Args:
        quant_model: A pytorch model.
        wildcard_or_filter_func: A wildcard string or a filter function. The wildcard string is
            matched against the quantizer module names. The quantizer modules are instances of
            :class:`TensorQuantizer <modelopt.torch.quantization.nn.modules.tensor_quantizer.TensorQuantizer>`.
            The filter function takes a quantizer module name as input and returns ``True`` if the
            quantizer should be adjusted and ``False`` otherwise.
        attributes: A :class:`QuantizerAttributeConfig <.config.QuantizerAttributeConfig>` (or a
            list of them) that **fully replaces** the matched quantizer's current attributes. All
            fields of the config are applied — unspecified fields revert to their defaults.
            If ``attributes`` is a list, the matched
            :class:`TensorQuantizer <nn.modules.tensor_quantizer.TensorQuantizer>`
            modules will be replaced with
            :class:`SequentialQuantizer <nn.modules.tensor_quantizer.SequentialQuantizer>`
            modules having one quantizer per attribute instance in the list.
            See
            :meth:`set_from_attribute_config() <nn.modules.tensor_quantizer.TensorQuantizer.set_from_attribute_config>`
            for details on supported attributes and their types.
        parent_class: (Optional) Restrict matching to quantizers whose immediate parent module is
            an instance of this class. If ``None``, all quantizers matching
            ``wildcard_or_filter_func`` are adjusted.
    """
    # With _subtree, from set_quantizer_by_cfg, a wildcard-free name walks only its subtree, and
    # the call returns whether it replaced a quantizer, between a TensorQuantizer and a
    # SequentialQuantizer, or warned.
    if not isinstance(attributes, (QuantizerAttributeConfig, list)):
        raise ValueError(
            f"Invalid type for attributes: {type(attributes)}, "
            "expected QuantizerAttributeConfig or list of QuantizerAttributeConfig."
        )
    if isinstance(attributes, list) and not all(
        isinstance(attr, QuantizerAttributeConfig) for attr in attributes
    ):
        raise ValueError(
            "All elements in attributes list must be of type QuantizerAttributeConfig."
        )
    ran_other_code = False
    for name, module in (
        _subtree_modules(quant_model, wildcard_or_filter_func)
        if _walks_subtree(wildcard_or_filter_func, _subtree)
        else quant_model.named_modules()
    ):
        if _match_quantizer(wildcard_or_filter_func, name, module, parent_class, quant_model):
            if isinstance(attributes, list):
                if not isinstance(module, SequentialQuantizer):
                    parent_module = quant_model.get_submodule(name.rpartition(".")[0])
                    module = SequentialQuantizer(
                        *(TensorQuantizer() for _ in range(len(attributes)))
                    )
                    setattr(parent_module, name.split(".")[-1], module)
                    ran_other_code = True
                elif len(attributes) != len(module):
                    warnings.warn(
                        f"The number of attributes ({len(attributes)}) does not match the number of "
                        f"quantizers of {module} leading to partial assignment.",
                    )
                    ran_other_code = True
                module.set_from_attribute_config(attributes)
            else:
                if isinstance(module, SequentialQuantizer):
                    # Downgrade SequentialQuantizer back to TensorQuantizer when the
                    # new entry provides a single (non-list) config.
                    parent_module = quant_model.get_submodule(name.rpartition(".")[0])
                    module = TensorQuantizer()
                    setattr(parent_module, name.split(".")[-1], module)
                    ran_other_code = True
                cast("TensorQuantizer", module).set_from_attribute_config(attributes)
    return ran_other_code if _subtree else None


def set_quantizer_attributes_partial(
    quant_model: nn.Module,
    wildcard_or_filter_func: str | Callable,
    partial_attributes: dict[str, Any] | list[dict[str, Any]],
    parent_class: type[nn.Module] | None = None,
    *,
    _subtree: bool = False,
):
    """Update a subset of quantizer attributes by wildcard or filter function, merging with existing attributes.

    Unlike :func:`set_quantizer_attributes_full`, this function accepts an arbitrary subset of
    quantizer attributes as a plain ``dict`` and **merges** them into the matched quantizer's
    current attributes, leaving unspecified attributes unchanged.

    Args:
        quant_model: A pytorch model.
        wildcard_or_filter_func: A wildcard string or a filter function. The wildcard string is
            matched against the quantizer module names. The quantizer modules are instances of
            :class:`TensorQuantizer <modelopt.torch.quantization.nn.modules.tensor_quantizer.TensorQuantizer>`.
            The filter function takes a quantizer module name as input and returns ``True`` if the
            quantizer should be adjusted and ``False`` otherwise.
        partial_attributes: A ``dict`` (or a list of ``dict``) containing only the attributes to
            update. Keys must be valid fields of
            :class:`QuantizerAttributeConfig <.config.QuantizerAttributeConfig>`. Only the
            specified keys are written; all other attributes on the quantizer remain unchanged.
            When a ``dict`` is passed and the matched module is a
            :class:`SequentialQuantizer <nn.modules.tensor_quantizer.SequentialQuantizer>`,
            the dict is broadcast to every sub-quantizer.
            When a ``list`` is passed, the matched module must already be a
            :class:`SequentialQuantizer <nn.modules.tensor_quantizer.SequentialQuantizer>` —
            unlike :func:`set_quantizer_attributes_full`, this function will **not** replace a
            :class:`TensorQuantizer <nn.modules.tensor_quantizer.TensorQuantizer>` with a
            ``SequentialQuantizer``.
            See
            :meth:`set_from_attribute_config() <nn.modules.tensor_quantizer.TensorQuantizer.set_from_attribute_config>`
            for details on supported attributes and their types.
        parent_class: (Optional) Restrict matching to quantizers whose immediate parent module is
            an instance of this class. If ``None``, all quantizers matching
            ``wildcard_or_filter_func`` are adjusted.
    """
    if not isinstance(partial_attributes, (dict, list)):
        raise ValueError(
            f"Invalid type for attributes: {type(partial_attributes)}, expected dictionary or list of dict."
        )
    if isinstance(partial_attributes, list) and not all(
        isinstance(attr, dict) for attr in partial_attributes
    ):
        raise ValueError("All elements in attributes list must be of type dict.")

    for name, module in (
        _subtree_modules(quant_model, wildcard_or_filter_func)
        if _walks_subtree(wildcard_or_filter_func, _subtree)
        else quant_model.named_modules()
    ):
        if _match_quantizer(wildcard_or_filter_func, name, module, parent_class, quant_model):
            module = cast("TensorQuantizer | SequentialQuantizer", module)  # for type checker
            if isinstance(partial_attributes, list):
                if not isinstance(module, SequentialQuantizer):
                    raise ValueError(
                        f"Attributes is a list but {module} is not a SequentialQuantizer."
                    )
                module.set_from_attribute_config(partial_attributes)
            elif isinstance(module, SequentialQuantizer):
                # Broadcast the dict to all sub-quantizers.
                module.set_from_attribute_config([partial_attributes] * len(module))
            else:
                module.set_from_attribute_config(partial_attributes)


@contextmanager
def preserve_quantizer_attributes_context(quant_model: nn.Module):
    """Restore tensor-quantizer properties and Tensor/Sequential types on exit.

    Properties are saved with ``get_modelopt_state(properties_only=True)``. Parameters,
    buffers, and referenced stateful objects such as calibrators are not copied.

    Args:
        quant_model: Model whose quantizer attributes will be preserved.
    """
    original_attributes: dict[str, dict] = {}
    original_types: dict[str, type] = {}
    for name, module in quant_model.named_modules():
        if isinstance(module, SequentialQuantizer):
            # SequentialQuantizer.get_modelopt_state does not support properties_only;
            # save per-sub-quantizer state so we can fully reconstruct on restore.
            original_attributes[name] = {
                "is_sequential_quantizer": True,
                "sub_states": [tq.get_modelopt_state(properties_only=True) for tq in module],
            }
            original_types[name] = SequentialQuantizer
        elif isinstance(module, TensorQuantizer):
            original_attributes[name] = module.get_modelopt_state(properties_only=True)
            original_types[name] = TensorQuantizer

    try:
        yield
    finally:
        # Restore original quantizer types and attributes. If set_quantizer_by_cfg downgraded a
        # SequentialQuantizer to a TensorQuantizer (or vice-versa), we need to re-create the
        # original module type before restoring attributes.
        for name, module in list(quant_model.named_modules()):
            if name not in original_attributes:
                continue
            orig_type = original_types[name]
            if orig_type is SequentialQuantizer and not isinstance(module, SequentialQuantizer):
                saved = original_attributes[name]
                parent_name, _, attr_name = name.rpartition(".")
                parent_module = (
                    quant_model.get_submodule(parent_name) if parent_name else quant_model
                )
                module = SequentialQuantizer(*(TensorQuantizer() for _ in saved["sub_states"]))
                setattr(parent_module, attr_name, module)
                for tq, sub_state in zip(module, saved["sub_states"]):
                    tq.set_from_modelopt_state(sub_state, properties_only=True)
            elif orig_type is TensorQuantizer and not isinstance(module, TensorQuantizer):
                parent_name, _, attr_name = name.rpartition(".")
                parent_module = (
                    quant_model.get_submodule(parent_name) if parent_name else quant_model
                )
                module = TensorQuantizer()
                setattr(parent_module, attr_name, module)
                module.set_from_modelopt_state(original_attributes[name], properties_only=True)
            elif orig_type is TensorQuantizer:
                module.set_from_modelopt_state(original_attributes[name], properties_only=True)
            elif orig_type is SequentialQuantizer:
                saved = original_attributes[name]
                for tq, sub_state in zip(module, saved["sub_states"]):
                    tq.set_from_modelopt_state(sub_state, properties_only=True)


@contextmanager
def set_quantizer_by_cfg_context(quant_model: nn.Module, quant_cfg: RawQuantizeQuantCfgType):
    """Context manager that temporarily applies a quantization config and restores the original state on exit.

    Calls :func:`set_quantizer_by_cfg` on entry and reverts every
    :class:`TensorQuantizer <nn.modules.tensor_quantizer.TensorQuantizer>` in
    ``quant_model`` to its original attributes on exit.

    .. caution::
        Changing stateful attributes such as ``calibrator`` inside this context may produce
        unexpected behavior because those objects are not deep-copied during save/restore.

    Args:
        quant_model: A quantized PyTorch model whose quantizers will be temporarily reconfigured.
        quant_cfg: A quantization config (or list of
            :class:`QuantizerCfgEntry <.config.QuantizerCfgEntry>` dicts) passed directly to
            :func:`set_quantizer_by_cfg`.  Sequential ``cfg`` lists are not allowed.

    Yields:
        None — the context body runs with the new quantizer attributes active.
    """
    quant_cfg = normalize_quant_cfg_list(quant_cfg)

    for entry in quant_cfg:
        if isinstance(entry.get("cfg"), list):
            raise ValueError(
                "Sequential cfg lists are not allowed in set_quantizer_by_cfg_context. "
                "Use only single-dict cfg entries."
            )

    with preserve_quantizer_attributes_context(quant_model):
        set_quantizer_by_cfg(quant_model, quant_cfg)
        yield


def set_quantizer_attribute(
    quant_model: nn.Module,
    wildcard_or_filter_func: str | Callable,
    attribute: Any,
    parent_class: type[nn.Module] | None = None,
):
    """Deprecated: use :func:`set_quantizer_attributes_partial` instead."""
    warnings.warn(
        "set_quantizer_attribute is deprecated, use set_quantizer_attributes_partial "
        "or set_quantizer_attributes_full instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return set_quantizer_attributes_partial(
        quant_model, wildcard_or_filter_func, attribute, parent_class
    )


def register(original_cls: nn.Module, quantized_cls: nn.Module):
    """Register a quantized class for the given un-quantized original class.

    Args:
        original_cls: The original un-quantized class.
        quantized_cls: The quantized class. This class should have a `_setup` method which initializes
            various quantizers called in the forward. The forward function of the quantized class should call the
            quantizers at the correct location.

    Here is an example of defining a quantized class and registering it:

    .. code-block:: python

        import modelopt.torch.quantization as mtq
        from modelopt.torch.quantization.nn import TensorQuantizer


        class QuantLayerNorm(nn.LayerNorm):
            def __init__(self, normalized_shape):
                super().__init__(normalized_shape)
                self._setup()

            def _setup(self):
                # Method to setup the quantizers
                self.input_quantizer = TensorQuantizer()
                self.weight_quantizer = TensorQuantizer()

            def forward(self, input):
                input = self.input_quantizer(input)
                weight = self.weight_quantizer(self.weight)
                return F.layer_norm(input, self.normalized_shape, weight, self.bias, self.eps)


        # Register the custom quantized module
        mtq.register(original_cls=nn.LayerNorm, quantized_cls=QuantLayerNorm)

    """
    assert hasattr(quantized_cls, "_setup"), (
        "Quantized class must have a _setup method which initializes various quantizers."
    )

    QuantModuleRegistry.register({original_cls: original_cls.__name__})(quantized_cls)


def unregister(original_cls: nn.Module):
    """Unregister the quantized class for the given un-quantized original class.

    Args:
        original_cls: The original un-quantized class.

    """
    QuantModuleRegistry.unregister(original_cls)


def export_quantized_model(model: nn.Module, config: _QuantizeExportConfig) -> ConvertReturnType:
    """Export the quantized model to a quantized model."""
    raise NotImplementedError("Exporting a quantized model is not supported yet.")


def restore_export_quantized_model(
    model: nn.Module, config: _QuantizeExportConfig, metadata: MetadataDict
) -> nn.Module:
    """Restores the quantized model from the given state dict."""
    raise NotImplementedError("Restoring a quantized & exported model is not supported yet.")
