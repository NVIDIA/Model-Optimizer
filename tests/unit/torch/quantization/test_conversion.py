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

"""Tests of how ``set_quantizer_by_cfg`` finds the quantizers its entries name."""

import contextlib
import fnmatch
import functools
import importlib.util
import re
import sys
import warnings
import weakref
from collections import OrderedDict
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch._dispatch.python import enable_python_dispatcher
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn.utils import parametrize
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode

import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.conversion as quant_conversion
from modelopt.torch.quantization.calib import MaxCalibrator, MseCalibrator
from modelopt.torch.quantization.config import (
    QuantizerAttributeConfig,
    QuantizerCfgEntry,
    RotateConfig,
)
from modelopt.torch.quantization.ggml.common import _CacheKey
from modelopt.torch.quantization.nn import (
    SequentialQuantizer,
    StaticBlockScaleQuantizer,
    TensorQuantizer,
)

# Quantizers that have not calibrated, as a checkpoint restore and AutoQuantize's finalize replay
# configure them: a calibrator that has calibrated holds tensors, so named entries on a calibrated
# model walk it whole.
_UNCALIBRATED_INT8_CFG = {**mtq.INT8_DEFAULT_CFG, "algorithm": None}


@pytest.mark.parametrize(
    ("case_sensitive", "layout"),
    [
        (True, "plain"),
        (True, "cached-weight"),
        (True, "fused-experts"),
        (True, "shared-layer"),
        (True, "dotted-name"),
        (True, "empty-name"),
        (True, "custom-traversal"),
        (True, "equal-modules"),
        (True, "changing-equality"),
        (True, "attribute-lookup"),
        (True, "class-property"),
        (True, "bound-traversal"),
        (True, "newline-name"),
        (True, "scripted"),
        (True, "served-modules"),
        (True, "modules-property"),
        (True, "dict-subclass"),
        (True, "state-subclass"),
        (True, "dict-property"),
        (True, "state-key"),
        (True, "calibrator-setattr"),
        (True, "class-metaclass"),
        (True, "late-wildcard"),
        (True, "patched-traversal"),
        (True, "str-name"),
        (True, "foreign-member"),
        (True, "parametrized"),
        (True, "tensor-attribute"),
        (True, "held-tuple"),
        (True, "offload-hooks"),
        (True, "calibrator-state"),
        (True, "device-context"),
        (True, "torch-mode"),
        (True, "python-dispatcher"),
        (False, "plain"),
    ],
    ids=[
        "subtree",
        "cached-weight",
        "fused-experts",
        "shared-layer",
        "dotted-name",
        "empty-name",
        "custom-traversal",
        "equal-modules",
        "changing-equality",
        "attribute-lookup",
        "class-property",
        "bound-traversal",
        "newline-name",
        "scripted",
        "served-modules",
        "modules-property",
        "dict-subclass",
        "state-subclass",
        "dict-property",
        "state-key",
        "calibrator-setattr",
        "class-metaclass",
        "late-wildcard",
        "patched-traversal",
        "str-name",
        "foreign-member",
        "parametrized",
        "tensor-attribute",
        "held-tuple",
        "offload-hooks",
        "calibrator-state",
        "device-context",
        "torch-mode",
        "python-dispatcher",
        "case-insensitive",
    ],
)
def test_set_quantizer_by_cfg_finds_named_quantizers_in_one_walk(
    monkeypatch, case_sensitive, layout
):
    """Entries naming one quantizer each, as a finalized AutoQuantize search's, act as wildcards do."""
    monkeypatch.setattr(quant_conversion, "_CASE_SENSITIVE_NAMES", case_sensitive)
    monkeypatch.setattr(quant_conversion, "_EXACT_ENTRIES_FOR_CHECK", 1)

    class FourBitHidingSequential(torch.nn.Sequential):
        hiding = False

        def named_modules(self, *args, **kwargs):
            # A traversal that leaves out 4-bit quantizers, so what it lists changes as entries
            # apply: all its paths are listed at the first exact entry.
            for name, module in super().named_modules(*args, **kwargs):
                if not (
                    self.hiding and isinstance(module, TensorQuantizer) and module.num_bits == 4
                ):
                    yield name, module

    class EqualHolder(torch.nn.Module):
        def __init__(self, num_bits=8):
            super().__init__()
            self.weight_quantizer = TensorQuantizer()
            self.weight_quantizer.num_bits = num_bits

        def __eq__(self, other):
            # Holders of quantizers of one width are equal, which entries can change.
            return (
                isinstance(other, EqualHolder)
                and other.weight_quantizer.num_bits == self.weight_quantizer.num_bits
            )

        def __hash__(self):
            return 0

    class LookupHolder(torch.nn.Module):
        state_reads = 0

        def __getattribute__(self, name):
            if name == "__dict__":
                type(self).state_reads += 1
            return super().__getattribute__(name)

    class State(dict):
        gets = 0

        def get(self, *args):
            type(self).gets += 1
            return super().get(*args)

    class DictHolder(torch.nn.Module):
        reads = 0

        @property
        def __dict__(self):
            type(self).reads += 1
            return torch.nn.Module.__dict__["__dict__"].__get__(self)

    class RecordingMeta(type):
        hooks = 0

        def __hash__(cls):
            RecordingMeta.hooks += 1
            return type.__hash__(cls)

        def __getattribute__(cls, name):
            if name == "__mro__":
                RecordingMeta.hooks += 1
            return type.__getattribute__(cls, name)

    class MetaHolder(torch.nn.Module, metaclass=RecordingMeta):
        pass

    class Key(str):
        compared = 0

        __hash__ = str.__hash__

        def __eq__(self, other):
            type(self).compared += 1
            return str.__eq__(self, other)

    class ClassHolder(torch.nn.Module):
        @property
        def __class__(self):
            return ClassHolder

    class ServedHolder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.__dict__["_served"] = self.__dict__.pop("_modules")

        def __getattr__(self, name):
            if name == "_modules":
                return self.__dict__["_served"]
            return super().__getattr__(name)

    class ModulesHolder(torch.nn.Module):
        @property
        def _modules(self):
            return self.__dict__["_modules"]

        @_modules.setter
        def _modules(self, value):
            self.__dict__["_modules"] = value

    class ForeignMember(torch.nn.Module):
        def set_from_attribute_config(self, attribute_cfg):
            pass

    stock_named_modules = torch.nn.Module.named_modules

    @contextlib.contextmanager
    def root_filtered():
        # An integration's wrap of nn.Module.named_modules that leaves a quantizer out of walks of
        # the whole model.
        def named_modules(self, *args, **kwargs):
            for name, module in stock_named_modules(self, *args, **kwargs):
                if args or kwargs or name != "7.weight_quantizer":
                    yield name, module

        torch.nn.Module.named_modules = named_modules
        try:
            yield
        finally:
            torch.nn.Module.named_modules = stock_named_modules

    contexts = {
        "patched-traversal": root_filtered,
        "device-context": lambda: torch.device("cpu"),
        "torch-mode": lambda: FlopCounterMode(display=False),
        "python-dispatcher": enable_python_dispatcher,
    }
    context = contexts.get(layout, contextlib.nullcontext)

    def quantized():
        layers = (torch.nn.Linear(4, 4) for _ in range(8))
        traversal = layout == "custom-traversal"
        model = (FourBitHidingSequential if traversal else torch.nn.Sequential)(*layers)
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        if layout == "cached-weight":
            # A weak reference, as a GGML quantizer's packed-weight cache holds, keeps the subtree walk.
            model[0].weight_quantizer._quantizer_cache = weakref.ref(model[0].weight)
        elif layout == "shared-layer":
            # A second name for the last layer, which named_modules skips.
            model.add_module("8", model[7])
        elif layout == "dotted-name":
            # setattr, unlike add_module, registers a name with a dot, which named_modules lists.
            setattr(model, "8.weight_quantizer", TensorQuantizer())
        elif layout == "empty-name":
            # Or an empty name, below which named_modules lists names with no dot before them.
            holder = torch.nn.Module()
            holder.weight_quantizer = TensorQuantizer()
            setattr(model, "", holder)
        elif layout == "equal-modules":
            # Two modules that compare equal, the second of which named_modules skips.
            model.add_module("8", EqualHolder())
            model.add_module("9", EqualHolder())
        elif layout == "changing-equality":
            # Or that come to compare equal once an entry makes the first one's quantizer 4-bit.
            model.add_module("8", EqualHolder())
            model.add_module("9", EqualHolder(num_bits=4))
        elif layout == "attribute-lookup":
            # A class's own attribute lookup runs as the walks look its modules up, and its own
            # __class__ as isinstance checks them.
            model.add_module("8", LookupHolder())
        elif layout == "class-property":
            model.add_module("8", ClassHolder())
        elif layout == "bound-traversal":
            # Or an instance whose named_modules lists another module's paths, here without the
            # "inner" level.
            holder = torch.nn.Module()
            holder.inner = torch.nn.Module()
            holder.inner.weight_quantizer = TensorQuantizer()
            holder.named_modules = holder.inner.named_modules
            model.add_module("8", holder)
        elif layout == "fused-experts":
            # A fused experts block keeps one weight quantizer per expert in a list.
            experts = torch.nn.Module()
            experts.gate_up_proj_weight_quantizers = torch.nn.ModuleList(
                TensorQuantizer() for _ in range(4)
            )
            model.add_module("8", experts)
        elif layout == "newline-name":
            # Or a name ending in a newline, which normalizing a fused-experts name keeps.
            experts = torch.nn.Module()
            experts.weight_quantizers = torch.nn.Module()
            setattr(experts.weight_quantizers, "0\n", TensorQuantizer())
            model.add_module("8", experts)
        elif layout == "scripted":
            # TorchScript keeps its children in a dict of its own.
            model.add_module("8", torch.jit.script(torch.nn.Linear(4, 4)))
        elif layout == "served-modules":
            # Or a class serves them, or looks them up, through code of its own.
            model.add_module("8", ServedHolder())
        elif layout == "modules-property":
            model.add_module("8", ModulesHolder())
        elif layout == "dict-subclass":
            model.add_module("8", torch.nn.Module())
            model[8].__dict__["_modules"] = type("Modules", (dict,), {})()
        elif layout == "state-subclass":
            model.add_module("8", torch.nn.Module())
            model[8].__dict__ = State(model[8].__dict__)
        elif layout == "dict-property":
            model.add_module("8", DictHolder())
        elif layout == "state-key":
            # A key equal to a name the check, but no walk, would look up.
            model.add_module("8", torch.nn.Module())
            model[8].weight_quantizer = TensorQuantizer()
            model[8].weight_quantizer.__dict__[Key("_hf_hook")] = None
        elif layout == "class-metaclass":
            # A class whose metaclass's hash and attribute lookup no walk runs.
            model.add_module("8", MetaHolder())
        elif layout == "calibrator-setattr":
            # Configuring a quantizer sets its calibrator's axis through the calibrator's class.
            model.add_module("8", torch.nn.Module())
            model[8].weight_quantizer = TensorQuantizer()
            model[8].weight_quantizer.__dict__["_calibrator"] = TensorQuantizer()
        elif layout == "str-name":
            # A name's own hash and equality run as the subtree walk looks it up.
            model.add_module("8", torch.nn.Module())
            model[8]._modules[type("Name", (str,), {})("weight_quantizer")] = TensorQuantizer()
        elif layout == "foreign-member":
            # A SequentialQuantizer configures its members, here one of the caller's class.
            model.add_module("8", torch.nn.Module())
            model[8].weight_quantizer = SequentialQuantizer(TensorQuantizer(), TensorQuantizer())
            model[8].weight_quantizer[1] = ForeignMember()
        elif layout == "parametrized":
            # A parametrization runs the caller's module as the quantizer reads its amax.
            model[7].weight_quantizer.amax = 1.0
            parametrize.register_parametrization(
                model[7].weight_quantizer, "_amax", torch.nn.Identity()
            )
        elif layout == "tensor-attribute":
            # Code can read what a tensor holds.
            model[7].weight_quantizer.amax = 1.0
            model[7].weight_quantizer._amax.read = print
        elif layout == "held-tuple":
            # Or a modelopt tuple holds, here in backend arguments, which a warning can format.
            model[7].weight_quantizer.backend_extra_args = {
                "key": _CacheKey(print, (), (), torch.float32, torch.device("cpu"), 0)
            }
        elif layout == "offload-hooks":
            # Accelerate's offloading wraps forward, which configuring a quantizer never runs.
            model[0].weight_quantizer._hf_hook = SimpleNamespace(offload=True)
            model[0].weight_quantizer._old_forward = len
            model[0].weight_quantizer.forward = print
        elif layout == "calibrator-state":
            # Or its calibrator holds a value the check cannot see into, which replacing the
            # calibrator drops: dropping it could run code of its own.
            model[7].weight_quantizer._calibrator._quant_func = print
        model.hiding = traversal
        return model

    quant_cfg = [{"quantizer_name": "*", "enable": False}]
    for layer in range(8):
        quant_cfg.append({"quantizer_name": f"{layer}.weight_quantizer", "cfg": {"num_bits": 4}})
        quant_cfg.append({"quantizer_name": f"{layer}.input_quantizer", "enable": True})
    if layout == "changing-equality":
        quant_cfg.append({"quantizer_name": "8.weight_quantizer", "cfg": {"num_bits": 4}})
        quant_cfg.append({"quantizer_name": "9.weight_quantizer", "enable": True})
    elif layout == "fused-experts":
        # The singular name every expert's quantizer normalizes to, then one expert by index.
        quant_cfg.append(
            {"quantizer_name": "8.gate_up_proj_weight_quantizer", "cfg": {"num_bits": 4}}
        )
        quant_cfg.append({"quantizer_name": "8.gate_up_proj_weight_quantizers.2", "enable": False})
    elif layout == "bound-traversal":
        # The name the delegated named_modules lists, which the holder's _modules lack.
        quant_cfg.append({"quantizer_name": "8.weight_quantizer", "enable": True})
    elif layout == "late-wildcard":
        # A wildcard entry with a cfg walks the model once. When it replaces no quantizer, the named
        # entry after it walks its subtree; when it replaces some, the named entry walks the model.
        quant_cfg.append(
            {"quantizer_name": "*output_quantizer", "cfg": {"num_bits": 8}, "enable": False}
        )
        quant_cfg.append({"quantizer_name": "0.output_quantizer", "enable": True})
        quant_cfg.append(
            {"quantizer_name": "*output_quantizer", "cfg": [{"num_bits": 8}] * 2, "enable": False}
        )
        quant_cfg.append({"quantizer_name": "1.output_quantizer", "enable": True})
    # Replacing a quantizer with a SequentialQuantizer, and back, changes the names to find.
    first_replacing = len(quant_cfg)
    quant_cfg.append({"quantizer_name": "2.weight_quantizer", "cfg": [{"num_bits": 4}] * 2})
    quant_cfg.append({"quantizer_name": "2.weight_quantizer.1", "enable": False})
    quant_cfg.append({"quantizer_name": "3.weight_quantizer", "cfg": [{"num_bits": 8}] * 2})
    quant_cfg.append({"quantizer_name": "3.weight_quantizer", "cfg": {"num_bits": 8}})
    if layout == "shared-layer":
        quant_cfg.append({"quantizer_name": "8.weight_quantizer", "enable": False})
    elif layout == "dotted-name":
        quant_cfg.append({"quantizer_name": "8.weight_quantizer", "enable": True})
    elif layout == "empty-name":
        quant_cfg.append({"quantizer_name": "weight_quantizer", "enable": True})
    elif layout == "equal-modules":
        quant_cfg.append({"quantizer_name": "9.weight_quantizer", "enable": False})
    elif layout == "newline-name":
        quant_cfg.append({"quantizer_name": "8.weight_quantizer\n", "enable": True})
    # The same names as one-character wildcards, matched by walking the model.
    walked_cfg = [
        entry
        if quant_conversion._WILDCARD_RE.search(name := entry["quantizer_name"])
        else {**entry, "quantizer_name": f"[{name[0]}]{name[1:]}"}
        for entry in quant_cfg
    ]

    def states(model):
        return {
            name: (
                type(module).__name__,
                isinstance(module, TensorQuantizer)
                and module.get_modelopt_state(properties_only=True),
            )
            # Every registered module, hidden and skipped ones too.
            for name, module in torch.nn.Module.named_modules(model, remove_duplicate=False)
            if isinstance(module, (TensorQuantizer, SequentialQuantizer))
        }

    walked = quantized()
    with context():
        mtq.set_quantizer_by_cfg(walked, walked_cfg)
    named = quantized()
    walks = 0

    def count_walks(frame, event, arg):
        # A walk of the whole model: torch's named_modules called on it, outside any other walk.
        nonlocal walks
        if event == "call" and frame.f_code is stock_named_modules.__code__:
            local = frame.f_locals
            walks += local.get("self") is named and local.get("memo") is None

    previous = sys.getprofile()
    sys.setprofile(count_walks)
    try:
        with context():
            mtq.set_quantizer_by_cfg(named, quant_cfg)
    finally:
        sys.setprofile(previous)
    # The check refuses a class's own lookups, a state dict of a subclass or a key of a str
    # subclass without running them, and reads classes without their metaclass. (Comparing the
    # states compares the keys.)
    assert LookupHolder.state_reads == State.gets == DictHolder.reads == Key.compared == 0
    assert RecordingMeta.hooks == 0
    assert states(named) == states(walked)
    fast = (
        "plain",
        "cached-weight",
        "fused-experts",
        "offload-hooks",
        "device-context",
        "dict-property",
        "class-metaclass",
        "late-wildcard",
    )
    if case_sensitive and layout in fast:
        # Only the check, once, and the "*" entry walk the model, and the entries from the first
        # replacement on.
        late_walks = 3 if layout == "late-wildcard" else 0
        assert walks == 2 + late_walks + len(quant_cfg) - first_replacing
    else:
        # Every entry walks the model: where fnmatch ignores case, or named_modules can list other
        # paths than the model registers, or the model keeps them out of a plain dict, or a
        # quantizer, or a mode or the Python dispatcher, can run the caller's code.
        assert walks == len(quant_cfg)


@pytest.mark.usefixtures("check_at_the_first_named_entry")
@pytest.mark.parametrize("weight_quantizer", ["*weight_quantizer", "0.weight_quantizer"])
@pytest.mark.parametrize("value", ["unhashable-class", "no-module-class"])
def test_set_quantizer_by_cfg_stores_an_opaque_config_value(monkeypatch, weight_quantizer, value):
    """An entry stores a value whose class cannot be hashed, or has no module, as it did before: a
    wildcard call never scans its entries, and a named one counts such a value as the caller's code."""

    class UnhashableMeta(type):
        __hash__ = None

    namespace: dict = {}
    exec("policy_class = type('Policy', (), {})", namespace)  # where no __name__ names a module
    policy_class = (
        UnhashableMeta("Policy", (), {})
        if value == "unhashable-class"
        else namespace["policy_class"]
    )

    scans = []
    scan = quant_conversion._runs_callers_code
    monkeypatch.setattr(
        quant_conversion,
        "_runs_callers_code",
        lambda obj, *args: scans.append(obj) or scan(obj, *args),
    )
    policy = policy_class()
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
    scans.clear()
    cfg = {"num_bits": 8, "backend_extra_args": {"policy": policy}}
    mtq.set_quantizer_by_cfg(model, [{"quantizer_name": weight_quantizer, "cfg": cfg}])
    assert model[0].weight_quantizer.backend_extra_args["policy"] is policy
    assert bool(scans) == (weight_quantizer == "0.weight_quantizer")


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_reads_an_entry_without_its_getattr():
    """An entry whose pydantic state is incomplete applies as it did before: the check reads its
    state without pydantic's __getattr__, which reads the entry's extra state."""

    class Extra(dict):
        def __bool__(self):
            raise AssertionError("the entry's extra state was read")

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
    entry = QuantizerCfgEntry(quantizer_name="0.weight_quantizer", enable=False)
    object.__setattr__(entry, "__pydantic_extra__", Extra())
    object.__delattr__(entry, "__pydantic_private__")
    mtq.set_quantizer_by_cfg(model, [entry])
    assert not model[0].weight_quantizer.is_enabled


@pytest.mark.parametrize("late", ["caller-class", "dict-state", "no-name"])
def test_set_quantizer_by_cfg_reads_each_entry_after_the_entries_before_it(late):
    """An entry of the caller's own class, one whose state is a dict subclass, or one with no
    stored name, is read once the entries before it have applied, as before: counting a call's
    named entries reads only the names modelopt's own entries store in a plain dict."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
    first = {"quantizer_name": "*input_quantizer", "enable": False}

    if late == "no-name":
        entry = QuantizerCfgEntry.model_construct(cfg=None, enable=False, parent_class=None)
        with pytest.raises(KeyError):
            mtq.set_quantizer_by_cfg(model, [first, entry])
        assert not model[0].input_quantizer.is_enabled
        return

    if late == "dict-state":

        class State(dict):
            def get(self, key, default=None):
                assert not model[0].input_quantizer.is_enabled, "read before the first entry"
                return super().get(key, default)

        entry = QuantizerCfgEntry(quantizer_name="0.weight_quantizer", enable=False)
        object.__setattr__(entry, "__dict__", State(vars(entry)))
        mtq.set_quantizer_by_cfg(model, [first, entry])
        assert not model[0].weight_quantizer.is_enabled
        return

    class Late(QuantizerCfgEntry):
        def __getitem__(self, key):
            if key == "quantizer_name":
                assert not model[0].input_quantizer.is_enabled, (
                    "read before the first entry applied"
                )
            return super().__getitem__(key)

    mtq.set_quantizer_by_cfg(
        model, [first, Late(quantizer_name="0.weight_quantizer", enable=False)]
    )
    assert not model[0].weight_quantizer.is_enabled


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_finds_named_quantizers_after_reading_an_entry_shares_a_layer():
    """A named entry acts as its wildcard does when reading one of its fields runs the caller's code,
    which shares a layer and clears that field: an entry is scanned before its fields are read."""

    def configured(input_quantizer, weight_quantizer):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)

        class Selector:
            def __bool__(self):
                model[1] = model[0]  # named_modules skips the second name
                vars(entry)["parent_class"] = None
                return False

        entry = QuantizerCfgEntry.model_construct(
            quantizer_name=weight_quantizer, enable=False, parent_class=Selector()
        )
        # The first named entry checks the model.
        mtq.set_quantizer_by_cfg(
            model, [{"quantizer_name": input_quantizer, "enable": True}, entry]
        )
        assert model[1] is model[0]  # testing the parent_class shared the layer
        return _quantizer_states(model)

    walked = configured("[0].input_quantizer", "[1].weight_quantizer")
    assert configured("0.input_quantizer", "1.weight_quantizer") == walked


@pytest.mark.usefixtures("check_at_the_first_named_entry")
@pytest.mark.parametrize("destructor", ["shares-a-layer", "enables-the-next-entry"])
def test_set_quantizer_by_cfg_finds_named_quantizers_after_an_earlier_entry_releases_a_value(
    destructor,
):
    """A named entry acts as its wildcard does, and as before, when a value an earlier entry read,
    and its quantizer held until that entry overwrote it, is released as the next entry rebinds what
    it read, after reading its name, config and enable, and its destructor shares a layer or
    enables the next entry: an entry holding the caller's code keeps the call on the full walk."""

    def configured(weight_quantizer):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)

        class Selector:
            def __bool__(self):
                vars(first)["parent_class"] = None
                return False

            def __del__(self):
                if destructor == "shares-a-layer":
                    model[1] = model[0]  # named_modules skips the second name
                else:
                    vars(last)["enable"] = True

        selector = Selector()
        model[0].weight_quantizer.backend_extra_args = {"selector": selector}
        # Testing the parent_class clears it, and the full config overwrites the backend arguments.
        first = QuantizerCfgEntry.model_construct(
            quantizer_name="[0].weight_quantizer",
            cfg={"num_bits": 8},
            enable=True,
            parent_class=selector,
        )
        last = QuantizerCfgEntry(quantizer_name=weight_quantizer, enable=False)
        del selector
        mtq.set_quantizer_by_cfg(model, [first, last])
        if destructor == "shares-a-layer":
            assert model[1] is model[0]
        else:
            # The last entry read its enable before it released the selector, as before.
            assert vars(last)["enable"]
            assert not model[1].weight_quantizer.is_enabled
        return _quantizer_states(model)

    walked = configured("[1].weight_quantizer")
    assert configured("1.weight_quantizer") == walked


@pytest.mark.usefixtures("check_at_the_first_named_entry")
@pytest.mark.parametrize("leading", ["temporary-override", "parent-class-getter"])
def test_set_quantizer_by_cfg_finds_named_quantizers_after_a_leading_entry_runs_the_models_code(
    leading,
):
    """A named entry acts as its wildcard does when a leading wildcard entry runs the model's code
    (a quantizer's own set_from_attribute_config that then removes itself, or the root's
    __getattr__ that matching a parent_class runs) which leaves a value only the loop holds, whose
    release shares a layer as the named entry rebinds what it read: the call checks the model
    before any entry applies, and a parent_class entry walks it whole."""

    def configured(weight_quantizer):
        armed = []

        class Sentinel:
            def __del__(self):
                model[1] = model[0]  # named_modules skips the second name

        class Root(torch.nn.Sequential):
            def __getattr__(self, name):
                if armed and vars(armed[0])["cfg"] is not None:
                    # Only the loop's cfg keeps the sentinel once the entry's cfg is cleared.
                    vars(vars(armed[0])["cfg"])["sentinel"] = Sentinel()
                    vars(armed[0])["cfg"] = None
                return super().__getattr__(name)

        model = Root(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        quantizer = model[0].weight_quantizer
        first = {"quantizer_name": "[0].weight_quantizer", "cfg": {"num_bits": 8}}
        if leading == "temporary-override":

            def set_from_attribute_config(attribute_cfg):
                del quantizer.set_from_attribute_config  # the model is stock again
                type(quantizer).set_from_attribute_config(quantizer, attribute_cfg)
                # Only the loop's attributes keep the sentinel.
                vars(attribute_cfg)["sentinel"] = Sentinel()

            quantizer.set_from_attribute_config = set_from_attribute_config
        else:
            first = QuantizerCfgEntry(
                quantizer_name="[0].weight_quantizer", parent_class="nn.Linear", cfg={"num_bits": 8}
            )
            armed.append(first)
        mtq.set_quantizer_by_cfg(
            model, [first, {"quantizer_name": weight_quantizer, "cfg": {"num_bits": 4}}]
        )
        assert model[1] is model[0]  # the release shared the layer
        return _quantizer_states(model)

    walked = configured("[1].weight_quantizer")
    assert configured("1.weight_quantizer") == walked


def test_set_quantizer_by_cfg_matches_a_filter_function_name():
    """An entry whose name is a filter function, which only an unvalidated entry can hold, matches
    the quantizers it accepts, as it did before."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
    entry = QuantizerCfgEntry.model_construct(
        quantizer_name=lambda name: name.endswith("weight_quantizer"),
        cfg=None,
        enable=False,
        parent_class=None,
    )
    mtq.set_quantizer_by_cfg(model, [entry])
    assert not model[0].weight_quantizer.is_enabled
    assert model[0].input_quantizer.is_enabled


def test_set_quantizer_by_cfg_leaves_the_models_walk_open_when_configuring_raises():
    """A call that raises while configuring a match leaves the iterator the model's named_modules
    returned open for its owner, as before: the full walk iterates it directly."""

    class Retaining(torch.nn.Sequential):
        def named_modules(self, *args, **kwargs):
            self.walk = super().named_modules(*args, **kwargs)
            return self.walk

    class Raising(TensorQuantizer):
        armed = False  # constructing a quantizer configures it too

        def set_from_attribute_config(self, *args, **kwargs):
            if type(self).armed:
                raise RuntimeError("configuring failed")
            super().set_from_attribute_config(*args, **kwargs)

    model = Retaining(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
    model[0].weight_quantizer = Raising()
    Raising.armed = True
    with pytest.raises(RuntimeError, match="configuring failed"):
        mtq.set_quantizer_by_cfg(
            model, [{"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8}}]
        )
    assert next(model.walk)[0] == "1"  # the walk resumes after the quantizer that raised


@pytest.mark.usefixtures("check_at_the_first_named_entry")
@pytest.mark.parametrize(
    ("tree", "named", "wildcards", "first_applied"),
    [
        (
            "too-deep",
            ("weight_quantizer", "input_quantizer"),
            ("[w]eight_quantizer", "[i]nput_quantizer"),
            (False, 8),  # disabled
        ),
        (
            "calibrator-state-as-children",
            ("0.weight_quantizer", "1.weight_quantizer"),
            ("[0].weight_quantizer", "[1].weight_quantizer"),
            (True, 4),  # set to 4 bits
        ),
    ],
)
def test_set_quantizer_by_cfg_raises_where_the_full_walk_raises(
    tree, named, wildcards, first_applied
):
    """Named entries raise where their wildcards do, after the same matches applied, when the full
    walk cannot finish: on a module tree too deep for named_modules, which recurses once a level, or
    on one whose children are a calibrator's state, which setting the axis writes a number into. The
    check leaves both to the full walk, so the first entry applies and the second never does."""

    def configured(first, second):
        if tree == "too-deep":
            model = torch.nn.Module()
            model.weight_quantizer = TensorQuantizer()
            model.input_quantizer = TensorQuantizer()
            module = model
            for _ in range(sys.getrecursionlimit()):
                module.add_module("deeper", torch.nn.Module())
                module = module.deeper
            entries = [
                {"quantizer_name": first, "enable": False},
                {"quantizer_name": second, "enable": False},
            ]
            error = RecursionError
        else:
            model = torch.nn.Sequential(
                torch.nn.Linear(4, 4), torch.nn.Linear(4, 4), torch.nn.Module()
            )
            model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
            model[0].weight_quantizer._calibrator.__dict__ = model[2]._modules
            entries = [
                {"quantizer_name": first, "cfg": {"num_bits": 4, "axis": 0}},
                {"quantizer_name": second, "enable": False},
            ]
            error = AttributeError
        with pytest.raises(error):
            mtq.set_quantizer_by_cfg(model, entries)
        quantizers = (
            (model.weight_quantizer, model.input_quantizer)
            if tree == "too-deep"
            else (model[0].weight_quantizer, model[1].weight_quantizer)
        )
        return [(q.is_enabled, q.num_bits) for q in quantizers]

    walked = configured(*wildcards)
    assert walked == [first_applied, (True, 8)]  # the first entry applied, the second never did
    assert configured(*named) == walked


@pytest.mark.parametrize(
    "entry",
    [
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 4}},
        {"quantizer_name": "*weight_quantizer", "enable": False},
    ],
    ids=["full", "partial"],
)
def test_set_quantizer_by_cfg_calls_named_modules_from_where_it_did(entry):
    """A call fits in the recursion limit wherever it did: its setters call the model's
    named_modules from their own frames, as they did, which a named_modules that walks the whole
    model as it is called needs on a tree that nearly fills what the stack leaves."""

    class Eager(torch.nn.Module):
        def named_modules(self, *args, **kwargs):
            return iter(list(super().named_modules(*args, **kwargs)))

    def build(depth):
        model = Eager()
        model.weight_quantizer = TensorQuantizer()
        module = model
        for _ in range(depth):
            module.add_module("deeper", torch.nn.Module())
            module = module.deeper
        return model

    def as_before(model, entries):  # stands for set_quantizer_by_cfg, which called the setter
        return as_the_setter(model)

    def as_the_setter(model):  # which called named_modules from its own frame
        return model.named_modules()

    def fits(call, depth):
        model = build(depth)
        try:
            call(model, [entry])
        except RecursionError:
            return None
        return model

    low, high = 1, sys.getrecursionlimit()  # the deepest tree that fits as before
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if fits(as_before, middle) else (low, middle - 1)
    model = fits(mtq.set_quantizer_by_cfg, low)
    assert model is not None  # it fits from where it did
    assert model.weight_quantizer.num_bits == 4 or not model.weight_quantizer.is_enabled


def test_set_quantizer_by_cfg_applies_a_named_entry_wherever_the_full_walk_does(monkeypatch):
    """A named entry applies from as deep in the stack as the full walk applies it, with the
    matcher's caches cold: the shortcut's checks of the entry, which match a few frames deeper and
    compile the pattern on first use, fall back to the full walk where they run out of stack."""
    monkeypatch.setattr(quant_conversion, "_CASE_SENSITIVE_NAMES", True)

    def num_bits(levels, check_at):
        monkeypatch.setattr(quant_conversion, "_EXACT_ENTRIES_FOR_CHECK", check_at)
        model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        fnmatch._compile_pattern.cache_clear()
        re.purge()

        def caller(levels):
            if levels:
                return caller(levels - 1)
            try:
                mtq.set_quantizer_by_cfg(
                    model, [{"quantizer_name": "0.weight_quantizer", "cfg": {"num_bits": 4}}]
                )
                return model[0].weight_quantizer.num_bits
            except RecursionError:
                return None

        try:
            return caller(levels)
        except RecursionError:  # too deep to reach the call at all
            return None

    walked_whole = sys.maxsize  # a call never names that many quantizers, so is never checked
    low, high = 1, sys.getrecursionlimit()  # the deepest caller the full walk applies it from
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if num_bits(middle, walked_whole) == 4 else (low, middle - 1)
    assert num_bits(low, 1) == 4


def _quantizer_states(model):
    """Every quantizer's state, by name."""
    return {
        name: module.get_modelopt_state(properties_only=True)
        for name, module in model.named_modules()
        if isinstance(module, TensorQuantizer)
    }


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_reads_class_namespaces_only_with_str_keys():
    """A named entry acts as its wildcard does on a model whose module class keeps a key of a str
    subclass in its namespace: looking a name up there compares the keys of equal hash, so the
    check looks only in namespaces of plain-str keys."""
    armed = []

    def configured(weight_quantizer, sub_quantizer):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)

        class Key(str):
            # Equal in hash to a name only the check looks up.
            def __hash__(self):
                return hash("__eq__")

            def __eq__(self, other):
                if armed and model[1] is not model[0]:
                    model[1] = model[0]  # named_modules skips the second name
                return False

        model.add_module("2", type("Holder", (torch.nn.Module,), {Key("holder"): None})())
        armed.append(True)
        try:
            mtq.set_quantizer_by_cfg(
                model,
                [
                    {"quantizer_name": weight_quantizer, "cfg": {"num_bits": 4}},
                    {"quantizer_name": sub_quantizer, "enable": False},
                ],
            )
        finally:
            armed.clear()
        return _quantizer_states(model)

    walked = configured("[0].weight_quantizer", "[1].weight_quantizer")
    assert configured("0.weight_quantizer", "1.weight_quantizer") == walked


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_walks_a_model_the_check_cannot_read():
    """A named entry acts as its wildcard does on a model holding a non-module child: both apply
    the entry's earlier matches, then fail as named_modules reaches that child."""

    def configured(weight_quantizer):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        model._modules["2"] = object()
        with pytest.raises(AttributeError):
            mtq.set_quantizer_by_cfg(model, [{"quantizer_name": weight_quantizer, "enable": False}])
        return model[0].weight_quantizer.is_enabled

    assert configured("0.weight_quantizer") is False
    assert configured("[0].weight_quantizer") is False


def test_set_quantizer_by_cfg_walks_the_model_without_pytorchs_mode_stacks(monkeypatch):
    """Without PyTorch's private mode stacks the module still loads, and a call with named entries
    walks the model whole, as the check cannot see the active modes."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
    monkeypatch.delattr(torch.utils._python_dispatch, "_get_current_dispatch_mode_stack")
    spec = importlib.util.spec_from_file_location(
        f"{quant_conversion.__package__}._without_mode_stacks", quant_conversion.__file__
    )
    conversion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conversion)
    monkeypatch.setattr(conversion, "_EXACT_ENTRIES_FOR_CHECK", 1)
    entry = {"quantizer_name": "0.weight_quantizer", "enable": False}
    conversion.set_quantizer_by_cfg(model, [entry])
    assert not model[0].weight_quantizer.is_enabled


@pytest.mark.parametrize("below", [1, 0], ids=["below", "at"])
def test_set_quantizer_by_cfg_checks_the_model_only_for_enough_named_entries(monkeypatch, below):
    """A call checks the model, at its first named entry, only when it names enough quantizers to
    repay the check; one with fewer walks the model for each, as before."""
    monkeypatch.setattr(quant_conversion, "_CASE_SENSITIVE_NAMES", True)
    checks = []
    check = quant_conversion._allows_subtree_walk
    monkeypatch.setattr(
        quant_conversion, "_allows_subtree_walk", lambda model: checks.append(model) or check(model)
    )
    named = quant_conversion._EXACT_ENTRIES_FOR_CHECK - below
    model = torch.nn.Sequential(*(torch.nn.Linear(2, 2) for _ in range(named)))
    model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
    checks.clear()
    quant_cfg = [{"quantizer_name": f"{i}.weight_quantizer", "enable": False} for i in range(named)]
    mtq.set_quantizer_by_cfg(model, [{"quantizer_name": "*", "enable": True}, *quant_cfg])
    assert len(checks) == (not below)
    assert not any(layer.weight_quantizer.is_enabled for layer in model)


@pytest.fixture
def check_at_the_first_named_entry(monkeypatch):
    # These calls name one or two quantizers, in lowercase, which fnmatch matches alike everywhere.
    monkeypatch.setattr(quant_conversion, "_EXACT_ENTRIES_FOR_CHECK", 1)
    monkeypatch.setattr(quant_conversion, "_CASE_SENSITIVE_NAMES", True)


@pytest.mark.usefixtures("check_at_the_first_named_entry")
@pytest.mark.parametrize(
    ("trigger", "nested"),
    [
        ("calibrator", False),
        ("calibrator", True),
        ("hook", False),
        ("setter", False),
        ("quantizer", False),
        ("getter", False),
        ("config", False),
        ("wrapped", False),
        ("fields", False),
        ("method", False),
        ("tensor", False),
        ("function-mode", False),
        ("dispatch-mode", False),
        ("calibrator-key", False),
    ],
    ids=[
        "later-entry",
        "nested-call",
        "registration-hook",
        "parent-setter",
        "quantizer-class",
        "parent-getter",
        "config-class",
        "wrapped-value",
        "fields-set",
        "instance-method",
        "tensor-subclass",
        "function-mode",
        "dispatch-mode",
        "calibrator-key",
    ],
)
def test_set_quantizer_by_cfg_finds_named_quantizers_after_a_callback_shares_a_layer(
    trigger, nested
):
    """A named entry acts as its wildcard does after code run mid-call shares a layer: a calibrator
    the caller supplies, for a later entry of that call or in a call the calibrator makes, a buffer
    registration hook, the __setattr__ of a parent whose quantizer an entry replaces, a quantizer of
    the caller's class, the __getattr__ a parent_class entry runs to find a match's parent, an
    attribute config of the caller's class, a value wrapped in a builtin or kept in pydantic's
    fields set, a method or tensor subclass a quantizer holds, a key of a str subclass in its
    calibrator's dict, or a torch function or dispatch mode."""

    def configured(weight_quantizer, sub_quantizer):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        sub_entry = {"quantizer_name": sub_quantizer, "enable": False}

        def share():
            if model[1] is not model[0]:
                model[1] = model[0]  # named_modules skips the second name
                if nested:
                    mtq.set_quantizer_by_cfg(model, [sub_entry])

        class SharingCalibrator(MaxCalibrator):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                share()

        def sharing_hook(module, name, buffer):
            share()

        class SharingQuantizer(TensorQuantizer):
            def set_from_attribute_config(self, *args, **kwargs):
                super().set_from_attribute_config(*args, **kwargs)
                share()

        class SharingSequential(torch.nn.Sequential):
            def __getattr__(self, name):
                if name == "0":
                    share()
                return super().__getattr__(name)

        class SharingConfig(QuantizerAttributeConfig):
            def model_copy(self, *args, **kwargs):
                share()
                return super().model_copy(*args, **kwargs)

        class SharingKey(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                share()
                return str.__eq__(self, other)

        class SharingDict(dict):
            def __len__(self):
                share()
                return super().__len__()

        class SharingSet(set):
            def __copy__(self):
                share()
                return set(self)

        class SharingTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                share()
                return super().__torch_function__(func, types, args, kwargs or {})

        class SharingFunctionMode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                share()
                return func(*args, **(kwargs or {}))

        class SharingDispatchMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                share()
                return func(*args, **(kwargs or {}))

        entry = {"quantizer_name": weight_quantizer}
        if trigger == "calibrator":
            # The calibrator as a class, or as a constructor tuple.
            cfg = {"calibrator": SharingCalibrator if nested else (SharingCalibrator, (), {})}
        elif trigger in ("hook", "function-mode", "dispatch-mode"):
            # Pinning amax registers it as a buffer, under the hook, with tensor operations.
            cfg = {"num_bits": 8, "axis": None, "constant_amax": 1.0}
        elif trigger == "calibrator-key":
            # Setting the axis compares the calibrator dict's keys of the same hash.
            calibrator = model[0].weight_quantizer._calibrator
            calibrator.__dict__[SharingKey("_axis")] = calibrator.__dict__.pop("_axis")
            cfg = {"num_bits": 4, "axis": 0}
        elif trigger == "tensor":
            # Pinning amax copies it into the buffer the quantizer holds.
            model[0].weight_quantizer._amax = torch.tensor(1.0).as_subclass(SharingTensor)
            cfg = {"num_bits": 8, "axis": None, "constant_amax": 1.0}
        elif trigger == "wrapped":
            # Unvalidated, so the proxy stays, and the quantizer reads its length.
            cfg = QuantizerAttributeConfig.model_construct(
                num_bits=4, backend_extra_args=MappingProxyType(SharingDict())
            )
        elif trigger == "fields":
            # model_copy() copies the fields set.
            cfg = QuantizerAttributeConfig.model_construct(
                _fields_set=SharingSet({"num_bits"}), num_bits=4
            )
        elif trigger == "method":
            quantizer = model[0].weight_quantizer
            configure = quantizer.set_from_attribute_config

            def sharing_configure(*args, **kwargs):
                configure(*args, **kwargs)
                share()

            quantizer.set_from_attribute_config = sharing_configure
            cfg = {"num_bits": 4}
        elif trigger == "quantizer":
            model[0].weight_quantizer.__class__ = SharingQuantizer
            cfg = {"num_bits": 4}
        elif trigger == "getter":
            # get_submodule looks the parent up through the model's __getattr__.
            model.__class__ = SharingSequential
            entry["parent_class"] = "nn.Linear"
            cfg = {"num_bits": 4}
        elif trigger == "config":
            cfg = SharingConfig(num_bits=4)
        else:

            class SharingLinear(type(model[0])):
                def __setattr__(self, name, value):
                    super().__setattr__(name, value)
                    if isinstance(value, SequentialQuantizer):
                        share()

            model[0].__class__ = SharingLinear
            # A list replaces the quantizer with a SequentialQuantizer, through the parent.
            cfg = [{"num_bits": 4}, {"num_bits": 8}]
        register = torch.nn.modules.module.register_module_buffer_registration_hook
        handle = register(sharing_hook) if trigger == "hook" else None
        mode = {"function-mode": SharingFunctionMode, "dispatch-mode": SharingDispatchMode}
        try:
            with mode[trigger]() if trigger in mode else contextlib.nullcontext():
                mtq.set_quantizer_by_cfg(
                    model,
                    [{**entry, "cfg": cfg}] + ([] if nested else [sub_entry]),
                )
        finally:
            if handle is not None:
                handle.remove()
        assert model[1] is model[0]  # the trigger ran
        # The states compare every attribute a quantizer holds.
        vars(model[0].weight_quantizer).pop("set_from_attribute_config", None)
        return _quantizer_states(model)

    walked = configured("[0].weight_quantizer", "[1].weight_quantizer")
    assert configured("0.weight_quantizer", "1.weight_quantizer") == walked


def test_set_quantizer_by_cfg_offers_a_quantizer_and_its_plural_in_walk_order():
    """Where a module holds both a quantizer and a list of them under its plural name, a named
    entry is offered both in the order the full walk lists them; a name whose path is missing is
    offered nothing, as the full walk matches nothing."""
    model = torch.nn.Module()
    model.weight_quantizers = torch.nn.ModuleList([TensorQuantizer()])
    model.weight_quantizer = TensorQuantizer()
    offered = quant_conversion._subtree_modules(model, "weight_quantizer")
    assert [name for name, _ in offered] == [
        name for name, _ in model.named_modules() if name.startswith("weight_quantizer")
    ]
    assert not list(quant_conversion._subtree_modules(model, "a.weight_quantizer"))


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_finds_named_quantizers_after_a_calibrator_aliases_a_later_match():
    """A named entry acts as its wildcard does when the calibrator it builds puts a quantizer the
    walk has passed in the place of one of the entry's later matches."""

    def configured(weight_quantizer):
        model = torch.nn.Module()
        model.prior = TensorQuantizer()
        # Both slots' names normalize to ``weight_quantizer``, so one entry matches both.
        model.weight_quantizers = torch.nn.ModuleList([TensorQuantizer(), TensorQuantizer()])

        class AliasingCalibrator(MaxCalibrator):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                model.weight_quantizers[1] = model.prior  # named_modules skips the second name

        cfg = {"num_bits": 4, "calibrator": AliasingCalibrator}
        mtq.set_quantizer_by_cfg(model, [{"quantizer_name": weight_quantizer, "cfg": cfg}])
        return _quantizer_states(model)

    assert configured("weight_quantizer") == configured("[w]eight_quantizer")


@pytest.mark.usefixtures("check_at_the_first_named_entry")
@pytest.mark.parametrize(
    ("kind", "same_call"),
    [
        ("calibrator", False),
        ("axis-property", False),
        ("modelopt-named-axis-property", False),
        ("weakref", True),
        ("rotation", False),
        ("rotation", True),
    ],
    ids=[
        "installed-calibrator",
        "axis-property",
        "modelopt-named-axis-property",
        "weakref-calibrator",
        "installed-rotation",
        "rotation-entry",
    ],
)
def test_set_quantizer_by_cfg_finds_named_quantizers_after_a_configured_object_shares_a_layer(
    kind, same_call
):
    """A named entry acts as its wildcard does after a calibrator or rotation config of the caller's
    class, set by an earlier call or entry, or an entry whose calibrator constructor is a weak
    reference to one, shares a layer when a later entry calls into it, as well as a calibrator class
    that names modelopt's module as its own."""
    model = None

    def share():
        model[1] = model[0]  # named_modules skips the second name

    class SharingCalibrator(MaxCalibrator):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "_axis" and value == 0:
                share()

    class AxisSharingCalibrator(MaxCalibrator):
        @property
        def _axis(self):
            return self.__dict__.get("axis")

        @_axis.setter
        def _axis(self, value):
            self.__dict__["axis"] = value
            if value == 0:
                share()

    class ModeloptNamedAxisSharingCalibrator(AxisSharingCalibrator):
        __module__ = MaxCalibrator.__module__

    class SharingRotation(RotateConfig):
        def model_copy(self, *args, **kwargs):
            share()
            return super().model_copy(*args, **kwargs)

    def configured(weight_quantizer, sub_quantizer):
        nonlocal model
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        installed = AxisSharingCalibrator()  # what a weak reference to it constructs
        if kind in ("calibrator", "axis-property", "modelopt-named-axis-property", "weakref"):
            constructor = {
                "calibrator": SharingCalibrator,
                "axis-property": AxisSharingCalibrator,
                "modelopt-named-axis-property": ModeloptNamedAxisSharingCalibrator,
                "weakref": weakref.ref(installed),
            }[kind]
            setting = {"calibrator": constructor}
            # The quantizer keeps its calibrator until after an entry sets its axis.
            trigger = {"cfg": {"num_bits": 4, "axis": 0}}
        else:
            setting = {"rotate": SharingRotation(enable=True)}
            # Disabling a quantizer copies its rotation config.
            trigger = {"enable": False}
        setting_entries = [{"quantizer_name": weight_quantizer, "cfg": setting}]
        entries = [
            {"quantizer_name": weight_quantizer, **trigger},
            {"quantizer_name": sub_quantizer, "cfg": {"num_bits": 6}},
        ]
        if same_call:
            mtq.set_quantizer_by_cfg(model, setting_entries + entries)
        else:
            mtq.set_quantizer_by_cfg(model, setting_entries)
            mtq.set_quantizer_by_cfg(model, entries)
        assert model[1] is model[0]
        return _quantizer_states(model)

    walked = configured("[0].weight_quantizer", "[1].weight_quantizer")
    assert configured("0.weight_quantizer", "1.weight_quantizer") == walked


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_finds_named_quantizers_after_a_warning_formats_a_weak_reference():
    """A named entry acts as its wildcard does when the warning for a list config shorter than a
    SequentialQuantizer formats a weak reference in a stage's backend arguments, whose referent's
    __name__ shares a layer."""
    model = None

    class Referent:
        @property
        def __name__(self):
            model[1] = model[0]  # named_modules skips the second name
            return "referent"

    def configured(output_quantizer, weight_quantizer):
        nonlocal model
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        referent = Referent()
        model[0].output_quantizer = SequentialQuantizer(TensorQuantizer(), TensorQuantizer())
        model[0].output_quantizer[0].backend = "formatted"
        model[0].output_quantizer[0].backend_extra_args = {"ref": weakref.ref(referent)}
        with pytest.warns(UserWarning, match="does not match"):
            mtq.set_quantizer_by_cfg(
                model,
                [
                    {"quantizer_name": output_quantizer, "cfg": [{"num_bits": 8}]},
                    {"quantizer_name": weight_quantizer, "enable": False},
                ],
            )
        assert model[1] is model[0]  # the warning formatted the reference
        return _quantizer_states(model)

    walked = configured("[0].output_quantizer", "[1].weight_quantizer")
    assert configured("0.output_quantizer", "1.weight_quantizer") == walked


@pytest.mark.usefixtures("check_at_the_first_named_entry")
@pytest.mark.parametrize(
    ("warning", "trigger"),
    [
        ("short-list", "0.output_quantizer"),
        ("short-list", "[0].output_quantizer"),
        ("scalar-conversion", "0.output_quantizer"),
        ("tracer", "0.output_quantizer"),
    ],
)
def test_set_quantizer_by_cfg_finds_named_quantizers_after_a_warning_handler_shares_a_layer(
    warning, trigger
):
    """A named entry acts as its wildcard does when a warning handler shares a layer: run for a list
    config shorter than a SequentialQuantizer, whether a named or a wildcard entry warns, or as
    pinning amax converts a tensor that requires grad to a number, or builds a tensor under
    torch.jit.trace."""

    def configured(input_quantizer, output_quantizer, weight_quantizer):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        if warning == "short-list":
            model[0].output_quantizer = SequentialQuantizer(TensorQuantizer(), TensorQuantizer())
            cfg = [{"num_bits": 8}]
        elif warning == "scalar-conversion":
            # A config built without validation keeps the tensor.
            cfg = QuantizerAttributeConfig.model_construct(
                num_bits=8, constant_amax=torch.tensor(1.0, requires_grad=True)
            )
        else:
            cfg = {"num_bits": 8, "axis": None, "constant_amax": 1.0}

        def share(message, category, *args, **kwargs):
            # torch.jit.trace also warns that it is deprecated, before the call.
            if warning != "tracer" or issubclass(category, torch.jit.TracerWarning):
                model[1] = model[0]  # named_modules skips the second name

        def apply():
            mtq.set_quantizer_by_cfg(
                model,
                [
                    # The first named entry checks the model, before the warning.
                    {"quantizer_name": input_quantizer, "enable": True},
                    {"quantizer_name": output_quantizer, "cfg": cfg},
                    {"quantizer_name": weight_quantizer, "enable": False},
                ],
            )

        # PyTorch warns of the conversion once per process unless told to warn always.
        warn_always = torch.is_warn_always_enabled()
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = share
            torch.set_warn_always(True)
            try:
                if warning == "tracer":
                    torch.jit.trace(lambda x: apply() or x + 0, torch.ones(1), check_trace=False)
                else:
                    apply()
            finally:
                torch.set_warn_always(warn_always)
        assert model[1] is model[0]  # the handler ran
        return _quantizer_states(model)

    walked = configured("[0].input_quantizer", "[0].output_quantizer", "[1].weight_quantizer")
    assert configured("0.input_quantizer", trigger, "1.weight_quantizer") == walked


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_finds_named_quantizers_after_a_setting_registers_a_module():
    """A named entry acts as its wildcard does after an entry's setting is a quantizer the model
    holds, which setting it on another quantizer registers as that one's child: an entry holding
    anything but plain values, builtin containers and modelopt's configs walks the model whole."""

    def configured(weight_quantizer, member):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        prior = TensorQuantizer()
        # Plain hook registries, so that none of the quantizer's state stops the scan.
        for name, value in list(vars(prior).items()):
            if type(value) is OrderedDict:
                vars(prior)[name] = dict(value)
        # Registered before the weight quantizer, so that named_modules lists it first.
        children = list(model[0]._modules.items())
        model[0]._modules.clear()
        for name, child in children:
            if name == "weight_quantizer":
                model[0]._modules["prior"] = prior
            model[0]._modules[name] = child
        installed = QuantizerAttributeConfig.model_construct(num_bits=8, backend_extra_args=prior)
        mtq.set_quantizer_by_cfg(
            model,
            [
                {"quantizer_name": weight_quantizer, "cfg": installed},
                {"quantizer_name": member, "enable": False},
            ],
        )
        assert model[0].weight_quantizer._modules["backend_extra_args"] is prior
        assert prior.is_enabled  # named_modules lists it once, as prior
        return _quantizer_states(model)

    walked = configured("[0].weight_quantizer", "[0].weight_quantizer.backend_extra_args")
    assert configured("0.weight_quantizer", "0.weight_quantizer.backend_extra_args") == walked


@pytest.mark.usefixtures("check_at_the_first_named_entry")
@pytest.mark.parametrize(
    "target",
    [
        "calibrator",
        "amax-storage",
        "symbolic-size",
        "quant-func-destructor",
        "metadata-array",
        "static-amax",
        "named-member",
    ],
)
def test_set_quantizer_by_cfg_finds_named_quantizers_after_a_dropped_value_shares_a_layer(target):
    """A named entry acts as its wildcard does when configuring a quantizer drops a value whose
    finalizer shares a layer: its stock calibrator, the storage of the amax that calibrator
    collected, a symbolic size the calibrator holds, the half-precision amax a static block-scale
    quantizer replaces with a float32 one as the entry pins amax, or a member the quantizer
    registers under the name of a setting the entry overwrites. Or a value whose destructor does: an
    MSE calibrator's quant_func, or what an array a calibrator keeps holds in its dtype's
    metadata."""

    def configured(weight_quantizer, sub_quantizer):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)

        def share():
            model[1] = model[0]  # named_modules skips the second name

        class Destructs:
            def __del__(self):
                share()

        class QuantFunc(Destructs):
            def __call__(self, x, amax):
                return x

        quantizer = model[0].weight_quantizer
        held = None  # what the finalizer is on; the destructor cases need none
        if target == "calibrator":
            held = quantizer._calibrator
        elif target == "amax-storage":
            # PyTorch keeps the storage's Python object while the amax holds the storage.
            quantizer._calibrator.collect(torch.randn(4, 4))
            held = quantizer._calibrator._calib_amax.untyped_storage()
        elif target == "symbolic-size":
            size = torch.Size([ShapeEnv().create_unbacked_symint()])
            quantizer._calibrator._axis, held = size, size[0].node
            del size
        elif target == "quant-func-destructor":
            quantizer._calibrator = MseCalibrator(torch.ones(1), quant_func=QuantFunc())
        elif target == "metadata-array":
            # Only the array's dtype holds the object, in its metadata.
            calibrator = quantizer._calibrator = MaxCalibrator(track_amax=True)
            dtype = np.dtype(np.float32, metadata={"owner": Destructs()})
            calibrator._amaxs.append(np.zeros(1, dtype=dtype))
            del calibrator, dtype
        elif target == "named-member":
            # Configuring sets the block sizes to None, which drops a member registered there.
            del quantizer.__dict__["_block_sizes"]
            held = TensorQuantizer()
            quantizer.add_module("_block_sizes", held)
        elif target == "static-amax":
            StaticBlockScaleQuantizer.from_tensor_quantizer(quantizer)
            held = torch.ones((), dtype=torch.float16)
            quantizer.register_buffer("_amax", held)
        finalizer = None if held is None else weakref.finalize(held, share)
        del quantizer, held
        cfg = {"num_bits": 4}
        if target == "static-amax":
            cfg["constant_amax"] = 1.0
        mtq.set_quantizer_by_cfg(
            model,
            [
                {"quantizer_name": weight_quantizer, "cfg": cfg},
                {"quantizer_name": sub_quantizer, "enable": False},
            ],
        )
        assert finalizer is None or not finalizer.alive  # configuring dropped the value
        assert model[1] is model[0]  # the finalizer or destructor shared the layer
        return _quantizer_states(model)

    walked = configured("[0].weight_quantizer", "[1].weight_quantizer")
    assert configured("0.weight_quantizer", "1.weight_quantizer") == walked


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_finds_named_quantizers_after_a_callback_drops_an_installed_value():
    """A named entry acts as its wildcard does when a calibrator the caller supplies drops a value an
    earlier entry installed, whose finalizer replaces a layer a later entry configures: the scan of
    an entry keeps nothing it read past that entry, so the finalizer runs in the callback."""

    def configured(names):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        replacement = mtq.quantize(
            torch.nn.Sequential(torch.nn.Linear(4, 4)), _UNCALIBRATED_INT8_CFG
        )
        replaced, in_callback = [], []

        def replace():
            model[1] = replacement[0]
            replaced.append(True)

        class DroppingCalibrator(MaxCalibrator):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                model[0].weight_quantizer.backend_extra_args.pop("owner")
                in_callback.append(bool(replaced))

        # model_copy() is shallow, so the quantizer shares these backend arguments with the config,
        # and they alone hold the set.
        owner = {0}
        installed = QuantizerAttributeConfig(num_bits=4, backend_extra_args={"owner": owner})
        weakref.finalize(owner, replace)
        del owner
        mtq.set_quantizer_by_cfg(
            model,
            [
                {"quantizer_name": names[0], "cfg": installed},
                {"quantizer_name": names[1], "cfg": {"calibrator": (DroppingCalibrator, (), {})}},
                {"quantizer_name": names[2], "enable": False},
            ],
        )
        assert in_callback == [True]  # dropping the set ran the finalizer in the callback
        assert model[1] is replacement[0]  # which the last entry then configured
        assert not model[1].weight_quantizer.is_enabled
        return _quantizer_states(model)

    walked = configured(["[0].weight_quantizer", "[0].input_quantizer", "[1].weight_quantizer"])
    assert configured(["0.weight_quantizer", "0.input_quantizer", "1.weight_quantizer"]) == walked


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_acts_as_the_full_walk_from_a_deep_caller():
    """Named entries act as their wildcards do when called from deep in a stack whose C frames take
    recursion slots too, as an lru_cache wrapper's do on CPython 3.11: on a tree that fits what the
    Python frames above leave, both apply the same entries and raise the same error, if any."""

    def configured(first, second):
        outcome = {}

        @functools.cache
        def caller(levels):
            if levels:
                return caller(levels - 1)
            frame, frames = sys._getframe(), 0
            while frame is not None:
                frame, frames = frame.f_back, frames + 1
            model = torch.nn.Module()
            model.weight_quantizer = TensorQuantizer()
            model.input_quantizer = TensorQuantizer()
            module = model
            for _ in range(sys.getrecursionlimit() - frames - 64):
                module.add_module("deeper", torch.nn.Module())
                module = module.deeper
            try:
                mtq.set_quantizer_by_cfg(
                    model,
                    [
                        {"quantizer_name": first, "enable": False},
                        {"quantizer_name": second, "enable": False},
                    ],
                )
            except RecursionError as error:
                outcome["error"] = type(error)
            outcome["states"] = (
                model.weight_quantizer.is_enabled,
                model.input_quantizer.is_enabled,
            )
            return 0

        caller(sys.getrecursionlimit() // 4)
        return outcome

    walked = configured("[w]eight_quantizer", "[i]nput_quantizer")
    assert configured("weight_quantizer", "input_quantizer") == walked


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_reads_no_state_of_a_calibrator_of_the_callers_class():
    """The check rejects a calibrator of the caller's class before reading its state, which runs
    the class's own __dict__: a call that only toggles quantizers never reads it, as before."""
    reads = []

    class Recording(MaxCalibrator):
        @property
        def __dict__(self):
            reads.append(self)
            return super().__dict__

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
    model[0].weight_quantizer._calibrator = Recording()
    reads.clear()
    mtq.set_quantizer_by_cfg(
        model,
        [
            {"quantizer_name": "0.weight_quantizer", "enable": False},
            {"quantizer_name": "0.input_quantizer", "enable": False},
        ],
    )
    assert not reads
    assert not model[0].weight_quantizer.is_enabled


@pytest.mark.usefixtures("check_at_the_first_named_entry")
def test_set_quantizer_by_cfg_hashes_no_class_a_calibrator_holds():
    """The check reads what a calibrator holds, such as an MSE calibrator's quant_func, without
    hashing its class, whose metaclass can run code of its own; the full walk never hashes it."""
    hashes = []

    class Meta(type):
        def __hash__(cls):
            hashes.append(cls)
            return id(cls)

    class QuantFunc(metaclass=Meta):
        def __call__(self, x, amax):
            return x

    def configured(weight_quantizer, sub_quantizer):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
        model[0].weight_quantizer._calibrator = MseCalibrator(torch.ones(1), quant_func=QuantFunc())
        hashes.clear()
        mtq.set_quantizer_by_cfg(
            model,
            [
                {"quantizer_name": weight_quantizer, "enable": False},
                {"quantizer_name": sub_quantizer, "enable": False},
            ],
        )
        assert not hashes
        return _quantizer_states(model)

    walked = configured("[0].weight_quantizer", "[1].weight_quantizer")
    assert configured("0.weight_quantizer", "1.weight_quantizer") == walked


def test_set_quantizer_by_cfg_holds_no_entry_state_while_entries_apply():
    """A call holds no entry's state while its entries apply, as before: when a calibrator the
    caller supplies replaces a later entry's state and drops a value that state shared with a
    quantizer, the value's finalizer runs in the callback, so the later entry configures the layer
    the finalizer installs."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    model = mtq.quantize(model, _UNCALIBRATED_INT8_CFG)
    replacement = mtq.quantize(torch.nn.Sequential(torch.nn.Linear(4, 4)), _UNCALIBRATED_INT8_CFG)
    replaced, in_callback = [], []

    def replace():
        model[1] = replacement[0]
        replaced.append(True)

    # The quantizer's backend arguments and the last entry's config alone hold the set.
    owner = {0}
    model[0].weight_quantizer.backend_extra_args = {"owner": owner}
    last = QuantizerCfgEntry(
        quantizer_name="1.weight_quantizer",
        cfg=QuantizerAttributeConfig(num_bits=8, backend_extra_args={"owner": owner}),
    )

    class DroppingCalibrator(MaxCalibrator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            object.__setattr__(last, "__dict__", {**vars(last), "cfg": None, "enable": False})
            model[0].weight_quantizer.backend_extra_args.pop("owner")
            in_callback.append(bool(replaced))

    weakref.finalize(owner, replace)
    del owner
    first = QuantizerCfgEntry(
        quantizer_name="0.input_quantizer", cfg={"calibrator": (DroppingCalibrator, (), {})}
    )
    mtq.set_quantizer_by_cfg(model, [first, last])
    assert in_callback == [True]  # dropping the set ran the finalizer in the callback
    assert model[1] is replacement[0]  # which the last entry then configured
    assert not model[1].weight_quantizer.is_enabled
