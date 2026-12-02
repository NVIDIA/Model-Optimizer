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

import pickle
from collections import UserDict
from collections.abc import Mapping
from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY
from modelopt.torch.quantization.nn import QuantLinearConvBase, TensorQuantizer
from modelopt.torch.quantization.nn.modules.quant_linear import RealQuantLinear
from modelopt.torch.quantization.qtensor import INT4QTensor, QTensorWrapper
from modelopt.torch.quantization.utils.core_utils import (
    _has_suspended_accelerate_offload,
    enable_weight_access_and_writeback,
    has_accelerate_offload,
    module_name_maps,
)

try:
    from accelerate import cpu_offload, disk_offload
    from accelerate import hooks as accelerate_hooks
    from accelerate.hooks import AlignDevicesHook, ModelHook, add_hook_to_module
    from accelerate.utils import set_module_tensor_to_device
    from accelerate.utils.offload import PrefixedDataset

except ImportError:
    pytest.skip("accelerate not available", allow_module_level=True)


def offload_weight_access(*args, **kwargs):
    # Keep the Accelerate-only tests collectable without the optional HF integration.
    pytest.importorskip("transformers")
    from modelopt.torch.quantization.plugins.accelerate import weight_access_and_writeback_context

    return weight_access_and_writeback_context(*args, **kwargs)


def offload_dispatch(*args, **kwargs):
    pytest.importorskip("transformers")
    return enable_weight_access_and_writeback(*args, **kwargs)


def test_linear_with_accelerate_monkey_patched_forward():
    module_test = nn.Linear(16, 16)
    add_hook_to_module(module_test, ModelHook())

    mtq.replace_quant_module(module_test)
    assert module_test._old_forward.__func__ == QuantLinearConvBase.forward

    module_test.input_quantizer.enable_calib()
    module_test.weight_quantizer.enable_calib()

    module_ref = nn.Linear(16, 16)
    mtq.replace_quant_module(module_ref)

    module_ref.load_state_dict(module_test.state_dict())

    x = torch.randn(1, 16)
    out1 = module_test(x)
    out2 = module_ref(x)
    assert torch.allclose(out1, out2)

    module_test.input_quantizer.load_calib_amax()
    module_test.weight_quantizer.load_calib_amax()

    assert module_test.input_quantizer.amax is not None
    assert module_test.weight_quantizer.amax is not None


def test_tensor_quantizer_modelopt_state_with_accelerate_hook():
    """Verify accelerate hook attributes are excluded from modelopt state.

    When accelerate's add_hook_to_module patches a TensorQuantizer, it adds
    _hf_hook, _old_forward, and an instance-level forward (a functools.partial
    wrapping a local function). These must be excluded from the modelopt state
    dict, otherwise torch.save / pickle will fail with:
        AttributeError: Can't get local object 'add_hook_to_module.<locals>.new_forward'
    """
    tq = TensorQuantizer()
    add_hook_to_module(tq, ModelHook())

    # The hook should have injected these instance attributes
    assert hasattr(tq, "_hf_hook")
    assert hasattr(tq, "_old_forward")
    assert "forward" in tq.__dict__

    # None of the accelerate attributes should appear in the modelopt state
    state = tq.get_modelopt_state()
    accelerate_attrs = {"_hf_hook", "_old_forward", "forward"}
    leaked = accelerate_attrs & state.keys()
    assert not leaked, f"Accelerate attributes leaked into modelopt state: {leaked}"

    # The state dict must be picklable (torch.save uses pickle internally)
    pickle.dumps(state)


def test_buffer_registered_during_weight_access_survives_buffer_offload():
    """GPTQ's payload pin is registered while the offloaded weight is materialized; the hook must
    still be able to reload it after offloading the module again."""
    torch.manual_seed(0)
    model = nn.Linear(512, 8, bias=False)
    inputs = torch.randn(128, 512)
    iq1_s_weights = {"num_bits": "iq1_s", "block_sizes": {-1: 256}, "backend": "ggml"}
    quant_cfg = [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*weight_quantizer", "cfg": iq1_s_weights, "enable": True},
    ]
    mtq.quantize(model, {"quant_cfg": quant_cfg, "algorithm": "max"}, lambda m: m(inputs))
    weights_map = {name: value.detach().clone() for name, value in model.state_dict().items()}
    hook = AlignDevicesHook(
        execution_device="cpu",
        offload=True,
        offload_buffers=True,
        place_submodules=True,
        weights_map=weights_map,
    )
    add_hook_to_module(model, hook)

    gptq = {"method": "gptq", "block_size": 256, "perc_damp": 0.3}
    mtq.calibrate(model, algorithm=gptq, forward_loop=lambda m: m(inputs))

    (pin_key,) = [key for key in weights_map if key.endswith("_ggml_pinned_iq1_s")]
    decoded = GGML_FORMAT_REGISTRY["iq1_s"].dequantize(
        weights_map[pin_key], torch.tensor((8, 512)), dtype=torch.float32
    )
    torch.testing.assert_close(model(inputs), inputs @ decoded.T)


@pytest.mark.parametrize("buffer_case", ["local", "sparse", "new_nested", "new_nested_resident"])
def test_weight_access_keeps_buffer_persistence_local_to_its_owner(buffer_case, monkeypatch):
    model = nn.Linear(4, 4, bias=False)
    model.register_buffer("scale", torch.ones(4))
    model.child = nn.Module()
    if buffer_case == "local":
        model.child.register_buffer("scale", torch.full((4,), 2.0), persistent=False)
    elif buffer_case == "sparse":
        model.child.register_buffer(
            "scale", torch.sparse_coo_tensor([[1, 3]], [2.0, 2.0], (4,), check_invariants=True)
        )
    weights = model.state_dict() if buffer_case != "sparse" else {"weight": model.weight.detach()}
    add_hook_to_module(
        model,
        AlignDevicesHook(
            execution_device="cpu",
            offload=True,
            offload_buffers=buffer_case != "sparse",
            place_submodules=buffer_case.startswith("new_nested"),
            weights_map=weights,
        ),
    )
    if buffer_case == "new_nested_resident":
        model._hf_hook.pre_forward(model)
    devices = {name: tensor.device for name, tensor in model.named_buffers()}
    keys = model.state_dict().keys()
    persistence = {owner: owner._non_persistent_buffers_set.copy() for owner in model.modules()}
    sets = {owner: owner._non_persistent_buffers_set for owner in model.modules()}
    inputs = torch.ones(1, 4)
    with offload_dispatch(model, model):
        torch.testing.assert_close(model.scale, torch.ones(4))
        if buffer_case == "local":
            torch.testing.assert_close(model.child.scale, torch.full((4,), 2.0))
        elif buffer_case == "sparse":
            torch.testing.assert_close(
                model.child.scale.to_dense(), torch.tensor([0.0, 2.0, 0.0, 2.0])
            )
        else:
            model.child.register_buffer("scratch", torch.full((4,), 2.0), persistent=False)
            model.child.register_buffer("keep", torch.full((4,), 3.0))
            scratch = model.child.scratch
            persistence[model.child].add("scratch")
            devices.update(
                {
                    "child.scratch": torch.device("cpu"),
                    "child.keep": model.weight.device
                    if buffer_case.endswith("resident")
                    else torch.device("meta"),
                }
            )
            keys = set(keys) | {"child.keep"}
        expected = model(inputs).detach()
    assert model.state_dict().keys() == keys
    assert {name: tensor.device for name, tensor in model.named_buffers()} == devices
    assert {owner: owner._non_persistent_buffers_set for owner in model.modules()} == persistence
    assert all(owner._non_persistent_buffers_set is saved for owner, saved in sets.items())
    torch.testing.assert_close(model(inputs), expected)
    if buffer_case.startswith("new_nested"):
        assert model.child.scratch is scratch
        assert "child.scratch" not in weights
        torch.testing.assert_close(weights["child.keep"], torch.full((4,), 3.0))
        set_tensor = accelerate_hooks.set_module_tensor_to_device
        armed = False

        def fail_placement(owner, name, device, *args, **kwargs):
            nonlocal armed
            if owner is model and name == "scale" and str(device) == failure_device and armed:
                armed = False
                raise RuntimeError("native placement failed")
            return set_tensor(owner, name, device, *args, **kwargs)

        for failure_device in ("cpu", "meta"):
            armed = True
            with monkeypatch.context() as patch:
                patch.setattr(accelerate_hooks, "set_module_tensor_to_device", fail_placement)
                with pytest.raises(RuntimeError, match="native placement failed"):
                    model(inputs)
            assert all(owner._non_persistent_buffers_set is saved for owner, saved in sets.items())
            assert {
                owner: owner._non_persistent_buffers_set for owner in model.modules()
            } == persistence
            torch.testing.assert_close(model(inputs), expected)


@pytest.mark.parametrize("offload_mode", ["direct_hook", "cpu_offload"])
def test_weight_access_restores_owners_after_later_onload_failure(offload_mode):
    model = nn.Sequential(*(nn.Linear(4, 4, bias=False) for _ in range(4)))
    for owner in model:
        owner.register_buffer("scale", torch.ones(4))
    originals = [
        {name: value.detach().clone() for name, value in owner.state_dict().items()}
        for owner in model
    ]
    if offload_mode == "cpu_offload":
        weights_map = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cpu_offload(model, execution_device="cpu", offload_buffers=True, state_dict=weights_map)
        backings = [(weights_map, f"{index}.") for index in range(len(model))]
    else:
        add_hook_to_module(model, ModelHook())
        backings = []
        for owner, original in zip(model, originals, strict=True):
            weights_map = {name: value.clone() for name, value in original.items()}
            add_hook_to_module(
                owner,
                AlignDevicesHook(
                    execution_device="cpu",
                    offload=True,
                    offload_buffers=True,
                    weights_map=weights_map,
                ),
            )
            backings.append((weights_map, ""))
    hooks = [owner._hf_hook for owner in model]

    # The caller already owns this resident update; entering must not reload its stale map.
    for name, value in originals[0].items():
        set_module_tensor_to_device(model[0], name, "cpu", value=value.clone().add_(1))
    resident_weight = model[0].weight.detach().clone()
    mixed_name = "weight" if offload_mode == "direct_hook" else "scale"
    updated = originals[2][mixed_name].clone().add_(2)
    set_module_tensor_to_device(model[2], mixed_name, "cpu", value=updated)
    set_module_tensor_to_device(model[2], mixed_name, "meta")

    # Owner 1 onloads successfully; owner 2 loads its weight then fails on its buffer.
    backing, prefix = backings[2]
    missing_key = prefix + "scale"
    missing = backing.pop(missing_key)
    devices = {name: tensor.device for name, tensor in model.state_dict().items()}
    try:
        with pytest.raises(KeyError) as error, offload_weight_access(model):
            pytest.fail("Weight access yielded after an incomplete onload")
        assert error.value.args == (missing_key,)
        assert {name: tensor.device for name, tensor in model.state_dict().items()} == devices
        assert all(hook.offload for hook in hooks)
        torch.testing.assert_close(model[0].weight, resident_weight, rtol=0, atol=0)
        for index, (owner_backing, owner_prefix) in enumerate(backings):
            for name, value in originals[index].items():
                if index != 2 or name != "scale":
                    torch.testing.assert_close(
                        owner_backing[owner_prefix + name], value, rtol=0, atol=0
                    )
    finally:
        backing[missing_key] = missing

    with offload_weight_access(model):
        assert all(not tensor.is_meta for tensor in model.state_dict().values())
        torch.testing.assert_close(model[0].weight, resident_weight, rtol=0, atol=0)
    assert {name: tensor.device for name, tensor in model.state_dict().items()} == devices
    assert all(hook.offload for hook in hooks)
    inputs = torch.randn(2, 4)
    expected = inputs @ resident_weight.T
    for original in originals[1:]:
        expected = expected @ original["weight"].T
    torch.testing.assert_close(model(inputs), expected)


@pytest.mark.parametrize("offload_mode", ["cpu_offload", "disk_offload"])
@pytest.mark.parametrize("failure_stage", ["body", "writeback", "cleanup", "partial_cleanup"])
def test_weight_access_writeback_failure_preserves_backing_maps(
    offload_mode, failure_stage, tmp_path, monkeypatch
):
    model = nn.Sequential(*(nn.Linear(4, 4, bias=False) for _ in range(3)))
    model[2].weight = model[1].weight
    for owner in model:
        owner.register_buffer("scale", torch.ones(4))
    originals = {name: value.detach().clone() for name, value in model.state_dict().items()}
    if offload_mode == "cpu_offload":
        cpu_offload(model, execution_device="cpu", offload_buffers=True)
    else:
        disk_offload(model, tmp_path / "offload", execution_device="cpu", offload_buffers=True)
    hooks = [owner._hf_hook for owner in model]
    dataset = hooks[0].weights_map.dataset
    backing = getattr(dataset, "state_dict", dataset)
    original_backing = dict(backing)
    tied_map = {}
    for hook in hooks[1:]:
        hook.tied_params_map = tied_map
        hook.tied_params_names.add("weight")

    # An already resident owner can share the CPU backing, as CPU pre_forward does.
    hooks[0].pre_forward(model[0])
    resident_weight = model[0].weight
    sibling = nn.Linear(16, 16, bias=False)
    mtq.replace_quant_module(sibling)
    RealQuantLinear._setup(sibling)
    packed = INT4QTensor(
        sibling.weight.shape, sibling.weight.dtype, torch.zeros((16, 8), dtype=torch.uint8)
    )
    sibling.weight = QTensorWrapper(packed)
    registry = sibling._parameters
    root = nn.ModuleDict({"layers": model, "packed_sibling": sibling})
    devices = {name: value.device for name, value in model.state_dict().items()}
    failure = RuntimeError("late writeback failure")

    def fail_writeback(module, state_dict, prefix, local_metadata):
        if failure_stage == "writeback":
            raise failure

    handle = model[1].register_state_dict_post_hook(fail_writeback)
    post_forward = None
    set_tensor = accelerate_hooks.set_module_tensor_to_device
    armed = True

    def fail_before_last_tensor(owner, name, device, *args, **kwargs):
        nonlocal armed
        if owner is model[1] and name == "scale" and device == "meta" and armed:
            armed = False
            raise failure
        return set_tensor(owner, name, device, *args, **kwargs)

    try:
        with (
            pytest.raises(RuntimeError) as error,
            offload_weight_access(root),
        ):
            post_forward = hooks[1].post_forward

            def fail_cleanup(owner, output):
                post_forward(owner, output)
                if failure_stage == "cleanup":
                    raise failure
                if failure_stage == "writeback":
                    raise RuntimeError("later cleanup failure")

            hooks[1].post_forward = fail_cleanup
            if failure_stage == "partial_cleanup":
                monkeypatch.setattr(
                    accelerate_hooks, "set_module_tensor_to_device", fail_before_last_tensor
                )
            with torch.no_grad():
                for index, owner in enumerate(model):
                    owner.weight = nn.Parameter(originals[f"{index}.weight"] + 1)
                    owner.scale = originals[f"{index}.scale"] + 2
            if failure_stage != "partial_cleanup":
                model[-1].register_buffer(
                    "_ggml_pinned_iq1_s", torch.tensor([3], dtype=torch.uint8)
                )
                model[-1].register_buffer("scale", model[-1].scale + 3, persistent=False)
            if failure_stage == "body":
                del model[1].scale
                model[1].scale = 2.0
                raise failure
        assert error.value is failure
    finally:
        handle.remove()
        if post_forward is not None:
            hooks[1].post_forward = post_forward
        monkeypatch.setattr(accelerate_hooks, "set_module_tensor_to_device", set_tensor)

    assert sibling._parameters is registry
    metadata = sibling.weight.metadata
    sibling.weight = nn.Parameter(sibling.weight.detach().clone(), requires_grad=False)
    assert isinstance(sibling.weight, QTensorWrapper)
    assert sibling.weight.metadata == metadata
    after = model.state_dict()
    assert after.keys() == originals.keys()
    assert {name: after[name].device for name in devices} == devices
    assert all(hook.offload for hook in hooks)
    assert model[0].weight is resident_weight
    assert not any(tied_map.values())
    assert backing.keys() == original_backing.keys()
    for name, value in originals.items():
        torch.testing.assert_close(dataset[name], value, rtol=0, atol=0)
    for name, value in original_backing.items():
        assert backing[name] is value
    if offload_mode == "cpu_offload":
        assert backing["1.weight"].data_ptr() == backing["2.weight"].data_ptr()

    with offload_weight_access(model):
        with torch.no_grad():
            for index, owner in enumerate(model):
                owner.weight.copy_(originals[f"{index}.weight"] + 1)
                owner.scale.copy_(originals[f"{index}.scale"] + 2)
        model[-1].register_buffer("_ggml_pinned_iq1_s", torch.tensor([3], dtype=torch.uint8))
    for name, value in originals.items():
        torch.testing.assert_close(dataset[name], value + (1 if name.endswith("weight") else 2))
    torch.testing.assert_close(
        dataset["2._ggml_pinned_iq1_s"], torch.tensor([3], dtype=torch.uint8)
    )
    inputs = torch.ones(2, 4)
    expected = inputs
    for index in range(3):
        expected = expected @ (originals[f"{index}.weight"] + 1).T
    torch.testing.assert_close(model(inputs), expected)


@pytest.mark.parametrize("mapping_mode", ["unknown", "custom_dict", "custom_userdict"])
def test_weight_access_refuses_custom_mapping_before_onload(mapping_mode, monkeypatch):
    model = nn.Linear(4, 4, bias=False)

    class LazyWeights(Mapping):
        def __getitem__(self, key):
            pytest.fail("Preflight read an unknown lazy mapping")

        def __iter__(self):
            return iter(("weight",))

        def __len__(self):
            return 1

    class RedirectedDict(dict):
        def __getitem__(self, key):
            return super().__getitem__("cpu." + key)

        def __contains__(self, key):
            return super().__contains__("cpu." + key)

    class RedirectedWeights(UserDict):
        def __getitem__(self, key):
            return self.data["cpu." + key]

        def __contains__(self, key):
            return "cpu." + key in self.data

    mapping = (
        LazyWeights()
        if mapping_mode == "unknown"
        else (RedirectedDict if mapping_mode == "custom_dict" else RedirectedWeights)(
            {"cpu.weight": model.weight.detach().double()}
        )
    )
    add_hook_to_module(
        model, AlignDevicesHook(execution_device="cpu", offload=True, weights_map=mapping)
    )
    hook, parameter, registry = model._hf_hook, model.weight, model._parameters
    onloads = []
    pre_forward = hook.pre_forward

    def observe_onload(*args, **kwargs):
        onloads.append(True)
        return pre_forward(*args, **kwargs)

    monkeypatch.setattr(hook, "pre_forward", observe_onload)
    with (
        pytest.raises(ValueError),
        offload_weight_access(model),
    ):
        pytest.fail("Uninspectable mapping yielded")
    assert not onloads and model.weight is parameter and model._parameters is registry
    assert model.weight.is_meta and hook.offload


@pytest.mark.parametrize("buffer_only", [False, True, "resident_child"])
def test_weight_access_dispatches_hookless_composite(buffer_only):
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    if buffer_only:
        for owner in model:
            weight = owner.weight.detach()
            del owner.weight
            owner.register_buffer("weight", weight)
    expected = [owner.weight.detach().clone() + 1 for owner in model]
    for owner in model:
        cpu_offload(owner, execution_device="cpu", offload_buffers=bool(buffer_only))
        if buffer_only == "resident_child":
            owner.resident = nn.Linear(4, 4, bias=False)
    assert not hasattr(model, "_hf_hook")
    with offload_dispatch(model, model), torch.no_grad():
        assert all(not owner.weight.is_meta for owner in model)
        for owner in model:
            owner.weight.add_(1)
    assert all(owner.weight.is_meta for owner in model)
    with offload_dispatch(model, model, writeback=False):
        for owner, weight in zip(model, expected, strict=True):
            torch.testing.assert_close(owner.weight, weight, rtol=0, atol=0)
    assert all(owner.weight.is_meta for owner in model)


@pytest.mark.parametrize("failure_scope", ["inner", "outer"])
@pytest.mark.parametrize("inner_composite", [False, True])
def test_weight_access_dispatches_nested_active_accelerate(inner_composite, failure_scope):
    owner = nn.Linear(4, 4, bias=False)
    model = nn.Sequential(owner)
    original_weight = owner.weight.detach().clone()
    cpu_offload(owner, execution_device="cpu")
    if failure_scope == "outer":
        with (
            pytest.raises(RuntimeError, match="outer body failed"),
            offload_dispatch(model, model),
            torch.no_grad(),
        ):
            owner.weight.data = original_weight + 2
            with offload_dispatch(model if inner_composite else owner, model):
                owner.weight.data = original_weight + 3
            raise RuntimeError("outer body failed")
        assert owner.weight.is_meta
        with offload_dispatch(owner, model, writeback=False):
            torch.testing.assert_close(owner.weight, original_weight)
        return
    with offload_dispatch(model, model), torch.no_grad():
        owner.weight.add_(2)
        original = owner.weight
        expected = original.clone()
        inner = model if inner_composite else owner
        with (
            pytest.raises(RuntimeError, match="nested body failed"),
            offload_dispatch(inner, model),
        ):
            assert owner.weight is original
            owner.weight = nn.Parameter(torch.zeros_like(original))
            raise RuntimeError("nested body failed")
        assert owner.weight is original
        torch.testing.assert_close(owner.weight, expected, rtol=0, atol=0)
    assert owner.weight.is_meta


def test_weight_access_keeps_non_offloading_hooks_on_plain_route():
    model = nn.Sequential(nn.Linear(2, 2, bias=False))
    add_hook_to_module(model[0], ModelHook())
    replacement = nn.Parameter(torch.zeros_like(model[0].weight))
    failure = RuntimeError("caller failed")
    with (
        pytest.raises(RuntimeError) as error,
        enable_weight_access_and_writeback(model, model, rollback=True) as undo,
    ):
        model[0].weight = replacement
        raise failure
    assert error.value is failure
    assert model[0].weight is replacement
    assert undo is None


@pytest.mark.parametrize("child_buffer", [False, True])
def test_weight_access_publishes_duplicate_hook_slots_before_parent_reload(
    monkeypatch, child_buffer
):
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    if child_buffer:
        for owner in model:
            owner.register_buffer("value", torch.ones(4))
    mappings = [
        UserDict({name: value.detach().double() for name, value in owner.state_dict().items()})
        for owner in model
    ]
    parent = {
        f"{index}.{name}": value
        for index, values in enumerate(mappings)
        for name, value in values.items()
    }
    add_hook_to_module(
        model,
        AlignDevicesHook(
            execution_device="cpu", offload=True, place_submodules=True, weights_map=parent
        ),
    )
    for owner, mapping in zip(model, mappings, strict=True):
        add_hook_to_module(
            owner,
            AlignDevicesHook(
                execution_device="cpu",
                offload=True,
                offload_buffers=child_buffer,
                weights_map=mapping,
            ),
        )
    onloads = []
    for owner in model.modules():
        hook = owner._hf_hook
        pre_forward = hook.pre_forward

        def observe_onload(mod, *args, _pre=pre_forward, **kwargs):
            onloads.append(mod)
            return _pre(mod, *args, **kwargs)

        monkeypatch.setattr(hook, "pre_forward", observe_onload)
    inputs = torch.randn(2, 4)
    originals = [mapping["weight"].clone() for mapping in mappings]
    if child_buffer:
        with pytest.raises(ValueError), offload_weight_access(model):
            pytest.fail("Composite yielded with a child's managed buffer still on meta")
        assert all(owner.weight.is_meta and owner.value.is_meta for owner in model)
        assert all(owner._hf_hook.offload for owner in model.modules())
        for mapping, expected in zip(mappings, originals, strict=True):
            torch.testing.assert_close(mapping["weight"], expected)
            torch.testing.assert_close(mapping["value"], torch.ones(4, dtype=torch.float64))
        return
    with offload_weight_access(model), torch.no_grad():
        assert all(owner.weight.dtype == torch.float32 for owner in model)
        model[0].weight.add_(1)
        model[1].weight.sub_(2)
        assert onloads == [model]
        expected = model(inputs).detach()
    for index, delta in enumerate((1, -2)):
        torch.testing.assert_close(mappings[index]["weight"], originals[index] + delta)
        torch.testing.assert_close(parent[f"{index}.weight"], originals[index] + delta)
        assert mappings[index]["weight"].dtype == parent[f"{index}.weight"].dtype == torch.float64
    model._hf_hook.pre_forward(model)
    try:
        actual = inputs @ model[0].weight.T @ model[1].weight.T
        torch.testing.assert_close(actual, expected)
    finally:
        model._hf_hook.post_forward(model, None)
    torch.testing.assert_close(model(inputs), expected)


@pytest.mark.parametrize("writeback", [False, True])
@pytest.mark.parametrize("resident_field", ["buffer", "weight"])
def test_weight_access_refuses_mixed_quantizer_buffer_placement(writeback, resident_field):
    model = nn.Linear(4, 4, bias=False)
    mtq.replace_quant_module(model)
    for quantizer in model.modules():
        if isinstance(quantizer, TensorQuantizer):
            quantizer.disable()
    model.input_quantizer._enable_pre_quant_scale = True
    model.input_quantizer.pre_quant_scale = torch.ones(4)
    weights = dict(model.state_dict())
    expected_weight = weights["weight"].clone() + 1
    add_hook_to_module(
        model,
        AlignDevicesHook(
            execution_device="cpu",
            offload=True,
            offload_buffers=True,
            place_submodules=True,
            weights_map=weights,
        ),
    )
    field = "input_quantizer._pre_quant_scale" if resident_field == "buffer" else "weight"
    set_module_tensor_to_device(
        model,
        field,
        "cpu",
        value=weights[field].clone() + 3 if resident_field == "buffer" else expected_weight,
    )
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    resident = model.input_quantizer.pre_quant_scale if resident_field == "buffer" else model.weight
    expected = resident.detach().clone()
    refusal = None
    try:
        with offload_dispatch(model, model, writeback=writeback):
            pass
    except ValueError as error:
        refusal = error
    assert all(model.get_parameter(name) is value for name, value in parameters.items())
    assert all(model.get_buffer(name) is value for name, value in buffers.items())
    torch.testing.assert_close(resident, expected, rtol=0, atol=0)
    assert refusal is not None
    assert model._hf_hook.offload


@pytest.mark.parametrize("with_sibling", [False, True])
@pytest.mark.parametrize("recursive", [False, True])
def test_weight_access_refuses_recursive_onload_over_active_child(with_sibling, recursive):
    owner = nn.Linear(4, 4, bias=False)
    parent = nn.Sequential(owner, *([nn.Linear(4, 4, bias=False)] if with_sibling else []))
    model = nn.Sequential(parent)
    backing = dict(parent.state_dict())
    add_hook_to_module(
        parent,
        AlignDevicesHook(
            execution_device="cpu", offload=True, place_submodules=recursive, weights_map=backing
        ),
    )
    add_hook_to_module(
        owner,
        AlignDevicesHook(
            execution_device="cpu", offload=True, weights_map=PrefixedDataset(backing, "0.")
        ),
    )
    with offload_dispatch(owner, model), torch.no_grad():
        owner.weight.add_(7)
        original = owner.weight
        expected = original.clone()
        sibling = parent[1].weight if with_sibling else None
        with (
            pytest.raises(ValueError, match="active descendant"),
            offload_dispatch(model, model),
        ):
            pass
        assert owner.weight is original
        torch.testing.assert_close(owner.weight, expected)
        if with_sibling:
            assert parent[1].weight is sibling
            assert parent[1].weight.is_meta == recursive
    assert owner.weight.is_meta


def test_cpu_weight_access_preserves_quantizer_storage_rebindings():
    owner = nn.Linear(4, 4, bias=False)
    mtq.replace_quant_module(owner)
    quantizer = owner.input_quantizer
    quantizer.pre_quant_scale = torch.ones(4)
    quantizer._calibrator._calib_amax = torch.tensor(2.0)
    cpu_offload(owner, execution_device="cpu")
    with offload_dispatch(owner, owner):
        quantizer.pre_quant_scale = torch.full((4,), 3.0)
        quantizer._calibrator._calib_amax.data = torch.tensor(4.0)
    torch.testing.assert_close(quantizer.pre_quant_scale, torch.full((4,), 3.0))
    torch.testing.assert_close(quantizer._calibrator._calib_amax, torch.tensor(4.0))


@pytest.mark.parametrize("suspended", [None, 0, 1])
def test_weight_access_refuses_multiple_offload_hooks(suspended):
    owner = nn.Linear(4, 4, bias=False)
    original = owner.weight.detach().clone()
    maps = [{"weight": original.clone()} for _ in range(2)]
    hooks = [AlignDevicesHook(execution_device="cpu", offload=True, weights_map=m) for m in maps]
    for hook in hooks:
        add_hook_to_module(owner, hook, append=True)
    if suspended is not None:
        hooks[suspended].pre_forward(owner)
        hooks[suspended].offload = False
    parameter = owner.weight
    with pytest.raises(ValueError), offload_dispatch(owner, owner):
        pytest.fail("An ambiguous offload chain entered")
    assert owner.weight is parameter
    assert all(hook.offload == (index != suspended) for index, hook in enumerate(hooks))
    assert _has_suspended_accelerate_offload(owner) == (suspended is not None)
    for mapping in maps:
        torch.testing.assert_close(mapping["weight"], original)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("route", ["unified", "vllm", "vllm_inplace"])
@pytest.mark.parametrize("custom_hook", [False, True])
def test_export_refuses_suspended_offload_without_detaching_hooks(
    tmp_path, partial, route, custom_hook
):
    # Transformers is optional for the Accelerate-only tests in this module.
    transformers = pytest.importorskip("transformers")
    from modelopt.torch.export import export_hf_checkpoint, export_hf_vllm_fq_checkpoint

    model = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    inputs = torch.tensor([[1, 2, 3, 4]])
    mtq.quantize(model, mtq.INT8_DEFAULT_CFG, lambda m: m(inputs))
    expected = model(inputs).logits.detach()
    cpu_offload(model, execution_device="cpu", offload_buffers=True)
    if custom_hook:
        model.unrelated = nn.Identity()
        hook = ModelHook()
        hook.hooks = None
        add_hook_to_module(model.unrelated, hook)
    hooks = {owner: owner._hf_hook for owner in model.modules() if hasattr(owner, "_hf_hook")}
    unit = model.model.layers[0] if partial else model
    with offload_dispatch(unit, model):
        with pytest.raises(NotImplementedError, match="offload"):
            if route == "unified":
                export_hf_checkpoint(model, export_dir=tmp_path / "export")
            else:
                export_hf_vllm_fq_checkpoint(
                    model,
                    export_dir=tmp_path / "export",
                    inplace_mem_efficient=route == "vllm_inplace",
                )
        assert not (tmp_path / "export").exists()
        assert all(owner._hf_hook is hook for owner, hook in hooks.items())
    torch.testing.assert_close(model(inputs).logits, expected)


@pytest.mark.parametrize("writeback", [False, True])
@pytest.mark.parametrize("buffer_only", [False, True])
def test_weight_access_refuses_partly_resident_owner(writeback, buffer_only):
    owner = nn.Linear(4, 4)
    if buffer_only:
        for name in ("weight", "bias"):
            tensor = getattr(owner, name).detach()
            delattr(owner, name)
            owner.register_buffer(name, tensor)
    cpu_offload(owner, execution_device="cpu", offload_buffers=buffer_only)
    replacement = torch.full((4, 4), 7.0)
    if not buffer_only:
        replacement = nn.Parameter(replacement)
    owner.weight = replacement
    bias = owner.bias
    model = nn.Sequential(owner)
    with (
        pytest.raises(ValueError),
        offload_dispatch(model, model, writeback=writeback),
    ):
        pytest.fail("Mixed placement entered native onload")
    assert owner.weight is replacement and owner.bias is bias
    assert has_accelerate_offload(owner) and bias.is_meta
    torch.testing.assert_close(owner.weight, torch.full((4, 4), 7.0))


@pytest.mark.parametrize("sibling_writer", [False, True])
def test_nested_suspended_owner_does_not_require_writable_backing(sibling_writer):
    class ReadableWeights(UserDict):
        pass

    class InheritedPrefix(PrefixedDataset):
        pass

    owner = nn.Linear(4, 4, bias=False)
    original = owner.weight.detach().clone()
    backing = ReadableWeights({"weight": original.clone()})
    sibling = nn.Linear(4, 4, bias=False)
    shared = {"0.weight": original.clone()}
    root = nn.ModuleDict({"owner": owner, "sibling": sibling})
    add_hook_to_module(
        owner,
        AlignDevicesHook(
            execution_device="cpu",
            offload=True,
            # An opaque wrapper can still resolve to the sibling's exact backing slot.
            weights_map=InheritedPrefix(shared, "0.") if sibling_writer else backing,
        ),
    )
    add_hook_to_module(
        sibling,
        AlignDevicesHook(
            execution_device="cpu", offload=True, weights_map=PrefixedDataset(shared, "0.")
        ),
    )
    with offload_weight_access(owner, writeback=False, root_model=root):
        parameter = owner.weight
        with offload_weight_access(owner, root_model=root):
            assert owner.weight is parameter
        if sibling_writer:
            with (
                pytest.raises(ValueError, match="active descendant"),
                offload_weight_access(sibling, root_model=root),
            ):
                pytest.fail("Nested publication yielded beside an opaque suspended owner")
            assert sibling.weight.is_meta and sibling._hf_hook.offload
        else:
            # Reads that cannot publish remain available beside an opaque suspended owner.
            with offload_weight_access(sibling, writeback=False, root_model=root):
                torch.testing.assert_close(sibling.weight, original)
    torch.testing.assert_close(shared["0.weight"], original)
    assert owner.weight.is_meta and sibling.weight.is_meta


@pytest.mark.parametrize("conflict", [False, True])
def test_composite_writeback_publishes_one_source_per_backing_slot(conflict):
    class StatefulLinear(nn.Linear):
        def get_extra_state(self):
            # Non-tensor extra state is part of state_dict but has no backing slot.
            return {"step": 1}

        def set_extra_state(self, state):
            pass

    model = nn.Sequential(StatefulLinear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    original = model[0].weight.detach().clone()
    backing = {"weight": original.clone()}
    for owner in model:
        add_hook_to_module(
            owner, AlignDevicesHook(execution_device="cpu", offload=True, weights_map=backing)
        )
    published = nn.Parameter(original + 7)
    with (
        pytest.raises(ValueError, match="conflicting sources") if conflict else nullcontext(),
        offload_dispatch(model, model),
    ):
        model[0].weight = published
        model[1].weight = nn.Parameter(original + 11) if conflict else published
    torch.testing.assert_close(backing["weight"], original if conflict else original + 7)
    assert all(owner.weight.is_meta and owner._hf_hook.offload for owner in model)


def test_failed_weight_access_preserves_unmanaged_lazy_initialization():
    owner = nn.Linear(4, 4)
    owner.lazy = nn.LazyLinear(4)
    backing = {
        name: tensor.detach().clone() for name, tensor in owner.named_parameters(recurse=False)
    }
    add_hook_to_module(
        owner, AlignDevicesHook(execution_device="cpu", offload=True, weights_map=backing)
    )
    model = nn.Sequential(owner)
    inputs = torch.ones(1, 4)
    failure = RuntimeError("caller failed")
    with pytest.raises(RuntimeError) as error, offload_dispatch(model, model):
        expected = owner.lazy(inputs).detach().clone()
        weight = owner.lazy.weight
        raise failure
    assert error.value is failure
    assert owner.lazy.weight is weight
    assert owner.lazy.weight.shape == (4, 4)
    torch.testing.assert_close(owner.lazy(inputs), expected)
    assert owner.weight.is_meta


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("separate_wrapper", [False, True])
@pytest.mark.parametrize("sharing", ["module", "parameter", "empty", "backing"])
def test_nested_weight_access_refuses_shared_child_publication(separate_wrapper, sharing, indexed):
    layer = nn.Linear(4, 4, bias=False)
    original = layer.weight.detach().clone()
    other = layer if sharing == "module" else nn.Linear(4, 4, bias=False)
    other.weight = nn.Parameter(original.clone())
    empty = nn.Module()
    model = nn.ModuleDict(
        {
            "left": nn.Sequential(layer, *([empty] if sharing == "empty" else [])),
            "right": nn.Sequential(other, *([empty] if sharing == "empty" else [])),
        }
    )
    maps = [{"0.weight": original.clone()} for _ in range(2)]
    if sharing == "backing":
        maps[1] = maps[0]
    for owner, weights in zip(model.values(), maps, strict=True):
        add_hook_to_module(
            owner,
            AlignDevicesHook(
                execution_device="cpu",
                offload=True,
                offload_buffers=sharing == "empty",
                place_submodules=True,
                weights_map=weights,
            ),
        )
    if sharing == "parameter":
        # Fully resident replacements are supported even while native offload is enabled.
        layer.weight = other.weight = nn.Parameter(original.clone())
    was_meta = layer.weight.is_meta
    right = model["right"]
    if separate_wrapper:
        model["right"] = nn.Sequential(right)
    inner = model["right"] if separate_wrapper else model
    names = module_name_maps(model) if indexed else None
    with (
        pytest.raises(RuntimeError, match="outer failed"),
        offload_dispatch(model["left"], model, names),
    ):
        if sharing == "parameter":
            layer.weight.data = original + 7
        else:
            layer.weight = nn.Parameter(original + 7)
        replacement = layer.weight
        refusal = None
        try:
            with offload_dispatch(inner, model, names):
                if sharing == "empty":
                    empty.register_buffer("published", torch.ones(2))
                elif sharing == "backing":
                    other.weight = nn.Parameter(original + 11)
        except ValueError as exc:
            refusal = exc
        assert set(maps[1]) == {"0.weight"}
        torch.testing.assert_close(maps[1]["0.weight"], original)
        assert refusal is not None and "active descendant" in str(refusal)
        assert layer.weight is replacement
        raise RuntimeError("outer failed")
    assert layer.weight.is_meta == was_meta
    for weights in maps:
        assert set(weights) == {"0.weight"}
        torch.testing.assert_close(weights["0.weight"], original)
    assert not hasattr(empty, "published")
    right._hf_hook.pre_forward(right)
    try:
        torch.testing.assert_close(other.weight, original)
    finally:
        right._hf_hook.post_forward(right, None)


@pytest.mark.parametrize("mutation", ["inner", "outer", "state_dict"])
def test_nested_writeback_refuses_dynamically_shared_backing_slots(mutation):
    original = torch.arange(4.0)
    backing = {"value": original.clone(), "other": original.clone()}
    left, right = nn.Module(), nn.Module()
    left.register_buffer("value", original.clone())
    right.register_buffer("other", original.clone())
    root = nn.ModuleDict({"left": left, "right": right})
    state_dict_calls = []
    for owner in (left, right):
        add_hook_to_module(
            owner,
            AlignDevicesHook(
                execution_device="cpu", offload=True, offload_buffers=True, weights_map=backing
            ),
        )
    with (
        pytest.raises(RuntimeError, match="outer failed"),
        offload_dispatch(left, root),
    ):
        left.value = original + 7
        refusal = None
        try:
            with offload_dispatch(right, root):
                if mutation == "inner":
                    right.register_buffer("value", original + 11)
                elif mutation == "outer":
                    left.register_buffer("other", original + 11)
                    right.other = original + 13
                else:

                    def shadow_slot(module, state_dict, prefix, metadata):
                        state_dict_calls.append(True)
                        state_dict[prefix + "value"] = original + 11

                    right.register_state_dict_post_hook(shadow_slot)
        except ValueError as error:
            refusal = error
        torch.testing.assert_close(backing["value"], original)
        torch.testing.assert_close(backing["other"], original)
        assert refusal is not None
        assert set(right._buffers) == {"other"}
        assert len(state_dict_calls) == (1 if mutation == "state_dict" else 0)
        raise RuntimeError("outer failed")
    assert left.value.is_meta and right.other.is_meta
    torch.testing.assert_close(backing["value"], original)
    torch.testing.assert_close(backing["other"], original)
