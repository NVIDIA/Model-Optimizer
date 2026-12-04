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

"""Offline end-to-end public Bypass flows, including real native save/restore."""

import copy
import json
import statistics
import subprocess
import sys
import time
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from _test_utils.bypass import BypassNetwork as _Network
from _test_utils.bypass import assert_exact_state, committed_checkpoint
from _test_utils.bypass import bypass_problem as _problem
from torch import nn
from torch.utils._pytree import tree_map

import modelopt.torch.distill as mtd
import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.distill._bypass_capture import ModuleBypassAdapter, mse_statistics
from modelopt.torch.distill._bypass_checkpoint import _rng_state
from modelopt.torch.distill._bypass_runner import _BypassRunner
from modelopt.torch.quantization.ggml import IQ_FORMAT_REGISTRY
from modelopt.torch.quantization.ggml.common import pinned_packed_weight
from modelopt.torch.quantization.ggml.scale_fields import decode_scale_fields, replace_scale_fields
from modelopt.torch.quantization.utils.core_utils import enable_weight_access_and_writeback


@pytest.mark.parametrize("validation_failure", [False, True])
def test_bypass_streams_independent_units_and_finalizes(tmp_path, validation_failure):
    student, teacher, batches = _problem()
    teacher_state = copy.deepcopy(teacher.state_dict())
    initial = (student(batches[0]) - teacher(batches[0])).square().mean().item()
    baseline = copy.deepcopy(student)
    original_codes = {
        name: IQ_FORMAT_REGISTRY[bits]
        .pack(student.get_submodule(name).weight, student.get_submodule(name).weight_quantizer)
        .clone()
        for name, bits in [("mlp", "iq1_m"), ("moe", "iq2_s")]
    }
    teacher_inputs, student_inputs = [], []
    handles = [
        teacher.moe.register_forward_pre_hook(
            lambda m, args: teacher_inputs.append(args[0].detach().clone())
        ),
        student.moe.register_forward_pre_hook(
            lambda m, args: student_inputs.append(args[0].detach().clone())
        ),
    ]
    config = {
        "num_steps": 8,
        "global_batch_size": 2,
        "micro_batch_size": 1,
        "sequence_length": 3,
        "scheduler": "constant",
        "warmup_fraction": 0,
    }

    def validation_batches():
        yield batches[0]
        if validation_failure:
            raise RuntimeError("deliberate validation failure")

    try:
        if validation_failure:
            with pytest.raises(RuntimeError, match="deliberate validation failure"):
                mtd.bypass(
                    student, teacher, batches, config, validation_dataloader=validation_batches()
                )
            result = student
        else:
            result = mtd.bypass(
                student, teacher, batches, config, validation_dataloader=validation_batches()
            )
    finally:
        for handle in handles:
            handle.remove()
    assert result is student
    assert len(teacher_inputs) == len(student_inputs) == 18
    for actual, expected in zip(student_inputs, teacher_inputs):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert student.training and teacher.training and not teacher.head.training
    assert all(torch.equal(teacher_state[k], v) for k, v in teacher.state_dict().items())
    torch.testing.assert_close(student.head.weight, baseline.head.weight, rtol=0, atol=0)
    assert (student(batches[0]) - teacher(batches[0])).square().mean() < initial
    for name, bits in [("mlp", "iq1_m"), ("moe", "iq2_s")]:
        q = student.get_submodule(name).weight_quantizer
        fmt = IQ_FORMAT_REGISTRY[bits]
        payload = pinned_packed_weight(q, bits)
        global_scale, local, _ = decode_scale_fields(original_codes[name], fmt)
        assert torch.equal(
            replace_scale_fields(payload, fmt, global_scale, local), original_codes[name]
        )
    config["micro_batch_size"] = 2
    mtd.bypass(baseline, teacher, batches, mtd.BypassConfig(**config))
    torch.testing.assert_close(student(batches[0]), baseline(batches[0]), rtol=0, atol=0)
    assert not any("repair" in name or "teacher" in name for name, _ in student.named_modules())
    mto.save(student, tmp_path / "student.pt")
    plain = _Network(
        OrderedDict(
            [
                ("mlp", nn.Linear(256, 256, bias=False)),
                ("activation", nn.SiLU()),
                ("moe", nn.Linear(256, 256, bias=False)),
                ("head", nn.Linear(256, 4, bias=False)),
            ]
        )
    )
    restored = mto.restore(plain, tmp_path / "student.pt")
    torch.testing.assert_close(restored(batches[0]), student(batches[0]), rtol=0, atol=0)


def test_bypass_refuses_aliases_and_cleans_failed_replay():
    student, teacher, batches = _problem()
    original = copy.deepcopy(student.state_dict())
    for path in ("missing", "mlp.missing"):
        with pytest.raises(ValueError):
            mtd.bypass(student, teacher, batches, {"num_steps": 0, "modules": [path]})
    with pytest.raises(ValueError):
        mtd.bypass(student, teacher, batches, {"num_steps": 0, "modules": ["", "mlp"]})
    for malformed in (
        {"hidden_states": batches[0]},
        (batches[0],),
        (torch.ones(2, 3, dtype=torch.long),),
        {"inputs_embeds": batches[0]},
    ):
        with pytest.raises(ValueError, match="sequence_length"):
            mtd.bypass(
                student,
                teacher,
                [malformed],
                {"num_steps": 1, "global_batch_size": 2, "sequence_length": 2},
            )
    shared = copy.deepcopy(student)
    shared.moe.input_quantizer = shared.mlp.input_quantizer
    shared.mlp.input_quantizer._if_calib = True
    with pytest.raises(
        ValueError, match="Selected Bypass quantizers are shared with another owner"
    ):
        mtd.bypass(shared, teacher, batches, {"num_steps": 0})
    assert shared.mlp.input_quantizer._if_calib
    teacher.mlp.weight = nn.Parameter(student.mlp.weight.detach())
    with pytest.raises(ValueError):
        mtd.bypass(student, teacher, batches, {"num_steps": 0, "modules": ["mlp"]})
    assert all(torch.equal(v, original[n]) for n, v in student.state_dict().items())
    student, teacher, batches = _problem()
    hook_counts = [(m, len(m._forward_hooks), len(m._forward_pre_hooks)) for m in teacher.modules()]
    flags = [(p, p.requires_grad) for p in [*student.parameters(), *teacher.parameters()]]

    def fail(module, args):
        raise RuntimeError("deliberate replay failure")

    handle = student.moe.register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="deliberate replay"):
            mtd.bypass(
                student,
                teacher,
                batches,
                {"num_steps": 1, "global_batch_size": 2, "sequence_length": 3},
            )
    finally:
        handle.remove()
    assert all(p.requires_grad == flag for p, flag in flags)
    assert all(
        len(m._forward_hooks) == after and len(m._forward_pre_hooks) == before
        for m, after, before in hook_counts
    )
    assert not any("repair" in n for n, _ in student.named_modules())


@pytest.mark.parametrize("reader", ["reused_storage", "shared_positions", "cache_keyword"])
def test_bypass_preserves_reader_samples_and_shared_positions(reader):
    student, teacher, batches = _problem()
    batches = [batch[:, :2].clone() for batch in batches[:2]]
    observed = []
    handle = teacher.mlp.register_forward_pre_hook(
        lambda module, args: observed.append(args[0].clone())
    )
    if reader == "cache_keyword":
        original_forward = teacher.forward

        def forward(hidden_states, use_cache=True):
            assert use_cache is False
            return original_forward(hidden_states)

        teacher.forward = forward

    def read():
        staging = torch.empty_like(batches[0])
        for batch in batches:
            if reader == "reused_storage":
                yield staging.copy_(batch)
            elif reader == "cache_keyword":
                yield (batch,)
            else:
                yield {"hidden_states": batch, "position_ids": torch.arange(2)}

    try:
        mtd.bypass(
            student,
            teacher,
            read(),
            {
                "num_steps": 1,
                "global_batch_size": 4,
                "micro_batch_size": 1,
                "sequence_length": 2,
                "modules": ["mlp"],
            },
        )
    finally:
        handle.remove()
    expected = torch.cat(batches)
    if reader == "shared_positions":
        expected = expected + torch.arange(2)[:, None]
    torch.testing.assert_close(torch.cat(observed), expected, rtol=0, atol=0)


@pytest.mark.parametrize("heldout", [False, True])
def test_bypass_rejects_misaligned_loss_masks_before_slicing(heldout):
    student, teacher, batches = _problem()
    malformed = {"hidden_states": batches[0], "valid_mask": torch.ones(1, 3, dtype=torch.bool)}
    with pytest.raises(ValueError):
        mtd.bypass(
            student,
            teacher,
            batches if heldout else [malformed],
            {
                "num_steps": 1,
                "global_batch_size": 2,
                "micro_batch_size": 1,
                "sequence_length": 3,
                "modules": ["mlp"],
            },
            validation_dataloader=[malformed] if heldout else None,
        )


def test_bypass_validates_held_out_budgets_and_public_arguments():
    student, teacher, batches = _problem()
    recipe = {"num_steps": 1, "global_batch_size": 2, "sequence_length": 3, "modules": ["mlp"]}
    with pytest.raises(ValueError, match="sequence_length"):
        mtd.bypass(
            copy.deepcopy(student),
            teacher,
            batches,
            recipe,
            validation_dataloader=[torch.randn(2, 4, 256)],
        )
    with pytest.raises(TypeError, match="BypassConfig"):
        mtd.bypass(student, teacher, batches, [])
    with torch.inference_mode(), pytest.raises(ValueError, match="inference_mode"):
        mtd.bypass(student, teacher, batches, recipe)
    plain = copy.deepcopy(student)
    plain.config = SimpleNamespace(model_type="llama")
    before = copy.deepcopy(plain.state_dict())
    with torch.no_grad():
        assert mtd.bypass(plain, teacher, batches, recipe) is plain
    assert any(not torch.equal(v, before[k]) for k, v in plain.state_dict().items())


def test_bypass_selects_the_transformers_adapter_for_hf_models():
    from modelopt.torch.distill.plugins.transformers.bypass import _require_transformers

    try:
        _require_transformers()
    except ImportError as exc:
        pytest.skip(str(exc))
    import transformers

    _, _, batches = _problem()
    hf = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size=8,
            hidden_size=8,
            intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=1,
        )
    )
    # Real Transformers models select the decoder-aware adapter, which finds no IQ boundary here.
    with pytest.raises(ValueError, match="eligible text boundaries"):
        mtd.bypass(hf, hf, batches, {"num_steps": 0})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA generator selection")
def test_bypass_forks_rng_on_accelerate_execution_devices(monkeypatch):
    accelerate = pytest.importorskip("accelerate")
    student, teacher, batches = _problem()
    device = torch.cuda.device_count() - 1
    accelerate.cpu_offload(teacher, execution_device=torch.device("cuda", device))
    assert not any(p.is_cuda for p in (*teacher.parameters(), *student.parameters()))
    forked, fork = [], torch.random.fork_rng
    monkeypatch.setattr(
        torch.random,
        "fork_rng",
        lambda devices, **kwargs: forked.append(list(devices)) or fork(devices, **kwargs),
    )
    monkeypatch.setattr(_BypassRunner, "_run", lambda runner, *_: runner.student)
    mtd.bypass(student, teacher, batches, {"num_steps": 1, "global_batch_size": 2})
    assert forked == [[device]]


@pytest.mark.parametrize(
    "mask_kind",
    [
        "valid_mask",
        "loss_mask",
        "attention_mask",
        "attention_with_metadata",
        "additive_attention",
        "weighted_valid",
        "weighted_loss",
        "integer_valid",
        "integer_loss",
        "integer_attention",
        "attention4d",
        "explicit_attention4d",
    ],
)
def test_bypass_normalizes_valid_elements_over_the_whole_update(monkeypatch, mask_kind):
    from modelopt.torch.distill._bypass_optimizer import Lion
    from modelopt.torch.quantization.repair import IQRepairPolicy, plan_iq_repair

    student, teacher, batches = _problem()
    reference = copy.deepcopy(student)
    x = batches[0]
    valid = torch.tensor([[True, True, True], [True, False, False]])
    attention4d = torch.ones(3, 3, dtype=torch.bool).tril()[None, None] & valid[:, None, None, :]
    if mask_kind in ("additive_attention", "weighted_valid", "weighted_loss", "attention4d"):
        key, mask = {
            "additive_attention": (
                "attention_mask",
                torch.zeros_like(valid, dtype=torch.float32).masked_fill_(~valid, -torch.inf),
            ),
            "weighted_valid": ("valid_mask", valid.float() * 0.5),
            "weighted_loss": ("loss_mask", valid.float() * 0.5),
            "attention4d": ("attention_mask", attention4d),
        }[mask_kind]
        before = copy.deepcopy(student.state_dict())
        with pytest.raises(ValueError):
            mtd.bypass(
                student,
                teacher,
                [{"hidden_states": x, key: mask}],
                {"num_steps": 1, "global_batch_size": 2, "sequence_length": 3, "modules": ["mlp"]},
            )
        assert all(torch.equal(value, before[name]) for name, value in student.state_dict().items())
        return
    policy = IQRepairPolicy()
    try:
        fields = policy.prepare_plan(plan_iq_repair([reference.mlp]), 0)
        # Match projection shapes so this isolates normalization from BLAS batch-shape roundoff.
        prediction = torch.cat([reference.mlp(sample) for sample in x.split(1)])
        target = torch.cat([teacher.mlp(sample) for sample in x.split(1)]).detach()
        torch.nn.functional.mse_loss(prediction[valid], target[valid]).backward()
        expected = [p.grad.detach().clone() for p in fields]
    finally:
        policy.close()
    observed = []
    original_step = Lion.step

    def record_actual_gradients(optimizer, *args, **kwargs):
        observed.extend(
            p.grad.detach().clone() for g in optimizer.param_groups for p in g["params"]
        )
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(Lion, "step", record_actual_gradients)
    key = mask_kind if mask_kind in ("valid_mask", "loss_mask") else "attention_mask"
    batch = {"hidden_states": x, key: valid}
    if mask_kind.startswith("integer_"):
        key = {
            "integer_valid": "valid_mask",
            "integer_loss": "loss_mask",
            "integer_attention": "attention_mask",
        }[mask_kind]
        batch = {"hidden_states": x, key: valid.long()}
    if mask_kind == "explicit_attention4d":
        batch.update(valid_mask=valid, attention_mask=attention4d)
    if mask_kind == "loss_mask":
        batch["attention_mask"] = torch.ones_like(valid)
    if mask_kind == "attention_with_metadata":
        batch.update(_packed_seq_ids=torch.tensor([[0, 0, 1], [0, 1, 1]]), padding_mask=~valid)
    mtd.bypass(
        student,
        teacher,
        [batch],
        {
            "modules": ["mlp"],
            "num_steps": 1,
            "global_batch_size": 2,
            "micro_batch_size": 1,
            "sequence_length": 3,
            "max_grad_norm": 1e9,
            "scheduler": "constant",
            "warmup_fraction": 0,
        },
    )
    assert len(observed) == len(expected)
    for actual, wanted in zip(observed, expected):
        torch.testing.assert_close(actual, wanted, rtol=1e-5, atol=1e-10)


@pytest.mark.parametrize(
    ("alias", "offload"),
    [
        ("parameter", False),
        ("storage_view", False),
        ("module", False),
        ("quantizer", False),
        ("router_weight", False),
        ("router_quantizer", False),
        ("parameter", True),
        ("storage_view", True),
        ("router_weight", True),
        ("teacher_storage", False),
        ("teacher_storage", "teacher"),
        ("teacher_storage", "student"),
        ("teacher_storage", "both"),
        ("teacher_storage", "preload_teacher"),
        ("teacher_storage", "preload_student"),
        ("buffer", False),
        ("buffer", True),
    ],
)
def test_bypass_refuses_selected_state_shared_with_excluded_owners(alias, offload):
    student, teacher, batches = _problem()
    selected = "mlp"
    if alias.startswith("router_"):

        class MoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(256, 1, bias=False)
                self.experts = nn.ModuleList([nn.Linear(256, 256, bias=False)])

            def forward(self, x):
                return self.experts[0](x) * self.gate(x).sigmoid()

        teacher = nn.Sequential(OrderedDict([("moe", MoE())]))
        student = mtq.quantize(
            copy.deepcopy(teacher),
            {
                "quant_cfg": [
                    {"quantizer_name": "*", "enable": False},
                    {
                        "quantizer_name": "*weight_quantizer",
                        "cfg": {"num_bits": "iq2_s", "backend": "ggml"},
                    },
                ],
                "algorithm": "max",
            },
            lambda model: model(batches[0]),
        )
        expert, router = student.moe.experts[0], student.moe.gate
        if alias == "router_weight":
            router.weight = nn.Parameter(expert.weight[:1].detach())
        else:
            router.weight_quantizer = expert.weight_quantizer
        selected = "moe"
    elif alias == "buffer":
        control = torch.ones(4)
        student.mlp.register_buffer("shared_control", control)
        student.moe.register_buffer("shared_control", control)
    elif alias == "teacher_storage":
        teacher.mlp.weight = nn.Parameter(student.mlp.weight.detach())
    elif alias == "parameter":
        student.moe.weight = student.mlp.weight
    elif alias == "storage_view":
        student.moe.weight = nn.Parameter(student.mlp.weight.detach().T)
    elif alias == "module":
        student.moe = student.mlp
    else:
        student.moe.weight_quantizer = student.mlp.weight_quantizer
    before = copy.deepcopy(student.state_dict())
    teacher_before = copy.deepcopy(teacher.state_dict())
    if offload in (True, "student", "both", "preload_student"):
        pytest.importorskip("accelerate").cpu_offload(
            student,
            execution_device="cpu",
            offload_buffers=True,
            preload_module_classes=[type(student).__name__] if offload == "preload_student" else [],
        )
    if offload in ("teacher", "both", "preload_teacher"):
        pytest.importorskip("accelerate").cpu_offload(
            teacher,
            execution_device="cpu",
            offload_buffers=True,
            preload_module_classes=[type(teacher).__name__] if offload == "preload_teacher" else [],
        )
    parameters = dict(student.named_parameters(remove_duplicate=False))
    flags = {name: parameter.requires_grad for name, parameter in parameters.items()}
    with pytest.raises(ValueError):
        mtd.bypass(student, teacher, batches, {"num_steps": 0, "modules": [selected]})
    assert all(
        parameter is parameters[name]
        for name, parameter in student.named_parameters(remove_duplicate=False)
    )
    assert {
        name: parameter.requires_grad
        for name, parameter in student.named_parameters(remove_duplicate=False)
    } == flags
    with mtq.utils.enable_weight_access_and_writeback(student, student, writeback=False):
        assert all(torch.equal(value, before[name]) for name, value in student.state_dict().items())
    with mtq.utils.enable_weight_access_and_writeback(teacher, teacher, writeback=False):
        assert all(
            torch.equal(value, teacher_before[name]) for name, value in teacher.state_dict().items()
        )
    assert not any("_local_repair_state" in name for name in student.state_dict())


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("teacher_offload", [False, True], ids=["resident", "cpu-offload"])
def test_public_bypass_preserves_caller_state_and_seeds_initial_reader(fail, teacher_offload):
    initial, teacher, batches = _problem()
    teacher.head.weight.requires_grad_(False)
    if teacher_offload:
        pytest.importorskip("accelerate").cpu_offload(teacher, execution_device="cpu")
    teacher_flags = {
        name: parameter.requires_grad for name, parameter in teacher.named_parameters()
    }
    teacher_modes = {module: module.training for module in teacher.modules()}

    class RandomBatches:
        def __init__(self):
            self.draws = []

        def draw(self):
            value = torch.rand(()).item()
            self.draws.append(value)
            return value * 0.01

        def __iter__(self):
            self.draw()
            return self.read()

        def read(self):
            for index, batch in enumerate(batches):
                if fail and index == 1:
                    raise OSError("reader failure")
                yield batch + self.draw()

    previous = None
    for caller_seed in (101, 203):
        torch.manual_seed(caller_seed)
        caller = (
            torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        )
        data, student = RandomBatches(), copy.deepcopy(initial)
        recipe = {
            "num_steps": 2,
            "global_batch_size": 2,
            "sequence_length": 3,
            "scheduler": "constant",
            "warmup_fraction": 0,
        }
        if fail:
            with pytest.raises(OSError):
                mtd.bypass(student, teacher, data, recipe)
        else:
            mtd.bypass(student, teacher, data, recipe)
        assert {
            name: parameter.requires_grad for name, parameter in teacher.named_parameters()
        } == teacher_flags
        assert all(module.training == mode for module, mode in teacher_modes.items())
        assert torch.equal(torch.get_rng_state(), caller[0])
        assert all(
            torch.equal(torch.cuda.get_rng_state(i), state) for i, state in enumerate(caller[1])
        )
        if previous is not None:
            draws, state = previous
            assert data.draws == draws
            assert all(
                torch.equal(value, state[name]) for name, value in student.state_dict().items()
            )
        previous = (data.draws, copy.deepcopy(student.state_dict()))


@pytest.mark.parametrize("noncurrent", [False, True], ids=["current", "noncurrent"])
@pytest.mark.timeout(180)
def test_native_valid_token_mse_bounds_saved_state(noncurrent):
    pytest.importorskip("triton")
    from modelopt.torch.kernels.quantization.repair import masked_mse_sum

    if noncurrent and torch.cuda.device_count() < 2:
        pytest.skip("Noncurrent loss dispatch requires two CUDA devices")
    if not torch.cuda.is_available():
        pytest.skip("Fused MSE requires CUDA")
    current = torch.cuda.current_device()
    device = torch.device("cuda", (current + int(noncurrent)) % torch.cuda.device_count())
    torch.manual_seed(113)
    for empty in (False, True):
        prediction = (
            torch.randn(1, 32768, 512, device=device, dtype=torch.bfloat16)[..., ::2]
            .detach()
            .requires_grad_(True)
        )
        target = torch.randn_like(prediction)
        valid = torch.rand(1, 32768, device=device) > 0.2
        if empty:
            valid.zero_()
        reference = prediction.detach().float().requires_grad_(True)
        oracle = torch.where(valid[..., None], reference - target.float(), 0).square().sum()
        expected = torch.autograd.grad(oracle, reference)[0].to(prediction.dtype)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(
            lambda x: saved.append((x.shape, x.dtype)) or x, lambda x: x
        ):
            actual, count = mse_statistics(prediction, target, valid)
        assert torch.cuda.current_device() == current
        assert count == valid.sum() * 256
        torch.testing.assert_close(actual, oracle, rtol=1e-6, atol=0)
        observed = torch.autograd.grad(actual, prediction)[0]
        assert torch.cuda.current_device() == current
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        assert (prediction.shape, torch.float32) not in saved

    for dtype, value in ((torch.bfloat16, 1.0001), (torch.float16, 40000.0)):
        for prediction_grad in (False, True):
            for valid in (
                None,
                torch.tensor([[True, False]], device=device),
                torch.zeros((1, 2), device=device, dtype=torch.bool),
            ):
                prediction = torch.zeros((1, 2, 4), device=device, dtype=dtype)[..., ::2]
                prediction.requires_grad_(prediction_grad)
                target = torch.full((1, 2, 4), value, device=device, dtype=torch.float32)[..., ::2]
                target.requires_grad_(True)
                reference_prediction = prediction.detach().float().requires_grad_(True)
                reference_target = target.detach().clone().requires_grad_(True)
                difference = reference_prediction - reference_target
                if valid is not None:
                    difference = torch.where(valid[..., None], difference, 0)
                oracle = difference.square().sum()
                expected = torch.autograd.grad(oracle, (reference_prediction, reference_target))
                actual, count = mse_statistics(prediction, target, valid)
                assert torch.cuda.current_device() == current
                torch.testing.assert_close(actual, oracle, rtol=1e-6, atol=0)
                assert count == (target.numel() if valid is None else valid.sum() * 2)
                inputs = (prediction, target) if prediction_grad else (target,)
                observed = torch.autograd.grad(actual, inputs)
                assert torch.cuda.current_device() == current
                assert torch.isfinite(observed[-1]).all()
                torch.testing.assert_close(observed[-1], expected[1], rtol=0, atol=0)
                if prediction_grad:
                    torch.testing.assert_close(observed[0], expected[0].to(dtype), rtol=0, atol=0)
    prediction = torch.ones(2, 3, device=device, dtype=torch.bfloat16, requires_grad=True)
    target = torch.zeros_like(prediction, requires_grad=True)
    loss, count = mse_statistics(
        prediction, target, torch.zeros(2, device=device, dtype=torch.bool)
    )
    assert loss == count == 0
    for gradient in torch.autograd.grad(loss.sqrt(), (prediction, target)):
        torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)

    prediction = torch.empty(2, 3, 0, device=device, dtype=torch.bfloat16, requires_grad=True)
    target = torch.empty_like(prediction, dtype=torch.float32, requires_grad=True)
    loss, count = mse_statistics(
        prediction, target, torch.ones(2, 3, device=device, dtype=torch.bool)
    )
    assert torch.cuda.current_device() == current
    assert loss == count == 0
    for gradient in torch.autograd.grad(loss, (prediction, target)):
        assert gradient.shape == prediction.shape and gradient.numel() == 0
    assert torch.cuda.current_device() == current

    prediction = torch.zeros(2, 3, device=device, dtype=torch.bfloat16)
    target = torch.zeros_like(prediction, dtype=torch.float32)
    mask = torch.ones(2, device=device, dtype=torch.bool)
    for wrong_prediction, wrong_target, wrong_mask in (
        (torch.zeros(2, 3), target, mask),
        (prediction, torch.zeros(2, 3), mask),
        (prediction, target[:, :2], mask),
        (prediction, target, torch.ones(2, dtype=torch.bool)),
    ):
        with pytest.raises(ValueError):
            masked_mse_sum(wrong_prediction, wrong_target, wrong_mask, 3)
    with pytest.raises(ValueError):
        masked_mse_sum(prediction, target, mask[:1], 3)
    for features in (0, -1, 1.5):
        with pytest.raises(ValueError):
            masked_mse_sum(prediction, target, mask, features)
    # Unused mask entries and empty feature payloads retain their existing safe behavior.
    with torch.cuda.device(device):
        assert (
            masked_mse_sum(prediction, target, torch.ones(4, device=device, dtype=torch.bool), 3)
            == 0
        )
    if torch.cuda.device_count() >= 2:
        other = torch.device("cuda", (device.index + 1) % torch.cuda.device_count())
        other_target = torch.zeros_like(target, device=other)
        with pytest.raises(ValueError):
            masked_mse_sum(prediction, other_target, mask, 3)
        with pytest.raises(ValueError):
            masked_mse_sum(prediction, target, torch.ones(2, device=other, dtype=torch.bool), 3)
        with pytest.raises(ValueError):
            mse_statistics(prediction, other_target)
    assert torch.cuda.current_device() == current


@pytest.mark.parametrize("offload", ["cpu", "disk"])
def test_public_bypass_offloaded_nested_boundary_matches_resident(offload, tmp_path):
    accelerate = pytest.importorskip("accelerate")
    initial, target, batches = _problem()
    initial.mlp, target.mlp = nn.Sequential(initial.mlp), nn.Sequential(target.mlp)
    config = {
        "num_steps": 2,
        "global_batch_size": 2,
        "micro_batch_size": 1,
        "sequence_length": 3,
        "modules": ["mlp"],
        "checkpoint_interval": 1,
    }
    reference = copy.deepcopy(initial)
    mtd.bypass(
        reference,
        copy.deepcopy(target),
        batches,
        {**config, "checkpoint_dir": str(tmp_path / "reference")},
    )
    # Checkpoint-disabled control: offloaded student with the resident teacher.
    control = copy.deepcopy(initial)
    if offload == "cpu":
        accelerate.cpu_offload(control, execution_device="cpu", offload_buffers=True)
    else:
        accelerate.disk_offload(
            control, tmp_path / "control", execution_device="cpu", offload_buffers=True
        )
    assert not hasattr(control.mlp, "_hf_hook")
    devices = {name: parameter.device for name, parameter in control.named_parameters()}
    flags = {name: parameter.requires_grad for name, parameter in control.named_parameters()}
    assert mtd.bypass(control, copy.deepcopy(target), batches, config) is control
    assert {name: parameter.device for name, parameter in control.named_parameters()} == devices
    assert {
        name: parameter.requires_grad for name, parameter in control.named_parameters()
    } == flags
    assert not hasattr(control.mlp[0].weight_quantizer, "_local_repair_state")
    torch.testing.assert_close(control(batches[0]), reference(batches[0]), rtol=0, atol=0)

    class BufferOnlyComposite(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.tensor(1.25))
            self.child = nn.Identity()
            self.child.register_buffer("offset", torch.tensor(0.125))

        def forward(self, hidden_states):
            return hidden_states * self.scale + self.child.offset

    def fresh_pair(label, changed=None, *, preload=False):
        student, teacher = copy.deepcopy(initial), copy.deepcopy(target)
        if changed is not None:
            root = teacher if changed == "teacher" else student
            with torch.no_grad():
                root.head.weight.add_(0.001)  # Frozen and outside selected mlp.
        for role, root in (("student", student), ("teacher", teacher)):
            if preload == "buffers":
                root.add_module("buffer_only", BufferOnlyComposite())
            elif preload:
                root.register_parameter("root_weight", nn.Parameter(torch.ones(())))
            preload_class = BufferOnlyComposite if preload == "buffers" else type(root)
            access = {
                "execution_device": "cpu",
                "offload_buffers": True,
                "preload_module_classes": [preload_class.__name__] if preload else None,
            }
            if offload == "cpu":
                accelerate.cpu_offload(root, **access)
            else:
                accelerate.disk_offload(root, tmp_path / f"{label}-{role}", **access)
            assert not hasattr(root.mlp, "_hf_hook")
        return student, teacher

    def caller_state(*models):
        return [
            (
                {name: (p.device, p.requires_grad) for name, p in model.named_parameters()},
                {name: b.device for name, b in model.named_buffers()},
                {name: m.training for name, m in model.named_modules()},
            )
            for model in models
        ]

    def assert_caller_state(models, expected, *, finalized=False):
        for current, previous in zip(caller_state(*models), expected, strict=True):
            assert current[0] == previous[0]  # Parameter devices and requires_grad.
            assert current[2] == previous[2]  # Per-module caller modes.
            assert all(current[1][name] == device for name, device in previous[1].items())
            assert finalized or current[1].keys() == previous[1].keys()
            for name in current[1].keys() - previous[1].keys():
                # Finalization adds real pinned IQ buffers to the managed layer.
                assert "_ggml_pinned_" in name and current[1][name].type == "meta"

    def backing_state(*roots):
        # Read one real owner at a time, including pinned codes and frozen moe/head
        # outside the selected boundary; never onload either whole model.
        states = []
        for root in roots:
            for path in ("mlp.0", "moe", "head"):
                owner = root.get_submodule(path)
                with enable_weight_access_and_writeback(owner, root, writeback=False):
                    states.append(
                        {
                            key: value.detach().clone()
                            if isinstance(value, torch.Tensor)
                            else copy.deepcopy(value)
                            for key, value in owner.state_dict().items()
                        }
                    )
        return states

    class Interrupted(list):
        def __iter__(self):
            for index, batch in enumerate(list.__iter__(self)):
                if index == 1:
                    raise OSError("Simulated offloaded data-reader interruption")
                yield batch

    student, teacher = fresh_pair("interrupted")
    before = caller_state(student, teacher)
    backing = backing_state(student, teacher)
    caller_rng = _rng_state([])
    with pytest.raises(OSError, match="offloaded data-reader"):
        mtd.bypass(
            student,
            teacher,
            Interrupted(batches),
            {**config, "checkpoint_dir": str(tmp_path / "resumed")},
        )
    assert_caller_state((student, teacher), before)
    assert_exact_state(backing_state(student, teacher), backing)
    assert_exact_state(_rng_state([]), caller_rng)
    generation, saved = committed_checkpoint(tmp_path / "resumed")
    assert saved["step"] == 1
    for role in ("student", "teacher"):
        refused, changed_target = fresh_pair(f"refused-{role}", changed=role)
        before = caller_state(refused, changed_target)
        # Forward reads real backing state while returning all owners to meta.
        outputs = [root(batches[0]).detach().clone() for root in (refused, changed_target)]
        with pytest.raises(ValueError, match="checkpoint identity"):
            mtd.bypass(
                refused,
                changed_target,
                batches,
                {**config, "resume_from": str(generation)},
            )
        assert_caller_state((refused, changed_target), before)
        assert_exact_state(_rng_state([]), caller_rng)
        for root, output in zip((refused, changed_target), outputs, strict=True):
            assert_exact_state(root(batches[0]), output)

    resumed, teacher = fresh_pair("resumed")
    before = caller_state(resumed, teacher)
    assert (
        mtd.bypass(
            resumed,
            teacher,
            batches,
            {
                **config,
                "resume_from": str(tmp_path / "resumed"),
                "checkpoint_dir": str(tmp_path / "resumed"),
            },
        )
        is resumed
    )
    assert_caller_state((resumed, teacher), before, finalized=True)
    assert_exact_state(_rng_state([]), caller_rng)
    _, actual = committed_checkpoint(tmp_path / "resumed")
    _, expected = committed_checkpoint(tmp_path / "reference")
    assert actual["step"] == expected["step"] == 2
    for key in ("fields", "optimizers", "rng_state", "data_position"):
        assert_exact_state(actual[key], expected[key])
    assert not hasattr(resumed.mlp[0].weight_quantizer, "_local_repair_state")
    assert_exact_state(backing_state(resumed, teacher), backing_state(reference, target))
    assert_exact_state(resumed(batches[0]), reference(batches[0]))
    assert_exact_state(teacher(batches[0]), target(batches[0]))

    # Composite preload hooks must refuse before onloading descendants, whether
    # their independent state consists of parameters or only persistent buffers.
    class PreflightCursor(list):
        started = False

        def __iter__(self):
            self.started = True
            return super().__iter__()

        def __getitem__(self, index):
            self.started = True
            return super().__getitem__(index)

    for preload in (True, "buffers"):
        composite, composite_teacher = fresh_pair(f"preload-{preload}", preload=preload)
        if preload == "buffers":
            for root in (composite, composite_teacher):
                owner = root.buffer_only
                assert not list(owner.parameters())
                assert owner.scale.is_meta and owner.child.offset.is_meta
        before = caller_state(composite, composite_teacher)
        outputs = [root(batches[0]).detach().clone() for root in (composite, composite_teacher)]
        data = PreflightCursor(batches)
        # Watch real Accelerate materialization hooks on each composite owner
        # and descendant. Final meta placement alone cannot prove no onload ran.
        with ExitStack() as stack:
            accesses = [
                stack.enter_context(mock.patch.object(hook, "pre_forward", wraps=hook.pre_forward))
                for root in (composite, composite_teacher)
                for owner in [root.buffer_only if preload == "buffers" else root]
                for module in owner.modules()
                if hasattr(module, "_hf_hook")
                for hook in getattr(module._hf_hook, "hooks", [module._hf_hook])
            ]
            with pytest.raises(ValueError, match="individually accessible offload weight owners"):
                mtd.bypass(
                    composite,
                    composite_teacher,
                    data,
                    {**config, "checkpoint_dir": str(tmp_path / f"preload-{preload}-checkpoint")},
                )
            for access in accesses:
                access.assert_not_called()
        assert not data.started  # Refuse during identity, before priming/training.
        assert_caller_state((composite, composite_teacher), before)
        assert_exact_state(_rng_state([]), caller_rng)
        for root, output in zip((composite, composite_teacher), outputs, strict=True):
            assert_exact_state(root(batches[0]), output)


@pytest.mark.timeout(240)
@pytest.mark.parametrize("first", ["distill", "quantization"])
def test_distill_quantization_import_order_keeps_trainer_plugin(first):
    pytest.importorskip("transformers")
    code = "\n".join(
        [
            f"import modelopt.torch.{first}",
            "import sys",
            "import modelopt.torch.distill as mtd",
            "import modelopt.torch.quantization as mtq",
            "assert callable(mtd.bypass)",
            "assert 'modelopt.torch.quantization.plugins.transformers_trainer' in sys.modules",
            "assert hasattr(mtq.plugins, 'QATTrainer')",
            "assert hasattr(mtq.plugins, 'QADTrainer')",
        ]
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=180)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory and kernel qualification")
def test_bypass_cuda_mse_bounds_scratch_and_preserves_masked_vjp(monkeypatch, capsys):
    from modelopt.torch.distill._bypass_capture import _MSE_CHUNK_ELEMENTS, mse_statistics

    prediction = torch.ones((1, 32768, 4096), device="cuda", dtype=torch.bfloat16)
    prediction.requires_grad_(True)
    target = torch.zeros_like(prediction)
    mask = torch.arange(32768, device="cuda").remainder(2).eq(0).unsqueeze(0)
    metrics = {"device": torch.cuda.get_device_name(), "shape": list(prediction.shape)}
    for elements in (1 << 18, _MSE_CHUNK_ELEMENTS["cuda"]):
        monkeypatch.setitem(_MSE_CHUNK_ELEMENTS, "cuda", elements)
        times, peaks = [], []
        for repeat in range(4):
            prediction.grad = None
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            loss, count = mse_statistics(prediction, target, mask)
            loss.backward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() - baseline
            if repeat:
                times.append(elapsed)
                peaks.append(peak)
        assert loss.item() == count.item() == prediction.numel() // 2
        assert torch.all(prediction.grad[:, ::2] == 2)
        assert torch.all(prediction.grad[:, 1::2] == 0)
        # One narrow gradient plus chunk-sized FP32 operands; prohibit full FP32 copies.
        budget = prediction.numel() * prediction.element_size() + 16 * elements + (16 << 20)
        assert max(peaks) <= budget
        metrics[str(elements)] = {
            "median_forward_backward_seconds": statistics.median(times),
            "extra_peak_allocated_bytes": max(peaks),
            "extra_budget_bytes": budget,
        }
    with capsys.disabled():
        print("Bypass CUDA MSE metrics: " + json.dumps(metrics, sort_keys=True), flush=True)


@pytest.mark.parametrize("shared", [False, True])
def test_bypass_checks_retained_backings_inside_resident_offload_windows(shared):
    accelerate = pytest.importorskip("accelerate")
    student, teacher, batches = _problem()
    student_state = {
        name: value.double() if value.is_floating_point() else value.clone()
        for name, value in student.state_dict().items()
    }
    teacher_state = {
        name: value.double() if value.is_floating_point() else value.clone()
        for name, value in teacher.state_dict().items()
    }
    if shared:
        teacher_state["mlp.weight"] = student_state["mlp.weight"].view_as(
            student_state["mlp.weight"]
        )
    for model, state in ((student, student_state), (teacher, teacher_state)):
        accelerate.cpu_offload(
            model, execution_device="cpu", offload_buffers=True, state_dict=state
        )
    with ExitStack() as stack:
        for model in (student, teacher):
            stack.enter_context(
                mtq.utils.enable_weight_access_and_writeback(model, model, writeback=False)
            )
        assert not student.mlp._hf_hook.offload and not teacher.mlp._hf_hook.offload
        assert (
            student.mlp.weight.untyped_storage().data_ptr()
            != teacher.mlp.weight.untyped_storage().data_ptr()
        )
        parameters = list(student.parameters())
        if shared:
            with pytest.raises(ValueError):
                mtd.bypass(student, teacher, batches, {"num_steps": 0, "modules": ["mlp"]})
        else:
            assert (
                mtd.bypass(student, teacher, batches, {"num_steps": 0, "modules": ["mlp"]})
                is student
            )
        assert all(
            actual is original
            for actual, original in zip(student.parameters(), parameters, strict=True)
        )
        assert not any(hasattr(module, "_local_repair_state") for module in student.modules())


def test_public_bypass_retries_backup_recovery_before_restoring_caller_state():
    accelerate = pytest.importorskip("accelerate")
    student, teacher, batches = _problem()
    teacher.head.weight.requires_grad_(False)
    modes = {module: module.training for model in (student, teacher) for module in model.modules()}
    teacher_flags = {
        name: parameter.requires_grad for name, parameter in teacher.named_parameters()
    }
    before = copy.deepcopy(student.state_dict())
    masters = {
        name: value.double() if value.is_floating_point() else value.clone()
        for name, value in before.items()
    }
    accelerate.cpu_offload(
        student, execution_device="cpu", offload_buffers=True, state_dict=masters
    )
    publication_error = RuntimeError("deliberate publication failure")
    remaining_failures = 2

    def fail_publication(module, state_dict, prefix, metadata):
        nonlocal remaining_failures
        if remaining_failures:
            remaining_failures -= 1
            if remaining_failures == 1:
                raise publication_error
            raise RuntimeError("transient owner recovery failure")

    handle = student.mlp.register_state_dict_post_hook(fail_publication)
    caught = None
    try:
        mtd.bypass(
            student,
            teacher,
            batches,
            {"num_steps": 1, "global_batch_size": 2, "sequence_length": 3},
        )
    except BaseException as exc:
        caught = exc
    finally:
        handle.remove()
    assert remaining_failures == 0
    assert caught is publication_error
    assert all(module.training == mode for module, mode in modes.items())
    assert {
        name: parameter.requires_grad for name, parameter in teacher.named_parameters()
    } == teacher_flags
    assert not any(hasattr(module, "_local_repair_state") for module in student.modules())
    with mtq.utils.enable_weight_access_and_writeback(student, student, writeback=False):
        torch.testing.assert_close(student.state_dict(), before, rtol=0, atol=0)


def test_bypass_finalization_failure_preserves_documented_boundary_commits():
    accelerate = pytest.importorskip("accelerate")
    student, teacher, batches = _problem()
    before = copy.deepcopy(student.state_dict())
    teacher_before = copy.deepcopy(teacher.state_dict())
    teacher.head.weight.requires_grad_(False)
    flags = {name: parameter.requires_grad for name, parameter in teacher.named_parameters()}
    modes = {module: module.training for root in (student, teacher) for module in root.modules()}
    accelerate.cpu_offload(student, execution_device="cpu", offload_buffers=True)
    publication_error = RuntimeError("deliberate second-boundary publication failure")
    armed = True

    def fail_publication(module, state_dict, prefix, metadata):
        nonlocal armed
        if armed:
            armed = False
            raise publication_error

    handle = student.moe.register_state_dict_post_hook(fail_publication)
    caught = None
    try:
        mtd.bypass(
            student,
            teacher,
            batches,
            {"num_steps": 1, "global_batch_size": 2, "sequence_length": 3},
        )
    except BaseException as exc:
        caught = exc
    finally:
        handle.remove()
    assert not armed
    assert caught is publication_error
    assert not any(hasattr(module, "_local_repair_state") for module in student.modules())
    assert all(module.training == mode for module, mode in modes.items())
    assert {
        name: parameter.requires_grad for name, parameter in teacher.named_parameters()
    } == flags
    torch.testing.assert_close(teacher.state_dict(), teacher_before, rtol=0, atol=0)
    with mtq.utils.enable_weight_access_and_writeback(student, student, writeback=False):
        torch.testing.assert_close(student.moe.weight, before["moe.weight"], rtol=0, atol=0)
        assert not torch.equal(student.mlp.weight, before["mlp.weight"])
        assert pinned_packed_weight(student.mlp.weight_quantizer, "iq1_m") is not None


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Paired normalization requires two GPUs")
def test_bypass_transfers_normalization_count_once_per_boundary_device(monkeypatch):
    student, teacher, batches = _problem()
    original_to = torch.Tensor.to
    original_replay = ModuleBypassAdapter.replay
    original_teacher = ModuleBypassAdapter.teacher_microbatch
    original_update = _BypassRunner._update
    counts, transfers, observed = {}, [], []

    def transport_replay(adapter, module, record):
        device = next(module.parameters()).device
        transported = replace(
            record,
            **{
                name: tree_map(
                    lambda value: value.to(device) if isinstance(value, torch.Tensor) else value,
                    getattr(record, name),
                )
                for name in ("args", "kwargs")
            },
        )
        with torch.cuda.device(device):
            return original_replay(adapter, module, transported).to(record.target.device)

    def teacher_microbatch(adapter, model, *args, **kwargs):
        with torch.cuda.device(next(model.parameters()).device):
            return original_teacher(adapter, model, *args, **kwargs)

    def track_count_transfer(value, *args, **kwargs):
        result = original_to(value, *args, **kwargs)
        if id(value) in counts and value.device != result.device:
            transfers[-1].append((counts[id(value)], value.device, result.device, result.dtype))
        return result

    def observe_update(runner, statistics, step):
        fields = runner._checkpoint_fields()
        raw = {name: p.grad.detach().cpu().clone() for name, p in fields.items()}
        counts.update((id(count), name) for name, (_, count) in statistics.items())
        transfers.append([])
        try:
            original_update(runner, statistics, step)
        finally:
            counts.clear()
        observed.append(
            {
                name: (raw[name], p.grad.detach().cpu().clone(), p.detach().cpu().clone())
                for name, p in fields.items()
            }
        )

    monkeypatch.setattr(ModuleBypassAdapter, "replay", transport_replay)
    monkeypatch.setattr(ModuleBypassAdapter, "teacher_microbatch", teacher_microbatch)
    monkeypatch.setattr(torch.Tensor, "to", track_count_transfer)
    monkeypatch.setattr(_BypassRunner, "_update", observe_update)
    config = {"num_steps": 3, "global_batch_size": 2, "micro_batch_size": 1, "sequence_length": 3}
    valid = [
        torch.tensor([[True, True, True], [True, True, False]]),
        torch.tensor([[True, True, False], [True, False, False]]),
        torch.tensor([[True, True, True], [True, True, True]]),
    ]
    for teacher_device in ("cuda:1", "cuda:0"):
        candidate = copy.deepcopy(student).to("cuda:1")
        target = copy.deepcopy(teacher).to(teacher_device)
        data = [
            {"hidden_states": batch.to(teacher_device), "valid_mask": mask.to(teacher_device)}
            for batch, mask in zip(batches[:3], valid)
        ]
        # The student owns a noncurrent GPU, including during normalization and Lion.
        with torch.cuda.device(0):
            mtd.bypass(candidate, target, data, config)
    assert len(observed) == 6
    for reference, paired in zip(observed[:3], observed[3:]):
        assert reference.keys() == paired.keys()
        for name in reference:
            for actual, expected in zip(paired[name], reference[name]):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(not copies for copies in transfers[:3])
    for copies in transfers[3:]:
        assert sorted(copies) == [
            ("mlp", torch.device("cuda:0"), torch.device("cuda:1"), torch.int64),
            ("moe", torch.device("cuda:0"), torch.device("cuda:1"), torch.int64),
        ]
