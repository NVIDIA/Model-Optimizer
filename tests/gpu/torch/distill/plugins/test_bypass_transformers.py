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

"""Real stable-5.23 text-model Bypass, selection, packing and original-weight prefixes."""

import copy
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from modelopt.torch.distill.plugins.transformers.bypass import _require_transformers

try:
    _require_transformers()
except ImportError as exc:
    pytest.skip(str(exc), allow_module_level=True)

from _test_utils.transformers_families import build_model, cases, hf_torch_kernels
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

import modelopt.torch.distill as mtd
import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.distill._bypass_capture import BypassUnit
from modelopt.torch.distill._bypass_optimizer import Lion
from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.ggml.common import pinned_packed_weight
from modelopt.torch.quantization.nn import QuantModuleRegistry, TensorQuantizer


@pytest.fixture(autouse=True)
def _restore_quant_module_registry():
    """PTQ registers native fused experts on the fly; keep later tests' registry pristine."""
    before = set(QuantModuleRegistry._registry)
    yield
    for module_type in set(QuantModuleRegistry._registry) - before:
        QuantModuleRegistry.unregister(module_type)


def test_teacher_replay_caches_model_scans_without_changing_targets():
    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen3_next", rope_parameters={})
            self.mlp = torch.nn.Linear(1, 4)
            self.lm_head = torch.nn.Linear(4, 7)
            self.scans = 0
            self.batches = []

        def named_modules(self, *args, **kwargs):
            self.scans += 1
            return super().named_modules(*args, **kwargs)

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, **kwargs):
            self.batches.append(tuple(input_ids.shape))
            return self.lm_head(self.mlp(input_ids.float().unsqueeze(-1)))

    teacher = Teacher()
    student = copy.deepcopy(teacher)
    adapter = TransformersBypassAdapter()
    adapter.student = student
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "_packed_seq_ids": torch.tensor([[1, 1, 2, 2]]),
    }
    adapter.validate_batch(batch, mtd.BypassConfig(sequence_length=4))
    units = [BypassUnit("mlp", "mlp", "mlp")]
    targets = []
    for _ in range(2):
        current = []
        adapter.teacher_microbatch(
            teacher, units, batch, lambda _unit, record: current.append(record.target)
        )
        targets.append(torch.cat(current))
        if len(targets) == 1:
            scans = teacher.scans, student.scans
    torch.testing.assert_close(targets[0], targets[1], rtol=0, atol=0)
    assert (teacher.scans, student.scans) == scans
    mtq.quantize(
        student,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {"quantizer_name": "mlp.input_quantizer", "cfg": {"num_bits": 8}},
            ],
            "algorithm": "max",
        },
        lambda model: model(input_ids=batch["input_ids"]),
    )
    adapter._facts(student)
    scans = teacher.scans, student.scans
    for enabled in (True, False, True):
        if enabled:
            student.mlp.input_quantizer.enable()
        else:
            student.mlp.input_quantizer.disable()
        teacher.batches.clear()
        current = []
        adapter.teacher_microbatch(
            teacher, units, batch, lambda _unit, record: current.append(record.target)
        )
        assert teacher.batches == ([(1, 2), (1, 2)] if enabled else [(2, 2)])
        torch.testing.assert_close(torch.cat(current), targets[0], rtol=0, atol=0)
        assert (teacher.scans, student.scans) == scans
    student.mlp.input_quantizer.disable()
    for validity in ({}, {"valid_mask": torch.ones_like(batch["input_ids"], dtype=torch.bool)}):
        ambiguous = {
            **batch,
            **validity,
            "attention_mask": torch.tensor([[0.0, 0.0, 0.0, float("-inf")]]),
        }
        teacher.batches.clear()
        with pytest.raises(ValueError, match="2D attention mask"):
            adapter.teacher_microbatch(teacher, units, ambiguous, lambda *_: None)
        assert not teacher.batches
    for name in (
        "q_bmm_quantizer",
        "k_bmm_quantizer",
        "v_bmm_quantizer",
        "p_bmm_quantizer",
        "future_activation",
    ):
        student.mlp.add_module(
            name, TensorQuantizer(QuantizerAttributeConfig(type="dynamic", enable=False))
        )
    adapter._facts(student)
    scans = teacher.scans, student.scans
    for name in (
        "q_bmm_quantizer",
        "k_bmm_quantizer",
        "v_bmm_quantizer",
        "p_bmm_quantizer",
        "future_activation",
    ):
        quantizer = getattr(student.mlp, name)
        quantizer.enable()
        teacher.batches.clear()
        current = []
        adapter.teacher_microbatch(
            teacher, units, batch, lambda _unit, record: current.append(record.target)
        )
        assert teacher.batches == [(1, 2), (1, 2)], name
        torch.testing.assert_close(torch.cat(current), targets[0], rtol=0, atol=0)
        assert (teacher.scans, student.scans) == scans
        quantizer.disable()
    old_mlp = student.mlp
    student.mlp = copy.deepcopy(old_mlp)
    student.mlp.input_quantizer.enable()
    teacher.batches.clear()
    adapter.teacher_microbatch(teacher, units, batch, lambda *_: None)
    assert teacher.batches == [(1, 2), (1, 2)]
    student.mlp.input_quantizer.disable()
    teacher.lm_head = torch.nn.Linear(4, 9)
    widths = []
    handle = teacher.lm_head.register_forward_hook(
        lambda _m, _a, output: widths.append(output.shape[-1])
    )
    try:
        adapter.teacher_microbatch(teacher, units, batch, lambda *_: None)
    finally:
        handle.remove()
    assert widths and set(widths) == {1}
    packed_4d = {
        **batch,
        "attention_mask": torch.ones(1, 1, 4, 4, dtype=torch.bool).tril_(),
    }
    for item in (
        packed_4d,
        {**packed_4d, "position_ids": torch.arange(4).expand(3, 1, -1)},
    ):
        adapter.validate_batch(item, mtd.BypassConfig(sequence_length=4))
        current = []
        for microbatch in adapter.microbatches(item, 1):
            adapter.teacher_microbatch(
                teacher, units, microbatch, lambda _unit, record: current.append(record.target)
            )
        torch.testing.assert_close(torch.cat(current), targets[0], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("family", "path"),
    [("deepseek_v4", "model.layers"), ("nemotron_h_omni", "language_model.model.layers")],
)
def test_declared_decoder_paths_resolve_native_models(family, path):

    model = build_model(cases([family])[0], "meta")
    decoder = TransformersBypassAdapter()._decoder_layers(model)
    assert isinstance(decoder, nn.ModuleList) and len(decoder)
    assert decoder is model.get_submodule(path)


def _quantize(model, batch, bits="iq1_m", *, patterns=None):
    return mtq.quantize(
        model,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                *[
                    {"quantizer_name": pattern, "cfg": {"num_bits": bits, "backend": "ggml"}}
                    for pattern in (patterns or ["*mlp*weight_quantizer*"])
                ],
                {"quantizer_name": "*mlp.gate.weight_quantizer*", "enable": False},
                {"quantizer_name": "*shared_expert_gate*", "enable": False},
            ],
            "algorithm": "max",
        },
        lambda m: m(**batch),
    )


def _moe():

    config = Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        mlp_only_layers=[0],
        use_cache=False,
    )
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return Qwen3MoeForCausalLM(config).eval()


@pytest.mark.parametrize("mrope", [False, True])
def test_transformers_teacher_replay_accepts_embeddings_without_token_ids(mrope):

    teacher = build_model(cases(["qwen3_vl_moe"])[0], "cpu") if mrope else _moe()
    adapter = TransformersBypassAdapter()
    adapter.student = copy.deepcopy(teacher)
    path = next(name for name, _ in teacher.named_modules() if name.endswith("layers.0.mlp"))
    units = [BypassUnit("mlp", path, path)]
    ids = torch.randint(3, 32, (2, 8))
    inputs = teacher.get_input_embeddings()(ids).detach()
    targets = []
    for batch in ({"input_ids": ids}, {"inputs_embeds": inputs}):
        if mrope:
            batch["position_ids"] = torch.arange(8).expand(3, 2, -1).clone()
            with pytest.raises(ValueError):
                list(
                    adapter.microbatches(
                        {**batch, "position_ids": batch["position_ids"][..., :-1]}, 1
                    )
                )
        adapter.validate_batch(batch, mtd.BypassConfig(sequence_length=8))
        with pytest.raises(ValueError, match="sequence_length"):
            adapter.validate_batch(batch, mtd.BypassConfig(sequence_length=7))
        current = []
        with hf_torch_kernels(teacher):
            for microbatch in adapter.microbatches(batch, 1):
                adapter.teacher_microbatch(
                    teacher, units, microbatch, lambda unit, record: current.append(record.target)
                )
        targets.append(torch.cat(current))
    torch.testing.assert_close(targets[1], targets[0], rtol=0, atol=0)


@pytest.mark.parametrize("bits", ["iq1_m", "iq2_s"])
def test_transformers_bypass_selection_and_prefix(bits, tmp_path):
    torch.manual_seed(41)
    teacher = _moe()
    batch = {
        "input_ids": torch.randint(3, 32, (2, 8)),
        "attention_mask": torch.ones(2, 8, dtype=torch.long),
    }
    batches = [batch, {**batch, "input_ids": batch["input_ids"].roll(1, -1)}]
    student = _quantize(copy.deepcopy(teacher), batch, bits)
    initial = copy.deepcopy(student)
    teacher_before = copy.deepcopy(teacher.state_dict())
    suffix_before = copy.deepcopy(student.model.layers[1].state_dict())
    config = {
        "num_steps": 2,
        "layer_indices": [0],
        "global_batch_size": 2,
        "micro_batch_size": 1,
        "sequence_length": 8,
        "scheduler": "constant",
        "warmup_fraction": 0,
    }
    assert mtd.bypass(student, teacher, batches, config) is student
    assert all(
        torch.equal(v, suffix_before[n]) for n, v in student.model.layers[1].state_dict().items()
    )
    assert all(torch.equal(v, teacher_before[n]) for n, v in teacher.state_dict().items())
    prefix_teacher, prefix_student = copy.deepcopy(teacher), initial
    for model in (prefix_teacher, prefix_student):
        model.model.layers = nn.ModuleList(list(model.model.layers)[:1])
        model.config.num_hidden_layers = 1
    mtd.bypass(prefix_student, prefix_teacher, batches, {**config, "layer_indices": None})
    for (name, actual), (other, expected) in zip(
        student.model.layers[0].state_dict().items(),
        prefix_student.model.layers[0].state_dict().items(),
    ):
        assert name == other
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    full = _quantize(copy.deepcopy(teacher), batch, bits)
    before = full.model.layers[0].mlp.gate_proj.weight.detach().clone()
    mtd.bypass(full, teacher, [batch], {**config, "num_steps": 1, "layer_indices": None})
    assert not torch.equal(full.model.layers[0].mlp.gate_proj.weight, before)
    assert all(
        pinned_packed_weight(q, bits) is not None
        for q in full.model.layers[1].mlp.experts.gate_up_proj_weight_quantizers
    )

    if bits == "iq2_s":
        with torch.no_grad():
            expected = full(**batch).logits
        mto.save(full, tmp_path / "student.pt")
        restored = mto.restore(_moe(), tmp_path / "student.pt")
        with torch.no_grad():
            torch.testing.assert_close(restored(**batch).logits, expected, rtol=0, atol=0)
        for actual, reference in zip(
            restored.model.layers[1].mlp.experts.gate_up_proj_weight_quantizers,
            full.model.layers[1].mlp.experts.gate_up_proj_weight_quantizers,
        ):
            assert torch.equal(
                pinned_packed_weight(actual, bits), pinned_packed_weight(reference, bits)
            )


@pytest.mark.parametrize(
    ("family", "loss_key"),
    [
        ("qwen3_next", "valid_mask"),
        ("qwen3_vl_moe", "loss_mask"),
        ("deepseek_v3", "loss_mask"),
        ("deepseek_v32", "loss_mask"),
        ("kimi_k25", "loss_mask"),
        ("minimax_m3_vl", "loss_mask"),
        ("nemotron_h", "loss_mask"),
        ("llama", "loss_mask"),
        ("qwen3", "loss_mask"),
        ("qwen3_moe", "loss_mask"),
        ("qwen3_5_moe", "loss_mask"),
    ],
)
def test_transformers_packed_replay_matches_independent_documents(family, loss_key):

    torch.manual_seed(43)
    teacher = build_model(cases([family])[0], "cpu")
    ids = torch.randint(3, 100, (2, 8))
    docs = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2], [1, 1, 2, 2, 2, 3, 3, 3]])
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 0, 1, 2, 0, 1, 2]])
    if family == "qwen3_vl_moe":
        positions = positions.unsqueeze(0).expand(3, -1, -1).clone()
    batch = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "_packed_seq_ids": docs,
        "position_ids": positions,
        loss_key: torch.arange(8).expand(2, -1).remainder(2).bool(),
    }
    adapter = TransformersBypassAdapter()
    with hf_torch_kernels(teacher):
        student = _quantize(
            copy.deepcopy(teacher),
            {k: v for k, v in batch.items() if k not in ("_packed_seq_ids", loss_key)},
            "iq2_s",
            patterns=adapter.weight_patterns(teacher) if family == "nemotron_h" else None,
        )
        units = adapter.resolve_units(student, teacher, mtd.BypassConfig())
        captured, separate = [], []
        replay_shapes = []
        handle = teacher.register_forward_pre_hook(
            lambda _m, _a, kwargs: replay_shapes.append(tuple(kwargs["input_ids"].shape)),
            with_kwargs=True,
        )
        try:
            adapter.teacher_microbatch(teacher, units, batch, lambda u, r: captured.append((u, r)))
        finally:
            handle.remove()
        assert any(shape[0] > 1 for shape in replay_shapes)
        for row in range(2):
            for document in docs[row].unique_consecutive():
                mask = docs[row] == document
                pos = (
                    positions[:, row : row + 1, mask]
                    if positions.ndim == 3
                    else positions[row : row + 1, mask]
                )
                item = {
                    "input_ids": ids[row : row + 1, mask],
                    "attention_mask": torch.ones_like(ids[row : row + 1, mask]),
                    "position_ids": pos,
                    loss_key: batch[loss_key][row : row + 1, mask],
                }
                adapter.teacher_microbatch(
                    teacher, units, item, lambda u, r: separate.append((u, r))
                )
        for unit in units:

            def targets(records):
                values = []
                for owner, record in records:
                    if owner.name == unit.name:
                        mask = record.valid_mask
                        values.append(
                            record.target.flatten(0, 1) if mask is None else record.target[mask]
                        )
                return torch.cat(values)

            torch.testing.assert_close(targets(captured), targets(separate), rtol=0.01, atol=0.01)
        mtd.bypass(
            student,
            teacher,
            [batch],
            {"num_steps": 1, "global_batch_size": 2, "sequence_length": 8},
        )
    assert all(torch.isfinite(p).all() for p in student.parameters())


def test_packed_dynamic_rope_targets_match_isolated_documents():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=4,
        rope_parameters={"rope_type": "dynamic", "factor": 2.0, "rope_theta": 10000.0},
    )
    config._attn_implementation = "eager"
    fresh = LlamaForCausalLM(config).eval()
    teacher = copy.deepcopy(fresh)
    units = [BypassUnit("mlp", "model.layers.0.mlp", "model.layers.0.mlp")]
    adapter = TransformersBypassAdapter()
    adapter.student = teacher
    # Lengths 8 then 6 exceed the original limit 4; length 3 exercises HF's own reset.
    lengths = (8, 6, 3)
    ids = torch.randint(3, 32, (1, sum(lengths)))
    docs = torch.cat([torch.full((1, n), i + 1) for i, n in enumerate(lengths)], dim=1)
    packed = []
    adapter.teacher_microbatch(
        teacher, units, {"input_ids": ids, "_packed_seq_ids": docs}, lambda _u, r: packed.append(r)
    )
    for record, document in zip(packed, docs[0].unique_consecutive(), strict=True):
        isolated = []
        adapter.teacher_microbatch(
            copy.deepcopy(fresh),
            units,
            {"input_ids": ids[:, docs[0] == document]},
            lambda _u, r: isolated.append(r),
        )
        torch.testing.assert_close(record.target, isolated[0].target, rtol=0, atol=0)


def test_modelspec_drives_nemotron_ptq_and_bypass():

    torch.manual_seed(47)
    teacher = build_model(cases(["nemotron_h"])[0], "cpu")
    batch = {
        "input_ids": torch.randint(3, 100, (1, 8)),
        "attention_mask": torch.ones(1, 8, dtype=torch.long),
    }
    adapter = TransformersBypassAdapter()
    patterns = adapter.weight_patterns(teacher)
    assert patterns
    with hf_torch_kernels(teacher):
        student = mtq.quantize(
            copy.deepcopy(teacher),
            {
                "quant_cfg": [
                    {"quantizer_name": "*", "enable": False},
                    *[
                        {"quantizer_name": path, "cfg": {"num_bits": "iq2_s", "backend": "ggml"}}
                        for path in patterns
                    ],
                ],
                "algorithm": "max",
            },
            lambda m: m(**batch),
        )
        original = {n: p.detach().clone() for n, p in student.named_parameters()}
        mtd.bypass(
            student,
            teacher,
            [batch],
            {"num_steps": 1, "global_batch_size": 1, "sequence_length": 8},
        )
    changed = [n for n, p in student.named_parameters() if not torch.equal(p, original[n])]
    assert changed
    assert all("mixer" in name for name in changed)
    assert all(torch.isfinite(p).all() for p in student.parameters())
    teacher_ref = weakref.ref(teacher)
    del teacher
    gc.collect()
    assert teacher_ref() is None
    assert not adapter._providers


@pytest.mark.parametrize("frozen_format", ["fp8", "nvfp4"])
def test_shared_iq2_routed_iq1_and_frozen_down_through_public_bypass(frozen_format, monkeypatch):

    if frozen_format == "nvfp4" and not torch.cuda.is_available():
        pytest.skip("Native NVFP4 requires an authorized CUDA test allocation")
    device = "cuda" if frozen_format == "nvfp4" else "cpu"
    torch.manual_seed(53)
    teacher = build_model(cases(["qwen3_next"])[0], device)
    batch = {
        "input_ids": torch.randint(3, 100, (1, 8), device=device),
        "attention_mask": torch.ones(1, 8, device=device, dtype=torch.long),
    }
    frozen_cfg = (
        {"num_bits": (4, 3), "axis": None}
        if frozen_format == "fp8"
        else {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}}
    )
    with hf_torch_kernels(teacher):
        student = mtq.quantize(
            copy.deepcopy(teacher),
            {
                "quant_cfg": [
                    {"quantizer_name": "*", "enable": False},
                    {
                        "quantizer_name": "*mlp.experts.*weight_quantizer*",
                        "cfg": {"num_bits": "iq1_m", "backend": "ggml"},
                    },
                    {
                        "quantizer_name": "*mlp.shared_expert.*weight_quantizer*",
                        "cfg": {"num_bits": "iq2_s", "backend": "ggml"},
                    },
                    {
                        "quantizer_name": "*mlp.experts.down_proj_weight_quantizers*",
                        "cfg": frozen_cfg,
                    },
                ],
                "algorithm": "max",
            },
            lambda m: m(**batch),
        )
        frozen = {
            n: v.detach().clone()
            for n, v in student.state_dict().items()
            if ".experts.down_proj" in n or ".mlp.gate." in n or "shared_expert_gate" in n
        }
        observed = set()
        original_step = Lion.step

        def record_gradients(optimizer, *args, **kwargs):
            for module in student.modules():
                state = getattr(module, "_local_repair_state", None)
                if state is not None and any(
                    p.grad is not None and p.grad.count_nonzero() for p in state.parameters()
                ):
                    observed.add(module.num_bits)
            return original_step(optimizer, *args, **kwargs)

        monkeypatch.setattr(Lion, "step", record_gradients)
        mtd.bypass(
            student,
            teacher,
            [batch],
            {"num_steps": 1, "global_batch_size": 1, "sequence_length": 8},
        )
    assert observed == {"iq1_m", "iq2_s"}
    after = student.state_dict()
    assert frozen
    for name, value in frozen.items():
        torch.testing.assert_close(after[name], value, rtol=0, atol=0)


def test_teacher_replay_preserves_shared_input_and_output_embedding():
    class Teacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen3_next", rope_parameters={})
            self.embed_tokens = nn.Embedding(8, 4)
            self.mlp = nn.Linear(4, 4)
            self.lm_head = self.embed_tokens

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, **kwargs):
            hidden = self.mlp(self.embed_tokens(input_ids))
            return torch.nn.functional.linear(hidden, self.lm_head.weight)

    teacher = Teacher()
    tokens = torch.tensor([[1, 2, 3, 4]])
    expected = teacher.mlp(teacher.embed_tokens(tokens)).detach()
    captured = []
    adapter = TransformersBypassAdapter()
    adapter.student = copy.deepcopy(teacher)
    adapter.teacher_microbatch(
        teacher,
        [BypassUnit("mlp", "mlp", "mlp")],
        {"input_ids": tokens},
        lambda _unit, record: captured.append(record.target),
    )
    torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)
    assert "forward" not in teacher.embed_tokens.__dict__


def test_weight_patterns_keep_nested_router_frozen():
    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_moe")
    model.mlp = nn.Module()
    model.mlp.register_parameter("fused_weight", nn.Parameter(torch.randn(4, 4)))
    model.mlp.gate = nn.Linear(4, 4)
    model.mlp.experts = nn.Linear(4, 4)
    patterns = TransformersBypassAdapter().weight_patterns(model, {"modules": ["mlp"]})
    assert patterns
    assert not TransformersBypassAdapter().weight_patterns(model, {"modules": ["mlp.gate"]})
    mtq.quantize(
        model,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                *[{"quantizer_name": pattern, "cfg": {"num_bits": 4}} for pattern in patterns],
            ],
            "algorithm": None,
        },
    )
    assert model.mlp.experts.weight_quantizer.is_enabled
    assert not model.mlp.gate.weight_quantizer.is_enabled


def test_exact_paths_intersect_layers_and_teacher_positions_are_unique():
    student = _moe()
    teacher = copy.deepcopy(student)
    adapter = TransformersBypassAdapter()
    config = mtd.BypassConfig(modules=["lm_head", "model.layers.0.mlp"], layer_indices=[0])
    assert adapter.weight_patterns(student, config) == adapter.weight_patterns(
        student, {"modules": ["model.layers.0.mlp"]}
    )
    with pytest.raises((ValueError, AttributeError)):
        adapter.weight_patterns(
            student, {"modules": ["no_such_module", "model.layers.0.mlp"], "layer_indices": [0]}
        )
    teacher.model.layers = nn.ModuleDict(
        {"0": teacher.model.layers[0], "00": teacher.model.layers[1]}
    )
    with pytest.raises(ValueError, match="duplicate logical"):
        adapter.resolve_units(student, teacher, mtd.BypassConfig(modules=["model.layers.0.mlp"]))
