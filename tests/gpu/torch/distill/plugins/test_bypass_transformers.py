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

from _test_utils.torch.transformers_families import build_model, cases, hf_torch_kernels
from _test_utils.torch.transformers_models import (
    get_tiny_llama,
    get_tiny_nemotron_h,
    get_tiny_qwen3_moe,
)
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

import modelopt.torch.distill as mtd
import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.distill._bypass_capture import BypassUnit, mse_statistics
from modelopt.torch.distill._bypass_optimizer import Lion
from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.ggml.common import pinned_packed_weight
from modelopt.torch.quantization.nn import QuantModuleRegistry, TensorQuantizer
from modelopt.torch.quantization.repair import IQRepairPolicy
from modelopt.torch.quantization.plugins.huggingface import register_hf_attentions_on_the_fly


@pytest.fixture(autouse=True)
def _restore_quant_module_registry():
    """PTQ registers native fused experts on the fly; keep later tests' registry pristine."""
    before = set(QuantModuleRegistry._registry)
    yield
    for module_type in set(QuantModuleRegistry._registry) - before:
        QuantModuleRegistry.unregister(module_type)


@pytest.fixture
def native_cp_models():
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        use_cache=False,
    )
    config._attn_implementation = "sdpa"
    teacher = LlamaForCausalLM(config).to(torch.bfloat16).eval()
    adapter = TransformersBypassAdapter()
    adapter.student = copy.deepcopy(teacher)
    return teacher, adapter


def test_native_cp_reads_live_quantizer_state(native_cp_models):
    teacher, adapter = native_cp_models
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
    adapter._cp_inputs(teacher, {**batch, "use_cache": False})
    # A requested KV cache keeps the faithful replicated route.
    with pytest.raises(ValueError, match="KV cache"):
        adapter._cp_inputs(teacher, {**batch, "use_cache": True})
    adapter._cp_inputs(teacher, batch)
    student = adapter.student
    register_hf_attentions_on_the_fly(student)
    attention = QuantModuleRegistry.convert(student.model.layers[0].self_attn)
    for name in ("q", "k", "v", "p"):
        getattr(attention, f"{name}_bmm_quantizer").disable()
    attention.add_module(
        "future_activation", TensorQuantizer(QuantizerAttributeConfig(type="dynamic", enable=False))
    )
    probability = attention.p_bmm_quantizer
    probability.num_bits = (4, 3)
    probability.block_sizes = None
    probability.amax = torch.tensor(3.0)
    adapter._cp_inputs(teacher, batch)
    for quantizer in (attention.future_activation, probability):
        for enabled in (False, True, False):
            quantizer.enable() if enabled else quantizer.disable()
            for length in (3, 4):
                document = {"input_ids": batch["input_ids"][:, :length]}
                if enabled:
                    with pytest.raises(ValueError):
                        adapter._cp_inputs(teacher, document)
                else:
                    tokens, _ = adapter._cp_inputs(teacher, document)
                    torch.testing.assert_close(tokens, document["input_ids"])


def test_native_cp_requires_a_ring_backend_for_the_head_dim(native_cp_models, monkeypatch):
    teacher, adapter = native_cp_models
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
    for name in ("mem_efficient_sdp_enabled", "cudnn_sdp_enabled"):
        monkeypatch.setattr(torch.backends.cuda, name, lambda: False)
    adapter._cp_inputs(teacher, batch)
    for model in (teacher, adapter.student):
        model.config.head_dim = 512
    # Full-context SDPA could still select math; the FlashAttention-only ring scope cannot.
    with pytest.raises(ValueError, match="full-context"):
        adapter._cp_inputs(teacher, batch)
    monkeypatch.setattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: True)
    adapter._cp_inputs(teacher, batch)


@pytest.mark.parametrize("missing", ["one", "all"])
def test_native_cp_requires_declared_decoder_attentions(native_cp_models, missing):
    teacher, adapter = native_cp_models
    if missing == "all":
        teacher.model.layers = nn.ModuleList()
    else:
        del teacher.model.layers[0].self_attn
    with pytest.raises(ValueError, match="self_attn"):
        adapter._cp_inputs(teacher, {"input_ids": torch.tensor([[1, 2, 3]])})


@pytest.mark.parametrize("validity", ["default", "all", "partial", "zero", "override"])
def test_native_cp_preserves_effective_loss_validity(native_cp_models, validity):
    teacher, adapter = native_cp_models
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7]])}
    if validity != "default":
        batch["loss_mask"] = torch.tensor(
            [[0, 0, 1, 1, 1, 1, 1]] if validity == "partial" else [[0] * 7]
        )
        if validity == "all":
            batch["loss_mask"].fill_(1)
        elif validity == "override":
            batch["valid_mask"] = torch.ones_like(batch["input_ids"], dtype=torch.bool)
    if validity in ("partial", "zero"):
        with pytest.raises(ValueError):
            adapter._cp_inputs(teacher, batch)
    else:
        tokens, positions = adapter._cp_inputs(teacher, batch)
        torch.testing.assert_close(tokens, batch["input_ids"])
        torch.testing.assert_close(positions, torch.arange(7).unsqueeze(0))


@pytest.mark.parametrize("side", ["teacher", "student"])
@pytest.mark.parametrize(
    "state", ["active_p", "disabled_p", "calibration_p", "calibration_k", "kv_only"]
)
def test_native_cp_refuses_alternate_p_attention(native_cp_models, side, state):
    teacher, adapter = native_cp_models
    model = teacher if side == "teacher" else adapter.student
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7]])}
    original_attention_type = type(model.model.layers[0].self_attn)
    with torch.no_grad():
        expected = model(**batch).logits
    register_hf_attentions_on_the_fly(model)
    attention = QuantModuleRegistry.convert(model.model.layers[0].self_attn)
    for name in ("q", "k", "v", "p"):
        getattr(attention, f"{name}_bmm_quantizer").disable()
    with torch.no_grad():
        torch.testing.assert_close(model(**batch).logits, expected, rtol=0, atol=0)
    assert original_attention_type in type(attention).__mro__
    quantizer = attention.k_bmm_quantizer if state == "calibration_k" else attention.p_bmm_quantizer
    quantizer.num_bits = (4, 3)
    quantizer.block_sizes = None
    quantizer.amax = torch.tensor(3.0)
    if state not in ("disabled_p", "kv_only"):
        quantizer.enable()
        if state != "calibration_k":
            assert attention._p_qdq_mode() == "fp8"
        if state in ("calibration_p", "calibration_k"):
            quantizer.disable_quant()
            quantizer.enable_calib()
    elif state == "kv_only":
        for name in ("k", "v"):
            kv = getattr(attention, f"{name}_bmm_quantizer")
            kv.num_bits = (4, 3)
            kv.block_sizes = None
            kv.amax = torch.tensor(3.0)
            kv.enable()
    if state in ("active_p", "calibration_p", "calibration_k"):
        assert quantizer.is_enabled
        with pytest.raises(ValueError):
            adapter._cp_inputs(teacher, batch)
    else:
        tokens, positions = adapter._cp_inputs(teacher, batch)
        torch.testing.assert_close(tokens, batch["input_ids"])
        torch.testing.assert_close(positions, torch.arange(7).unsqueeze(0))


@pytest.mark.parametrize("side", ["teacher", "student"])
@pytest.mark.parametrize(
    ("family", "attention"),
    [
        ("llama", "default"),
        ("llama", "dynamic"),
        ("llama", "longrope"),
        ("qwen3", "default"),
        ("qwen3", "sliding"),
        ("qwen3", "bidirectional_config"),
        ("qwen3", "bidirectional_attention"),
        ("qwen3_moe", "default"),
        ("qwen3_moe", "sliding"),
    ],
)
def test_native_cp_refuses_document_dependent_attention(family, attention, side):
    config_cls, model_cls = {
        "llama": (LlamaConfig, LlamaForCausalLM),
        "qwen3": (Qwen3Config, Qwen3ForCausalLM),
        "qwen3_moe": (Qwen3MoeConfig, Qwen3MoeForCausalLM),
    }[family]
    kwargs = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 4,
        "use_cache": False,
    }
    if family == "qwen3_moe":
        kwargs.update(moe_intermediate_size=16, num_experts=2, num_experts_per_tok=1)
    policy = {}
    if attention == "dynamic":
        policy["rope_parameters"] = {"rope_type": "dynamic", "factor": 2.0}
    elif attention == "longrope":
        policy["rope_parameters"] = {
            "rope_type": "longrope",
            "factor": 2.0,
            "original_max_position_embeddings": 4,
            "short_factor": [1.0] * 4,
            "long_factor": [2.0] * 4,
        }
    elif attention == "sliding":
        # Let HF realize the layer policy, including Qwen3's max_window_layers rule.
        policy.update(use_sliding_window=True, sliding_window=2)
        if family == "qwen3":
            policy["max_window_layers"] = 0
    teacher_config = config_cls(**kwargs, **(policy if side == "teacher" else {}))
    student_config = config_cls(**kwargs, **(policy if side == "student" else {}))
    for config in (teacher_config, student_config):
        config._attn_implementation = "sdpa"
    teacher = model_cls(teacher_config).to(torch.bfloat16).eval()
    adapter = TransformersBypassAdapter()
    adapter.student = model_cls(student_config).to(torch.bfloat16).eval()
    target = teacher if side == "teacher" else adapter.student
    if attention == "bidirectional_config":
        target.config.is_causal = False
    elif attention == "bidirectional_attention":
        target.model.layers[0].self_attn.is_causal = False
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])}
    if attention != "default":
        with pytest.raises(ValueError):
            adapter._cp_inputs(teacher, batch)
    else:
        tokens, positions = adapter._cp_inputs(teacher, batch)
        torch.testing.assert_close(tokens, batch["input_ids"])
        torch.testing.assert_close(positions, torch.arange(8).unsqueeze(0))


@pytest.mark.parametrize(
    ("family", "path"),
    [
        ("llama", "model.layers"),
        ("qwen3", "model.layers"),
        ("qwen3_moe", "model.layers"),
        ("qwen3_next", "model.layers"),
        ("qwen3_vl_moe", "model.language_model.layers"),
        ("qwen3_5_moe", "model.language_model.layers"),
        ("deepseek_v3", "model.layers"),
        ("deepseek_v32", "model.layers"),
        ("deepseek_v4", "model.layers"),
        ("kimi_k25", "model.language_model.layers"),
        ("minimax_m3_vl", "model.language_model.layers"),
        ("nemotron_h", "model.layers"),
        ("nemotron_h_omni", "language_model.model.layers"),
    ],
)
def test_get_decoder_resolves_native_decoder_layers(family, path):

    model = build_model(cases([family])[0], "meta")
    decoder = TransformersBypassAdapter()._decoder_layers(model)
    assert isinstance(decoder, nn.ModuleList) and len(decoder)
    assert decoder is model.get_submodule(path)


@pytest.mark.parametrize("failure", ["prepare", "validate", "documents"])
def test_local_teacher_preparation_preserves_exception_identity(failure):
    class BrokenBatch(dict):
        def items(self):
            raise original

    class BrokenValidation(dict):
        def get(self, key, default=None):
            raise original

    class BrokenModel(torch.nn.Module):
        @property
        def config(self):
            raise original

    original = OSError("caller preparation failure")
    adapter = TransformersBypassAdapter()
    model = torch.nn.Linear(1, 1) if failure != "documents" else BrokenModel()
    batch = {"input_ids": torch.ones(1, 1, dtype=torch.long)}
    with pytest.raises(OSError) as caught:
        if failure == "prepare":
            adapter._document_teacher(model, [], BrokenBatch(batch), lambda *_: None)
        elif failure == "validate":
            adapter.teacher_microbatch(model, [], BrokenValidation(batch), lambda *_: None)
        else:
            adapter.teacher_microbatch(model, [], batch, lambda *_: None)
    assert caught.value is original
    frames = []
    tb = caught.value.__traceback__
    while tb is not None:
        frames.append(tb.tb_frame.f_code.co_name)
        tb = tb.tb_next
    assert {"prepare": "items", "validate": "get", "documents": "config"}[failure] in frames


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
    return get_tiny_qwen3_moe(
        dtype=torch.float32,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_attention_heads=4,
        mlp_only_layers=[0],
        use_cache=False,
        attn_implementation="eager",
        experts_implementation="eager",
    ).eval()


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
    if mrope:
        # A larger multimodal forward caches wrapper rope_deltas; embedding-only replay
        # without positions must still match a fresh teacher.
        stale = copy.deepcopy(teacher)
        config, vision = stale.config, stale.config.vision_config
        config.image_token_id = 31
        images = torch.randint(3, 30, (2, 8))
        images[:, 2:6] = config.image_token_id
        width = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        with torch.no_grad():
            stale(
                input_ids=images,
                pixel_values=torch.randn(32, width),
                image_grid_thw=torch.tensor([[1, 4, 4]] * 2),
                mm_token_type_ids=images.eq(config.image_token_id).long(),
            )
        deltas = stale.model.rope_deltas
        assert deltas.shape[0] == 2 and deltas.any()
        replays = []
        for model in (teacher, stale):
            current = []
            with hf_torch_kernels(model):
                for microbatch in adapter.microbatches({"inputs_embeds": inputs}, 1):
                    adapter.teacher_microbatch(
                        model, units, microbatch, lambda _u, r: current.append(r.target)
                    )
            replays.append(torch.cat(current))
        torch.testing.assert_close(replays[1], replays[0], rtol=0, atol=0)
        assert stale.model.rope_deltas is deltas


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
    fresh = get_tiny_llama(
        dtype=torch.float32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=4,
        rope_parameters={"rope_type": "dynamic", "factor": 2.0, "rope_theta": 10000.0},
        attn_implementation="eager",
    ).eval()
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
    # Mamba, MoE, attention and MLP blocks, wide enough for IQ blocks of 256 weights.
    teacher = get_tiny_nemotron_h(
        hybrid_override_pattern="ME*-",
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        mamba_head_dim=64,
        moe_intermediate_size=256,
        moe_shared_expert_intermediate_size=256,
        use_cache=False,
        attn_implementation="eager",
    ).eval()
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
    # Boundaries outside decoder layers keep their own path; no teacher layer map is needed.
    teacher.model.layers = nn.Sequential(*teacher.model.layers.values())
    (unit,) = adapter.resolve_units(student, teacher, mtd.BypassConfig(modules=["lm_head"]))
    assert unit.teacher_path == "lm_head"
    with pytest.raises(ValueError, match="No text decoder"):
        adapter.resolve_units(student, teacher, mtd.BypassConfig(modules=["model.layers.0.mlp"]))


@pytest.mark.parametrize(
    ("family", "device"),
    [
        ("qwen3_next", "cpu"),
        ("qwen3_vl_moe", "cpu"),
        ("qwen3_5", "cpu"),
        ("qwen3_5_text", "cpu"),
        pytest.param("qwen3_5", "cuda", marks=pytest.mark.manual),
        pytest.param("qwen3_5_text", "cuda", marks=pytest.mark.manual),
    ],
)
def test_packed_document_batching_preserves_attention_context(family, device):
    from _test_utils.transformers_families import build_model, cases, hf_torch_kernels

    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA document batching requires an allocated GPU")
    torch.manual_seed(43)
    record = cases(["qwen3_5" if family == "qwen3_5_text" else family])[0]
    teacher = build_model(record, device)
    if family == "qwen3_5_text":
        teacher = teacher.model.language_model
    ids = torch.randint(3, 100, (2, 8), device=device)
    docs = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2], [1, 1, 2, 2, 2, 3, 3, 3]], device=device)
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 0, 1, 2, 0, 1, 2]], device=device)
    if family == "qwen3_vl_moe":
        positions = positions.unsqueeze(0).expand(3, -1, -1).clone()
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[:, 0] = False
    valid[:, 1:] &= docs[:, 1:] == docs[:, :-1]
    batch = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "valid_mask": valid,
        "_packed_seq_ids": docs,
        "position_ids": positions,
    }
    adapter = TransformersBypassAdapter()
    with hf_torch_kernels(teacher):
        student = _quantize(
            copy.deepcopy(teacher),
            {k: v for k, v in batch.items() if k not in ("_packed_seq_ids", "valid_mask")},
            "iq2_s",
        )
        units = adapter.resolve_units(student, teacher, mtd.BypassConfig())
        captured, separate, forwards = [], [], []
        handle = teacher.register_forward_pre_hook(lambda *_: forwards.append(1))
        adapter.teacher_microbatch(teacher, units, batch, lambda u, r: captured.append((u, r)))
        batched_forwards = len(forwards)
        forwards.clear()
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
                    "valid_mask": valid[row : row + 1, mask],
                    "position_ids": pos,
                }
                adapter.teacher_microbatch(
                    teacher, units, item, lambda u, r: separate.append((u, r))
                )
        handle.remove()
        if family.startswith("qwen3_5"):
            assert batched_forwards < len(forwards)
        without_attention = []
        adapter.teacher_microbatch(
            teacher,
            units,
            {key: value for key, value in batch.items() if key != "attention_mask"},
            lambda u, r: without_attention.append((u, r)),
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

            for records in (captured, without_attention):
                torch.testing.assert_close(
                    targets(records), targets(separate), rtol=0.01, atol=0.01
                )
            if family.startswith("qwen3_5"):
                module = student.get_submodule(unit.student_path)
                policy = IQRepairPolicy()
                fields = policy.prepare(module)
                expected_count = int(valid.sum()) * targets(separate).shape[-1]
                try:
                    gradients = []
                    for records in (captured, separate):
                        for field in fields:
                            field.grad = None
                        count = 0
                        for owner, record in records:
                            if owner.name == unit.name:
                                error, elements = mse_statistics(
                                    adapter.replay(module, record), record.target, record.valid_mask
                                )
                                (error / expected_count).backward()
                                count += int(elements)
                        assert count == expected_count
                        gradients.append(torch.cat([field.grad.flatten() for field in fields]))
                    actual, reference = gradients
                    assert torch.isfinite(actual).all() and reference.norm() > 0
                    # BF16 row batching changes reductions, so bound aggregate raw-gradient drift.
                    assert (actual - reference).norm() / reference.norm() < 0.02
                finally:
                    policy.close()
        if family.startswith("qwen3_5"):
            changed = ids.clone()
            changed[0, :4] = (changed[0, :4] - 2) % 97 + 3
            perturbed = []
            adapter.teacher_microbatch(
                teacher,
                units,
                {**batch, "input_ids": changed},
                lambda u, r: perturbed.append((u, r)),
            )
            # Prompt tokens remain context even when omitted from the MSE target mask.
            first_document_count = int(valid[0, :4].sum())
            # The first document changes; every subsequent document stays independent.
            for unit in units:
                before, after = targets(captured), targets(perturbed)
                assert not torch.equal(before[:first_document_count], after[:first_document_count])
                torch.testing.assert_close(
                    before[first_document_count:], after[first_document_count:], rtol=0, atol=0
                )
        mtd.bypass(
            student,
            teacher,
            [batch],
            {"num_steps": 1, "global_batch_size": 2, "sequence_length": 8},
        )
    assert all(torch.isfinite(p).all() for p in student.parameters())
