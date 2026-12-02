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


"""V4.1 MoE checkpoint reconstruction and differentiable reference execution."""

import copy
import json
from contextlib import nullcontext
from types import MappingProxyType

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.utils._python_dispatch import TorchDispatchMode

pytest.importorskip("transformers", minversion="5.23")

# This port uses the dedicated 5.23 lane; admit it before importing versioned HF APIs.
from accelerate.utils import send_to_device
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast
from transformers.distributed.configuration_utils import DistributedConfig

expert_parallel = pytest.importorskip("transformers.distributed.expert_parallel")


parallel_utils = pytest.importorskip("transformers.distributed.parallel_utils")


EpDispatchExpertsParallel = expert_parallel.EpDispatchExpertsParallel


ALL_PARALLEL_STYLES = parallel_utils.ALL_PARALLEL_STYLES


from modelopt.torch.export.layer_utils import get_expert_linear_names
from modelopt.torch.models.deepseek_v41 import (
    DeepseekV41Config,
    DeepseekV41ForCausalLM,
    DeepseekV41MoE,
    DeepseekV41MoEConfig,
    DeepseekV41RecomputeCache,
)
from modelopt.torch.models.deepseek_v41 import _hf_attention as attention_module
from modelopt.torch.models.deepseek_v41 import _hf_checkpoint as checkpoint_module
from modelopt.torch.models.deepseek_v41 import _hf_math as math_module
from modelopt.torch.models.deepseek_v41._hf_moe import V41FusedExperts
from modelopt.torch.models.deepseek_v41.moe import _fp8_inputs


def test_v41_autocast_preserves_required_fp32_math():
    torch.manual_seed(53)
    model = DeepseekV41ForCausalLM._from_config(_tiny_hf_config(2), dtype=torch.bfloat16).eval()
    tokens = torch.tensor([[3, 5, 7, 11]])
    with torch.no_grad():
        expected = model(tokens).logits
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = model(tokens).logits
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _reference(module, hidden, image_mask):
    x = hidden.reshape(-1, hidden.shape[-1])
    scores = F.linear(x.float(), module.gate.weight.float()) / module.config.gate_temp
    if module.config.scoring_func == "softmax":
        scores = scores.softmax(-1)
    elif module.config.scoring_func == "sigmoid":
        scores = scores.sigmoid()
    else:
        scores = F.softplus(scores).sqrt()
    bias = torch.where(image_mask.reshape(-1, 1), module.gate.bias_vl, module.gate.bias)
    indices = (scores + bias).topk(module.config.num_experts_per_tok, dim=-1).indices
    routing = scores.gather(-1, indices)
    if module.config.norm_topk_prob and routing.shape[-1] > 1:
        routing = routing / (routing.sum(-1, keepdim=True) + 1e-20)
    routing = routing * module.config.routed_scaling_factor
    limit = module.config.swiglu_limit

    def expert_forward(expert, weights):
        gate, up = F.linear(x, expert.w1.weight).float(), F.linear(x, expert.w3.weight).float()
        if limit > 0:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        value = F.silu(gate) * up
        return F.linear((value * weights).to(x.dtype), expert.w2.weight)

    output = expert_forward(module.shared_experts, 1).float()
    for index, expert in enumerate(module.experts):
        weights = ((indices == index) * routing).sum(-1, keepdim=True)
        output = output + expert_forward(expert, weights).float()
    return output.to(hidden.dtype).reshape_as(hidden)


@pytest.mark.parametrize("scoring_func", ["sqrtsoftplus", "softmax", "sigmoid"])
def test_v41_moe_matches_reference_outputs_and_gradients(scoring_func):
    torch.manual_seed(13)
    config = DeepseekV41MoEConfig(
        hidden_size=32,
        moe_intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        scoring_func=scoring_func,
        gate_temp=0.7,
        swiglu_limit=0.2,
        vision_routing_bias=True,
    )
    module = DeepseekV41MoE(config)
    with torch.no_grad():
        module.gate.bias.copy_(torch.tensor([0.1, -0.3, 0.2, 0.4]))
        module.gate.bias_vl.copy_(module.gate.bias.flip(0))
    other = copy.deepcopy(module)
    x = torch.randn(2, 3, 32, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    mask = torch.tensor([[True, False, True], [False, False, True]])

    class NoPerExpertNonzero(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func != torch.ops.aten.nonzero.default, "Variable-size expert routing gather"
            return func(*args, **(kwargs or {}))

    with NoPerExpertNonzero():
        actual = module(x, image_mask=mask)
    expected = _reference(other, y, mask)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=1e-7, rtol=1e-5)
    for (name, value), (_, ref) in zip(module.named_parameters(), other.named_parameters()):
        if ref.grad is not None:
            torch.testing.assert_close(value.grad, ref.grad, atol=2e-7, rtol=1e-5, msg=name)
    assert module.gate.bias.grad is None
    torch.testing.assert_close(module(x.detach(), image_mask=mask), actual.detach())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_v41_moe_reconstructs_mixed_checkpoint_weights(dtype):
    config = DeepseekV41MoEConfig(
        hidden_size=32,
        moe_intermediate_size=32,
        n_routed_experts=2,
        num_experts_per_tok=1,
        checkpoint_quantized_projections=("shared_experts.w2",),
    )
    module = DeepseekV41MoE(config, dtype=dtype)
    state = {
        "layers.7.ffn." + key: value.detach().clone() for key, value in module.state_dict().items()
    }
    prefix = "layers.7.ffn."
    fp8 = torch.linspace(-3, 3, 1024).reshape(32, 32).to(torch.float8_e4m3fn)
    state[prefix + "shared_experts.w1.weight"] = fp8
    state[prefix + "shared_experts.w1.weight_scale_inv"] = torch.tensor(
        [[124]], dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    state[prefix + "experts.0.w3.weight"] = torch.full((32, 16), 0xA3, dtype=torch.uint8)
    state[prefix + "experts.0.w3.weight_scale_inv"] = torch.full(
        (32, 1), 128, dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    restored = DeepseekV41MoE.from_checkpoint(config, state, prefix=prefix, dtype=dtype)
    torch.testing.assert_close(restored.shared_experts.w1.weight, (fp8.float() * 0.125).to(dtype))
    expected_fp4 = torch.tensor([3.0, -2.0], dtype=dtype).repeat(32, 16)
    torch.testing.assert_close(restored.experts[0].w3.weight, expected_fp4)
    x = torch.linspace(-1, 1, 64, dtype=dtype).reshape(2, 32)
    scale = torch.pow(
        2.0, torch.ceil(torch.log2(x.float().abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448))
    )
    qdq = ((x.float() / scale).to(torch.float8_e4m3fn).float() * scale).to(dtype)
    expert = restored.shared_experts
    hidden = F.silu(F.linear(qdq, expert.w1.weight).float().clamp(max=config.swiglu_limit))
    hidden = hidden * expert.w3(x).float().clamp(-config.swiglu_limit, config.swiglu_limit)
    assert expert.checkpoint_quantized_projections == {"w1", "w2"}
    torch.testing.assert_close(expert(x), expert.w2(_fp8_inputs(hidden.to(dtype))))
    config_roundtrip = DeepseekV41MoEConfig.from_hf_config(
        json.loads(json.dumps(restored.config.to_dict()))
    )
    reloaded = DeepseekV41MoE(config_roundtrip, dtype=dtype)
    reloaded.load_state_dict(restored.state_dict())
    torch.testing.assert_close(reloaded(x), restored(x), rtol=0, atol=0)
    malformed = {**state, prefix + "experts.0.w3.weight_scale_inv": torch.ones(1, 1)}
    with pytest.raises(ValueError, match="scale"):
        DeepseekV41MoE.from_checkpoint(config, malformed, prefix=prefix)
    mixed = {
        **state,
        prefix + "experts.1.w1.weight": torch.empty(32, 32, device="meta", dtype=dtype),
    }
    with pytest.raises(ValueError, match="Mixed-device"):
        DeepseekV41MoE.from_checkpoint(config, mixed, prefix=prefix, dtype=dtype)


def _tiny_hf_config(ratio=2, **kwargs):
    values = {
        "vocab_size": 31,
        "hidden_size": 32,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "head_dim": 32,
        "qk_rope_head_dim": 8,
        "q_lora_rank": 16,
        "o_lora_rank": 16,
        "o_groups": 1,
        "n_routed_experts": 2,
        "num_experts_per_tok": 2,
        "compress_ratios": [ratio, ratio],
        "kv_source_layer_ids": [0] if ratio else [],
        "index_source_layer_ids": [0] if ratio else [],
        "index_n_heads": 2,
        "index_head_dim": 32,
        "index_topk": 2,
        "candidate_source_layer_id": 0 if ratio else -1,
        "candidate_topk_blocks": 1,
        "candidate_block_size": 2,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 3,
        "sliding_window": 3,
        "engram_layer_ids": [1],
        "engram_num_embeddings": [18],
        "engram_max_ngram_size": 2,
        "engram_vocab_size": 7,
        "engram_n_heads": 2,
        "engram_head_dim": 32,
        "engram_compressed_vocab_size": 31,
        "engram_token_map": list(range(31)),
        "num_nextn_predict_layers": 0,
        "dspark_block_size": 0,
        "use_cache": False,
    }
    values.update(kwargs)
    return DeepseekV41Config(**values)


@pytest.mark.parametrize("shape", [(33, 35), (32, 64), (64, 32), (64, 96)])
def test_v41_fp8_reconstruction_preserves_partial_scale_blocks(shape):
    rows, columns = shape
    config = DeepseekV41MoEConfig(
        hidden_size=columns, moe_intermediate_size=rows, n_routed_experts=2, num_experts_per_tok=1
    )
    source = DeepseekV41MoE(config).state_dict()
    raw = (
        (torch.arange(rows * columns).reshape(rows, columns) % 9 - 4)
        .T.contiguous()
        .T.to(torch.float8_e4m3fn)
    )
    source["shared_experts.w1.weight"] = raw
    scales = (
        torch.arange(1, ((rows + 31) // 32) * ((columns + 31) // 32) + 1)
        .reshape((rows + 31) // 32, (columns + 31) // 32)
        .float()
        / 2
    )
    source["shared_experts.w1.weight_scale_inv"] = scales
    expected = (
        raw.float() * scales.repeat_interleave(32, 0).repeat_interleave(32, 1)[:rows, :columns]
    )
    restored = DeepseekV41MoE.from_checkpoint(config, source, dtype=torch.float32)
    torch.testing.assert_close(restored.shared_experts.w1.weight, expected, rtol=0, atol=0)
    inputs = torch.randn(2, columns, requires_grad=True)
    actual = restored(inputs)
    assert torch.isfinite(actual).all()
    actual.sum().backward()
    assert torch.isfinite(inputs.grad).all()


@pytest.mark.parametrize("ratio", [0, 1, 2])
def test_v41_hf_two_layer_text_is_causal_differentiable_and_cache_equivalent(ratio, monkeypatch):
    torch.manual_seed(5)
    model = DeepseekV41ForCausalLM(_tiny_hf_config(ratio)).eval()
    ids = torch.tensor([[3, 7, 11, 5, 8, 4], [5, 3, 7, 8, 11, 4]])
    loss_inputs = []
    cross_entropy = F.cross_entropy

    def record_loss(value, *args, **kwargs):
        loss_inputs.append(value)
        return cross_entropy(value, *args, **kwargs)

    monkeypatch.setattr(F, "cross_entropy", record_loss)
    output = model(ids, labels=ids, output_hidden_states=True)
    assert loss_inputs[0].untyped_storage().data_ptr() == output.logits.untyped_storage().data_ptr()
    monkeypatch.undo()
    assert output.logits.shape == (2, 6, 31)
    assert torch.isfinite(output.loss)
    changed = ids.clone()
    changed[:, 4:] = 9
    torch.testing.assert_close(model(changed).logits[:, :4], output.logits[:, :4], rtol=0, atol=0)
    output.loss.backward()
    for path in [
        "model.embed.weight",
        "model.layers.0.attn.wq_b.weight",
        "model.layers.0.hc_attn_fn",
        "model.layers.0.ffn.experts.gate_up_proj",
        "model.layers.1.engram.wkv.weight",
    ]:
        grad = model.get_parameter(path).grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0, path
    prefill = model(ids[:, :3], position_ids=torch.arange(3).unsqueeze(0), use_cache=True)
    decoded = model(
        ids[:, 3:],
        past_key_values=prefill.past_key_values,
        use_cache=True,
        output_hidden_states=True,
    )
    for cached, full in zip(decoded.hidden_states, output.hidden_states, strict=True):
        torch.testing.assert_close(cached, full[:, 3:], rtol=0, atol=0)
    # The backbone replay is exact; different row counts can select different FP32 head GEMMs.
    torch.testing.assert_close(decoded.logits, output.logits[:, 3:], rtol=1e-6, atol=1e-7)
    assert decoded.past_key_values is prefill.past_key_values
    assert decoded.past_key_values.get_seq_length() == 6
    decoded.past_key_values.crop(-2)
    assert decoded.past_key_values.get_seq_length() == 4
    torch.testing.assert_close(decoded.past_key_values.input_ids, ids[:, :4])
    resumed = model(
        ids[:, 4:],
        past_key_values=decoded.past_key_values,
        use_cache=True,
        output_hidden_states=True,
    )
    for cached, full in zip(resumed.hidden_states, output.hidden_states, strict=True):
        torch.testing.assert_close(cached, full[:, 4:], rtol=0, atol=0)
    torch.testing.assert_close(resumed.logits, output.logits[:, 4:], rtol=1e-6, atol=1e-7)
    resumed.past_key_values.crop(9)
    assert resumed.past_key_values.get_seq_length() == 6
    resumed.past_key_values.crop(1)
    assert resumed.past_key_values.get_seq_length() == 1
    # HF 5.23 generation calls crop(0) to remove zero tokens; reset() is the clearing API.
    resumed.past_key_values.crop(0)
    assert resumed.past_key_values.get_seq_length() == 1
    resumed.past_key_values.reset()
    assert resumed.past_key_values.get_seq_length() == 0
    normalized = model(ids, labels=ids, num_items_in_batch=10).loss
    torch.testing.assert_close(
        normalized, output.loss.detach() * ((ids.shape[1] - 1) * ids.shape[0] / 10)
    )
    torch.testing.assert_close(model(ids, logits_to_keep=2).logits, output.logits[:, -2:])
    torch.testing.assert_close(
        model(ids, position_ids=torch.arange(ids.shape[1])).logits, output.logits, rtol=0, atol=0
    )
    assert model.config.base_model_ep_plan["layers.*.ffn.experts"] == "ep_dispatch_experts"
    if ratio == 2:
        generated = model.generate(ids, max_new_tokens=2, do_sample=False, use_cache=True)
        greedy = torch.cat((ids, output.logits[:, -1].argmax(-1, keepdim=True)), -1)
        greedy = torch.cat((greedy, model(greedy).logits[:, -1].argmax(-1, keepdim=True)), -1)
        torch.testing.assert_close(generated, greedy)
    with pytest.raises(ValueError, match="Unsupported"):
        model(ids, pixel_values=torch.ones(1))


@pytest.mark.parametrize("ratio", [0, 1, 2])
def test_v41_hf_cache_retains_padding_when_continuation_omits_mask(ratio):
    torch.manual_seed(5)
    model = DeepseekV41ForCausalLM(_tiny_hf_config(ratio)).eval()
    ids = torch.tensor([[3, 7, 11, 5, 8, 4]])
    mask = torch.tensor([[False, True, True, True, True, True]])
    expected = model(ids, attention_mask=mask, output_hidden_states=True)
    source_ids, source_mask = ids[:, :3].clone(), mask[:, :3].clone()
    source_positions = torch.arange(3).unsqueeze(0)
    prefill = model(
        source_ids, attention_mask=source_mask, position_ids=source_positions, use_cache=True
    )
    source_ids.fill_(9)
    source_mask.fill_(False)
    source_positions.fill_(99)
    with pytest.raises(ValueError, match="nonnegative"):
        model(
            ids[:, 3:], past_key_values=prefill.past_key_values, use_cache=True, logits_to_keep=-1
        )
    assert prefill.past_key_values.get_seq_length() == 3
    for invalid in ({"logits_to_keep": torch.tensor([3])}, {"labels": torch.full((1, 3), 99)}):
        with pytest.raises(IndexError):
            model(ids[:, 3:], past_key_values=prefill.past_key_values, use_cache=True, **invalid)
        assert prefill.past_key_values.get_seq_length() == 3
        torch.testing.assert_close(prefill.past_key_values.input_ids, ids[:, :3])
    actual = model(
        ids[:, 3:],
        past_key_values=prefill.past_key_values,
        use_cache=True,
        output_hidden_states=True,
    )
    torch.testing.assert_close(actual.past_key_values.attention_mask, mask, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.hidden_states[-1], expected.hidden_states[-1][:, 3:], rtol=0, atol=0
    )
    torch.testing.assert_close(actual.logits, expected.logits[:, 3:], rtol=1e-6, atol=1e-7)
    actual.past_key_values.crop(3)
    full_mask = mask.clone()
    repeated = model(
        ids[:, 3:], past_key_values=actual.past_key_values, attention_mask=full_mask, use_cache=True
    )
    full_mask.zero_()
    torch.testing.assert_close(repeated.past_key_values.attention_mask, mask)


def test_v41_hf_fused_moe_preserves_published_router_and_predown_weighting():
    torch.manual_seed(9)
    config = _tiny_hf_config(
        0,
        swiglu_limit=0.1,
        checkpoint_quantized_projections=[
            "lm_head",
            "model.layers.0.ffn.experts.1.w2",
            "model.layers.1.ffn.shared_experts.w2",
        ],
    )
    model = DeepseekV41ForCausalLM(config)
    fused = model.model.layers[0].ffn
    # Full-model projection names are only meaningful for one explicitly selected layer.
    with pytest.raises(ValueError, match="layer"):
        DeepseekV41MoE(config)
    reference = DeepseekV41MoE(config, layer=0)
    assert reference.config.checkpoint_quantized_projections == ("experts.1.w2",)
    assert get_expert_linear_names(reference, config.model_type) == ["w1", "w2", "w3"]
    with pytest.raises(NotImplementedError):
        get_expert_linear_names(fused, config.model_type)
    with torch.no_grad():
        reference.gate.load_state_dict(fused.gate.state_dict())
        reference.shared_experts.load_state_dict(fused.shared_experts.state_dict())
        for i, expert in enumerate(reference.experts):
            expert.w1.weight.copy_(fused.experts.gate_up_proj[i, :32])
            expert.w3.weight.copy_(fused.experts.gate_up_proj[i, 32:])
            expert.w2.weight.copy_(fused.experts.down_proj[i])
    x = torch.randn(2, 3, 32, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    actual, expected = fused(x), reference(y)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize(
    ("quantized", "tied_keys"),
    [
        (False, None),
        (True, None),
        (False, "both"),
        (False, "embed"),
        (False, "head"),
        (True, "both"),
        (True, "head"),
        (True, "embed"),
    ],
)
def test_v41_hf_published_checkpoint_fusion_and_native_roundtrip(
    tmp_path, monkeypatch, quantized, tied_keys
):
    torch.manual_seed(17)
    model = DeepseekV41ForCausalLM(
        _tiny_hf_config(
            2, tie_word_embeddings=tied_keys is not None, attention_quantization=not quantized
        )
    ).eval()
    published = {}
    for name, tensor in model.state_dict().items():
        if name == "model.engram_hash.token_map":
            continue
        if name.endswith("experts.gate_up_proj"):
            prefix = name.removesuffix("gate_up_proj")
            for index in range(tensor.shape[0]):
                published[prefix + str(index) + ".w1.weight"] = tensor[index, :32].clone()
                published[prefix + str(index) + ".w3.weight"] = tensor[index, 32:].clone()
        elif name.endswith("experts.down_proj"):
            prefix = name.removesuffix("down_proj")
            for index in range(tensor.shape[0]):
                published[prefix + str(index) + ".w2.weight"] = tensor[index].clone()
        else:
            published[name.replace("lm_head.weight", "model.head.weight")] = tensor.clone()
    if tied_keys is not None:
        if tied_keys == "both":
            weight = published["model.head.weight"]
            invalid = {
                **published,
                "model.head.weight": torch.nextafter(weight, torch.full_like(weight, torch.inf)),
            }
            with pytest.raises(ValueError, match="Tied"):
                DeepseekV41ForCausalLM.from_checkpoint(model.config, invalid, dtype=torch.bfloat16)
        elif tied_keys == "embed":
            del published["model.head.weight"]
        else:
            del published["model.embed.weight"]
    if quantized:
        if tied_keys is not None:
            raw = model.model.embed.weight.detach().to(torch.float8_e4m3fn)
            for key in ("model.embed.weight", "model.head.weight"):
                if key in published:
                    published[key] = raw
                    published[key.removesuffix("weight") + "weight_scale_inv"] = torch.ones((1, 1))
            model.model.embed.weight.data.copy_(raw.float())
            model.lm_head.checkpoint_quantized = True
        for projection in ("w1", "w3"):
            key = f"model.layers.0.ffn.experts.0.{projection}.weight"
            published[key] = torch.full((32, 16), 0x21, dtype=torch.int8)
            published[key.removesuffix("weight") + "weight_scale_inv"] = torch.full((32, 1), 0.125)
        with torch.no_grad():
            model.model.layers[0].ffn.experts.gate_up_proj[0].copy_(
                torch.tensor([0.0625, 0.125]).repeat(64, 16)
            )
        model.model.layers[0].ffn.experts.quantized_gate_up = frozenset({0})
        for key in ("model.layers.0.attn.wo_a.weight", "model.head.weight"):
            if key not in published:
                continue
            raw = published[key].to(torch.float8_e4m3fn)
            published[key] = raw
            published[key.removesuffix("weight") + "weight_scale_inv"] = torch.ones(
                ((raw.shape[0] + 31) // 32, (raw.shape[1] + 31) // 32)
            )
            path = key.replace("model.head", "lm_head").removesuffix(".weight")
            target = model.get_submodule(path)
            target.weight.data.copy_(raw.float())
            target.checkpoint_quantized = True
        table_key = "model.layers.1.engram.embed.weight"
        table = published[table_key].to(torch.float8_e4m3fn)
        published[table_key] = table
        scales = (
            torch.arange(1, table.shape[0] + 1).float()[:, None].expand(-1, table.shape[1] // 32)
            / 8
        )
        published[table_key.removesuffix("weight") + "weight_scale_inv"] = scales
        model.get_parameter(table_key).data.copy_(
            (table.float().unflatten(-1, (-1, 32)) * scales.unsqueeze(-1)).flatten(-2)
        )
        monkeypatch.setattr(
            checkpoint_module, "_CHECKPOINT_CHUNK_ELEMENTS", table.shape[1], raising=False
        )
        table_storage = table.untyped_storage().data_ptr()
        converted_rows = []

        class BoundTableDecode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if (
                    func == torch.ops.aten._to_copy.default
                    and args[0].dtype == torch.float8_e4m3fn
                    and kwargs.get("dtype") == torch.float32
                    and not args[0].is_meta
                    and args[0].untyped_storage().data_ptr() == table_storage
                ):
                    assert args[0].numel() <= table.shape[1], "Unbounded Engram FP32 decode"
                    converted_rows.append(args[0].shape[0])
                return func(*args, **kwargs)

    with BoundTableDecode() if quantized else nullcontext():
        restored = DeepseekV41ForCausalLM.from_checkpoint(
            model.config, published, dtype=torch.float32
        ).eval()
    if quantized:
        assert sum(converted_rows) == table.shape[0]
        assert restored.model.layers[0].attn.wo_a.checkpoint_quantized
        hidden = torch.randn(2, 32)
        torch.testing.assert_close(
            restored.lm_head(hidden),
            F.linear(_fp8_inputs(hidden).float(), restored.lm_head.weight.float()),
        )

        def rounded_input(module, args):
            torch.testing.assert_close(args[0], _fp8_inputs(args[0]), rtol=0, atol=0)

        restored.model.layers[0].attn.wo_a.register_forward_pre_hook(rounded_input)
    if tied_keys is not None:
        assert restored.lm_head.weight is restored.model.embed.weight
    ids = torch.tensor([[3, 5, 7, 11]])
    torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)
    restored.save_pretrained(tmp_path)
    loaded = DeepseekV41ForCausalLM.from_pretrained(
        tmp_path, distributed_config=MappingProxyType({"tp_size": 1})
    ).eval()
    torch.testing.assert_close(loaded(ids).logits, restored(ids).logits, rtol=0, atol=0)
    if not quantized and tied_keys is None:
        missing = {
            name: 1.0 if name.endswith(("q_weight", "k_weight")) else 0.0
            for name in loaded.state_dict()
            if name.endswith(("attn_sink", "q_weight", "k_weight", ".gate.bias"))
        }
        router = "model.layers.0.ffn.gate.weight"
        partial = {
            name: value
            for name, value in loaded.state_dict().items()
            if name not in missing and name != router
        }
        partial_dir = tmp_path / "partial"
        loaded.save_pretrained(partial_dir, state_dict=partial)
        initialized = DeepseekV41ForCausalLM.from_pretrained(partial_dir)
        for name, default in missing.items():
            value = initialized.get_parameter(name)
            torch.testing.assert_close(value, torch.full_like(value, default))
        weight = initialized.get_parameter(router)
        assert torch.isfinite(weight).all() and 0.005 < weight.std() < 0.05
    unsupported = dict(published)
    prefix = "model.layers.0.ffn.experts."
    for name in list(unsupported):
        if name.startswith(prefix):
            del unsupported[name]
    unsupported[prefix + "gate_up_proj"] = model.model.layers[0].ffn.experts.gate_up_proj.to(
        torch.float8_e4m3fn
    )
    unsupported[prefix + "down_proj"] = model.model.layers[0].ffn.experts.down_proj
    with pytest.raises(ValueError, match=r"floating|fused"):
        DeepseekV41ForCausalLM.from_checkpoint(model.config, unsupported, dtype=torch.float32)
    with pytest.raises(ValueError, match="auxiliary"):
        DeepseekV41ForCausalLM.from_checkpoint(
            model.config, {**published, "model.vision.weight": torch.ones(1)}
        )


def _v41_weighted_dispatch_job(rank, world_size, *, prepare_only=False):
    if prepare_only:
        return
    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
    for dtype in (torch.float32, torch.bfloat16):
        for implementation in ("eager", "grouped_mm"):
            for empty_owner in (False, True):
                torch.manual_seed(37)
                config = _tiny_hf_config(0, n_routed_experts=4, swiglu_limit=0.35)
                reference = V41FusedExperts(config).to(dtype)
                with torch.no_grad():
                    reference.gate_up_proj.normal_(std=0.25)
                    reference.down_proj.normal_(std=0.25)
                local = copy.deepcopy(reference)
                local.config._experts_implementation = implementation
                hidden = torch.randn(world_size * 3, 32, dtype=dtype, requires_grad=True)
                weights = (
                    torch.linspace(0.13173, 1.21119, world_size * 6).reshape(-1, 2).requires_grad_()
                )
                indices = torch.tensor([[0, 1], [2, 3], [0, 3], [1, 2], [0, 2], [1, 3]])
                if empty_owner:
                    indices = torch.tensor([[0, 1]]).expand(world_size * 3, -1)
                expected = torch.zeros(hidden.shape, dtype=torch.float32)
                for expert in range(4):
                    gate = (
                        F.linear(hidden, reference.gate_up_proj[expert, :32])
                        .float()
                        .clamp(max=0.35)
                    )
                    up = (
                        F.linear(hidden, reference.gate_up_proj[expert, 32:])
                        .float()
                        .clamp(-0.35, 0.35)
                    )
                    routing = (weights * (indices == expert)).sum(-1, keepdim=True)
                    value = (F.silu(gate) * up * routing).to(hidden.dtype)
                    expected = expected + F.linear(value, reference.down_proj[expert]).float()
                upstream = torch.randn_like(expected)
                (expected * upstream).sum().backward()
                for name in ("gate_up_proj", "down_proj"):
                    ALL_PARALLEL_STYLES["grouped_gemm"].shard_param(local, name, mesh)
                with pytest.raises(RuntimeError, match="model-owned"):
                    local(
                        hidden.detach()[:1], torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1)
                    )
                strategy = getattr(local, "_modelopt_ep_dispatch", EpDispatchExpertsParallel())
                strategy.install_forward(
                    local,
                    ep_mesh=mesh,
                    tp_mesh=init_device_mesh(
                        "cpu", (world_size, 1), mesh_dim_names=("owners", "tp")
                    )["tp"],
                )
                rows = slice(rank * 3, (rank + 1) * 3)
                inputs = hidden.detach()[rows].clone().requires_grad_()
                routing = weights.detach()[rows].clone().requires_grad_()
                actual = local(inputs, indices[rows], routing)
                error = None
                try:
                    assert actual.dtype == torch.float32, f"Rank {rank} returned {actual.dtype}"
                    torch.testing.assert_close(
                        actual, expected.detach()[rows], rtol=1e-5, atol=2e-6
                    )
                except AssertionError as exc:
                    error = str(exc)
                errors = [None] * world_size
                torch.distributed.all_gather_object(errors, error)
                assert all(error is None for error in errors), errors
                (actual * upstream[rows]).sum().backward()
                grad_rtol, grad_atol = (1e-5, 2e-6) if dtype == torch.float32 else (0.03, 0.004)
                # Separate BF16 gate/up projections round their input gradients before adding;
                # the fused projection sums them before one BF16 cast.
                error = None
                try:
                    torch.testing.assert_close(
                        inputs.grad, hidden.grad[rows], rtol=grad_rtol, atol=grad_atol
                    )
                    torch.testing.assert_close(
                        routing.grad, weights.grad[rows], rtol=1e-5, atol=2e-6
                    )
                    owned = slice(rank * 2, (rank + 1) * 2)
                    for name in ("gate_up_proj", "down_proj"):
                        local_grad = getattr(local, name).grad
                        assert local_grad is not None, f"Rank {rank} has no gradient for {name}"
                        actual_grad = local_grad.to_local()
                        expected_grad = getattr(reference, name).grad[owned]
                        torch.testing.assert_close(
                            actual_grad, expected_grad, rtol=grad_rtol, atol=grad_atol
                        )
                except AssertionError as exc:
                    error = str(exc)
                errors = [None] * world_size
                torch.distributed.all_gather_object(errors, error)
                assert all(error is None for error in errors), errors


@pytest.fixture
def v41_dispatch_workers(cpu_dist_workers):
    cpu_dist_workers.run(_v41_weighted_dispatch_job, prepare_only=True)
    return cpu_dist_workers


def test_v41_native_ep_dispatch_preserves_predown_weights_and_fp32_output(v41_dispatch_workers):
    v41_dispatch_workers.run(_v41_weighted_dispatch_job)


@pytest.mark.parametrize(("ratio", "tied"), [(1, False), (2, False), (1, True), (2, True)])
def test_v41_compressed_attention_is_independent_of_left_padding(ratio, tied):
    torch.manual_seed(61)
    model = DeepseekV41ForCausalLM(_tiny_hf_config(ratio)).eval()
    if tied:
        # Every valid index score is zero, so selection is decided only by the top-k tie-break.
        model.model.layers[0].attn.indexer.weights_proj.weight.data.zero_()
    ids = torch.tensor([[3, 7, 11, 5, 8, 4]])
    expected = model(ids).logits
    # Accelerate moves arguments at each decoder boundary, including shared KV ownership.
    for layer in model.model.layers:
        layer.register_forward_pre_hook(lambda module, args: send_to_device(args, "cpu"))
    for width in (1, 6):
        padded = F.pad(ids, (width, 0))
        mask = torch.arange(padded.shape[1]) >= width
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        actual = model(padded, attention_mask=mask[None], position_ids=positions[None])
        torch.testing.assert_close(actual.logits[:, width:], expected, rtol=1e-5, atol=1e-6)


def test_v41_rejects_incompatible_candidate_owners_and_native_ep_loading(tmp_path):
    with pytest.raises(ValueError, match="Candidate"):
        _tiny_hf_config(
            2, compress_ratios=[2, 1], kv_source_layer_ids=[0, 1], index_source_layer_ids=[0, 1]
        )
    for distributed in (
        DistributedConfig(ep_size=2, tp_size=2),
        {"tp_size": 2, "enable_expert_parallel": True},
    ):
        with pytest.raises(ValueError, match="ModelOpt placement"):
            DeepseekV41ForCausalLM.from_pretrained(tmp_path, distributed_config=distributed)


def test_v41_engram_tokenizer_preserves_configured_exact_map():
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(31)}, unk_token="0"))
    )
    config = _tiny_hf_config(0)
    model = DeepseekV41ForCausalLM(config)
    model.set_engram_tokenizer(tokenizer)
    expected = model.model.engram_hash.token_map.clone()
    config.engram_token_map = list(reversed(range(31)))
    with pytest.raises(ValueError, match="exact Engram"):
        model.set_engram_tokenizer(tokenizer)
    torch.testing.assert_close(model.model.engram_hash.token_map, expected)


def test_v41_indexer_never_reintroduces_excluded_candidates(monkeypatch):
    model = DeepseekV41ForCausalLM(
        _tiny_hf_config(
            1,
            index_source_layer_ids=[0, 1],
            index_topk=6,
            candidate_block_size=1,
        )
    ).eval()
    observed = []

    def check_selected(module, args, output):
        state = args[2]
        selected = state["topk"][0] - args[0].shape[1]
        blocks = state["candidates"][0]
        assert blocks.shape == (*selected.shape[:2], 1)
        assert not state["index_key"][0].requires_grad
        allowed = selected == blocks
        assert ((selected < 0) | allowed).all()
        assert (selected[:, -1] >= 0).sum() == 1
        observed.append(True)

    model.model.layers[1].attn.register_forward_hook(check_selected)
    ids = torch.tensor([[3, 7, 11, 5, 8, 4]])
    expected = model(ids).logits
    original_einsum = torch.einsum

    def bounded_scores(equation, *args, **kwargs):
        result = original_einsum(equation, *args, **kwargs)
        if equation == "bshd,bstd->bsht":
            assert args[1].numel() <= 32, "Unbounded selected-key gather"
        if equation.endswith("->bsht"):
            assert result.numel() <= 32, "Unbounded indexer scores"
        return result

    monkeypatch.setattr(attention_module, "_INDEX_SCORE_ELEMENTS", 32, raising=False)
    monkeypatch.setattr(torch, "einsum", bounded_scores)
    actual = model(ids).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert observed


@pytest.mark.parametrize("ratio", [0, 2])
def test_v41_embedding_prompt_continues_with_generated_ids(ratio):
    model = DeepseekV41ForCausalLM(
        _tiny_hf_config(ratio, engram_layer_ids=[], engram_num_embeddings=[])
    ).eval()
    ids = torch.tensor([[3, 5, 7]])
    expected = model.generate(ids, max_new_tokens=2, do_sample=False, eos_token_id=None)[:, -2:]
    actual = model.generate(
        inputs_embeds=model.get_input_embeddings()(ids),
        max_new_tokens=2,
        do_sample=False,
        eos_token_id=None,
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "invalid",
    [
        {"sliding_window": 0},
        {"engram_token_map": [3.5, *range(1, 31)]},
        {"engram_pad_token_id": -1},
        {"engram_pad_token_id": 31},
        {"engram_pad_token_id": 1.5},
        {"candidate_block_size": 0},
    ],
)
def test_v41_refuses_invalid_text_config(invalid):
    with pytest.raises(ValueError):
        DeepseekV41ForCausalLM(_tiny_hf_config(**invalid))


def test_v41_native_config_overrides(tmp_path):
    _tiny_hf_config().save_pretrained(tmp_path)
    with pytest.raises(ValueError):
        DeepseekV41Config.from_pretrained(tmp_path, sliding_window=0)
    loaded, unused = DeepseekV41Config.from_pretrained(
        tmp_path, engram_layer_ids=[], engram_num_embeddings=[], unused=2, return_unused_kwargs=True
    )
    assert "layers.*.engram" not in loaded.base_model_fsdp_plan
    assert unused == {"unused": 2}
    # Native loading applies the vision override after construction; the router must follow it.
    vision = DeepseekV41Config.from_pretrained(tmp_path, vision_config={"hidden_size": 1024})
    assert vision.vision_routing_bias
    assert DeepseekV41Config.from_pretrained(tmp_path, vision_routing_bias=True).vision_routing_bias


def test_v41_configured_output_attentions():
    model = DeepseekV41ForCausalLM(_tiny_hf_config(output_attentions=True))
    ids = torch.tensor([[3, 5]])
    with pytest.raises(NotImplementedError):
        model(ids)
    assert model(ids, output_attentions=False).logits.shape[:2] == ids.shape


@pytest.mark.parametrize("native", [False, True])
def test_v41_checkpoint_refuses_packed_router(native):
    if native:
        with pytest.raises(ValueError):
            DeepseekV41ForCausalLM(
                _tiny_hf_config(checkpoint_quantized_projections=["model.layers.0.ffn.gate"])
            )
        return
    model = DeepseekV41ForCausalLM(_tiny_hf_config())
    source = model.state_dict()
    key = "model.layers.0.ffn.gate.weight"
    source[key] = source[key].to(torch.float8_e4m3fn)
    source[key.removesuffix("weight") + "scale"] = torch.ones(1, 1)
    with pytest.raises(ValueError):
        DeepseekV41ForCausalLM.from_checkpoint(model.config, source)


def test_v41_sparse_attention_bounds_saved_and_recomputed_activations(monkeypatch):
    query = torch.randn(1, 7, 2, 8, requires_grad=True)
    kv = torch.randn(1, 7, 8, requires_grad=True)
    sink = torch.randn(2, requires_grad=True)
    indices = torch.randint(-1, 7, (1, 7, 3))
    indices[:, 0] = -1
    upstream = torch.randn_like(query)
    expected = math_module.sparse_attention(query, kv, sink, indices)
    gradients = torch.autograd.grad(expected, (query, kv, sink), upstream)
    budget = 48
    monkeypatch.setattr(math_module, "_SPARSE_ATTENTION_ELEMENTS", budget, raising=False)
    original = torch.einsum

    def bounded(equation, *args):
        if equation == "bshd,bskd->bshk":
            assert args[1].numel() <= budget
        return original(equation, *args)

    monkeypatch.setattr(torch, "einsum", bounded)
    saved = []

    def pack(tensor):
        saved.append(tensor.untyped_storage().data_ptr())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        actual = math_module.sparse_attention(query, kv, sink, indices)
    inputs = (query, kv, sink, indices)
    assert set(saved) <= {0, *(v.untyped_storage().data_ptr() for v in inputs)}
    torch.testing.assert_close(actual, expected)
    full_kv_fills = []

    class CountFullKVFills(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            if func.overloadpacket in (torch.ops.aten.new_zeros, torch.ops.aten.zeros_like):
                full_kv_fills.append(output.shape == kv.shape)
            return output

    with CountFullKVFills():
        actual_gradients = torch.autograd.grad(actual, inputs[:3], upstream)
    # Tiles accumulate into one KV gradient rather than zero-filling a full KV per tile.
    assert sum(full_kv_fills) == 1
    for grad, reference in zip(actual_gradients, gradients, strict=True):
        torch.testing.assert_close(grad, reference)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_v41_lm_head_bounds_fp32_weight_copies(dtype, monkeypatch):
    torch.manual_seed(67)
    head = math_module.V41LMHead(16, 37, bias=False, dtype=dtype)
    hidden = torch.randn(2, 3, 16, dtype=dtype, requires_grad=True)
    upstream = torch.randn(2, 3, 37)
    expected = F.linear(hidden.float(), head.weight.float())
    gradients = torch.autograd.grad(expected, (hidden, head.weight), upstream)
    budget = 5 * 16
    monkeypatch.setattr(math_module, "_LM_HEAD_ELEMENTS", budget, raising=False)
    largest = []

    class LargestFP32Copy(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            if func is torch.ops.aten._to_copy.default and output.ndim == 2:
                largest.append(output.numel())
            return output

    with LargestFP32Copy():
        actual = head(hidden)
        actual_gradients = torch.autograd.grad(actual, (hidden, head.weight), upstream)
    assert actual.dtype == torch.float32
    if dtype != torch.float32:
        assert max(largest) <= budget
    torch.testing.assert_close(actual, expected)
    for grad, reference in zip(actual_gradients, gradients, strict=True):
        torch.testing.assert_close(grad, reference)


def test_v41_cache_prefill_snapshot_failure_is_retryable():
    model = DeepseekV41ForCausalLM(_tiny_hf_config()).model
    ids = torch.tensor([[3, 5, 7]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    cache = DeepseekV41RecomputeCache()

    class FailMaskClone(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.clone.default and args[0].data_ptr() == mask.data_ptr():
                raise torch.OutOfMemoryError
            return func(*args, **(kwargs or {}))

    with FailMaskClone(), pytest.raises(torch.OutOfMemoryError):
        model(ids, attention_mask=mask, past_key_values=cache, use_cache=True)
    assert cache.get_seq_length() == 0
    retried = model(ids, past_key_values=cache, use_cache=True)
    assert retried.past_key_values.get_seq_length() == ids.shape[1]


def test_v41_floating_checkpoint_owns_one_copy_per_large_tensor():
    model = DeepseekV41ForCausalLM(_tiny_hf_config())
    source = model.state_dict()
    large = [
        name
        for name in source
        if name.endswith(("gate_up_proj", "down_proj", "engram.embed.weight"))
    ]
    shapes = {source[name].shape for name in large}
    storage = set()

    class CountDestinations(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if (
                isinstance(result, torch.Tensor)
                and not result.is_meta
                and result.dtype == torch.bfloat16
                and result.shape in shapes
            ):
                storage.add(result.untyped_storage())
            return result

    with CountDestinations():
        restored = DeepseekV41ForCausalLM.from_checkpoint(
            model.config, source, dtype=torch.bfloat16
        )
    assert len(storage) == len(large)
    for name in large:
        torch.testing.assert_close(restored.get_parameter(name), source[name].bfloat16())
