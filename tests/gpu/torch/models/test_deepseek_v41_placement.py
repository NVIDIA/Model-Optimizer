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


"""Mixed-device replay, loss, and checkpoint conversion for DeepSeek V4.1."""

import pytest
import torch

pytest.importorskip("transformers", minversion="5.23")

from accelerate.hooks import AlignDevicesHook, add_hook_to_module

from modelopt.torch.models.deepseek_v41 import (
    DeepseekV41Config,
    DeepseekV41ForCausalLM,
    DeepseekV41MoE,
    DeepseekV41MoEConfig,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires CPU and CUDA devices"
)


def test_v41_split_embeddings_and_lm_head():
    config = DeepseekV41Config(
        vocab_size=31,
        hidden_size=32,
        num_hidden_layers=0,
        engram_layer_ids=[],
        engram_num_embeddings=[],
    )
    model = DeepseekV41ForCausalLM(config).eval()
    ids = torch.tensor([[1, 5, 7, 3]])
    batch_count = torch.tensor([3])
    with torch.no_grad():
        prompt = model.get_input_embeddings()(ids[:, :2])
        expected = model(ids, labels=ids, num_items_in_batch=batch_count)
        for module in (model.get_input_embeddings(), model.get_output_embeddings()):
            add_hook_to_module(module, AlignDevicesHook(execution_device=torch.device("cuda")))
        prefill = model(inputs_embeds=prompt, use_cache=True)
        continuation = model(ids[:, 2:], past_key_values=prefill.past_key_values, use_cache=True)
        torch.testing.assert_close(continuation.logits.cpu(), expected.logits[:, 2:])
        output = model(
            inputs_embeds=torch.cat((prompt, model.get_input_embeddings()(ids[:, 2:]).cpu()), 1),
            labels=ids,
            num_items_in_batch=batch_count,
            logits_to_keep=1,
        )
        torch.testing.assert_close(output.loss.cpu(), expected.loss)
        torch.testing.assert_close(output.logits.cpu(), expected.logits[:, -1:])


def test_v41_decodes_mixed_device_expert_weights_to_cpu():
    config = DeepseekV41MoEConfig(
        hidden_size=32, moe_intermediate_size=32, n_routed_experts=2, num_experts_per_tok=1
    )
    source = DeepseekV41MoE(config).state_dict()
    source["experts.0.w1.weight"] = torch.ones(32, 32, device="cuda").to(torch.float8_e4m3fn)
    source["experts.0.w1.scale"] = torch.full((1, 1), 2.0)
    source["experts.0.w3.weight"] = torch.full((32, 16), 0x22, device="cuda", dtype=torch.int8)
    source["experts.0.w3.scale"] = torch.full((32, 1), 3.0)
    restored = DeepseekV41MoE.from_checkpoint(config, source, device="cpu", dtype=torch.float32)
    torch.testing.assert_close(restored.experts[0].w1.weight, torch.full((32, 32), 2.0))
    torch.testing.assert_close(restored.experts[0].w3.weight, torch.full((32, 32), 3.0))


def test_v41_cuda_generation_keeps_exact_grouped_mm_experts():
    torch.manual_seed(7)
    config = DeepseekV41Config(
        vocab_size=31,
        hidden_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=32,
        qk_rope_head_dim=8,
        q_lora_rank=16,
        o_lora_rank=16,
        o_groups=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        compress_ratios=[2, 2],
        kv_source_layer_ids=[0],
        index_source_layer_ids=[0],
        index_n_heads=2,
        index_head_dim=32,
        index_topk=2,
        candidate_source_layer_id=0,
        candidate_topk_blocks=1,
        candidate_block_size=2,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        sliding_window=3,
        engram_layer_ids=[],
        engram_num_embeddings=[],
        num_nextn_predict_layers=0,
        dspark_block_size=0,
        experts_implementation="grouped_mm",
    )
    model = DeepseekV41ForCausalLM(config).cuda().eval()
    ids = torch.tensor([[3, 7, 11, 5], [5, 3, 8, 4]], device="cuda")
    with torch.no_grad():
        # HF 5.23 would otherwise request generic batched_mm for CUDA decoding.
        generated = model.generate(
            ids, max_new_tokens=3, do_sample=False, use_cache=True, eos_token_id=None
        )
        assert model.get_experts_implementation() == {"": "grouped_mm"}
        greedy = ids
        for _ in range(3):
            greedy = torch.cat((greedy, model(greedy).logits[:, -1].argmax(-1, keepdim=True)), -1)
        torch.testing.assert_close(generated, greedy)
        grouped = model(generated).logits
        model.set_experts_implementation("eager")
        torch.testing.assert_close(grouped, model(generated).logits, rtol=1e-5, atol=1e-5)
