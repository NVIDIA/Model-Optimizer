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

"""Check FP4 cache scheduling with live CUDA graphs and explicit slot expectations."""

from types import SimpleNamespace

import pytest
import torch

from modelopt.torch.quantization.plugins import vllm_linear_attention as adapter


@pytest.mark.parametrize("rounding", ["rne_norm", "zbsr"])
def test_fp4_state_keeps_one_token_prefills_unrounded(monkeypatch, rounding):
    # vLLM groups one-token tails with real decodes, even in mixed batches.
    native = torch.tensor([7, 2, 5, 9], dtype=torch.int32, device="cuda")

    def build(common_prefix_len, common_attn_metadata):
        return SimpleNamespace(
            num_decodes=3, non_spec_state_indices_tensor=native, spec_sequence_masks=None
        )

    builder = SimpleNamespace(build=build, non_spec_state_indices_tensor=native)
    adapter._bind_decode_slots(builder, 4)
    phase = SimpleNamespace(is_prefilling=torch.tensor([False, True, False, True]))
    first = builder.build(0, phase)
    assert first._modelopt_decode_slots.tolist() == [7, 0, 5]
    assert first.non_spec_state_indices_tensor.tolist() == [7, 2, 5, 9]

    # Observe actual cache writes, including replay without a Python forward.
    original = torch.randn(10, 1, 128, 128, device="cuda")
    cache = original.clone()
    layer = SimpleNamespace(
        linear_attention_config=SimpleNamespace(rounding=rounding),
        _linear_attn_state=SimpleNamespace(is_enabled=True, _if_quant=True),
        kv_cache=(None, cache),
    )
    monkeypatch.setattr(adapter, "_metadata", lambda: first)
    adapter._QuantVllmLinearAttention._round_after_decode(layer)
    assert (cache != original).flatten(1).any(1).nonzero().flatten().tolist() == [5, 7]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        adapter._QuantVllmLinearAttention._round_after_decode(layer)

    # A fresh single-token prompt and a one-token tail share the decode
    # graph. Only the fresh prompt may discard the recycled page contents.
    conv = torch.randn(10, 3, 32, device="cuda")
    old_conv = conv.clone()
    layer.kv_cache = (conv, cache)
    cache.copy_(original)
    adapter._bind_decode_slots(builder, 4, [layer])
    native.copy_(torch.tensor([5, 2, 7, 9], device="cuda"))
    phase.is_prefilling = torch.tensor([True, False, True, True])
    phase.seq_lens_cpu_upper_bound = torch.tensor([1, 8, 1025, 12])
    second = builder.build(common_prefix_len=0, common_attn_metadata=phase)
    assert first._modelopt_decode_slots.data_ptr() == second._modelopt_decode_slots.data_ptr()
    assert first._modelopt_decode_slots.tolist() == [0, 2, 0]
    for current, saved in ((conv, old_conv), (cache, original)):
        assert (current != saved).flatten(1).any(1).nonzero().flatten().tolist() == [5]
        assert not current[5].any()
    graph.replay()
    assert (cache != original).flatten(1).any(1).nonzero().flatten().tolist() == [2, 5]
    assert not cache[5].any()
    # Invalid indices include -1, which index_fill_ otherwise interprets as the last page.
    native[0] = -1
    native[2] = 10
    saved_conv, saved_cache = conv.clone(), cache.clone()
    builder.build(0, phase)
    assert torch.equal(conv[1:], saved_conv[1:]) and torch.equal(cache[1:], saved_cache[1:])
    native[0] = 5
    native[2] = 7
    phase.seq_lens_cpu_upper_bound = None
    with pytest.raises(ValueError, match="CPU sequence lengths"):
        builder.build(0, phase)
    phase.is_prefilling.zero_()
    assert builder.build(0, phase)._modelopt_decode_slots.tolist() == [5, 2, 7]
    phase.is_prefilling = None
    with pytest.raises(ValueError, match="per-request prefill flags"):
        builder.build(0, phase)
