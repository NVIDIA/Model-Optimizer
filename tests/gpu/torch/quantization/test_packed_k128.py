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


"""Independent packing and indexed decode tests for GDN's E2M1/FP32 cache."""

import pytest
import torch

from modelopt.torch.kernels.quantization.linear_attention.packed_k128 import _PackedK128Cache
from modelopt.torch.kernels.quantization.linear_attention.reference_k128 import norm_k128_cache_qdq_
from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor


def test_pack_midpoints_and_zero_rows():
    # Decay one, zero key. With max 6 the block scale is exactly one.
    state = torch.zeros(1, 1, 128, 128, device="cuda")
    points = state.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6])
    state[0, 0, 0, :16] = torch.cat([points, -points])
    # Multiplication by a rounded reciprocal can change decisions at these scales.
    factors = torch.linspace(1, 1.99, 126, device=state.device)
    state[0, 0, 1:-1, :16] = factors[:, None] * state[0, 0, 0, :16]
    codes = torch.empty(2, 1, 128, 64, dtype=torch.uint8, device=state.device)
    scales = state.new_empty(2, 1, 128)
    cache = _PackedK128Cache(codes, scales, 1)
    row = torch.ones(1, dtype=torch.int32, device=state.device)
    rate = state.new_zeros(1)
    a = state.new_full((1, 1), -100, dtype=torch.bfloat16)
    token = state.new_zeros((1, 384), dtype=torch.bfloat16)
    token[0, 0] = 1
    out = state.new_empty(1, 1, 128)
    cache.step(token, a, a, rate, rate, row, out, initial=state, sources=row - 1)
    # The first output must see 0.25, although its saved code is zero.
    torch.testing.assert_close(out[0, 0, 0], rate.new_tensor(0.25 * 128**-0.5))
    assert codes[1, 0, 0, :8].tolist() == [0x20, 0x42, 0x64, 0x76, 0xA8, 0xCA, 0xEC, 0xFE]
    sigma = state[0, 0, :-1].abs().amax(-1, keepdim=True) * (1.0 / 6)
    expected = NVFP4QTensor._cast_fp4(state[0, 0, :-1] / sigma)
    assert torch.equal(codes[1, 0, :-1], expected[:, ::2] | (expected[:, 1::2] << 4))
    assert not codes[1, 0, -1].any() and not scales[1, 0, -1].any()
    expected_codes = codes[1].clone()
    levels = NVFP4QTensor.get_e2m1_values(state.device)[expected.long()].double()
    reference = state[0, 0, :-1].double().norm(dim=-1) / levels.norm(dim=-1)
    # Standalone packing and fused decode can reduce the norm in a different order.
    torch.testing.assert_close(scales[1, 0, :-1], reference.float(), atol=0, rtol=2.5e-7)
    codes[1].zero_()
    scales[1].zero_()
    cache.pack_from(row, state)
    assert torch.equal(codes[1], expected_codes) and not scales[1, 0, -1]
    torch.testing.assert_close(scales[1, 0, :-1], reference.float(), atol=0, rtol=2.5e-7)
    cache.step(token, a, a, rate, rate, row, out)
    assert not out[0, 0, 0] and not out[0, 0, -1]


def test_packed_k128_matches_simulator_storage():
    # Zero key and decay one isolate the codec from the state update. Use
    # midpoint ties, random rows and a zero row in the same cache slot.
    torch.manual_seed(61)
    initial = torch.randn(1, 1, 128, 128, device="cuda")
    ties = initial.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6])
    initial[0, 0, :2].zero_()
    initial[0, 0, 0, :16] = torch.cat([ties, -ties])
    initial[0, 0, 0, 16] = -0.125
    # Make the block scale exactly one and check both FP32 neighbors of every tie.
    below = torch.nextafter(ties[:-1], torch.zeros_like(ties[:-1]))
    above = torch.nextafter(ties[:-1], ties[-1:])
    initial[0, 0, 0, 17:45] = torch.cat([below, -below, above, -above])
    # Repeat at non-unit scales, including decayed states with subnormal scales.
    factors = initial.new_tensor([2.0**-130, 2.0**-100, 0.83, 1.00000012, 1.37, 2.0**48])
    initial[0, 0, 2:8] = factors[:, None] * initial[0, 0, 0]
    codes = initial.new_zeros((2, 1, 128, 64), dtype=torch.uint8)
    scales = initial.new_zeros(2, 1, 128)
    gains = torch.zeros_like(scales)
    cache = _PackedK128Cache(codes, scales, 1, norm_gains=gains)
    qkv = initial.new_zeros((1, 384), dtype=torch.bfloat16)
    qkv[0, 0] = 1
    slot = initial.new_ones(1, dtype=torch.int32)
    gate = qkv.new_full((1, 1), -100)
    rate = initial.new_zeros(1)
    out = initial.new_empty(1, 1, 128)
    cache.step(qkv, gate, gate, rate, rate, slot, out, initial=initial, sources=slot - 1)
    assert codes[1, 0, 0, :8].tolist() == [0x21, 0x43, 0x65, 0x77, 0xA9, 0xCB, 0xED, 0xFF]
    # A subnormal scale must preserve the ratios, including the zero elements.
    assert torch.equal(codes[1, 0, 2, :8], codes[1, 0, 0, :8])
    assert codes[1, 0, 0, 8].item() == 0
    torch.testing.assert_close(out[0, 0, 0], rate.new_tensor(0.25 * 128**-0.5))
    expected = torch.cat([torch.zeros_like(initial), initial])
    norm_k128_cache_qdq_(expected, slot)
    levels = NVFP4QTensor.get_e2m1_values(initial.device)
    index = torch.stack([codes & 15, codes >> 4], dim=-1).flatten(-2)
    decoded = levels[index.long()] * scales[..., None] * gains[..., None]
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    # Folding the gain into the scale changes some entries by one ULP.
    assert not torch.equal(levels[index.long()] * (scales * gains)[..., None], expected)
    cache.step(qkv, gate, gate, rate, rate, slot, out)
    torch.testing.assert_close(out, expected[1:, :, :, 0] * 128**-0.5, atol=1e-6, rtol=2e-6)


def test_packed_k128_rejects_invalid_norm_buffers():
    codes = torch.empty(2, 1, 128, 64, dtype=torch.uint8, device="cuda")
    scales = torch.empty(2, 1, 128, device="cuda")
    for gains in (scales, scales.half(), scales[:1], scales[:, :, :1].expand_as(scales)):
        with pytest.raises(ValueError, match="row gains"):
            _PackedK128Cache(codes, scales, 1, norm_gains=gains)
    odd = codes.new_empty(codes.numel() + 1)[1:].view_as(codes)
    with pytest.raises(ValueError, match="alignment"):
        _PackedK128Cache(odd, scales, 1, norm_gains=torch.empty_like(scales))
    # An in-place restore could overwrite another tile's unread packed bytes.
    dense = scales.new_empty(1, 1, 128, 128)
    aliased = dense.view(torch.uint8).flatten()[: codes.numel()].view_as(codes)
    with pytest.raises(ValueError, match="separate storage"):
        _PackedK128Cache(aliased, scales, 1).unpack_into(
            torch.ones(1, dtype=torch.long, device="cuda"), dense
        )
    with pytest.raises(ValueError, match="separate storage"):
        _PackedK128Cache(aliased, scales, 1).pack_from(
            torch.ones(1, dtype=torch.long, device="cuda"), dense
        )


@pytest.mark.parametrize(("simulator", "kda"), [(False, False), (True, False), (True, True)])
def test_packed_k128_mixed_handoff_graph(simulator, kda):
    torch.manual_seed(73)
    heads = 3
    key_heads = heads if kda else 1
    # Place all views in one page with guard bytes on either side of the state.
    payload = heads * (9216 if simulator else 8704)
    pages = torch.full((6, payload + 32), 255, dtype=torch.uint8, device="cuda")
    state = pages[:, 16:-16]
    codes = state[:, : heads * 8192].view(6, heads, 128, 64)
    scales = state[:, heads * 8192 : heads * 8704].view(torch.float32).view(6, heads, 128)
    gains = state[:, heads * 8704 :].view(torch.float32).view_as(scales) if simulator else None
    storage = state.view(torch.float32).view(6, heads, 128, -1)
    cache = _PackedK128Cache.from_pages(storage, key_heads, separate_norm=simulator)
    with pytest.raises(ValueError):
        _PackedK128Cache.from_pages(storage, key_heads, separate_norm=not simulator)
    for aliased in (storage[:1], storage[:, :, :1]):
        with pytest.raises(ValueError):
            _PackedK128Cache.from_pages(
                aliased.expand_as(storage), key_heads, separate_norm=simulator
            )
    initial = torch.randn(2, heads, 128, 128, device=pages.device) * 0.1
    slots = torch.zeros(5, dtype=torch.int32, device=pages.device)
    src = torch.full_like(slots, -1)
    prompts = torch.full((2,), -1, device=slots.device, dtype=torch.int64)
    token = initial.new_zeros((5, (2 * key_heads + heads) * 128), dtype=torch.bfloat16)
    a = token.new_zeros((5, heads, 128) if kda else (5, heads))
    b = token.new_zeros(5, heads)
    rate = initial.new_empty(heads).normal_()
    bias = initial.new_empty(a.shape[1:]).normal_()
    out = initial.new_empty(5, heads, 128)
    restored = initial.new_full((5, heads, 128, 128), -1)
    reads = torch.zeros_like(slots, dtype=torch.int64 if simulator else torch.int32)

    def step():
        cache.step(
            token,
            a,
            b,
            rate,
            bias,
            slots,
            out,
            initial=initial,
            sources=src,
            prompt_requests=prompts,
        )
        cache.unpack_into(reads, restored)

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    levels = NVFP4QTensor.get_e2m1_values(initial.device)
    expected = {}
    # The third request takes over row 0 after the second request reads it,
    # continues its prompt, then hands the unrounded state to decode.
    for active, sources, tail in [
        ([4, 2], [1, 0], -1),
        ([2, 3], [-1, 1], 0),
        ([4, 2], [0, -1], None),
    ]:
        before = pages.clone()
        pool = initial.clone()
        prompts.copy_(prompts.new_tensor([2 if tail is not None else -1, 2**32 + 2]))
        slots.copy_(slots.new_tensor([*active, 0, 6, 1]))
        reads.copy_(reads.new_tensor([*reversed(active), 0, 2**32 + 2 if simulator else 6, -1]))
        src.copy_(src.new_tensor([*sources, -1 if tail is None else tail, -1, 2]))
        token.normal_()
        a.normal_()
        a[0, 0] = 1000  # complete forgetting
        b.normal_()
        graph.replay()
        assert not out[2 if tail is None else 3 :].any()
        assert torch.equal(initial[1], pool[1])
        if tail is None:
            assert torch.equal(initial[0], pool[0])
        assert (restored[2:] == -1).all()
        untouched = sorted(set(range(len(pages))) - set(active))
        assert torch.equal(pages[untouched], before[untouched])
        assert torch.equal(pages[:, :16], before[:, :16])
        assert torch.equal(pages[:, -16:], before[:, -16:])
        rows = list(zip(active, sources))
        if tail is not None:
            rows.append((0, tail))
        for i, (slot, source) in enumerate(rows):
            if slot == 0 and source == -1:
                prev = torch.zeros_like(pool[0])
            else:
                prev = pool[source] if source >= 0 else expected[slot]
            q, k, values = token[i].float().view(-1, 128).split((key_heads, key_heads, heads))
            q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
            g = -rate.exp()[:, None] * torch.nn.functional.softplus(a[i].float() + bias).view(
                heads, -1
            )
            decayed = prev * g.exp()[:, None, :]
            delta = b[i].float().sigmoid()[:, None] * (
                values - (decayed @ k[..., None]).squeeze(-1)
            )
            work = decayed + delta[:, :, None] * k[:, None, :]
            expected_out = (work @ q[..., None]).squeeze(-1) * 128**-0.5
            torch.testing.assert_close(out[i], expected_out, atol=2e-6, rtol=1e-4)
            if slot == 0:
                torch.testing.assert_close(initial[0], work, atol=2e-6, rtol=1e-4)
                continue
            sigma = work.abs().amax(-1, keepdim=True) / 6
            scaled = work / sigma.clamp_min(1e-30)
            if simulator:
                bounds = NVFP4QTensor.get_e2m1_bounds(work.device)
                # A negative magnitude below the first midpoint rounds to positive zero.
                want = torch.bucketize(scaled.abs(), bounds, right=True) | (
                    (scaled <= -0.25).long() << 3
                )
            else:
                want = NVFP4QTensor._cast_fp4(scaled)
            pair = codes[slot]
            got = torch.stack([pair & 15, pair >> 4], dim=-1).flatten(-2)
            if simulator:
                assert not (got == 8).any()
            # A reduction-order difference may cross an isolated rounding boundary.
            assert (got != want).float().mean() < 1e-4
            expected[slot] = levels[got.int()] * scales[slot, :, :, None]
            if simulator:
                expected[slot] *= gains[slot, :, :, None]
            torch.testing.assert_close(restored[1 - i], expected[slot], atol=0, rtol=0)
            torch.testing.assert_close(
                expected[slot].norm(dim=-1), work.norm(dim=-1), atol=2e-6, rtol=1e-5
            )

    # A mixed batch returns FP32 states in batch order. Only decode rows
    # should go back to the cache, including after reordering under a graph.
    mixed = torch.randn_like(restored)

    def write_back():
        cache.pack_from(reads, mixed)
        cache.unpack_into(reads, restored)

    write_back()
    transfer = torch.cuda.CUDAGraph()
    with torch.cuda.graph(transfer):
        write_back()
    for active in ([5, 2], [1, 5]):
        before = pages.clone()
        mixed.normal_()
        mixed[0, 0, 0].zero_()
        mixed[0, 0, 1].zero_()
        mixed[0, 0, 1, :3] = mixed.new_tensor([0.25, -5.0, 6.0])
        reads[:2].copy_(reads.new_tensor(active))
        transfer.replay()
        untouched = sorted(set(range(len(pages))) - set(active))
        assert torch.equal(pages[untouched], before[untouched])
        assert torch.equal(pages[:, :16], before[:, :16])
        assert torch.equal(pages[:, -16:], before[:, -16:])
        assert (restored[2:] == -1).all()
        if simulator:
            full = mixed.new_zeros((6, heads, 128, 128))
            full[active] = mixed[:2]
            norm_k128_cache_qdq_(full, reads[:2])
            assert torch.equal(restored[:2], full[active])
        else:
            torch.testing.assert_close(restored[:2].norm(dim=-1), mixed[:2].norm(dim=-1))
            assert not restored[0, 0, 1, 0]


@pytest.mark.parametrize("separate_norm", [True, False])
def test_mixed_batch_reuses_retiring_prompt_row(separate_norm):
    # Slot 5 consumes prompt 0 before slot 4 reuses it. Slot 3 continues a
    # chunk, slot 1 starts packed, and slot zero must not touch the scratch.
    device = "cuda"
    words = 18 if separate_norm else 17
    slab = torch.full((6, 2 * 128 * words + 32), -1.0, device=device)
    pages = slab[:, 16:-16].view(6, 2, 128, words)
    pages.zero_()
    cache = _PackedK128Cache.from_pages(pages, 1, separate_norm=separate_norm)
    conv = torch.randn((6, 3, 640), device=device)
    prompts = torch.randn((2, 2, 128, 128), device=device)
    dense = torch.randn((6, 2, 128, 128), device=device)
    slots = torch.tensor([5, 1, 3, 4, 0], device=device, dtype=torch.int32)
    src = slots.new_tensor([0, -1, 1, -1, -1])
    dst = slots.new_tensor([-1, -1, 1, 0, -1])
    cache.pack_from(slots[1:2], dense[1:2])
    cache.unpack_into(slots[1:2], dense[1:2])
    history = torch.full_like(conv, -1.0)
    work = torch.full_like(dense, -1.0)
    before = pages.clone()
    with _PackedK128Cache.stage_mixed(
        pages, slots, conv, prompts, history, work, src, dst, separate_norm=separate_norm
    ):
        assert torch.equal(history[1:4], conv[[5, 1, 3]])
        assert torch.equal(work[[1, 3]], prompts) and torch.equal(work[2], dense[1])
        assert (history[4] == 0).all() and (work[4] == 0).all()
        assert (history[[0, 5]] == -1).all() and (work[[0, 5]] == -1).all()
        history.normal_()
        work.normal_()
    assert (slab[:, :16] == -1).all() and (slab[:, -16:] == -1).all()
    assert torch.equal(conv[[5, 1, 3, 4]], history[1:5])
    assert torch.equal(prompts, work[[4, 3]])
    assert torch.equal(before[[0, 2, 3, 4]], pages[[0, 2, 3, 4]])
    decoded = work[1:3].clone()
    cache.unpack_into(slots[:2], decoded)
    if separate_norm:
        dense[[5, 1]] = work[1:3]
        norm_k128_cache_qdq_(dense, slots[:2])
        assert torch.equal(decoded, dense[[5, 1]])
    else:
        state = work[1:3]
        sigma = state.abs().amax(-1, keepdim=True) * (1.0 / 6)
        codes = NVFP4QTensor._cast_fp4(state / sigma)
        levels = NVFP4QTensor.get_e2m1_values(state.device)[codes.long()].double()
        tau = state.double().norm(dim=-1, keepdim=True) / levels.norm(dim=-1, keepdim=True)
        torch.testing.assert_close(decoded, (tau * levels).float(), atol=0, rtol=4e-7)


@pytest.mark.parametrize("separate_norm", [True, False])
def test_paged_prompt_tail_matches_first_decode_readout(separate_norm):
    """Moving a prompt tail into its own step must preserve the pre-quantization output."""
    torch.manual_seed(912)
    pages = torch.zeros(3, 2, 128, 18 if separate_norm else 17, device="cuda")
    cache = _PackedK128Cache.from_pages(pages, 1, separate_norm=separate_norm)
    initial = pages.new_empty(2, 2, 128, 128).normal_()
    qkv = pages.new_empty(2, 512, dtype=torch.bfloat16).normal_()
    a, b = (qkv.new_empty(2, 2).normal_() for _ in range(2))
    rate, bias = (pages.new_empty(2).normal_() for _ in range(2))
    rows = torch.arange(2, dtype=torch.int32, device=pages.device)
    decoded = pages.new_empty(2, 2, 128)
    prompt = torch.empty_like(decoded)
    cache.step(qkv, a, b, rate, bias, rows + 1, decoded, initial=initial, sources=rows)
    pages.zero_()
    cache.step(
        qkv,
        a,
        b,
        rate,
        bias,
        torch.zeros_like(rows),
        prompt,
        initial=initial,
        sources=rows,
        prompt_requests=rows,
    )
    assert not pages.any()
    assert decoded.abs().max() > 0
    torch.testing.assert_close(prompt, decoded, rtol=0, atol=0)
