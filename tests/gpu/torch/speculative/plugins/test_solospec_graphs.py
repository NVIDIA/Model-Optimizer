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

"""GPU tests for SoloSpec's CUDA graphs of the draft and verify passes."""

import copy
import functools

import pytest
import torch
import transformers
from _test_utils.torch.speculative.solospec import SEQ_LEN, TINY_FAMILY_MODELS
from packaging.version import Version

import modelopt.torch.speculative as mtsp
from modelopt.torch.speculative.plugins import solospec_graphs
from modelopt.torch.speculative.plugins.solospec_draft import MIN_TRANSFORMERS_VERSION
from modelopt.torch.speculative.solospec.data import collate_solospec

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)


def _model(family, windows_per_seq, **options):
    # BF16 base, as in training: transformers' grouped MoE GEMM copies from the host for FP32, and
    # the packed flash attention that the graphs run takes BF16.
    model = TINY_FAMILY_MODELS[family](dtype=torch.bfloat16).cuda()
    config = {
        "solospec_lora_rank": 4,
        "solospec_lora_alpha": 8,
        "solospec_mask_token_id": 18,
        "solospec_block_len": 6,
        "solospec_windows_per_seq": windows_per_seq,
        **options,
    }
    mtsp.convert(model, [("solospec", config)])
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(std=0.1)
    return model.train()


def _batches(windows, lengths=None):
    """Micro-batches of two sequences, by default the second shorter, with these windows each."""
    torch.manual_seed(1)
    batches = []
    for per_batch, per_lengths in zip(windows, lengths or [(SEQ_LEN, SEQ_LEN - 9)] * len(windows)):
        items = [
            {"input_ids": torch.randint(19, 32, (length,)), "anchors": torch.tensor(anchors)}
            for length, anchors in zip(per_lengths, per_batch)
        ]
        batches.append({k: v.cuda() for k, v in collate_solospec(items).items()})
    return batches


def _train(model, batches, updates=2):
    """Per update: the micro-batches' backward, then an SGD step. Returns each update's metrics and
    gradients, read after the last micro-batch, when the graphs have replayed again."""
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    optimizer = torch.optim.SGD(lora, lr=0.1)
    history = []
    for _ in range(updates):
        total = 0
        for batch in batches:
            out = model(**batch)
            out.loss.backward()
            total = total + out.metrics
        history.append((total, [p.grad.float().clone() for p in lora]))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return history


def _gap(run, reference):
    """The largest relative difference of the metric sums and of the gradients over the updates."""
    gap = 0.0
    for (sums, grads), (ref_sums, ref_grads) in zip(run, reference, strict=True):
        gap = max(gap, ((sums - ref_sums).abs() / ref_sums.abs().clamp(min=1e-6)).max().item())
        for g, r in zip(grads, ref_grads, strict=True):
            gap = max(gap, ((g - r).norm() / r.norm().clamp(min=1e-12)).item())
    return gap


def _runs(family, windows_per_seq, windows, lengths=None, **options):
    """Each run's training history, eager, eager again and with graphs, and the graphs."""
    base = _model(family, windows_per_seq, **options)
    batches = _batches(windows, lengths)
    runs = {}
    for name in ("eager", "eager_again", "graphed"):
        model = copy.deepcopy(base)
        if name == "graphed":
            model.use_cuda_graphs(SEQ_LEN)
        runs[name] = _train(model, batches)
    return runs, model._solospec_graphs


@functools.cache
def _grouped_mm_captures() -> bool:
    """Whether the grouped GEMM that runs the MoE experts captures into a CUDA graph on this GPU:
    on some, such as sm_120 with torch 2.14, it copies its offsets from the host."""
    a = torch.zeros(16, 16, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros(2, 16, 16, device="cuda", dtype=torch.bfloat16)
    offs = torch.tensor([8, 16], device="cuda", dtype=torch.int32)
    torch.nn.functional.grouped_mm(a, b, offs=offs)
    try:
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            torch.nn.functional.grouped_mm(a, b, offs=offs)
    except RuntimeError:
        return False
    return True


# The capture path has no family code beyond the draft routing and weights, which the last two
# cases replay: a shared block's experts follow each replay's windows.
@pytest.mark.parametrize(
    ("family", "options"),
    [
        ("gemma4_dense", {}),
        ("nemotron_h", {}),
        ("qwen3_5", {}),
        ("qwen3_5_moe", {"solospec_draft_moe_shared_topk": 3}),
        ("gemma4", {"solospec_draft_moe_topk": 1, "solospec_draft_weight_quant": "nvfp4"}),
    ],
)
def test_graphs_pad_the_windows(family, options):
    """Fewer windows than the graphs hold, and windows that stop early: padding changes no window.

    Two micro-batches per update: the second replays the graphs before the gradients are read. The
    second update's graphs must read the updated weights.
    """
    if family in ("nemotron_h", "qwen3_5_moe", "gemma4") and not _grouped_mm_captures():
        pytest.skip("this GPU's grouped GEMM, which runs the MoE experts, cannot be captured")
    runs, graphs = _runs(family, 4, [[[8, 16, 24], [29]], [[5, 13], [7, 20, 26]]], **options)
    assert graphs.passes, "the graphs never replayed"
    noise = _gap(runs["eager_again"], runs["eager"])
    # Fixed-size attention plans and padded shapes round differently: BF16's precision.
    assert _gap(runs["graphed"], runs["eager"]) <= max(2 * noise, 2e-2)


@pytest.mark.parametrize("family", ["gemma4_dense", "qwen3_5"])
def test_graphs_switch_buckets(family, monkeypatch, capsys):
    """Micro-batches whose prefixes fall in different buckets replay those buckets' graphs, which
    share their pass's pool and static inputs. The prefix buffers hold the longest sequence, but no
    micro-batch's K/V after its step."""
    monkeypatch.setattr(solospec_graphs, "_MIN_BUCKET", 16)
    replayed, replay = set(), solospec_graphs._PassGraph.replay

    def recording(graph, num_windows):
        replayed.add(graph)
        return replay(graph, num_windows)

    monkeypatch.setattr(solospec_graphs._PassGraph, "replay", recording)
    # Prefixes of 40 and 20 rows: buckets 48 and 24. Every micro-batch fills its graphs' windows.
    lengths = [(SEQ_LEN, SEQ_LEN - 9), (20, 17)]
    runs, graphs = _runs(family, 2, [[[4, 9], [3, 8]], [[5, 12], [3, 10]]], lengths)
    assert "buckets [16, 24, 32, 48]" in capsys.readouterr().out
    # Each of the 3 draft passes and the verify, which records its mixer inputs, replays one graph
    # per bucket, captured once: none runs eagerly or captures again.
    assert len(replayed) == 4 * 2 and len({graph.max_k for graph in replayed}) == 2
    assert graphs.prefix.length == SEQ_LEN and graphs.prefix._source() is None
    noise = _gap(runs["eager_again"], runs["eager"])
    assert _gap(runs["graphed"], runs["eager"]) <= max(2 * noise, 2e-2)
