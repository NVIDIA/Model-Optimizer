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

"""The sparse-policy producer must write what SparsePolicyDataset reads."""

import gzip
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from modelopt.torch.speculative.external.sparse_data import SparsePolicyDataset

_PRODUCERS = (
    Path(__file__).parents[4] / "examples" / "speculative_decoding" / "collect_hidden_states"
)

VOCAB = 64
TOPK = 8


def _load_producer(name):
    """Import the example script by path; it is not an installed module."""
    sys.path.insert(0, str(_PRODUCERS))
    try:
        spec = importlib.util.spec_from_file_location(name, _PRODUCERS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        # The script does `from common import ...`, so leaving either the path entry or the
        # cached module behind would shadow the several other `common` modules in the tree
        # for every test collected after this one in the same process.
        sys.path.pop(0)
        sys.modules.pop("common", None)


pytest.importorskip("datasets")
pytest.importorskip("transformers")

# Below the guards: the plugins package registers this behind an import_plugin guard, but
# importing the submodule directly does not, so on a torch-only install this module would
# fail to collect rather than skip.
from modelopt.torch.speculative.plugins.hf_external import HFExternalDraftModel

producer = _load_producer("compute_sparse_policy_hf")
vllm_producer = _load_producer("compute_sparse_policy_vllm")


def test_record_round_trips_with_the_shift_the_loss_expects(tmp_path):
    """Position t of the stored policy must be the distribution that produced ids[t]."""
    torch.manual_seed(0)
    n_prompt, n_gen = 4, 6
    ids = torch.randint(0, VOCAB, (n_prompt + n_gen,))
    logits = torch.randn(n_prompt + n_gen, VOCAB) * 2

    record = producer.policy_record("c0", ids, n_prompt, ids.shape[0], logits, TOPK, 0.95)
    shard = tmp_path / "p.jsonl.gz"
    with gzip.open(shard, "wt") as f:
        f.write(json.dumps(record) + "\n")

    ds = SparsePolicyDataset([str(shard)], max_length=64, top_k=TOPK)
    assert len(ds) == 1
    item = ds[0]
    assert torch.equal(item["input_ids"], ids.long())
    assert item["loss_mask"][:n_prompt].sum() == 0, "context must not be scored"
    assert item["loss_mask"][n_prompt:].sum() == n_gen

    # The policy stored at sequence index t must be the one derived from logits[t - 1].
    for t in range(n_prompt, n_prompt + n_gen):
        expected = logits[t - 1].softmax(-1).topk(TOPK).indices
        assert torch.equal(item["teacher_topk_tok"][t], expected.long()), f"misaligned at {t}"

    # The probabilities have to survive the -inf -> exp -> float16 trip through the cache,
    # which is the one place the producer's encoding meets the consumer's decoding. The
    # tolerance is loose because the memmap stores float16.
    scored = item["teacher_topk_prob"][n_prompt:]
    assert torch.allclose(scored.sum(-1), torch.ones(n_gen), atol=1e-2)
    # and must be the serving filter's distribution, which pins top-p as well as top-k
    want = HFExternalDraftModel._deployment_probs(logits[n_prompt - 1 : -1], TOPK, 0.95)
    got = torch.zeros_like(want).scatter(-1, item["teacher_topk_tok"][n_prompt:], scored.float())
    assert torch.allclose(got, want, atol=1e-3)
    assert (item["teacher_topk_prob"][:n_prompt] == 0).all(), "context carries no policy"


def test_multi_turn_spans_do_not_swallow_the_user_turns():
    """Each assistant turn is its own record; the user turns between them are context."""
    # positions 3-5 and 9-11 are assistant turns; 6-8 is a user turn between them
    mask = torch.zeros(1, 13)
    mask[0, 3:6] = 1.0
    mask[0, 9:12] = 1.0
    assert producer.scored_spans(mask) == [(3, 6), (9, 12)]
    # position 0 has no context to condition on, so a mask covering it starts at 1
    assert producer.scored_spans(torch.ones(1, 13)) == [(1, 13)]

    ids = torch.randint(0, VOCAB, (13,))
    logits = torch.randn(13, VOCAB)
    first = producer.policy_record("c", ids, 3, 6, logits, TOPK, 0.95)
    second = producer.policy_record("c", ids, 9, 12, logits, TOPK, 0.95)

    # the second turn's prompt carries the intervening user turn as context, unscored
    assert len(first["gen_ids"]) == 3 and len(second["gen_ids"]) == 3
    assert len(second["prompt_ids"]) == 9


def test_vllm_record_round_trips(tmp_path):
    """The vLLM dump's records decode to the policy vLLM returned, at the right positions."""
    prompt, gen = [1, 2, 3], [7, 9]
    lp = lambda p: SimpleNamespace(logprob=math.log(p) if p else -math.inf)  # noqa: E731
    # Position 0: vLLM returns top_k entries plus the sampled token (11) outside them, and
    # the nucleus dropped one slot. Position 1: the sampled token is among the top_k.
    completion = SimpleNamespace(
        token_ids=gen,
        logprobs=[
            {5: lp(0.7), 7: lp(0.3), 8: lp(0), 11: lp(0)},
            {9: lp(0.6), 4: lp(0.4), 6: lp(0)},
        ],
    )
    record = vllm_producer.policy_record("c0", prompt, completion, top_k=3)
    shard = tmp_path / "p.jsonl.gz"
    with gzip.open(shard, "wt") as f:
        f.write(json.dumps(record) + "\n")

    item = SparsePolicyDataset([str(shard)], max_length=16, top_k=3)[0]
    assert item["input_ids"].tolist() == prompt + gen
    assert item["loss_mask"].tolist() == [0, 0, 0, 1, 1]
    # The policy for gen[i] is stored at its own sequence index, as the HF dump stores it.
    got = {
        t: {
            k: round(float(p), 2)
            for k, p in zip(item["teacher_topk_tok"][t].tolist(), item["teacher_topk_prob"][t])
            if p > 0
        }
        for t in (3, 4)
    }
    assert got == {3: {5: 0.7, 7: 0.3}, 4: {9: 0.6, 4: 0.4}}


def test_shard_writer_publishes_only_complete_shards(tmp_path):
    """Full shards are published as they fill, the last only on a clean exit."""
    writer_cls = vllm_producer.PolicyShardWriter
    with writer_cls(tmp_path, dp_rank=0, shard_size=2) as writer:
        for i in range(3):
            writer.write([{"id": str(i)}])
    assert [p.name for p in sorted(tmp_path.iterdir())] == [
        "policy-000-00000.jsonl.gz",
        "policy-000-00001.jsonl.gz",
    ]
    with pytest.raises(FileExistsError):  # a second export would mix with this one
        writer_cls(tmp_path, dp_rank=0, shard_size=2)

    # A failure discards the open shard: nothing partial is published or left behind.
    failed = tmp_path / "failed"
    with pytest.raises(RuntimeError), writer_cls(failed, dp_rank=0, shard_size=2) as writer:
        writer.write([{"id": "0"}])
        raise RuntimeError("generation failed")
    assert list(failed.iterdir()) == []

    # Cleanup never touches a file another export owns: here one
    # export blocks the rotation and another recreates the shard just published.
    other = tmp_path / "rank1"
    other.mkdir()
    blocking = other / "policy-001-00001.jsonl.gz.tmp"
    blocking.write_text("another export")
    racing = other / "policy-001-00000.jsonl.gz.tmp"

    class RacedWriter(writer_cls):
        def _open(self):
            if self.shard_idx == 1:
                racing.write_text("a third export")
            super()._open()

    with pytest.raises(FileExistsError), RacedWriter(other, dp_rank=1, shard_size=1) as writer:
        writer.write([{"id": "0"}])
    assert blocking.read_text() == "another export"
    assert racing.read_text() == "a third export"

    # A second export that passed the existence check before this shard was published
    # must fail at its own publish, not replace the shard.
    late = tmp_path / "late"
    with pytest.raises(FileExistsError), writer_cls(late, dp_rank=0, shard_size=1) as writer:
        (late / "policy-000-00000.jsonl.gz").write_text("published first")
        writer.write([{"id": "0"}])
    assert (late / "policy-000-00000.jsonl.gz").read_text() == "published first"
    assert not (late / "policy-000-00000.jsonl.gz.tmp").exists()
