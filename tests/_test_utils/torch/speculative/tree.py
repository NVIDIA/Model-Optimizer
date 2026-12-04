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

"""A model-free tree-decoding backend whose verifier's stream is known exactly, and a random head."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from modelopt.torch.speculative.tree_decoding import (
    TreeBackend,
    TreeStepRecorder,
    sample_and_match,
    tree_generate,
)

TREE = {"n_nodes": 8, "candidates": 8, "stock_candidates": 4}


class BigramBackend(TreeBackend):
    """A verifier whose next-token logits are a fixed table of the last token, and a drafter.

    The drafter proposes the table's exact d-step marginals plus fixed noise, and its hidden rows
    project those marginals, so a head has signal to learn. Verify rows past a branch's end are NaN.
    """

    name = "bigram"

    def __init__(self, vocab_size=24, max_depth=5, embed_dim=8, hidden_dim=12, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.vocab_size, self.max_depth = vocab_size, max_depth
        self.table = 3 * torch.randn(vocab_size, vocab_size, generator=g)
        self.input_embeddings = torch.randn(vocab_size, embed_dim, generator=g)
        self._noise = torch.randn(max_depth, vocab_size, generator=g)
        self._proj = torch.randn(vocab_size, hidden_dim, generator=g)

    @contextmanager
    def session(self, input_ids):
        yield self.table[int(input_ids[-1])]

    def draft(self, root, rows):
        marginal = F.one_hot(torch.tensor(root), self.vocab_size).float()
        marginals = []
        for _ in range(rows):
            marginal = marginal @ self.table.softmax(-1)
            marginals.append(marginal)
        probs = torch.stack(marginals)
        return (probs.log() + self._noise[:rows]).log_softmax(-1), probs @ self._proj

    def verify(self, branches):
        width = max(len(branch) for branch in branches)
        logits = torch.full((len(branches), width, self.vocab_size), float("nan"))
        for w, branch in enumerate(branches):
            logits[w, : len(branch)] = self.table[branch]
        return logits

    def commit(self, branch, committed):
        pass


def bigram_stream(backend, prompt, length, seed, **sampling):
    """The verifier's own S&M samples after ``prompt``, drawn one token at a time."""
    tokens = list(prompt)
    for _ in range(length):
        key = torch.tensor(len(tokens) - 1)
        tokens.append(int(sample_and_match(backend.table[tokens[-1]], key, seed, **sampling)))
    return tokens[len(prompt) :]


class RandomHead:
    """Scores at random, keyed by the root: trees unlike the stock ones."""

    backend = None

    def __init__(self, num_candidates, depth):
        self.num_candidates, self.depth = num_candidates, depth

    def __call__(self, ids, lp, root, embed, hidden):
        g = torch.Generator().manual_seed(int(root[0]) * 7 + int(ids[0, 0, 0]))
        batch, depth, k = ids.shape
        scores = torch.randn(batch, depth, k + 1, k, generator=g).log_softmax(-1)
        return scores.to(ids.device), None


def record_bigram_steps(out_dir, requests, length, chunk_steps=4096):
    """The toy backend and its generations, recorded into ``out_dir``, of ``requests`` prompts."""
    backend, generations = BigramBackend(), []
    recorder = TreeStepRecorder(out_dir, chunk_steps, manifest={"backend": backend.name})
    g = torch.Generator().manual_seed(0)
    for seed in range(requests):
        prompt = torch.randint(backend.vocab_size, (3 + seed % 5,), generator=g)
        out = tree_generate(
            backend, prompt, length, seed=seed, temperature=1.0, top_p=0.95, record_topk=12, **TREE
        )
        recorder.add_request(len(prompt), out, group=f"p{seed}")
        generations.append(out)
    recorder.close()
    return backend, generations
