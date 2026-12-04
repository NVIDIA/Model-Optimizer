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

"""Tree decoding of a block drafter: a best-first tree of its candidates, verified by sample-and-match.

A block drafter's one draft pass gives a marginal distribution for each depth d = 1..D after the
pending token, the tree's root. A node at depth j offers as children the top-K candidates of row
j + 1, scored by a table ``S[j, s, c]``: the log-score of candidate c of row j + 1 when the parent
sits in slot s, the parent's rank in row j, or slot K for the root. The builder pops the best path
score (the sum of the scores along the path) until the tree has ``n_nodes`` nodes, root included.
Stock scores are the drafter's log-probs renormalized over each row's top ``stock_candidates``, the
same for every parent; a trained re-scorer head conditions them on the parent.

Verification is sample-and-match (S&M): at every position the verifier commits its own sample, the
argmax of its processed logits plus Gumbel noise keyed by (seed, position, token), and a drafted
node is accepted iff it equals that sample. The committed stream so does not depend on the tree:
decoding is lossless, and any tree replays exactly against a logged stream (on GPU, up to the
numerics of the verify batches, which near-tie samples can feel).

:func:`tree_generate` runs the method; a :class:`TreeBackend` holds the drafter and the verifier.
"""

import json
import os
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "TreeBackend",
    "TreeGeneration",
    "TreeStepRecorder",
    "accepted_depth",
    "build_trees",
    "gumbel_noise",
    "node_tokens",
    "processed_logprobs",
    "sample_and_match",
    "stock_scores",
    "tree_generate",
    "truncate_probs",
]

_M32 = 0xFFFFFFFF


def _mul32(a: torch.Tensor, c: int) -> torch.Tensor:
    """``a * c mod 2**32`` for ``a``, ``c`` below 2**32, in int64 without overflow."""
    return ((a & 0xFFFF) * c + ((((a >> 16) * c) & 0xFFFF) << 16)) & _M32


def _rotl32(x: torch.Tensor, s: int) -> torch.Tensor:
    return ((x << s) | (x >> (32 - s))) & _M32


def _mix32(h: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    k = _mul32(_rotl32(_mul32(k, 0xCC9E2D51), 15), 0x1B873593)
    return (_mul32(_rotl32(h ^ k, 13), 5) + 0xE6546B64) & _M32


def _fmix32(h: torch.Tensor) -> torch.Tensor:
    h = _mul32(h ^ (h >> 16), 0x85EBCA6B)
    h = _mul32(h ^ (h >> 13), 0xC2B2AE35)
    return h ^ (h >> 16)


def _uniform(seed: int, keys: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Uniforms (0, 1) [*keys.shape, vocab_size], float32, from a murmur3 hash of (seed, key, token)."""
    if seed < 0:
        raise ValueError(f"The noise seed must be non-negative, not {seed}.")
    keys = keys.long()[..., None]
    tokens = torch.arange(vocab_size, device=keys.device)
    h = torch.zeros_like(tokens)
    for word in (seed & _M32, (seed >> 32) & _M32):
        h = _mix32(h, torch.full_like(tokens, word))
    h = _fmix32(_mix32(_mix32(h, keys & _M32), tokens) ^ 16)
    return (h >> 16).float() * 2.0**-16 + ((h & 0xFFFF).float() + 0.5) * 2.0**-32


def gumbel_noise(seed: int, keys: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Gumbel noise ``G(seed, key, token)`` [*keys.shape, vocab_size], float32, on ``keys``' device.

    A draw reads the verifier row whose input sits at position ``key``, as in vLLM's sampler, so the
    token at position p is drawn with key p - 1. As in the serving stack of the method's reference,
    the uniform u of a murmur3 hash of (seed, key, token), exact, gives G = -log(-log(1 - u)),
    rounded once from float64.
    """
    u = _uniform(seed, keys, vocab_size).double()
    # log(1 - u): exact for small u; 1 - u is floored where u rounds to 1.
    x = torch.where(
        u < 0.25, torch.log1p(-u), torch.log((1 - u.float()).clamp(min=2.0**-24).double())
    )
    return (-torch.log(-x)).float()


def truncate_probs(probs: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """``probs`` [..., vocab] cut to their top ``top_k`` (ties kept) and nucleus ``top_p``, renormalized.

    The nucleus keeps the most probable tokens up to the first one that takes the kept probability
    to ``top_p``. It measures the probabilities left by top-k without renormalizing them, as the
    method's reference evaluator does, where vLLM renormalizes first: the two agree at ``top_k`` 0.
    ``top_k`` 0 and ``top_p`` 1 cut nothing.
    """
    kept = probs
    if 0 < top_k < probs.shape[-1]:
        kept = kept.masked_fill(kept < kept.topk(top_k, dim=-1).values[..., -1:], 0)
    if top_p < 1:
        ranked, order = kept.sort(dim=-1, descending=True)
        before = F.pad(ranked.cumsum(-1)[..., :-1], (1, 0))
        kept = kept.scatter(-1, order, ranked.masked_fill(before >= top_p, 0))
    return kept / kept.sum(-1, keepdim=True)


def processed_logprobs(
    logits: torch.Tensor, temperature: float, top_k: int = 0, top_p: float = 1.0
) -> torch.Tensor:
    """Log-probs [..., vocab] of the distribution the verifier samples.

    That is ``logits`` at ``temperature``, cut to ``top_k`` and ``top_p`` and renormalized (-inf
    outside); at temperature 0, all on the argmax.
    """
    if temperature == 0:
        top = logits.argmax(-1, keepdim=True)
        return torch.full_like(logits, -float("inf")).scatter(-1, top, 0.0)
    return truncate_probs(F.softmax(logits / temperature, -1), top_k, top_p).log()


def sample_and_match(
    logits: torch.Tensor,
    keys: torch.Tensor,
    seed: int,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """The verifier's samples [...] from ``logits`` [..., vocab].

    The argmax of the processed distribution (see :func:`processed_logprobs`) after Gumbel noise
    keyed by ``keys`` [...] (see :func:`gumbel_noise`); greedy at temperature 0.
    """
    if temperature == 0:
        return logits.argmax(-1)
    kept = processed_logprobs(logits, temperature, top_k, top_p) > -float("inf")
    noisy = logits / temperature + gumbel_noise(seed, keys, logits.shape[-1])
    return noisy.masked_fill(~kept, -float("inf")).argmax(-1)


def stock_scores(lp: torch.Tensor, stock_candidates: int) -> torch.Tensor:
    """Stock scores [B, D, K + 1, K] (float64) of candidate log-probs ``lp`` [B, D, K].

    Each row's top ``stock_candidates`` renormalized among themselves, the same for every parent
    slot; the other candidates score -inf.
    """
    batch, depth, k = lp.shape
    if not 1 <= stock_candidates <= k:
        raise ValueError(f"stock_candidates must lie in [1, {k}], not {stock_candidates}.")
    kept = lp[..., :stock_candidates].double()
    scores = F.pad(
        kept - kept.logsumexp(-1, keepdim=True), (0, k - stock_candidates), value=-float("inf")
    )
    return scores[:, :, None, :].expand(batch, depth, k + 1, k)


def build_trees(
    scores: torch.Tensor, n_nodes: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Best-first trees of ``n_nodes`` nodes from candidate ``scores`` [B, D, K + 1, K].

    Returns each node's candidate rank in its row (K for the root), parent and depth [B, n_nodes],
    in pop order; a tree whose frontier holds only -inf scores stops early, its missing nodes at
    rank, parent and depth -1. A popped node at depth j < D offers the K candidates of row j + 1,
    scored ``path score + scores[j, slot, c]`` with its rank as the slot. The frontier pops its best
    score, ties to the earliest offered: the order of a heap keyed by (-score, push counter).
    """
    batch, depth, slots, k = scores.shape
    if slots != k + 1:
        raise ValueError(f"scores need K + 1 = {k + 1} slots, not {slots}.")
    device = scores.device
    rows = torch.arange(batch, device=device)
    rank = torch.full((batch, n_nodes), -1, dtype=torch.long, device=device)
    parent = torch.full_like(rank, -1)
    node_depth = torch.full_like(rank, -1)
    rank[:, 0], node_depth[:, 0] = k, 0
    # offered[b, i, c]: path score of candidate c as the child of node i; -inf once popped.
    offered = scores.new_full((batch, n_nodes, k), -float("inf"))
    offered[:, 0] = scores[:, 0, k]
    for t in range(1, n_nodes):
        flat = offered[:, :t].reshape(batch, t * k)
        best = flat.argmax(-1)
        path = flat.gather(1, best[:, None]).squeeze(1)
        live = path > -float("inf")
        i, c = best // k, best % k
        offered[rows, i, c] = -float("inf")
        parent[:, t] = torch.where(live, i, -1)
        rank[:, t] = torch.where(live, c, -1)
        d = torch.where(live, node_depth[rows, i] + 1, -1)
        node_depth[:, t] = d
        children = path[:, None] + scores[rows, d.clamp(0, depth - 1), c]
        offered[:, t] = children.masked_fill(~(live & (d < depth))[:, None], -float("inf"))
    return rank, parent, node_depth


def node_tokens(
    ids: torch.Tensor, root: torch.Tensor, rank: torch.Tensor, depth: torch.Tensor
) -> torch.Tensor:
    """Tokens [B, N] of tree nodes, -1 for missing ones.

    Node 0 holds the ``root`` [B]; a node at ``depth`` d >= 1 is candidate ``rank`` of draft row d,
    ``ids[:, d - 1]`` of the candidates ``ids`` [B, D, K].
    """
    rows = torch.arange(len(ids), device=ids.device)[:, None]
    tokens = ids[rows, (depth - 1).clamp(min=0), rank.clamp(0, ids.shape[-1] - 1)]
    tokens = tokens.masked_fill(depth < 1, -1)
    tokens[:, 0] = root
    return tokens


def accepted_depth(
    tokens: torch.Tensor, parents: torch.Tensor, window: torch.Tensor, n_known: torch.Tensor
) -> torch.Tensor:
    """Drafted tokens [B] a tree accepts against the committed stream after its root.

    ``window`` [B, D] holds the committed tokens at depths 1..D, its first ``n_known`` [B] known:
    under S&M a node is accepted iff its parent is and its token is the committed one.
    """
    batch, n = tokens.shape
    device = tokens.device
    current = torch.zeros(batch, dtype=torch.long, device=device)
    accepted = torch.zeros(batch, dtype=torch.long, device=device)
    alive = torch.ones(batch, dtype=torch.bool, device=device)
    not_root = torch.arange(n, device=device) > 0
    for d in range(window.shape[1]):
        alive &= d < n_known
        match = (parents == current[:, None]) & (tokens == window[:, d, None]) & not_root
        alive &= match.any(-1)
        current = torch.where(alive, match.long().argmax(-1), current)
        accepted += alive.long()
    return accepted


@dataclass
class TreeGeneration:
    """A tree-decoded completion, with what the re-scorer head trains on when recorded."""

    tokens: list[int]  # the completion, without its stop token
    # Per step: the root and the accepted nodes, cut at the stop token or the length limit. They
    # add up to the completion.
    block_tokens: list[int]
    # The verifier's samples after the prompt, to the first stop token: the committed stream.
    stream: list[int] = field(default_factory=list)
    # Per step, when recorded: see :class:`TreeStepRecorder` for the arrays.
    steps: list[dict[str, np.ndarray]] = field(default_factory=list)


class TreeStepRecorder:
    """Writes the steps of tree-decoded requests, the data the re-scorer head trains on.

    Per step, in ``steps_<chunk>.npz``: the ``request`` (line of ``requests.jsonl``), the root's
    ``position`` and token (``root``), each row's top drafter candidates (``draft_ids``,
    ``draft_logprobs``: sorted, the drafter's excluded tokens left out), the tree (``tree_tokens``,
    ``tree_parents``: -1 past its nodes), the verifier's processed distribution at every node
    (``node_ids``, ``node_logprobs``: its top tokens, -1 / -inf where it has fewer), the
    ``accepted`` drafted tokens, and the committed ``window`` after the root, its first ``n_known``
    known. The drafter's final hidden rows (the LM head's input) go to ``steps_<chunk>_hidden.npy``
    as BF16 bits (uint16). ``manifest.json`` holds the run's settings.
    """

    def __init__(self, out_dir, chunk_steps: int = 4096, manifest: dict | None = None):
        """Record into the new or empty directory ``out_dir``."""
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if any(self.out_dir.iterdir()):
            raise FileExistsError(f"{self.out_dir} is not empty.")
        self.chunk_steps = chunk_steps
        _write_json(self.out_dir / "manifest.json", manifest or {})
        self._requests = open(self.out_dir / "requests.jsonl", "w")
        self._num_requests = 0
        self._chunk = 0
        self._ready: list[dict] = []

    def add_request(self, prompt_len: int, generation: TreeGeneration, **info):
        """Add a request of a ``prompt_len``-token prompt, recorded by ``generation``.

        ``info`` (JSON) goes to its line of ``requests.jsonl``.
        """
        stream = generation.stream
        for step in generation.steps:
            depth = step["draft_ids"].shape[0]
            start = int(step["position"]) + 1 - prompt_len  # stream index after the root
            window = stream[start : start + depth]
            self._ready.append(
                {
                    **step,
                    "request": np.asarray(self._num_requests),
                    "window": np.asarray(window + [-1] * (depth - len(window)), np.int32),
                    "n_known": np.asarray(len(window), np.int32),
                }
            )
        line = {"prompt_len": prompt_len, "steps": len(generation.steps), "stream": stream, **info}
        self._requests.write(json.dumps(line) + "\n")
        self._requests.flush()
        self._num_requests += 1
        if len(self._ready) >= self.chunk_steps:
            self._flush()

    def close(self):
        """Write the remaining steps."""
        if self._ready:
            self._flush()
        self._requests.close()

    def _flush(self):
        steps, self._ready = self._ready, []
        stacked = {k: np.stack([s[k] for s in steps]) for k in steps[0] if k != "hidden"}
        name = self.out_dir / f"steps_{self._chunk:05d}"
        _atomic(np.savez, f"{name}.npz", **stacked)
        _atomic(np.save, f"{name}_hidden.npy", np.stack([s["hidden"] for s in steps]))
        self._chunk += 1


def _atomic(save, path, *args, **kwargs):
    with open(f"{path}.tmp", "wb") as f:
        save(f, *args, **kwargs)
    os.replace(f"{path}.tmp", path)


def _write_json(path, obj):
    with open(f"{path}.tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(f"{path}.tmp", path)


def _branches(tokens: list[int], parents: list[int]) -> list[list[int]]:
    """Root-to-leaf node paths of a tree (nodes with parents < them)."""
    n = len(tokens)
    has_child = [False] * n
    for t in range(1, n):
        has_child[parents[t]] = True
    paths = []
    for leaf in (t for t in range(n) if not has_child[t]):
        path = [leaf]
        while path[-1] > 0:
            path.append(parents[path[-1]])
        paths.append(path[::-1])
    return paths


def _bf16_bits(x: torch.Tensor) -> np.ndarray:
    return x.to(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)


class TreeBackend(ABC):
    """A drafter and the verifier it drafts for, driven one request at a time by :func:`tree_generate`.

    The context is the prompt and every committed token; the pending token, the tree's root, sits
    right after it. Draft row j proposes the token j + 1 positions after the root.
    """

    name: str  # the kind of drafter, recorded with the steps; not one checkpoint
    max_depth: int  # rows one draft pass offers
    vocab_size: int  # the verifier's; candidates are its token ids
    input_embeddings: torch.Tensor  # [V, E] the verifier's input table, indexed by candidate ids

    @abstractmethod
    def session(self, input_ids: torch.Tensor) -> AbstractContextManager[torch.Tensor]:
        """Prefill the prompt ``input_ids`` [S]; yield the verifier's FP32 logits [V] for position S.

        The request's state lives until exit. Exit leaves the model as it found it, on error too.
        """

    @abstractmethod
    def draft(self, root: int, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One draft pass after the pending ``root``, for depths 1..``rows`` (``rows <= max_depth``).

        Returns FP32 log-probs [rows, V] at temperature 1, normalized over the vocabulary with the
        tokens the drafter never proposes held out, and the drafter's final hidden rows [rows, H]
        (its LM head's input) that gave them.
        """

    @abstractmethod
    def verify(self, branches: list[list[int]]) -> torch.Tensor:
        """The verifier's FP32 logits [W, L, V] on root-to-leaf ``branches``; L >= the longest.

        Each branch starts with the root. Row r of branch w reads the context and
        ``branches[w][: r + 1]`` and holds the logits the verifier samples, its own logit
        transforms applied. Rows past a branch's end are never read. The context does not change.
        """

    @abstractmethod
    def commit(self, branch: int, committed: int) -> None:
        """Append the first ``committed`` tokens of the last verify's ``branches[branch]``.

        They are the root and the accepted nodes, all of them verifier samples.
        """


@torch.no_grad()
def tree_generate(
    backend: TreeBackend,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    seed: int,
    stop_token_ids: tuple[int, ...] = (),
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    n_nodes: int = 12,
    candidates: int = 20,
    stock_candidates: int = 6,
    head=None,
    record_topk: int = 0,
) -> TreeGeneration:
    """Complete the prompt ``input_ids`` [S] by tree decoding with ``backend``.

    Each step builds a tree of ``n_nodes`` nodes over the top ``candidates`` of the draft rows it can
    reach, D = min(``backend.max_depth``, ``n_nodes`` - 1). A re-scorer ``head`` scores them, called
    as ``head(ids [1, D, K], lp [1, D, K], root [1], backend.input_embeddings, draft hidden rows
    [1, D, H])`` for ``(scores, none)`` (see :func:`build_trees`); its ``num_candidates`` and
    ``depth`` must be ``candidates`` and D, and its ``backend`` None or ``backend.name``. Without
    one, stock scores over the top ``stock_candidates`` do. S&M with noise ``seed`` commits the
    verifier's samples at ``temperature``, cut to ``top_k`` and ``top_p`` (greedy at temperature
    0), so the completion does not depend on the tree. Stops after ``max_new_tokens`` tokens or
    before one of ``stop_token_ids``. With ``record_topk``, each step is recorded with the top
    ``record_topk`` tokens of its distributions (see :class:`TreeStepRecorder`).
    """
    if input_ids.dim() != 1 or not len(input_ids):
        raise ValueError("tree_generate takes one non-empty prompt [S].")
    if max_new_tokens < 1 or n_nodes < 2:
        raise ValueError(
            f"Needs max_new_tokens >= 1 and n_nodes >= 2, not {max_new_tokens} and {n_nodes}."
        )
    if temperature < 0 or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError(
            f"Needs temperature >= 0, top_k >= 0 and 0 < top_p <= 1, not {temperature}, {top_k} "
            f"and {top_p}."
        )
    vocab = backend.vocab_size
    if not 1 <= stock_candidates <= candidates < vocab:
        raise ValueError(
            f"Needs 1 <= stock_candidates <= candidates < {vocab}, not {stock_candidates} and "
            f"{candidates}."
        )
    rows = min(backend.max_depth, n_nodes - 1)  # no node lies deeper
    if head is not None and (head.num_candidates, head.depth) != (candidates, rows):
        raise ValueError(
            f"The head scores {head.num_candidates} candidates of {head.depth} rows, not "
            f"{candidates} of {rows}."
        )
    # Heads of two drafters can share every shape; scoring with the wrong one only lowers AL.
    if head is not None and head.backend not in (None, backend.name):
        raise ValueError(f"The head was trained for {head.backend}, not {backend.name}.")
    embed = backend.input_embeddings
    topk = min(max(candidates, record_topk), vocab - 1)
    stops = set(stop_token_ids)

    def sample(logits, key):
        keys = torch.tensor(key, device=logits.device)
        return int(sample_and_match(logits, keys, seed, temperature, top_k, top_p))

    out = TreeGeneration(tokens=[], block_tokens=[])
    with backend.session(input_ids) as first:
        position = len(input_ids)  # the root's
        pending = sample(first, position - 1)
        out.stream.append(pending)
        while pending not in stops:
            draft, hidden = backend.draft(pending, rows)
            draft_lp, draft_ids = draft.topk(topk, -1)
            root = torch.tensor([pending], device=draft_ids.device)
            ids, lp = draft_ids[None, :, :candidates], draft_lp[None, :, :candidates]
            if head is None:
                scores = stock_scores(lp, stock_candidates)
            else:
                scores = head(ids, lp, root, embed, hidden[None])[0].double()
            rank, parent, depth = build_trees(scores, n_nodes)
            built = int((depth[0] >= 0).sum())
            tree = node_tokens(ids, root, rank, depth)[0, :built].tolist()
            parents, depths = parent[0, :built].tolist(), depth[0, :built].tolist()

            # Verify every root-to-leaf branch; a node reads the verifier row of the first branch
            # through it.
            paths = _branches(tree, parents)
            branch_of: dict[int, int] = {}
            for w, path in enumerate(paths):
                for t in path:
                    branch_of.setdefault(t, w)
            logits = backend.verify([[tree[t] for t in path] for path in paths])
            node_logits = torch.stack([logits[branch_of[t], depths[t]] for t in range(built)])

            node = 0  # S&M walks down while a child holds the verifier's sample
            while True:
                bonus = sample(node_logits[node], position + depths[node])
                child = next(
                    (t for t in range(1, built) if parents[t] == node and tree[t] == bonus),
                    None,
                )
                if child is None:
                    break
                node = child
            accepted, branch = depths[node], branch_of[node]
            committed = accepted + 1
            new = [tree[t] for t in paths[branch][:committed]]
            out.stream += [*new[1:], bonus]
            if record_topk:
                pad = n_nodes - built
                target = processed_logprobs(node_logits, temperature, top_k, top_p)
                node_lp, node_ids = target.topk(topk, -1)
                node_ids = node_ids.masked_fill(node_lp == -float("inf"), -1)
                out.steps.append(
                    {
                        "position": np.asarray(position),
                        "root": np.asarray(pending),
                        "draft_ids": draft_ids.int().cpu().numpy(),
                        "draft_logprobs": draft_lp.cpu().numpy(),
                        "hidden": _bf16_bits(hidden),
                        "tree_tokens": np.asarray(tree + [-1] * pad, np.int32),
                        "tree_parents": np.asarray(parents + [-1] * pad, np.int32),
                        "node_ids": F.pad(node_ids, (0, 0, 0, pad), value=-1).int().cpu().numpy(),
                        "node_logprobs": F.pad(node_lp, (0, 0, 0, pad), value=-float("inf"))
                        .cpu()
                        .numpy(),
                        "accepted": np.asarray(accepted),
                    }
                )
            stopped = next((i for i, token in enumerate(new) if token in stops), None)
            kept = new[:stopped][: max_new_tokens - len(out.tokens)]
            out.tokens += kept
            out.block_tokens.append(len(kept))
            if stopped is not None or len(out.tokens) >= max_new_tokens:
                break
            backend.commit(branch, committed)
            position += committed
            pending = bonus
        else:  # the pending token stops: the step that would draft from it commits nothing
            out.block_tokens.append(0)
    first_stop = next((i for i, token in enumerate(out.stream) if token in stops), None)
    if first_stop is not None:
        del out.stream[first_stop + 1 :]
    return out
