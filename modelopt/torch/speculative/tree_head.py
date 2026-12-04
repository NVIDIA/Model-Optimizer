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

"""The re-scorer head of tree decoding, its training data, loss and training loop.

A parallel block drafter emits one marginal distribution per row, so stock tree scores give every
parent the same children. The head re-scores the drafter's own top-K candidates of each row,
conditioned on the parent: ``S[j, s, c] = log P(the child of the parent in slot s is candidate c
of row j + 1)``, a log-softmax over the K candidates and "none of them". Every term it adds to the
drafter's log-prob starts at zero, so at initialization S is the drafter's log-prob.

It trains on steps recorded by :class:`~.tree_decoding.TreeStepRecorder`. Every node of a
recorded tree is a target: the verifier's distribution there over the node's K candidate
children, plus "other", weighted by the probability that S&M reaches the node (the product of the
verifier's probabilities along its path). The loss is the weighted cross-entropy of the head's
distribution at the node's (row, slot) to that target, and training keeps the weights whose trees
accept the most on held-out steps, by exact replay against their committed streams.
"""

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tree_decoding import accepted_depth, build_trees, node_tokens, stock_scores

__all__ = [
    "TreeHead",
    "load_tree_steps",
    "node_loss",
    "node_targets",
    "replay_acceptance",
    "train_tree_head",
]

NONE_FLOOR = 1e-6  # floor of the drafter's probability outside its top K


def _rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _rank_one_hot(tokens: torch.Tensor, row: torch.Tensor, k: int) -> torch.Tensor:
    """One-hot [B, D, M, K + 1] of the rank of ``tokens`` [B, D, M] in ``row`` [B, D, K]; K: absent."""
    eq = tokens[..., :, None] == row[..., None, :]
    has = eq.any(-1)
    rank = torch.where(has, eq.float().argmax(-1), torch.full_like(has, k, dtype=torch.long))
    return F.one_hot(rank, k + 1).float()


class TreeHead(nn.Module):
    """Re-scores each row's top-K drafter candidates, conditioned on the parent node.

    For row j, parent slot s and candidate c, with e = RMSNorm(verifier input embedding) and
    h = the drafter's final hidden state of the row:

    * ``z[j,s,c] = exp(lp_log_scale[j] + t) * lp[j,c] + mlp bias + slot_table[j,s,c]
      + token_prior(e_c) + neighbor_rank(ranks of c in rows j - 1, j + 1)
      + repeat_bias[j] * [parent == c] + <Q[j,s], cand_proj(e_c)> / sqrt(r)``,
      with ``Q = U * parent_gain + U * parent_hidden_mix(hp) + hidden_gain * hp``,
      ``U = LN(parent_proj(e_parent))`` and ``hp = LN(hidden_proj(RMSNorm(h)))``;
    * ``z_none = log(1 - sum_c exp lp[j,c]) + none_bias[j] + mlp bias``;
    * an MLP of the row's log-probs, the row above's, the none mass, the depth, the slot, the
      parent's log-prob, the parent's rank in the row and ``hidden_proj``'s features gives the
      biases and t.

    Every term but the drafter's log-prob starts at zero. The four projections from embeddings and
    hidden states (the "wide" parameters) run in BF16 on CUDA. The parameters are created in the
    order of the method's reference implementation, so a seed initializes them alike. ``backend``
    names the kind of drafter (``TreeBackend.name``) whose steps the head trained on, and decoding
    with another kind refuses the head; that it is the drafter which recorded them is not checked.
    """

    WIDE = ("token_prior", "cand_proj", "parent_proj", "hidden_proj")

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        depth: int,
        num_candidates: int = 20,
        rank: int = 512,
        mlp_dim: int = 512,
        mlp_layers: int = 1,
        hidden_features: int = 32,
        candidate_dropout: float = 0.5,
        hidden_dropout: float = 0.1,
        backend: str | None = None,
    ):
        """A head for ``depth`` draft rows of ``num_candidates`` candidates each."""
        super().__init__()
        if depth < 1 or num_candidates < 2 or min(rank, mlp_dim, mlp_layers) < 1:
            raise ValueError("Needs depth >= 1, num_candidates >= 2 and positive sizes.")
        self.config = {
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "depth": depth,
            "num_candidates": num_candidates,
            "rank": rank,
            "mlp_dim": mlp_dim,
            "mlp_layers": mlp_layers,
            "hidden_features": hidden_features,
            "candidate_dropout": candidate_dropout,
            "hidden_dropout": hidden_dropout,
            "backend": backend,
        }
        self.backend = backend
        k, slots = num_candidates, num_candidates + 1
        self.depth, self.num_candidates, self.rank = depth, k, rank
        self.candidate_dropout, self.hidden_dropout = candidate_dropout, hidden_dropout
        self.lp_log_scale = nn.Parameter(torch.zeros(depth))
        self.none_bias = nn.Parameter(torch.zeros(depth))
        self.slot_table = nn.Parameter(torch.zeros(depth, slots, k))
        self.token_prior = nn.Linear(embed_dim, 1, bias=False)
        nn.init.zeros_(self.token_prior.weight)
        self.neighbor_rank = nn.Linear(2 * (k + 1), 1, bias=False)
        nn.init.zeros_(self.neighbor_rank.weight)
        n_in = 2 * k + 1 + depth + slots + 1 + (k + 1) + hidden_features
        layers: list[nn.Module] = [nn.Linear(n_in, mlp_dim), nn.SiLU()]
        for _ in range(mlp_layers - 1):
            layers += [nn.Linear(mlp_dim, mlp_dim), nn.SiLU()]
        layers.append(nn.Linear(mlp_dim, k + 2))
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
        self.mlp = nn.Sequential(*layers)
        self.cand_proj = nn.Linear(embed_dim, rank, bias=False)
        nn.init.zeros_(self.cand_proj.weight)
        self.parent_proj = nn.Linear(embed_dim, rank, bias=False)
        self.parent_gain = nn.Parameter(torch.ones(depth, rank))
        self.repeat_bias = nn.Parameter(torch.zeros(depth))
        self.hidden_proj = nn.Linear(hidden_dim, rank, bias=False)
        self.hidden_gain = nn.Parameter(torch.ones(depth, rank))
        self.hidden_mlp_proj = nn.Linear(rank, hidden_features, bias=False)
        self.parent_hidden_mix = nn.Linear(rank, rank, bias=False)
        nn.init.zeros_(self.parent_hidden_mix.weight)

    def save(self, path):
        """Save the head's configuration and weights to ``path``."""
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device=None) -> "TreeHead":
        """The head saved at ``path``, on ``device``, for scoring."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        head = cls(**saved["config"])
        head.load_state_dict(saved["state_dict"])
        return head.to(device).eval()

    def param_groups(self) -> tuple[list, list, list]:
        """(wide, other weight matrices, the rest): the learning-rate and weight-decay groups."""
        wide, decay, rest = [], [], []
        for name, p in self.named_parameters():
            top = name.split(".")[0]
            if top in self.WIDE:
                wide.append(p)
            elif p.dim() >= 2 and top != "slot_table":
                decay.append(p)
            else:
                rest.append(p)
        return wide, decay, rest

    def _wide(self, linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return linear(x).float()
        return linear(x.float())

    @staticmethod
    def _ln(x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],))

    def forward(self, ids, lp, root, embed, hidden):
        """Scores of the candidates ``ids`` [B, D, K] (log-probs ``lp``) under the ``root`` [B].

        ``embed`` [V, E] is the verifier's input embedding table, ``hidden`` [B, D, H] the
        drafter's final hidden rows. Returns ``(scores [B, D, K + 1, K], none [B, D, K + 1])``:
        log-probs of each candidate and of none, per parent slot (slot K: the root).
        """
        batch, depth, k = ids.shape
        slots, root_slot = k + 1, k
        if (depth, k) != (self.depth, self.num_candidates) or hidden.shape[:2] != (batch, depth):
            raise ValueError(f"Inputs of shape {tuple(ids.shape)} do not fit this head.")
        device = lp.device
        lp = lp.float()
        ec = _rms(embed[ids])
        if self.training and self.candidate_dropout > 0:
            ec = F.dropout(ec, self.candidate_dropout)
        mass = torch.logsumexp(lp, -1)
        none0 = torch.log(torch.clamp(-torch.expm1(torch.clamp(mass, max=0.0)), min=NONE_FLOOR))
        lp_prev = torch.cat([torch.zeros_like(lp[:, :1]), lp[:, :-1]], 1)
        depth_oh = torch.eye(depth, device=device).expand(batch, depth, depth)
        ctx = torch.cat([lp, lp_prev, none0[..., None], depth_oh], -1)
        pad = torch.full_like(ids[:, :1], -1)
        nxt = torch.cat([ids[:, 1:], pad.expand(batch, 1, k)], 1)
        prv = torch.cat([pad.expand(batch, 1, k), ids[:, :-1]], 1)
        cf = torch.cat([_rank_one_hot(ids, nxt, k), _rank_one_hot(ids, prv, k)], -1)
        hp = self._ln(self._wide(self.hidden_proj, _rms(hidden)))
        if self.training and self.hidden_dropout > 0:
            hp = F.dropout(hp, self.hidden_dropout)
        hm = self.hidden_mlp_proj(hp)
        ptok = torch.full((batch, depth, slots), -1, dtype=ids.dtype, device=device)
        ptok[:, 0, :] = root[:, None]
        ptok[:, 1:, :k] = ids[:, :-1]
        ptok[:, 1:, root_slot] = root[:, None]
        slot_oh = torch.eye(slots, device=device).expand(batch, depth, slots, slots)
        plp = torch.zeros(batch, depth, slots, device=device)
        plp[:, 1:, :k] = lp[:, :-1, :]
        feats = torch.cat(
            [
                ctx[:, :, None, :].expand(batch, depth, slots, ctx.shape[-1]),
                slot_oh,
                plp[..., None],
                _rank_one_hot(ptok, ids, k),
                hm[:, :, None, :].expand(batch, depth, slots, hm.shape[-1]),
            ],
            -1,
        )
        o = self.mlp(feats)
        bias_c, bias_none, t = o[..., :k], o[..., k], o[..., k + 1]
        temp = torch.exp(self.lp_log_scale[None, :, None] + t)
        z = temp[..., None] * lp[:, :, None, :] + bias_c + self.slot_table[None]
        z = z + self._wide(self.token_prior, ec)[..., 0][:, :, None, :]
        z = z + self.neighbor_rank(cf)[..., 0][:, :, None, :]
        z = z + self.repeat_bias[None, :, None, None] * (ptok[..., None] == ids[:, :, None, :])
        v = self._wide(self.cand_proj, ec)
        uc = self._ln(self._wide(self.parent_proj, ec))
        ur = self._ln(self._wide(self.parent_proj, _rms(embed[root])))
        u = ur[:, None, None, :].expand(batch, depth, slots, ur.shape[-1]).clone()
        u[:, 1:, :k, :] = uc[:, :-1]
        q = u * self.parent_gain[None, :, None, :]
        q = q + u * self.parent_hidden_mix(hp)[:, :, None, :]
        q = q + (self.hidden_gain[None] * hp)[:, :, None, :]
        z = z + torch.einsum("bjsr,bjcr->bjsc", q, v) / math.sqrt(self.rank)
        zn = none0[:, :, None] + self.none_bias[None, :, None] + bias_none
        full = torch.log_softmax(torch.cat([z, zn[..., None]], -1), -1)
        return full[..., :k], full[..., k]


def node_targets(ids, tree_tokens, tree_parents, node_ids, node_logprobs):
    """Training targets at every node of recorded trees, over candidate lattices ``ids`` [n, D, K].

    ``tree_tokens`` / ``tree_parents`` [n, N] (-1 past a tree's nodes; parents precede children) and
    the verifier's top tokens at each node, ``node_ids`` / ``node_logprobs`` [n, N, T], are as
    recorded. A node at depth j < D whose token is a candidate of its own row (always so for the
    root) is a target of the head's (row j, slot) distribution: ``q`` [K + 1] = the verifier's
    probabilities of its K candidate children and of the rest, ``w`` = its path probability.
    Returns ``(row, slot)`` int64 [n, N] (-1: no target), ``q`` float32 [n, N, K + 1] and ``w``
    float32 [n, N].
    """
    n, depth, k = ids.shape
    width = tree_tokens.shape[1]
    steps = np.arange(n)
    logp = np.where(np.isfinite(node_logprobs), node_logprobs, -np.inf).astype(np.float64)

    def prob_of(nodes, tokens):  # [n, C] probabilities of ``tokens`` [n, C] at ``nodes`` [n]
        at, lps = node_ids[steps, nodes, None, :], logp[steps, nodes, None, :]
        hit = (tokens[:, :, None] == at) & (at >= 0)
        return (hit * np.exp(lps)).sum(-1)

    node_depth = np.full((n, width), -1)
    node_depth[:, 0] = 0
    path_prob = np.zeros((n, width))
    path_prob[:, 0] = 1.0
    row = np.full((n, width), -1, np.int64)
    slot = np.full((n, width), -1, np.int64)
    q = np.zeros((n, width, k + 1), np.float32)
    for t in range(width):
        if t:
            par = tree_parents[:, t]
            ok = par >= 0
            p = np.clip(par, 0, width - 1)
            node_depth[:, t] = np.where(ok, node_depth[steps, p] + 1, -1)
            step_p = prob_of(p, tree_tokens[:, t, None])[:, 0]
            path_prob[:, t] = np.where(ok, path_prob[steps, p] * step_p, 0.0)
            own = ids[steps, np.clip(node_depth[:, t] - 1, 0, depth - 1)] == tree_tokens[:, t, None]
            s = np.where(own.any(-1), own.argmax(-1), -1)
        else:
            s = np.full(n, k)
        d = node_depth[:, t]
        target = (d >= 0) & (d < depth) & (s >= 0)
        cand = prob_of(np.full(n, t), ids[steps, np.clip(d, 0, depth - 1)])
        q[:, t, :k] = np.where(target[:, None], cand, 0.0)
        q[:, t, k] = np.where(target, np.clip(1.0 - cand.sum(-1), 0.0, 1.0), 0.0)
        row[:, t] = np.where(target, d, -1)
        slot[:, t] = np.where(target, s, -1)
    w = np.where(row >= 0, path_prob, 0.0).astype(np.float32)
    return row, slot, q, w


def node_loss(scores, none, row, slot, q, w):
    """Weighted cross-entropy of the head's distributions to the node targets.

    The targets are :func:`node_targets`'; returns (loss, mean KL, total weight).
    """
    full = torch.cat([scores, none[..., None]], -1)
    ok = row >= 0
    b = torch.arange(len(row), device=row.device)[:, None].expand_as(row)
    pred = full[b, row.clamp(min=0), slot.clamp(min=0)]
    ce = -(q * pred).sum(-1)
    ent = torch.where(q > 0, q * torch.log(q.clamp(min=1e-30)), torch.zeros_like(q)).sum(-1)
    w = w * ok
    total = w.sum().clamp(min=1e-12)
    return (ce * w).sum() / total, ((ce + ent) * w).sum() / total, float(w.sum())


def load_tree_steps(dirs, num_candidates: int) -> dict[str, np.ndarray]:
    """The steps recorded in ``dirs``, as head inputs, targets and replay windows.

    The candidates are each row's top ``num_candidates``. ``group`` [n] is each step's request
    group (its ``group`` in ``requests.jsonl``, else its directory and line), for splits that keep
    a request together.
    """
    parts, hidden, groups = [], [], []
    for d in map(Path, dirs):
        requests = [json.loads(line) for line in open(d / "requests.jsonl")]
        names = [str(r.get("group", f"{d}:{i}")) for i, r in enumerate(requests)]
        for path in sorted(d.glob("steps_*[0-9].npz")):
            with np.load(path) as z:
                parts.append({key: z[key] for key in z.files})
            hidden.append(np.load(path.with_name(f"{path.stem}_hidden.npy"), mmap_mode="r"))
            groups.append(np.asarray(names)[parts[-1]["request"]])
    if not parts:
        raise FileNotFoundError(f"No recorded steps in {list(dirs)}.")
    steps = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    if steps["draft_ids"].shape[-1] < num_candidates:
        raise ValueError(f"The steps hold {steps['draft_ids'].shape[-1]} candidates per row.")
    ids = steps["draft_ids"][..., :num_candidates].astype(np.int64)
    row, slot, q, w = node_targets(
        ids, steps["tree_tokens"], steps["tree_parents"], steps["node_ids"], steps["node_logprobs"]
    )
    return {
        "ids": ids,
        "lp": steps["draft_logprobs"][..., :num_candidates].astype(np.float32),
        "root": steps["root"].astype(np.int64),
        "hidden": np.concatenate(hidden),
        "row": row,
        "slot": slot,
        "q": q,
        "w": w,
        "window": steps["window"].astype(np.int64),
        "n_known": steps["n_known"].astype(np.int64),
        "accepted": steps["accepted"].astype(np.int64),
        "tree_tokens": steps["tree_tokens"].astype(np.int64),
        "tree_parents": steps["tree_parents"].astype(np.int64),
        "group": np.concatenate(groups),
    }


@torch.no_grad()
def replay_acceptance(scores, ids, root, window, n_known, n_nodes: int) -> torch.Tensor:
    """Drafted tokens [B] that the trees of ``scores`` [B, D, K + 1, K] accept.

    Each tree, over the candidates ``ids`` [B, D, K] under the ``root`` [B], replays against its
    committed ``window`` [B, D], the first ``n_known`` [B] known: exact under S&M.
    """
    rank, parent, depth = build_trees(scores.double(), n_nodes)
    return accepted_depth(node_tokens(ids, root, rank, depth), parent, window, n_known)


def _to_bf16(bits: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(bits).view(np.int16)).view(torch.bfloat16)


class _Steps:
    """Steps of a split on a device, batched for the head."""

    def __init__(self, data: dict, index: np.ndarray, device):
        self.n = len(index)

        def take(key):
            return torch.as_tensor(data[key][index], device=device)

        self.ids, self.lp, self.root = take("ids"), take("lp"), take("root")
        self.row, self.slot, self.q, self.w = take("row"), take("slot"), take("q"), take("w")
        self.window, self.n_known = take("window"), take("n_known")
        self.hidden = _to_bf16(data["hidden"][index]).to(device)

    def scores(self, head, b, embed):
        return head(self.ids[b], self.lp[b], self.root[b], embed, self.hidden[b])


class _SWA:
    """Uniform average of the end-of-epoch weights from epoch 2 on; ``swapped`` evaluates with it."""

    def __init__(self, model):
        self.params = list(model.parameters())
        self.mean = None
        self.n = 0

    def end_epoch(self, epoch: int):
        if epoch < 2:
            return
        with torch.no_grad():
            if self.mean is None:
                self.mean = [p.detach().clone() for p in self.params]
                self.n = 1
            else:
                self.n += 1
                for m, p in zip(self.mean, self.params):
                    m.add_(p.detach() - m, alpha=1.0 / self.n)

    @contextmanager
    def swapped(self):
        if self.mean is None:
            yield
            return
        raw = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for p, m in zip(self.params, self.mean):
                p.copy_(m)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, r in zip(self.params, raw):
                    p.copy_(r)


def _lr_factor(step: int, total: int, warmup: int, floor: float = 0.05) -> float:
    """Linear warmup over ``warmup`` steps, then cosine to ``floor``."""
    if step < warmup:
        return (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))


def train_tree_head(
    head: TreeHead,
    data: dict,
    train_index: np.ndarray,
    val_index: np.ndarray,
    embed: torch.Tensor,
    *,
    n_nodes: int = 12,
    stock_candidates: int = 6,
    epochs: int = 90,
    patience: int = 30,
    batch_size: int = 256,
    eval_batch_size: int = 1024,
    lr: float = 3e-4,
    lr_wide: float = 6e-5,
    weight_decay: float = 0.03,
    warmup: int = 500,
    seed: int = 0,
    log=print,
) -> dict:
    """Train ``head`` in place and keep its weights of the epoch whose trees accept the most.

    It trains on the ``train_index`` steps of ``data`` (see :func:`load_tree_steps`) and validates on
    the ``val_index`` ones whose committed windows are complete. AdamW (betas 0.9 / 0.98; the wide
    group at ``lr_wide``; no weight decay on 1-D parameters and the slot table) with gradient
    clipping at 1, ``warmup`` steps then cosine to 5 % of the rates; from epoch 2 the epochs are
    averaged (SWA), and the average is what is evaluated and kept. Stops after ``epochs`` or
    ``patience`` epochs without a new best. ``embed`` is the verifier's input embedding table, on
    the training device. Seed the global RNG before building ``head``: dropout draws from it;
    ``seed`` orders the batches. Training matmuls run in TF32, scoring for validation in FP32.
    Returns the history.
    """
    device = embed.device
    window_known = data["n_known"][val_index] == data["window"].shape[1]
    val_index = val_index[window_known]  # replay needs every committed token of a window
    train_index = train_index[(data["row"][train_index] >= 0).any(1)]
    if not len(train_index) or not len(val_index):
        raise ValueError(f"{len(train_index)} training and {len(val_index)} validation steps.")
    train, val = _Steps(data, train_index, device), _Steps(data, val_index, device)

    @torch.no_grad()
    def evaluate(scores_of):
        accepted, loss, weight = [], 0.0, 0.0
        for s in range(0, val.n, eval_batch_size):
            b = slice(s, s + eval_batch_size)
            scores, none = scores_of(b)
            if none is not None:
                _, kl, w = node_loss(scores, none, val.row[b], val.slot[b], val.q[b], val.w[b])
                loss, weight = loss + float(kl) * w, weight + w
            accepted.append(
                replay_acceptance(
                    scores, val.ids[b], val.root[b], val.window[b], val.n_known[b], n_nodes
                )
            )
        return 1 + torch.cat(accepted).double().mean().item(), loss / max(weight, 1e-12)

    def head_scores(b):
        head.eval()
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return val.scores(head, b, embed)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
            head.train()

    stock_al, _ = evaluate(lambda b: (stock_scores(val.lp[b], stock_candidates), None))
    wide, decay, rest = head.param_groups()
    groups = [
        {"params": wide, "weight_decay": weight_decay, "base_lr": lr_wide},
        {"params": decay, "weight_decay": weight_decay, "base_lr": lr},
        {"params": rest, "weight_decay": 0.0, "base_lr": lr},
    ]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, betas=(0.9, 0.98))
    swa = _SWA(head)
    per_epoch = math.ceil(train.n / batch_size)
    total = epochs * per_epoch
    init_al, init_kl = evaluate(head_scores)
    history = {
        "train_steps": train.n,
        "val_steps": val.n,
        "stock_al": stock_al,
        "curve": [{"epoch": 0, "val_al": init_al, "val_kl": init_kl}],
    }
    best = {"epoch": 0, "val_al": init_al}
    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    log(f"stock AL {stock_al:.4f}; init AL {init_al:.4f} KL {init_kl:.4f}; {train.n} train steps")
    generator = torch.Generator().manual_seed(seed)
    step = 0
    head.train()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        for epoch in range(1, epochs + 1):
            start = time.time()
            perm = torch.randperm(train.n, generator=generator)
            train_kl = train_weight = 0.0
            skipped = 0
            for s in range(0, train.n, batch_size):
                b = perm[s : s + batch_size].to(device)
                factor = _lr_factor(step, total, warmup)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * factor
                scores, none = train.scores(head, b, embed)
                loss, kl, w = node_loss(
                    scores, none, train.row[b], train.slot[b], train.q[b], train.w[b]
                )
                opt.zero_grad(set_to_none=True)
                step += 1
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                train_kl, train_weight = train_kl + float(kl.detach()) * w, train_weight + w
            if skipped == per_epoch:
                raise RuntimeError(f"Every batch of epoch {epoch} had a non-finite loss.")
            swa.end_epoch(epoch)
            with swa.swapped():
                val_al, val_kl = evaluate(head_scores)
                if val_al > best["val_al"]:
                    best = {"epoch": epoch, "val_al": val_al}
                    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            history["curve"].append(
                {
                    "epoch": epoch,
                    "train_kl": train_kl / max(train_weight, 1e-12),
                    "val_al": val_al,
                    "val_kl": val_kl,
                    "skipped_steps": skipped,
                    "seconds": time.time() - start,
                }
            )
            log(
                f"epoch {epoch}: train KL {history['curve'][-1]['train_kl']:.4f}, val KL "
                f"{val_kl:.4f}, val AL {val_al:.4f} (best {best['val_al']:.4f} at epoch "
                f"{best['epoch']})"
                + (f"; {skipped} batches of a non-finite loss skipped" if skipped else "")
            )
            if epoch - best["epoch"] >= patience:
                history["stop"] = f"no better validation AL in {patience} epochs"
                break
        else:
            history["stop"] = f"{epochs} epochs"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    head.load_state_dict(best_state)
    history["best"] = best
    return history
