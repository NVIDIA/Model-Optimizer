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

"""Train the re-scorer head of tree decoding on recorded tree steps.

Record the steps with measure_acceptance.py (``--record_topk 64``, with trees) on prompts of the
drafter's own training corpus, at the sampling settings the head will serve, then::

    python train_tree_head.py --data <measure_acceptance output dir> [...] --output_dir <dir> \\
        [--recipe <recipe> [tree_head.<field>=...]] [--val_fraction 0.1] [--device cuda]

Steps of stock trees must first replay as they decoded: rebuilt from the recorded candidates,
their trees accept what decoding accepted. The steps split by prompt: a salted hash of each
prompt's source_id sends all its steps to training or to validation. Training keeps the epoch
whose trees accept the most validation tokens, by exact replay against the recorded streams (see
``train_tree_head``). ``<output_dir>/tree_head.pt`` holds the head for measure_acceptance.py's
``--tree_head``, which refuses it for another kind of drafter than the one that recorded the
steps (a head of DFlash steps for SoloSpec or DFlash2), though not for another checkpoint of that
kind; ``history.json`` the curve and the settings. Trees have the recorded settings unless
``--n_nodes`` or ``--stock_candidates`` says otherwise. Each other setting of the head and its
training is its flag, else the field of the ``--recipe``'s ``tree_head`` section (extra arguments
override recipe fields, as in measure_acceptance.py), else ``TreeHeadConfig``'s default, the
method's reference setting. The whole data set, its drafter hidden rows included, is held in
device memory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from modelopt.recipe import load_recipe
from modelopt.torch.speculative.config import TreeHeadConfig
from modelopt.torch.speculative.tree_decoding import stock_scores
from modelopt.torch.speculative.tree_head import (
    TreeHead,
    load_tree_steps,
    replay_acceptance,
    train_tree_head,
)


def _validation(groups, fraction: float, salt: str) -> np.ndarray:
    """Whether each step's group falls in the validation ``fraction``, by a salted hash."""
    picked = {}
    for g in np.unique(groups):
        digest = hashlib.sha256(f"{salt}:{g}".encode()).digest()
        picked[g] = int.from_bytes(digest[:8], "big") / 2**64 < fraction
    return np.array([picked[g] for g in groups])


def _check_replay(data, shards) -> tuple[dict, str]:
    """The tree settings the shards agree on, and how their steps replay.

    Replays the steps' stock trees, if stock trees decoded them; refuses data that does not replay
    as it decoded, as other settings or a corrupt record would.
    """
    settings = {
        json.dumps(
            {
                # Steps recorded before the manifest named a backend are SoloSpec's.
                "backend": m.get("backend", "solospec"),
                **{k: m[k] for k in ("tree_nodes", "tree_stock_candidates", "tree_head")},
            }
        )
        for m in (json.loads((s / "manifest.json").read_text()) for s in shards)
    }
    if len(settings) != 1:
        raise ValueError(f"The shards were recorded with different tree settings: {settings}.")
    recorded = json.loads(settings.pop())
    if recorded["tree_head"]:
        return recorded, "steps of a head's trees: not replayed"
    complete = np.flatnonzero(data["n_known"] == data["window"].shape[1])
    accepted = replay_acceptance(
        stock_scores(torch.as_tensor(data["lp"][complete]), recorded["tree_stock_candidates"]),
        torch.as_tensor(data["ids"][complete]),
        torch.as_tensor(data["root"][complete]),
        torch.as_tensor(data["window"][complete]),
        torch.as_tensor(data["n_known"][complete]),
        recorded["tree_nodes"],
    ).numpy()
    match = float((accepted == data["accepted"][complete]).mean())
    # Float ties between candidates may flip a rare tree.
    if match < 0.999:
        raise ValueError(f"Only {match:.2%} of the recorded steps replay as they decoded.")
    return recorded, f"{match:.4%} of {len(complete)} complete steps replay as they decoded"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", nargs="+", required=True, help="measure_acceptance output dirs.")
    parser.add_argument("--output_dir", required=True, help="Where the head and its curve go.")
    parser.add_argument("--recipe", help="Recipe whose tree_head gives the head's defaults.")
    parser.add_argument("--val_fraction", type=float, default=0.1, help="Prompts to validate on.")
    parser.add_argument("--split_salt", default="solospec-tree-head", help="Salt of the split.")
    parser.add_argument("--n_nodes", type=int, help="Tree size, root included; default recorded.")
    parser.add_argument("--candidates", type=int, help="Candidates per row.")
    parser.add_argument("--stock_candidates", type=int, help="Of stock trees; default recorded.")
    parser.add_argument("--rank", type=int, help="Parent-candidate bilinear rank.")
    parser.add_argument("--mlp_dim", type=int, help="Width of the MLP.")
    parser.add_argument("--mlp_layers", type=int, help="Hidden layers of the MLP.")
    parser.add_argument("--hidden_features", type=int, help="Hidden-state features.")
    parser.add_argument("--candidate_dropout", type=float, help="On embeddings.")
    parser.add_argument("--hidden_dropout", type=float, help="On hidden features.")
    parser.add_argument("--epochs", type=int, help="Most epochs.")
    parser.add_argument("--patience", type=int, help="Epochs without a new best.")
    parser.add_argument("--batch_size", type=int, help="Steps per update.")
    parser.add_argument("--lr", type=float, help="Peak learning rate.")
    parser.add_argument("--lr_wide", type=float, help="Of the wide projections.")
    parser.add_argument("--weight_decay", type=float, help="AdamW weight decay.")
    parser.add_argument("--warmup", type=int, help="Linear warmup updates.")
    parser.add_argument("--seed", type=int, default=0, help="Initialization and batch order.")
    parser.add_argument("--device", default="cuda", help="Training device.")
    args, overrides = parser.parse_known_args(argv)
    if not 0 < args.val_fraction < 1:
        parser.error("--val_fraction must lie in (0, 1)")
    defaults = TreeHeadConfig()
    if args.recipe:
        recipe = load_recipe(args.recipe, overrides=overrides)
        if "tree_head" not in type(recipe).model_fields:
            parser.error(f"{args.recipe} is a {type(recipe).__name__}, which has no tree_head")
        if recipe.tree_head is not None:
            defaults = recipe.tree_head
    elif overrides:
        parser.error(f"unrecognized arguments: {' '.join(overrides)}")
    # The trees keep the recorded n_nodes and stock_candidates (below): the steps replay under them.
    for name in TreeHeadConfig.model_fields.keys() - {"n_nodes", "stock_candidates"}:
        if getattr(args, name) is None:
            setattr(args, name, getattr(defaults, name))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    shards = [
        d for root in map(Path, args.data) for d in sorted(root.glob("steps_*")) if d.is_dir()
    ]
    data = load_tree_steps(shards, args.candidates)
    recorded, replay = _check_replay(data, shards)
    print(f"{len(data['root'])} steps from {len(shards)} shards; {replay}")
    if args.n_nodes is None:
        args.n_nodes = recorded["tree_nodes"]
    if args.stock_candidates is None:
        args.stock_candidates = recorded["tree_stock_candidates"]
    val = _validation(data["group"], args.val_fraction, args.split_salt)
    embed = torch.load(Path(args.data[0]) / "input_embeddings.pt", weights_only=True)
    embed = embed.to(args.device)
    torch.manual_seed(args.seed)
    head = TreeHead(
        embed.shape[1],
        data["hidden"].shape[-1],
        data["ids"].shape[1],
        num_candidates=args.candidates,
        rank=args.rank,
        mlp_dim=args.mlp_dim,
        mlp_layers=args.mlp_layers,
        hidden_features=args.hidden_features,
        candidate_dropout=args.candidate_dropout,
        hidden_dropout=args.hidden_dropout,
        backend=recorded["backend"],
    ).to(args.device)
    history = train_tree_head(
        head,
        data,
        np.flatnonzero(~val),
        np.flatnonzero(val),
        embed,
        n_nodes=args.n_nodes,
        stock_candidates=args.stock_candidates,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_wide=args.lr_wide,
        weight_decay=args.weight_decay,
        warmup=args.warmup,
        seed=args.seed,
        log=lambda msg: print(msg, flush=True),
    )
    head.save(out / "tree_head.pt")
    with open(out / "history.json", "w") as f:
        json.dump({"args": vars(args), "shards": [str(s) for s in shards], **history}, f, indent=1)
    best = history["best"]
    print(
        f"best epoch {best['epoch']}: validation AL {best['val_al']:.4f} vs stock trees "
        f"{history['stock_al']:.4f} ({history['stop']}); saved {out / 'tree_head.pt'}"
    )


if __name__ == "__main__":
    main()
