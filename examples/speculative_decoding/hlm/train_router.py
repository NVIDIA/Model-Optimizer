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

"""Step 3: fit the cluster router to the frozen draft LM head.

Single GPU: the router is ``num_clusters x hidden_size`` (11M parameters for
NemotronH-3.5-Lightning at 4096 clusters), and the teacher is one matmul against
the frozen head, so there is nothing to shard.
"""

import argparse
import json
import math
import random
from pathlib import Path

import torch
from common import load_tensor, shard_paths
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from modelopt.torch.speculative.hlm import HierarchicalRouter, hierarchical_distillation_loss


def batches(paths, batch_rows, device, seed):
    """Yield shuffled row batches, one shard in memory at a time.

    Rows left over at the end of a shard carry into the next, so every full
    batch of the epoch is used however small the shards are.
    """
    rng = random.Random(seed)
    paths = list(paths)
    rng.shuffle(paths)
    carry = None
    for path in paths:
        rows = load_file(path)["hidden_states"]
        order = torch.randperm(
            rows.shape[0], generator=torch.Generator().manual_seed(rng.getrandbits(63))
        )
        rows = rows[order]
        if carry is not None:
            rows = torch.cat([carry, rows])
        end = rows.shape[0] - rows.shape[0] % batch_rows
        for start in range(0, end, batch_rows):
            yield rows[start : start + batch_rows].to(device, non_blocking=True)
        carry = rows[end:]


def num_rows(path):
    """Row count from the shard header, without reading the data."""
    with safe_open(path, framework="pt") as handle:
        return handle.get_slice("hidden_states").get_shape()[0]


@torch.no_grad()
def evaluate(router, rows, lm_head, top_ks, batch_rows):
    totals: dict[str, float] = {}
    count = 0
    for start in range(0, rows.shape[0], batch_rows):
        chunk = rows[start : start + batch_rows].float()
        _, metrics = hierarchical_distillation_loss(router, chunk, lm_head, top_ks=top_ks)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * chunk.shape[0]
        count += chunk.shape[0]
    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Checkpoint holding the draft's LM head.")
    parser.add_argument("--lm-head-key", default="lm_head.weight")
    parser.add_argument("--token-ordering", required=True, help="Output of cluster_lm_head.py.")
    parser.add_argument("--num-clusters", type=int, required=True)
    parser.add_argument("--data", required=True, help="Output dir of the hidden-state dump.")
    parser.add_argument("--val-shards", type=int, default=1, help="Shards held out for evaluation.")
    parser.add_argument("--max-val-rows", type=int, default=200_000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-rows", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument(
        "--top-ks", default=None, help="Comma list; default num_clusters / 256, 128, 64."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    top_ks = (
        tuple(int(k) for k in args.top_ks.split(","))
        if args.top_ks
        else tuple(max(1, args.num_clusters // d) for d in (256, 128, 64))
    )

    lm_head = load_tensor(args.model, args.lm_head_key).to(device, torch.float32)
    router = HierarchicalRouter(
        torch.load(args.token_ordering, weights_only=True), args.num_clusters, lm_head.shape[1]
    )
    router.to(device)
    router.init_from_lm_head(lm_head)

    paths = shard_paths(args.data)
    if len(paths) <= args.val_shards:
        raise ValueError(f"need more than {args.val_shards} shards, found {len(paths)}")
    val_rows = torch.cat([load_file(p)["hidden_states"] for p in paths[: args.val_shards]])
    val_rows = val_rows[: args.max_val_rows].to(device)
    train_paths = paths[args.val_shards :]
    train_rows = sum(num_rows(p) for p in train_paths)
    total_steps = args.epochs * (train_rows // args.batch_rows)
    if total_steps == 0:
        raise ValueError(f"{train_rows} train rows fill no batch of {args.batch_rows}")
    print(f"{train_rows} train rows in {len(train_paths)} shards, {val_rows.shape[0]} val rows")
    print(f"{total_steps} steps of {args.batch_rows} rows, top-K diagnostics {top_ks}")

    optimizer = torch.optim.AdamW(router.parameters(), lr=args.learning_rate, weight_decay=0.0)

    def lr_scale(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log = [{"step": 0, **evaluate(router, val_rows, lm_head, top_ks, args.batch_rows)}]
    print(log[-1])

    step = 0
    for epoch in range(args.epochs):
        for batch in batches(train_paths, args.batch_rows, device, args.seed + epoch):
            loss, _ = hierarchical_distillation_loss(
                router, batch.float(), lm_head, temperature=args.temperature
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            if step % args.eval_interval == 0 or step == total_steps:
                log.append(
                    {
                        "step": step,
                        "train_loss": float(loss),
                        **evaluate(router, val_rows, lm_head, top_ks, args.batch_rows),
                    }
                )
                print(log[-1])

    state = {key: value.detach().cpu().contiguous() for key, value in router.state_dict().items()}
    save_file(state, output_dir / "router.safetensors")
    (output_dir / "router.json").write_text(
        json.dumps(
            {
                "num_clusters": args.num_clusters,
                "hidden_size": lm_head.shape[1],
                "args": vars(args),
                "log": log,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {output_dir / 'router.safetensors'}")


if __name__ == "__main__":
    main()
