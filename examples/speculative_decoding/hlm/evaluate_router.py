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

"""Score an exported hierarchical draft's router on recorded hidden states.

Reads the router from a draft checkpoint (as vLLM would) rather than from a
training directory, so routers from any source compare on identical rows.
"""

import argparse
import json
from pathlib import Path

import torch
from common import load_tensor, shard_paths
from safetensors.torch import load_file

from modelopt.torch.speculative.hlm import (
    ROUTER_PREFIX,
    HierarchicalRouter,
    hierarchical_distillation_loss,
    validate_hlm_draft,
)


def load_router(draft_dir: Path) -> HierarchicalRouter:
    config = validate_hlm_draft(draft_dir)
    centroids = load_tensor(draft_dir, ROUTER_PREFIX + "centroids.weight")
    ordering = load_tensor(draft_dir, ROUTER_PREFIX + "token_ordering")
    router = HierarchicalRouter(ordering, config["num_centroids"], centroids.shape[1])
    router.centroids.weight.data.copy_(centroids.float())
    return router


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Checkpoint holding the draft's LM head.")
    parser.add_argument("--lm-head-key", default="lm_head.weight")
    parser.add_argument(
        "--draft", required=True, action="append", help="Exported draft; repeatable."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--shards", type=int, default=1, help="Evaluate the first N shards.")
    parser.add_argument("--max-rows", type=int, default=200_000)
    parser.add_argument(
        "--top-ks",
        default=None,
        help="Comma list; default 8,16,32,64, keeping those no larger than each router.",
    )
    parser.add_argument("--batch-rows", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default=None, help="Write results as JSON here.")
    args = parser.parse_args()

    lm_head = load_tensor(args.model, args.lm_head_key).to(args.device, torch.float32)
    paths = shard_paths(args.data)[: args.shards]
    rows = torch.cat([load_file(p)["hidden_states"] for p in paths])[: args.max_rows]

    results = {}
    for draft in args.draft:
        router = load_router(Path(draft)).to(args.device)
        num_clusters = router.num_clusters
        if args.top_ks:
            top_ks = tuple(int(k) for k in args.top_ks.split(","))
            if not all(1 <= k <= num_clusters for k in top_ks):
                raise ValueError(f"--top-ks {top_ks} outside [1, {num_clusters}] for {draft}")
        else:
            top_ks = tuple(k for k in (8, 16, 32, 64) if k <= num_clusters) or (num_clusters,)
        totals: dict[str, float] = {}
        for start in range(0, rows.shape[0], args.batch_rows):
            chunk = rows[start : start + args.batch_rows].to(args.device).float()
            _, metrics = hierarchical_distillation_loss(router, chunk, lm_head, top_ks=top_ks)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value) * chunk.shape[0]
        results[draft] = {key: value / rows.shape[0] for key, value in totals.items()}
        print(draft, json.dumps(results[draft], indent=2))

    if args.output:
        Path(args.output).write_text(
            json.dumps(
                {"rows": rows.shape[0], "shards": [str(p) for p in paths], "results": results},
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
