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

"""Step 1: cluster the draft head's LM-head rows into equal-sized groups.

Needs only the checkpoint's LM-head weight; no data.
"""

import argparse
import json
from pathlib import Path

import torch
from common import load_lm_head_weight

from modelopt.torch.speculative.hlm import balanced_spherical_kmeans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Checkpoint holding the draft's LM head.")
    parser.add_argument("--lm-head-key", default="lm_head.weight")
    parser.add_argument("--num-clusters", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--top-m", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", required=True, help="Path for token_ordering.pt.")
    args = parser.parse_args()

    weight = load_lm_head_weight(args.model, args.lm_head_key)
    print(f"LM head {tuple(weight.shape)} from {args.model}")
    token_ordering, history = balanced_spherical_kmeans(
        weight,
        args.num_clusters,
        iterations=args.iterations,
        top_m=args.top_m,
        seed=args.seed,
        device=args.device,
    )
    for record in history:
        print(record)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(token_ordering, output)
    output.with_suffix(".json").write_text(
        json.dumps({"args": vars(args), "history": history}, indent=2) + "\n"
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
