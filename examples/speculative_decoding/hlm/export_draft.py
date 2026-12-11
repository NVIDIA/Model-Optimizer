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

"""Step 4: write a draft checkpoint vLLM serves with the trained router.

Serve the output as the ``model`` of an ``mtp`` speculative config; vLLM takes
the dense head from the target.
"""

import argparse
import json
from pathlib import Path

from safetensors.torch import load_file

from modelopt.torch.speculative.hlm import HierarchicalRouter, export_hlm_draft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router", required=True, help="Output dir of train_router.py.")
    parser.add_argument("--source", required=True, help="Checkpoint holding the draft weights.")
    parser.add_argument(
        "--weight-prefix",
        action="append",
        default=None,
        help="Copy only tensors with this prefix; repeatable. Use 'mtp.' for an MTP head "
        "inside the target checkpoint. Default: copy all tensors.",
    )
    parser.add_argument("--top-k", type=int, required=True, help="Clusters kept per draft step.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    meta = json.loads((Path(args.router) / "router.json").read_text())
    state = load_file(Path(args.router) / "router.safetensors")
    router = HierarchicalRouter(state["token_ordering"], meta["num_clusters"], meta["hidden_size"])
    router.load_state_dict(state)
    out = export_hlm_draft(
        router, args.source, args.output_dir, top_k=args.top_k, weight_prefixes=args.weight_prefix
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
