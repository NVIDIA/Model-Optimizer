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

"""Confirm that vLLM serves an exported draft with its hierarchical head.

A vLLM build without the hierarchical head, or a draft whose config does not
enable it, serves the dense head without complaint, so an acceptance benchmark
would silently measure the baseline. This loads the target with the draft, as
the benchmark does, generates a few tokens and fails unless the draft's
hierarchical head was loaded with the exported settings and scored proposals.

Runs in a stock vLLM container (no ``modelopt`` import).
"""

import argparse
import json
from pathlib import Path


class HLMProbe:
    """vLLM worker extension that counts the hierarchical head's scoring calls."""

    def hlm_probe_install(self):
        runner = self.model_runner
        speculator = getattr(runner, "speculator", None) or getattr(runner, "drafter", None)
        head = getattr(getattr(speculator, "model", None), "masked_embedding", None)
        self._hlm_calls = {"forward": 0, "get_top_tokens": 0}
        if head is None:
            return None
        for name in self._hlm_calls:
            setattr(head, name, self._counted(name, getattr(head, name)))
        return {
            "num_centroids": head.num_centroids,
            "centroid_intermediate_top_k": head.centroid_intermediate_top_k,
        }

    def _counted(self, name, method):
        def wrapper(*args, **kwargs):
            self._hlm_calls[name] += 1
            return method(*args, **kwargs)

        return wrapper

    def hlm_probe_calls(self):
        return dict(self._hlm_calls)


def check(loaded: dict | None, calls: dict, draft_config: dict) -> None:
    """Raise unless the served head matches ``draft_config`` and scored at least once."""
    if loaded is None:
        raise RuntimeError(
            "the draft was served with its dense head: this vLLM lacks the hierarchical head "
            "or the draft config does not enable it"
        )
    expected = {key: draft_config.get(key) for key in loaded}
    if loaded != expected:
        raise RuntimeError(f"served router {loaded} does not match the draft config {expected}")
    if not sum(calls.values()):
        raise RuntimeError("the hierarchical head never scored a draft proposal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Target checkpoint.")
    parser.add_argument("--draft", required=True, help="Exported draft directory.")
    parser.add_argument("--num-speculative-tokens", type=int, default=7)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--engine-args",
        default=None,
        help="JSON file of extra vLLM engine arguments, flat or under an 'engine_args' key.",
    )
    args = parser.parse_args()

    engine_args = {}
    if args.engine_args:
        engine_args = json.loads(Path(args.engine_args).read_text())
        engine_args = engine_args.get("engine_args", engine_args)
    draft_config = json.loads((Path(args.draft) / "config.json").read_text())

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        # The call counters are Python wrappers, which CUDA-graph replay bypasses.
        enforce_eager=True,
        speculative_config={
            "method": "mtp",
            "model": args.draft,
            "num_speculative_tokens": args.num_speculative_tokens,
        },
        # Imported by name in the engine process; this script's directory is on sys.path.
        worker_extension_cls=f"{Path(__file__).stem}.HLMProbe",
        **engine_args,
    )
    loaded = llm.collective_rpc("hlm_probe_install")[0]
    prompts = [[{"role": "user", "content": "Count from one to twenty in words."}]] * 4
    llm.chat(prompts, SamplingParams(temperature=0, max_tokens=64), use_tqdm=False)
    calls = llm.collective_rpc("hlm_probe_calls")[0]
    print(json.dumps({"router": loaded, "calls": calls}))
    check(loaded, calls, draft_config)
    print("hierarchical head served and scoring")


if __name__ == "__main__":
    main()
