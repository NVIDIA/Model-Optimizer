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

"""Offline acceptance length (AL) evaluation for standalone (external) draft models.

Two steps:

    trace  sample the target on a dataset with vLLM and save, for every generated token,
           its logprob under the target's processed sampling distribution
    score  teacher-force a standalone draft over the trace and compute the expected AL
           under rejection sampling at one or more draft lengths

One trace serves any number of drafts, and every draft length comes from the same draft
forward pass. Usage is in "Evaluation: offline acceptance length" in ../doc/external_draft.md.

Why the result is exact in expectation
--------------------------------------
Let p be the target's sampling distribution and q the draft's, both after temperature,
top-k and top-p, at the same prefix.

1. Rejection sampling emits tokens with exactly the target's distribution, so plain target
   samples (the trace) have the same distribution as the outputs of a speculative run.
2. At a position where the draft proposes, the emitted token x comes from an accepted
   proposal with probability min(p(x), q(x)), out of p(x) in total. Given x, the proposal
   was therefore accepted with probability a = min(1, q(x) / p(x)).
   A greedy draft (--draft_sampling greedy) proposes its argmax d instead, accepted with
   probability p(d), and a rejection never resamples d: given x, a = 1 if x = d, else 0.
3. A standalone draft conditions only on the tokens before the position, which the trace
   fixes. Its proposal there is a fresh draw that does not depend on where the round
   started or on what happened at other positions. So, given the trace, the accept events
   are independent with the probabilities a_i, wherever the round boundaries fall.
4. The round boundaries follow from those events: a round ends at a rejection, after
   draft_length accepts in a row (the next token is the target's bonus token, with no
   proposal), or at the last token. expected_rounds sums the probability of each position
   ending a round, which is the exact expected number of rounds for the trace.

AL is generated tokens divided by expected rounds, both summed over the traces in a
category. SpecDec Bench instead averages AL over requests, so the two are not directly
comparable. The only sources of error are sampling noise in the trace and numerical
differences between this q and p and those used in serving (bf16, kernels).

The argument needs step 3: drafts that read the target's hidden states (EAGLE, MTP) see
different inputs depending on where the round started, so it does not apply to them.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

UNBOUNDED = "inf"


def expected_rounds(accept: np.ndarray, draft_length: int | None) -> float:
    """Expected number of verification rounds for one trace.

    ``accept[i]`` is the probability that the draft's proposal at position ``i`` is accepted,
    given the trace up to and including ``i``. Position ``i`` ends a round when the proposal
    there is rejected, or when ``draft_length`` proposals were accepted in a row and ``i``
    is the target's bonus token. The last position always ends a round.
    """
    n = len(accept)
    reject = 1.0 - accept
    if draft_length is None:
        return float(reject[: n - 1].sum()) + 1.0
    # Products of accept over windows of draft_length, via log prefix sums with zeros counted.
    pos = accept > 0
    logsum = np.concatenate(
        ([0.0], np.cumsum(np.where(pos, np.log(np.where(pos, accept, 1.0)), 0.0)))
    )
    zeros = np.concatenate(([0], np.cumsum(~pos)))
    end = np.empty(n)  # end[i] = P(position i ends a round)
    for i in range(n):
        start = i - draft_length  # a forced end at i needs draft_length accepts from here
        if start >= 0 and zeros[i] == zeros[start]:
            prev = end[start - 1] if start > 0 else 1.0
            forced = prev * math.exp(logsum[i] - logsum[start])
        else:
            forced = 0.0
        end[i] = 1.0 if i == n - 1 else forced + (1.0 - forced) * reject[i]
    return float(end.sum())


def trace(args):
    if args.temperature <= 0:
        raise SystemExit("greedy decoding (temperature 0) is not supported; use temperature > 0")
    # Reuse SpecDec Bench's SPEED-Bench loader (prepare the data with its prepare_data.py).
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "specdec_bench"))
    from specdec_bench import datasets
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.target)
    requests = datasets.SPEEDBench(args.dataset_path, num_samples=args.num_requests).data
    template_args = json.loads(args.chat_template_args)
    prompts = []
    for r in requests:
        messages = [{"role": "user", "content": r.turns[0]}]  # first turn only
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_args
        )
        prompts.append({"prompt_token_ids": tok.encode(text, add_special_tokens=False)})

    # processed_logprobs: logprobs after temperature, top-k and top-p, i.e. the distribution
    # the verifier actually samples from. logprobs=0 returns only the sampled token's.
    llm = LLM(
        model=args.target,
        tensor_parallel_size=args.tp_size,
        max_model_len=args.max_model_len,
        logprobs_mode="processed_logprobs",
        seed=args.seed,
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        logprobs=0,
        seed=args.seed,
    )
    outputs = llm.generate(prompts, sampling)
    meta = {"target": args.target, "temperature": args.temperature, "top_k": args.top_k}
    meta["top_p"] = args.top_p
    with open(args.output, "w") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for r, p, o in zip(requests, prompts, outputs):
            out = o.outputs[0]
            lps = [lp[t].logprob for t, lp in zip(out.token_ids, out.logprobs)]
            rec = {"question_id": r.question_id, "category": r.category}
            rec.update(prompt_ids=p["prompt_token_ids"], output_ids=list(out.token_ids))
            f.write(json.dumps({**rec, "output_logprobs": lps}) + "\n")
    print(f"wrote {len(outputs)} traces to {args.output}")


def draft_logprobs(logits, tokens, temperature, top_k, top_p):
    """Logprob of each target token under the draft's processed sampling distribution."""
    logits = logits.float() / temperature
    if top_k > 0:
        kth = logits.topk(top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, idx = logits.sort(descending=True, dim=-1)
        probs = sorted_logits.softmax(-1)
        sorted_logits = sorted_logits.masked_fill(probs.cumsum(-1) - probs > top_p, float("-inf"))
        logits = torch.empty_like(logits).scatter_(-1, idx, sorted_logits)
    return logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def parse_draft_length(d):
    """Parse one ``--draft_lengths`` entry; a negative length would make the AL meaningless."""
    d = d.strip()
    if d == UNBOUNDED:
        return None
    if not d.isdigit():
        raise SystemExit(f"draft lengths must be integers >= 0 or {UNBOUNDED!r}, got {d!r}")
    return int(d)


@torch.no_grad()
def score(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with open(args.trace) as f:
        meta = json.loads(f.readline())["meta"]
        records = [json.loads(line) for line in f]
    # The draft's sampling settings default to the target's, as recorded in the trace.
    temperature = meta["temperature"] if args.temperature is None else args.temperature
    top_k = meta["top_k"] if args.top_k is None else args.top_k
    top_p = meta["top_p"] if args.top_p is None else args.top_p
    if meta["temperature"] <= 0:
        raise SystemExit("the trace's target temperature must be > 0; retrace with temperature > 0")
    if args.draft_sampling == "greedy":
        temperature = top_k = top_p = None  # unused: the draft proposes its argmax
    elif temperature <= 0:
        raise SystemExit("probabilistic drafting needs --temperature > 0; or use greedy")
    if AutoTokenizer.from_pretrained(args.draft).get_vocab() != (
        AutoTokenizer.from_pretrained(meta["target"]).get_vocab()
    ):
        raise SystemExit("draft and target vocabularies differ; swap the draft's vocabulary first")
    model = AutoModelForCausalLM.from_pretrained(args.draft, dtype=torch.bfloat16)
    model = model.to(args.device).eval()

    # Deduplicated: a repeated length would add its rounds twice and halve its AL.
    lengths = list(dict.fromkeys(parse_draft_length(d) for d in args.draft_lengths.split(",")))
    tokens, rounds = {}, {}
    for i, rec in enumerate(records):
        prompt, out = rec["prompt_ids"], rec["output_ids"]
        if not out:
            continue
        ids = torch.tensor([prompt + out], device=args.device)
        # Logits at positions len(prompt)-1 .. end-1 predict the generated tokens.
        logits = model(ids, logits_to_keep=len(out) + 1).logits[0, :-1]
        target = torch.tensor(out, device=args.device)
        if args.draft_sampling == "greedy":
            # The draft proposes its argmax and the verifier treats q as one-hot, so a
            # proposal is accepted with probability p(argmax) and a rejection never resamples
            # it: given the trace, position i was accepted exactly when x_i is the argmax.
            accept = (logits.argmax(-1) == target).cpu().double().numpy()
        else:
            chunks = range(0, len(out), args.chunk)
            q = torch.cat(
                [
                    draft_logprobs(
                        logits[s : s + args.chunk],
                        target[s : s + args.chunk],
                        temperature,
                        top_k,
                        top_p,
                    )
                    for s in chunks
                ]
            )
            p = np.asarray(rec["output_logprobs"], dtype=np.float64)
            # min(1, q(x)/p(x)) at the target's token x
            accept = np.exp(np.minimum(0.0, q.cpu().double().numpy() - p))
        cat = rec.get("category") or "all"
        tokens[cat] = tokens.get(cat, 0) + len(out)
        for d in lengths:
            rounds[cat, d] = rounds.get((cat, d), 0.0) + expected_rounds(accept, d)
        if (i + 1) % 50 == 0:
            print(f"scored {i + 1}/{len(records)}", flush=True)

    result = {
        "draft": args.draft,
        "trace": args.trace,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "draft_sampling": args.draft_sampling,
        "per_category": {},
        "category_mean": {},
        "pooled": {},
    }
    for d in lengths:
        key = UNBOUNDED if d is None else str(d)
        per_cat = {c: tokens[c] / rounds[c, d] for c in sorted(tokens)}
        for c, al in per_cat.items():
            result["per_category"].setdefault(c, {})[key] = round(al, 4)
        result["category_mean"][key] = round(sum(per_cat.values()) / len(per_cat), 4)
        result["pooled"][key] = round(sum(tokens.values()) / sum(rounds[c, d] for c in tokens), 4)
    print(json.dumps({k: result[k] for k in ("category_mean", "pooled")}, indent=2))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("trace", help="sample the target and save the processed logprobs")
    t.add_argument("--target", required=True)
    t.add_argument(
        "--dataset_path",
        required=True,
        help="SPEED-Bench split prepared by specdec_bench/prepare_data.py",
    )
    t.add_argument("--output", required=True)
    t.add_argument("--num_requests", type=int, default=None)
    t.add_argument("--temperature", type=float, default=1.0)
    t.add_argument("--top_k", type=int, default=-1)
    t.add_argument("--top_p", type=float, default=1.0)
    t.add_argument("--max_tokens", type=int, default=8192)
    t.add_argument("--max_model_len", type=int, default=None)
    t.add_argument("--tp_size", type=int, default=1)
    t.add_argument("--chat_template_args", default="{}", help="JSON, e.g. reasoning settings")
    t.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("score", help="score a standalone draft on a trace")
    s.add_argument("--draft", required=True)
    s.add_argument("--trace", required=True)
    s.add_argument("--output", default="")
    s.add_argument(
        "--draft_lengths", default="7,11,16,inf", help="comma separated; inf = unbounded"
    )
    s.add_argument("--temperature", type=float, default=None, help="default: the trace's")
    s.add_argument("--top_k", type=int, default=None, help="draft top-k; default: the trace's")
    s.add_argument("--top_p", type=float, default=None, help="draft top-p; default: the trace's")
    s.add_argument(
        "--draft_sampling",
        choices=["probabilistic", "greedy"],
        default="probabilistic",
        help="how the draft proposes: sampled from q, or its argmax (vLLM's default)",
    )
    s.add_argument("--chunk", type=int, default=1024, help="positions per softmax chunk")
    s.add_argument("--device", default="cuda")

    args = ap.parse_args()
    trace(args) if args.cmd == "trace" else score(args)


if __name__ == "__main__":
    main()
