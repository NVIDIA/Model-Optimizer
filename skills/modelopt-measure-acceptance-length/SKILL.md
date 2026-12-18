---
name: modelopt-measure-acceptance-length
description: >-
  Measure a speculative-decoding drafter's acceptance length (AL) against a running
  vLLM server with AIPerf on SPEED-Bench, GSM8K or MT-Bench, and optionally publish it
  to NVIDIA's internal speculative-decoding dashboard. Use when the user wants the
  acceptance length of any drafter vLLM serves (a ModelOpt export, a published
  checkpoint, an MTP head) measured or explained. Do NOT use for training, debugging or
  validating a ModelOpt draft-training pipeline run (use modelopt-speculative-decoding),
  serving a checkpoint without measuring AL (use modelopt-deployment), or accuracy
  evaluation (use modelopt-evaluation).
license: Apache-2.0
---

# Measure Acceptance Length

[AIPerf](https://github.com/ai-dynamo/aiperf) replays a benchmark dataset against a running
vLLM server and saves vLLM's per-request speculative-decoding counters in each request
record. A conversation's AL is `1 + sum(accepted draft tokens) / sum(verification steps)`
over its turns. Report the **mean over conversations**, which the team dashboard shows as
`avg_al`, with the pooled AL over all verification steps beside it: the two can differ by
several percent in either direction.

## Prerequisites

- vLLM 0.29.0 or later (`--per-request-spec-decode-metrics`); validated on 0.33.0.
- AIPerf at commit `d1f80b6` (Python 3.11–3.13), the build validated here. It resolves
  SPEED-Bench at revision `487aa71`, whose qualitative split matches v1.0; AIPerf 0.14.0
  uses v1.1, which changed it:
  `pip install "aiperf @ git+https://github.com/ai-dynamo/aiperf@d1f80b6f04dd3b14f1c5afd955ef1ec7d26612a7"`
- SPEED-Bench only: a Hugging Face token whose account accepted the gated `cais/hle`
  terms (approved automatically).

| `--public-dataset` | `--num-conversations` | `--request-count` |
| --- | --- | --- |
| `speed_bench_qualitative` | 880 | 1138 (185 sessions are multi-turn) |
| `spec_al_gsm8k` | 1319 | 1319 |
| `spec_al_mtbench` | 80 | 160 |

For `speed_bench_throughput_32k`, count both from the resolved file (Step 1).

## Step 1 — Resolve the dataset before taking GPUs

Only SPEED-Bench needs this step. It publishes placeholders for prompts it cannot
redistribute, and AIPerf fetches them from the source datasets on first use. That takes
minutes (over an hour on a parallel filesystem), about 40 GB in `HF_HOME` and more than
8 GB of memory: on a login node that caps memory it fails with only "An error occurred
while generating the dataset" (`ArrowMemoryError` in the traceback), so use a compute node.
Set `HF_HOME` to local disk or to a cache that already holds those datasets; the Hub login
token moves with `HF_HOME`, so export `HF_TOKEN` too. AIPerf caches under
`.cache/aiperf/datasets/` **relative to the current directory**: run every `aiperf` command
from the directory used here, and keep that directory to this AIPerf build, since the cache
path names the subset but not the SPEED-Bench revision. The first command below
reuses a valid cache and resolves the dataset only when there is none. If it rejects an
existing cache for unresolved rows, it keeps the file, so delete that `.jsonl` before
retrying. The second writes `plan.json`, the turns of each conversation, for Step 4; the
dataset is ready when it prints the counts in the table above.

```bash
python -c "from aiperf.dataset.loader.speed_bench_public import SpeedBenchPublicLoader as L; L.preflight_materialize(hf_subset='qualitative')"
python -c "
import collections, json
c = collections.Counter(); plan = []
for line in open('.cache/aiperf/datasets/speed-bench/qualitative.jsonl'):
    r = json.loads(line)
    turns = [m for m in r['messages'] if str(m.get('content', '')).strip()]  # AIPerf sends every non-empty message, whatever its role
    c[r['category']] += len(turns)  # one request per turn
    if turns: plan.append(len(turns))
json.dump(sorted(plan), open('plan.json', 'w'))
print(dict(sorted(c.items())), 'requests:', sum(c.values()), 'conversations:', len(plan))"
```

For `speed_bench_throughput_32k`, put `throughput_32k` in place of `qualitative` in both
commands; its categories are the three entropy tiers.

## Step 2 — Serve

```bash
vllm serve <target> --host 127.0.0.1 \
  --speculative-config '{"method": "eagle3", "model": "<drafter>", "num_speculative_tokens": 7}' \
  --per-request-spec-decode-metrics detailed --generation-config vllm \
  --max-model-len 16384 --max-num-seqs 224 --max-num-batched-tokens 2048 \
  --no-enable-prefix-caching --seed 0
```

- Set `method` to the drafter's type (`eagle3`, `dflash`, `mtp`, ...); an MTP head that ships
  in the target checkpoint needs no `model`.
- `detailed` adds the per-step arrays needed for per-position acceptance curves.
- `--generation-config vllm` keeps the sampling defaults in the target's
  `generation_config.json` out of requests that leave them unset: Qwen2.5's
  `repetition_penalty` of 1.05, for one, changes tokens even at temperature 0. Its EOS
  tokens still apply.
- If the run will be published, write the command in the form Step 5 requires.
- No reasoning parser, so the streamed `content` that AIPerf replays as the next turn's
  history carries the whole reply.
- The last two lines match `specdec_bench`'s engine on vLLM 0.33.0 (224 = 32 sequences x 7
  draft tokens); `vllm serve`'s own defaults gave the same AL in one test.
- `--max-model-len` must fit every chat-templated prompt plus `max_tokens`; never shorten
  prompts or the output cap to make them fit. For `speed_bench_throughput_32k` start from
  40960 (32K input, 4K output and 4K headroom), but first tokenize the Step 1 file with the
  target's chat template: with Qwen4's tokenizer the longest prompt is 46.6K tokens. Recent
  vLLM shortens `max_tokens` to fit instead of rejecting the request; Step 4 catches that.

## Step 3 — Run AIPerf

```bash
aiperf profile --model <served-model-name> --tokenizer <target> \
  --url http://127.0.0.1:8000 --endpoint-type chat --streaming \
  --public-dataset speed_bench_qualitative --dataset-sampling-strategy sequential \
  --num-conversations 880 --request-count 1138 --concurrency 32 \
  --extra-inputs '{"temperature": 0, "top_p": 1.0, "top_k": 0, "max_tokens": 4096, "ignore_eos": false,
                  "chat_template_kwargs": {"enable_thinking": true}}' \
  --use-server-token-count --no-server-metrics --no-gpu-telemetry --ui-type none \
  --export-level records --artifact-dir <run-dir>
```

- `--model` is the name vLLM serves: `<target>` unless `--served-model-name` is set.
- Set **both** run bounds. `--request-count` alone starts extra sessions and cuts
  multi-turn ones short; `--num-conversations` alone keeps sessions whole but gives the
  run no request budget, which the publisher rejects.
- Keep `ignore_eos` false and set no `min_tokens`: forcing the output length lowers AL.
- Send `temperature`, `top_p` and `top_k` explicitly; with `--generation-config vllm` an
  unset `temperature` samples at 1.0.
- Always set the reasoning mode explicitly in `chat_template_kwargs`, even to the
  model's default: template defaults differ by model, and the mode moves AL a lot
  (turning off Qwen3's thinking raised it by 20% on SPEED-Bench qualitative). Use the keys
  the model's chat template reads (`reasoning_effort`, `enable_thinking`, ...).
- The client fetches the tokenizer, and the GSM8K and MT-Bench prompts, from the Hub at
  run time. With `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE` set, give `--tokenizer` the Hub
  id and a warm `HF_HOME`: this AIPerf build rejects a local tokenizer path.
- If the target's tokenizer runs remote code, add `--tokenizer-trust-remote-code`; if it
  still fails to load in the client's environment (Qwen4's imports `xgrammar` and `torch`),
  pass `--tokenizer builtin`. Nothing read here depends on it: token counts come from the
  server (`--use-server-token-count`), as do the AL counters.
- Smoke test: SPEED-Bench rows are grouped by category, so sample a few sessions with
  `--dataset-sampling-strategy shuffle --random-seed <s> --num-conversations <k>` and no
  `--request-count`. It checks the setup only: Step 4's plan check rejects it, and it is
  not for publishing.

## Step 4 — Read the AL

```python
import collections, json, statistics
plan = json.load(open("plan.json"))  # from Step 1; [2] * 80 for MT-Bench, [1] * 1319 for GSM8K
recs = [json.loads(l) for l in open("<run-dir>/profile_export.jsonl")]
recs = [r for r in recs if r["metadata"].get("benchmark_phase") == "profiling"]
bad = [r for r in recs if "spec_decode_acceptance" not in r or "error" in r or r["metadata"].get("was_cancelled")]
convs = collections.defaultdict(list)
for r in recs:
    convs[r["metadata"]["x_correlation_id"]].append(r)
whole = all(sorted(r["metadata"]["turn_index"] for r in c) == list(range(len(c))) for c in convs.values())  # no repeated or skipped turn
assert not bad and whole and sorted(map(len, convs.values())) == plan, "incomplete run"
max_model_len, max_tokens = 16384, 4096  # as served in Step 2 and sent in Step 3
assert all(r["metrics"]["input_sequence_length"]["value"] + max_tokens <= max_model_len for r in recs), "max_tokens was cut"
def counts(rs):  # accepted draft tokens, verification steps
    s = [r["spec_decode_acceptance"] for r in rs]
    return sum(x["num_accepted_draft_tokens"] for x in s), sum(x["num_spec_steps"] for x in s)
per_conv = [1 + a / n for a, n in map(counts, convs.values()) if n]  # a conversation without steps has no AL
assert per_conv, "no verification steps"
acc, steps = counts(recs)
print("AL, mean over conversations:", statistics.fmean(per_conv), "pooled:", 1 + acc / steps)
```

Report AL only from a complete run: the checks stop on failed or cancelled requests, records
without counters, conversations whose turns differ from the plan, a prompt that left less
than `max_tokens` of context, or no verification steps.
AIPerf's own summary does not print the mean over conversations. Its "Token-Weighted
Acceptance Length" (`spec_decode_token_weighted_acceptance_length` in
`profile_export_aiperf.json`) equals the pooled AL; its "Acceptance Length" averages
requests, one per turn. Per-category AL: average the conversations of each
`metadata.source_kind`. `metadata.x_correlation_id` groups the turns of one conversation;
`session_num` is assigned per request.

## Step 5 — Publish to the team tracker (NVIDIA internal)

Publish only when the user asks to. The team's speculative-decoding dashboard reads these
runs from MLflow; the publisher is `acceptance_results.py` in the internal GitLab repository
[omniml/specdec-visualizer](https://gitlab-master.nvidia.com/omniml/specdec-visualizer)
(NVIDIA account required). It reports the same two values as Step 4, the mean over
conversations as `avg_al` and the pooled AL as `pooled_al`. Its `docs/acceptance.md` owns
the setup, the manifest that describes the run, and compatibility; follow it.

- Validate first, without `--publish`. `--publish` writes the run's raw AIPerf files to the
  shared experiment the dashboard reads; send a trial upload to a scratch experiment with
  `--experiment <name>` instead.
- Publish only runs exported with `--export-level records` and without `--export-http-trace`,
  which adds request headers and streamed chunks to the records.
- The publisher parses the saved server command: pass the `--speculative-config` JSON as a
  separate argument (no `=`) and name the drafter by its Hub id. To serve a local copy under
  that id, start `vllm serve` in a directory holding it at `<org>/<repo>`.
- vLLM serves some drafters under their base method, a DFlash2 drafter as `dflash`: set the
  manifest's `algorithm` to the variant (`DFLASH2`), or the dashboard shows the served method.
- Pass `<run-dir>` as an absolute path: the publisher runs from its own checkout.
- The manifest records the server and client commands verbatim, so keep credentials
  (`--api-key`, tokens) out of them.

## Compare runs

Compare only runs over identical inputs: the same conversations and turn text, reasoning
mode and sampling. Dashboard rows measured with `specdec_bench` report its `Average_AL`,
the same mean over conversations counted from streamed output chunks; on identical inputs
the two differed by 0.1% and 0.4% in two validations, about as much as repeated runs do.
Current `specdec_bench` prepares SPEED-Bench v1.1, whose qualitative split differs from
this AIPerf build's.

Greedy decoding in vLLM is not batch-invariant: temperature-0 replicates, even on
servers started with identical flags, differ by up to about 1% overall and a few
percent per category. Repeat a run before reading anything into a gap that size.
