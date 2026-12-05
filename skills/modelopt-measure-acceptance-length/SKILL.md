---
name: modelopt-measure-acceptance-length
description: >-
  Measure a speculative-decoding drafter's acceptance length (AL) against a running
  vLLM server with AIPerf on SPEED-Bench, GSM8K or MT-Bench, compare it with
  specdec_bench, and optionally publish it to NVIDIA's internal speculative-decoding
  dashboard. Use when the user wants the acceptance length of any drafter vLLM serves
  (a ModelOpt export, a published checkpoint, an MTP head) measured or explained.
  Do NOT use for training, debugging or validating a ModelOpt draft-training pipeline
  run (use modelopt-speculative-decoding), serving a checkpoint without measuring AL
  (use modelopt-deployment), or accuracy evaluation (use modelopt-evaluation).
license: Apache-2.0
---

# Measure Acceptance Length

[AIPerf](https://github.com/ai-dynamo/aiperf) replays a benchmark dataset against a running
vLLM server and saves vLLM's per-request speculative-decoding counters in each request
record. Report **pooled AL**, `1 + sum(accepted draft tokens) / sum(verification steps)`
over the run — not [`specdec_bench`](https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/specdec_bench)'s
`Average_AL` (see the last section).

## Prerequisites

- vLLM 0.29.0 or later (`--per-request-spec-decode-metrics`); validated on 0.33.0.
- AIPerf at commit `d1f80b6`, the build validated here. It resolves SPEED-Bench at revision
  `487aa71`, whose qualitative split matches v1.0; current `specdec_bench` and AIPerf 0.14.0
  use v1.1, which changed it:
  `pip install "aiperf @ git+https://github.com/ai-dynamo/aiperf@d1f80b6f04dd3b14f1c5afd955ef1ec7d26612a7"`
- SPEED-Bench only: a Hugging Face token whose account accepted the gated `cais/hle` terms.

| `--public-dataset` | `--num-conversations` | `--request-count` |
| --- | --- | --- |
| `speed_bench_qualitative` | 880 | 1138 (185 sessions are multi-turn) |
| `spec_al_gsm8k` | 1319 | 1319 |
| `spec_al_mtbench` | 80 | 160 |

For `speed_bench_throughput_32k`, count both from the resolved file (Step 1).

## Step 1 — Resolve the dataset before taking GPUs

Only SPEED-Bench needs this step. It publishes placeholders for prompts it cannot
redistribute, and AIPerf fetches them from the source datasets on first use. That takes
minutes, or over an hour on a parallel filesystem, so set `HF_HOME` to local disk or to a
cache that already holds those datasets; the Hub login token moves with `HF_HOME`, so
export `HF_TOKEN` too. AIPerf caches under `.cache/aiperf/datasets/` **relative to the
current directory**: run every `aiperf` command from the directory used here, and keep that
directory to this AIPerf build, since the cache path names the subset but not the SPEED-Bench
revision. The first command below reuses a valid cache and resolves the dataset only when
there is none. If it rejects an existing cache for unresolved rows, it keeps the file, so
delete that `.jsonl` before retrying. The second writes `plan.json`, the turns of each
conversation, for Step 4.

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
  --per-request-spec-decode-metrics detailed \
  --max-model-len 16384 --max-num-seqs 224 --max-num-batched-tokens 2048 \
  --no-enable-prefix-caching --seed 0
```

- `detailed` adds the per-step arrays needed for per-position acceptance curves.
- If the run will be published, write the command in the form Step 5 requires.
- No reasoning parser, so the streamed `content` that AIPerf replays as the next turn's
  history carries the whole reply, as in `specdec_bench`.
- On vLLM 0.33.0, the last two lines match `specdec_bench`'s in-process engine at
  concurrency 32, 7 draft tokens and `--max_seq_len 16384`: it sets `max_num_seqs`
  (concurrency x draft tokens) and disables prefix caching, and its engine context defaults
  `max_num_batched_tokens` to 2048, where `vllm serve` defaults higher on large GPUs (16384
  on GB300); `--seed 0` is vLLM's default. Keep them when the result will sit next to
  `specdec_bench` numbers; on other versions, compare the resolved `max_num_batched_tokens`,
  `max_num_seqs` and `GPU KV cache size` in both logs.
- For `speed_bench_throughput_32k`, use `--max-model-len 40960` (32K input, 4K output and
  4K headroom, as `specdec_bench` recommends); 16384 rejects those prompts. The target must
  accept that length, and its longest chat-templated prompt plus `max_tokens` must fit;
  never shorten prompts or the output cap to make them fit.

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

- Set **both** run bounds. `--request-count` alone starts extra sessions and cuts
  multi-turn ones short; `--num-conversations` alone keeps sessions whole but gives the
  run no request budget, which the publisher rejects.
- Keep `ignore_eos` false and set no `min_tokens`: forcing the output length lowers AL.
- Send `temperature`, `top_p` and `top_k` explicitly; `vllm serve` fills unset fields
  from the model's `generation_config.json`.
- Always set the reasoning mode explicitly in `chat_template_kwargs`, even to the
  model's default: it changes AL, and template defaults differ by model. Use the keys
  the model's chat template reads (`reasoning_effort`, `enable_thinking`, ...).
- Unset `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` for the client: offline mode makes
  this AIPerf build fail to load the tokenizer, even from a local path.
- Smoke test: SPEED-Bench rows are grouped by category, so sample a few sessions with
  `--dataset-sampling-strategy shuffle --random-seed <s> --num-conversations <k>` and no
  `--request-count`. It checks the setup; do not publish it.

## Step 4 — Read the AL

```python
import collections, json
plan = json.load(open("plan.json"))  # from Step 1; [2] * 80 for MT-Bench, [1] * 1319 for GSM8K
recs = [json.loads(l) for l in open("<run-dir>/profile_export.jsonl")]
recs = [r for r in recs if r["metadata"].get("benchmark_phase") == "profiling"]
bad = [r for r in recs if "spec_decode_acceptance" not in r or "error" in r or r["metadata"].get("was_cancelled")]
convs = collections.defaultdict(list)
for r in recs:
    convs[r["metadata"]["x_correlation_id"]].append(r["metadata"]["turn_index"])
whole = all(sorted(t) == list(range(len(t))) for t in convs.values())  # no repeated or skipped turn
assert not bad and whole and sorted(map(len, convs.values())) == plan, "incomplete run"
acc = sum(r["spec_decode_acceptance"]["num_accepted_draft_tokens"] for r in recs)
steps = sum(r["spec_decode_acceptance"]["num_spec_steps"] for r in recs)
assert steps > 0, "no verification steps"
print(1 + acc / steps)
```

Report AL only from a complete run: the checks stop on failed or cancelled requests, records
without counters, conversations whose turns differ from the plan, or no verification steps. The result equals
`spec_decode_token_weighted_acceptance_length` in `profile_export_aiperf.json`; its
`spec_decode_acceptance_length` is a mean over requests. Per-category AL: group by
`metadata.source_kind`. To group the turns of one conversation use
`metadata.x_correlation_id` — `session_num` is assigned per request.

## Step 5 — Publish to the team tracker (NVIDIA internal)

Publish only when the user asks to. The team's speculative-decoding dashboard reads these
runs from MLflow; the publisher is `acceptance_results.py` in the internal GitLab repository
[omniml/specdec-visualizer](https://gitlab-master.nvidia.com/omniml/specdec-visualizer)
(NVIDIA account required). Its `docs/acceptance.md` owns the setup, the manifest that
describes the run, and compatibility; follow it.

- Validate first, without `--publish`. `--publish` writes the run's raw AIPerf files to the
  shared experiment the dashboard reads; send a trial upload to a scratch experiment with
  `--experiment <name>` instead.
- Publish only runs exported with `--export-level records` and without `--export-http-trace`,
  which adds request headers and streamed chunks to the records.
- The publisher parses the saved server command: pass the `--speculative-config` JSON as a
  separate argument (no `=`) and name the drafter by its Hub id. To serve a local copy under
  that id, start `vllm serve` in a directory holding it at `<org>/<repo>`.
- Pass `<run-dir>` as an absolute path: the publisher runs from its own checkout.
- The manifest records the server and client commands verbatim, so keep credentials
  (`--api-key`, tokens) out of them.

## Compare with specdec_bench

Compare only runs over identical inputs: check that both tools resolved the same
conversations and turn text (current `specdec_bench` prepares SPEED-Bench v1.1 only) before
reading a gap. `specdec_bench` also counts AL over streamed output chunks: each turn's first
chunk (the prefill token) counts as a step, and its vLLM wrapper drops each turn's final EOS
token (and a last chunk holding only that EOS). The two definitions therefore agree only
approximately:

- Pooled: the mean of `Acceptance_Length_Histogram` in its `acceptance_rate.json`,
  `sum(k * n) / sum(n)`, is the counterpart of Step 4; in the validation run the prefill
  chunks moved it by about 0.1%.
- Per conversation: the `SpecBench` metric's `Average_AL` and `Category_AL` average over
  conversations (`AcceptanceRate`'s `Average_AL` averages over turns). The AIPerf
  counterpart is `sum(completion_tokens) / sum(num_spec_steps + 1)` over each
  conversation's turns, averaged over conversations. It can differ from the pooled AL by
  several percent in either direction.

Greedy decoding in vLLM is not batch-invariant: temperature-0 replicates, even on
servers started with identical flags, differ by up to about 1% overall and a few
percent per category. Repeat a run before reading anything into a gap that size.
