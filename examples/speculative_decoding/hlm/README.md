# Hierarchical LM head for draft models

A draft head spends much of each step scoring the full vocabulary. A
hierarchical LM head first routes the hidden state to a few vocabulary
clusters, then scores only their tokens. The target model still verifies every
proposal with its full head, so routing errors cost acceptance, never accuracy.

This is a post-training step for an existing draft. The draft's LM head stays
frozen; only a small router is trained (`num_clusters x hidden_size`). The
output is a draft checkpoint that vLLM serves directly
([vllm-project/vllm#67300](https://github.com/vllm-project/vllm/pull/67300)).

| | |
|---|---|
| Validated | NemotronH MTP (Nemotron-3.5-Lightning) |
| Not yet supported | Tied LM heads (no `lm_head.weight`) and logit softcapping, e.g. Gemma4: the teacher here is plain `hidden @ lm_head.T` |
| Constraints (vLLM) | `vocab_size % num_clusters == 0`; unquantized LM head matching the draft dtype; NemotronH needs TP=1 |
| Trainable parameters | 11M for NemotronH-3.5-Lightning at 4096 clusters |

The method and its first implementation are by Jiaji Huang.

## Pipeline

The example uses `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, whose MTP head
shares the target's LM head (vocab 131072, hidden 2688).

### 1. Cluster the LM head

Groups LM-head rows into equal-sized clusters by cosine similarity. Needs the
weights only.

```bash
python cluster_lm_head.py --model $MODEL --num-clusters 4096 --output clusters/token_ordering.pt
```

### 2. Record draft hidden states

Generates with the target and its MTP drafter in vLLM and records every hidden
state the draft head scores.

```bash
python dump_draft_hidden_states_vllm.py --model $MODEL --prompts prompts.jsonl \
    --num-speculative-tokens 7 --output-dir data/ \
    --engine-args ../../../tools/launcher/examples/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/engine_args.json
```

Run vLLM with the model card's serving settings, both here and when serving
the result. For Nemotron-3.5-Lightning those are the Mamba settings in
`engine_args.json` above; without them most first draft tokens are rejected,
so the dump records states the deployed draft never sees and acceptance is
understated.

Two points matter here:

- **Draft states must come from real speculation.** From the second draft step
  on, the draft head runs on its own earlier proposals. A teacher-forced dump
  would train the router on inputs it never sees in serving.
- **Only hidden states are stored.** The teacher is the frozen head, so its
  logits are recomputed during training as `hidden @ lm_head.T`. The script
  checks that equality on its first scoring calls and reports
  `max_abs_err` and `argmax_agreement` in `stats_*.json`.

Each row is `hidden_size` bf16 values (5.4 KB for Lightning). Use `--max-rows`
(a per-shard cap, enforced while recording) and `--keep-fraction` to fit a
storage budget while spreading rows over many prompts, and
`--num-shards`/`--shard-index` to run several jobs in parallel.

Training reads every `hidden_*.safetensors` in the data directory, so the first
shard to start writes `dump_manifest.json` (shard count, seed, prompt sources)
and a run with a different layout refuses the directory. Rerunning one shard of
the same layout needs `--overwrite`, which replaces only that shard's files.

The prompts decide which tokens the router learns to keep, so cover every
language and domain you serve. `--prompts` takes several files or globs, each
optionally ending in `:N` to sample N records per file (drawn from the file's
first 50 x N lines, so shuffle or split files whose order matters). On Nemotron-3.5-Lightning,
adding about 400 prompts per language to 10K mostly English prompts cut the
multilingual acceptance-length loss from 5.0% to 3.0%:

```bash
--prompts general.jsonl "multilingual/*.jsonl:120"
```

### 3. Train the router

Each cluster vector starts at the mean of its tokens' LM-head rows. Training
minimises the KL divergence between the dense head's probability mass per
cluster and the router's distribution over clusters.

```bash
python train_router.py --model $MODEL --token-ordering clusters/token_ordering.pt \
    --num-clusters 4096 --data data/ --output-dir router/
```

Evaluation on held-out shards reports, for each top-K:

- `argmax_recall@K`: how often the dense argmax falls in a selected cluster.
  With greedy drafting this is how often the hierarchical head proposes the
  same token as the dense one.
- `mass@K`: dense probability mass inside the selected clusters.

### 4. Export and serve

```bash
python export_draft.py --router router/ --source $MODEL --weight-prefix mtp. \
    --top-k 32 --output-dir draft-hlm/

vllm serve $MODEL --tensor-parallel-size 1 --speculative-config '{
    "method": "mtp", "model": "draft-hlm/",
    "num_speculative_tokens": 7, "use_local_argmax_reduction": true}' \
    --mamba-backend flashinfer --mamba-ssm-cache-dtype float16 \
    --enable-mamba-cache-stochastic-rounding --mamba-cache-philox-rounds 5
```

The `--mamba-*` flags are the Nemotron-3.5-Lightning settings from
`engine_args.json`.

The draft checkpoint holds the MTP layers, `masked_embedding.centroids.weight`,
`masked_embedding.token_ordering`, and a `config.json` that sets
`use_ordered_embeddings`, `num_centroids` and `centroid_intermediate_top_k`.
Change top-K by editing `centroid_intermediate_top_k`; no retraining is needed.
Export into a new directory (or one holding only an earlier single-file export):
it refuses the source checkpoint and any directory with an index or other shards.

A vLLM build without the hierarchical head serves the dense head without an
error. Before measuring the draft, confirm the router is served and scoring:

```bash
python check_hlm_serving.py --model $MODEL --draft draft-hlm/ \
    --engine-args ../../../tools/launcher/examples/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/engine_args.json
```

## Running the pipeline with the ModelOpt launcher

The scripts above run anywhere. To run the whole pipeline on a Slurm cluster or a
local Docker host, the [ModelOpt launcher](../../../tools/launcher) adds four
files:

| File | What it does |
|---|---|
| [`tools/launcher/common/specdec/hlm_dump.sh`](../../../tools/launcher/common/specdec/hlm_dump.sh) | Step 2 on one node: runs `dump_draft_hidden_states_vllm.py` once per GPU, each on its own prompt shard, and fails early if the vLLM image cannot serve the hierarchical head |
| [`tools/launcher/common/specdec/hlm_train.sh`](../../../tools/launcher/common/specdec/hlm_train.sh) | Steps 1, 3 and 4 on one GPU: `cluster_lm_head.py`, `train_router.py`, then `export_draft.py` |
| [`tools/launcher/common/specdec/hlm_bench.sh`](../../../tools/launcher/common/specdec/hlm_bench.sh) | Acceptance length of the hierarchical draft: runs `check_hlm_serving.py`, then the `specdec_bench` benchmark |
| [`tools/launcher/examples/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/hf_hlm_router.yaml`](../../../tools/launcher/examples/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/hf_hlm_router.yaml) | The four-task pipeline for Lightning: dump, train, then acceptance length with the dense and the hierarchical head |

```bash
cd tools/launcher
uv run launch.py --yaml examples/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/hf_hlm_router.yaml --yes
```

Paths inside a launcher YAML are relative to the job's working directory, where
the launcher places `tools/launcher/common` at `common/` and
`tools/launcher/examples` at `examples/`. So `examples/nvidia/...` in the
YAML means `tools/launcher/examples/nvidia/...`, not this directory; these
example scripts are at `modules/Model-Optimizer/examples/speculative_decoding/hlm/`.

## Choosing clusters and top-K

The router costs `num_clusters x hidden_size` per step, and the selected tokens
cost `top_k x vocab_size / num_clusters x hidden_size`. Measure acceptance
length at the deployed top-K, not only throughput: a cheaper step that proposes
different tokens can lose more in acceptance than it gains in speed.
