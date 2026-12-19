# External Draft — Training a Standalone Draft Model

An external draft is an ordinary pretrained causal LM trained to propose tokens for a
target model. Unlike the head-based modes (EAGLE, Medusa, DFlash) nothing is grafted onto
the target, and it has no dependence on target hidden states. Any serving engine that supports a
separate draft model can load it without mode-specific support.

This document serves as a "quick start" guide to get users up and running with training drafts.

Recipe: [`modelopt_recipes/general/speculative_decoding/external_draft.yaml`](../../../modelopt_recipes/general/speculative_decoding/external_draft.yaml)
Swap implementation: [`vocab_swap.py`](../../../modelopt/torch/speculative/external/vocab_swap.py)

## Architecture

```text
Target (frozen, never modified)
  │
  ├─ sparse path:  top-k deployment policy  ──► dumped to disk ──┐
  │                                                              │
  └─ dense path:   hidden states ──► target lm_head ──► logits ──┤
                                                                 │
                                                         TVD / soft_ce
                                                                 │
Draft (a complete causal LM, trained)  ──► its own lm_head ──► draft logits
```

## Training

We generally start draft training with an existing pre-trained small model. We then perform a "vocabulary" or "tokenizer swap" (see [`vocab_swap.py`](../../../modelopt/torch/speculative/external/vocab_swap.py)) to transform the existing small model into the target's embedding space. This allows for the small draft to be (1) directly optimized via logit distillation, (2) used directly as a draft, without the need for any transformation between the draft and target token spaces during inference.

The tokenizer-swap does not completely preserve the small draft model's performance, and on top of this, we need to align the draft. As our intended deployment setting is always speculative decoding at non-zero temperatures with rejection sampling, we tend to opt for TVD loss, or TVD combined with cross entropy (`tvd_ce`). Under rejection sampling the probability that a proposed token is rejected equals the TVD between the draft and target distributions the server samples from. Only `tvd_deploy` computes that quantity, since it puts both sides through the serving top-k and top-p filter. `tvd` leaves the draft unfiltered and `tvd_ce` adds a cross-entropy term, so neither equals the deployed rejection probability.

Furthermore, in search for a good drafter we recommend sweeping other hyperparameters, primarily the training loss, batch size, and potentially even teacher deployment settings.

### Quick Start

```bash
# Every command in this section reads $SEQ_LEN; change it here and they stay consistent.
SEQ_LEN=4096

torchrun --nproc_per_node 8 main.py \
  --config ../../modelopt_recipes/general/speculative_decoding/external_draft.yaml \
  model.model_name_or_path=$TARGET \
  draft_model_name_or_path=$DRAFT \
  data.sparse_data_path=$POLICY_DIR \
  data.sparse_cache_dir=$CACHE_DIR \
  training.training_seq_len=$SEQ_LEN \
  training.output_dir=$OUTPUT_DIR
```

### Recipe

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.model_name_or_path` | — | The **target**, used for its vocabulary and `lm_head` |
| `draft_model_name_or_path` | — | The draft, the model actually trained |
| `external.external_loss` | `tvd` | `soft_ce`, `tvd`, `tvd_deploy` or `tvd_ce` (see below) |
| `external.external_top_k` | 20 | Serving top-k; must match the dump |
| `external.external_top_p` | 0.95 | Serving top-p; must match the dump |
| `external.external_tvd_alpha` | 0.9 | Weight on the TVD term under `tvd_ce` |
| `external.external_ce_alpha` | 0.1 | Weight on the CE term under `tvd_ce` |
| `external.external_vocab_swap` | false | Re-index the draft onto the target's vocabulary |
| `external.external_report_acc` | true | Log top-1 agreement during training |
| `data.sparse_data_path` | — | Dumped top-k policy; selects `data.mode=sparse` |
| `data.sparse_cache_dir` | — | Where the memmapped cache is built |
| `data.offline_data_path` | — | Dumped hidden states; the alternative to the above |
| `model.use_fake_base_for_offline` | true | Load only the target's `lm_head`, not its layers |

> **Note on `external_top_k` / `external_top_p`:** the stored policy *is* the teacher
> distribution, so a dump narrower than the objective expects charges the draft for mass on
> tokens the teacher actually supported. A top-k mismatch draws a warning under
> `tvd_deploy`; the dump does not record its top-p, so a top-p mismatch goes undetected.

### Objectives

We currently support the following objectives for external draft training though we intend to add more in the future:

| `external_loss` | Scores | Needs |
|-----------------|--------|-------|
| `soft_ce` | Cross-entropy against the target's soft distribution (the EAGLE offline objective) | hidden states |
| `tvd` | Total-variation distance between the two distributions | either format |
| `tvd_deploy` | The same, with both sides put through the serving filter first | either format |
| `tvd_ce` | `tvd` plus a cross-entropy term on the target's argmax token | either format |

We generally recommend starting with `tvd_deploy`, as it matches the deployment conditions for a draft model. The reference configuration below uses `tvd_ce` because it gave the higher acceptance length in the sweep for that draft. TVD is bounded, so it ranks weakly among tokens inside the target's support, and the cross-entropy term's log penalty has no such ceiling. Include both in a sweep.

On the sparse path the target side is truncated by the dump whichever objective runs, since that is all the saved dataset holds. The `tvd` and `tvd_deploy` losses then differ only in whether the *draft* is put through the filter too. Only `tvd_deploy` applies the same nucleus to both sides. Pairing `soft_ce` with `data.sparse_data_path` is a hard error, not a quiet degradation.

Report which truncation you trained under. Different `top_k` and `top_p` settings give different targets, so a number quoted without them cannot be compared with anything.

### Teacher policy data

Standalone draft models are aligned via logit distillation against the target model. The required
training data is a set of prompts with responses the **target generated itself**, not the responses
that shipped with the prompts, plus the target's top-k logprobs at each response token. The draft
is trained to match the target at the positions it will meet when serving, and those lie along the
target's own samples. [Data Synthesis](../README.md#data-synthesis) covers generating them.
Generate the responses at the sampling parameters the draft will be deployed with, usually the
target model's recommended ones.

The losses apply no temperature. `compute_sparse_policy_hf.py` saves the temperature-1 policy, so at
a deployment temperature other than 1 the draft learns the temperature-1 distribution rather than
the one the server samples from. `compute_sparse_policy_vllm.py --temperature T` saves the target's
policy at `T`, and the draft learns it as its own temperature-1 distribution: serve the draft at
temperature 1 to propose from it. A draft sampled at `T` as well proposes from a sharper
distribution than the target's when `T < 1`, and a flatter one when `T > 1`.

For a simple first attempt at draft training we tend to use 100-200k training samples taken from `nvidia/Nemotron-Post-Training-Dataset-v2`, we recommend initially trying an even split of datasets. If a user has a specific deployment use case then training data should be specialized toward that, however, we do still recommend maintaining a mix of subjects in the training data. Ideally some component of the training data should also match the context size that you intend to deploy the draft-target pair at.

The data format: `$CONVERSATIONS` is a `.jsonl` file, or a directory of them, with one
conversation per line under a `messages` (or `conversations`) key holding the usual list of
`{"role", "content"}` turns. The dump below scores the assistant turns and writes gzipped JSONL
shards of the target's truncated next-token distribution to `$POLICY_DIR`.

```bash
python collect_hidden_states/compute_sparse_policy_hf.py \
  --model $TARGET --input-data $CONVERSATIONS --output-dir $POLICY_DIR \
  --top-k 20 --top-p 0.95 --max-seq-len $SEQ_LEN \
  --answer-only-loss --chat-template ./template.jinja
```

Set `--max-seq-len` to the `training.training_seq_len` you will train at. The producer skips
whole conversations longer than it, scored turns included, and prints how many it skipped. The
collator pads every sample to `training_seq_len`, so over-sizing spends the difference on
padding and under-sizing drops the long conversations from the dump.

If you have prompts but no target responses yet, `compute_sparse_policy_vllm.py` generates the
responses and records the policy in the same vLLM pass, so the target runs once instead of twice.
It takes the same input, drops each conversation's final assistant turn if there is one, and
generates a new one at the given temperature (default 1), top-k and top-p. The output is the same
shard format, and no generation-tag chat template is needed. It needs vLLM 0.10.2 or later.

```bash
python collect_hidden_states/compute_sparse_policy_vllm.py \
  --model $TARGET --input-data $CONVERSATIONS --output-dir $POLICY_DIR \
  --top-k 20 --top-p 0.95 --max-seq-len $SEQ_LEN
```

On a large corpus the first run spends a long time building the memmapped cache beside the
shards. Under `torchrun` only rank 0 builds it and the others wait, so build it once in a
single process first and point every run at the same `data.sparse_cache_dir`:

```bash
python - <<PY
from modelopt.torch.speculative.external.sparse_data import (
    SparsePolicyDataset,
    discover_shards,
)

SparsePolicyDataset(
    discover_shards("$POLICY_DIR"), max_length=$SEQ_LEN, cache_dir="$CACHE_DIR"
)
PY
```

Use `discover_shards` and the same `cache_dir` the training run will use: a cache keyed on a
different shard list is ignored, and `torchrun` rebuilds it from scratch. A ragged
third-party dump also needs `top_k=<its top-k>` here, since the cache width is otherwise
inferred from the first record and the recipe has no field to set it.

> **Note on `answer_only_loss` and chat templates:** when `--answer-only-loss` is set, the
> chat template must wrap assistant content in `{% generation %}` / `{% endgeneration %}`
> tags. Most published templates do not. Copy the model's own template and add them:
>
> 1. Print `AutoTokenizer.from_pretrained(TARGET).chat_template` to a file
> 2. Wrap the assistant content each branch emits, including a reasoning branch if present
> 3. Pass it with `--chat-template` to **every** dump command for that target
>
> Verify by decoding, not by counting: `tokenizer.decode(record["gen_ids"])` should read as
> the assistant's reply alone. A misplaced wrap still cuts at the wrong boundary, so a
> length check passes while the span is wrong.

The dense alternative dumps hidden states instead. Pass `--no-aux-hidden-states`: this mode
never reads the aux planes and they dominate the dump size.

```bash
python collect_hidden_states/compute_hidden_states_hf.py \
  --model $TARGET --input-data $CONVERSATIONS --output-dir $HIDDEN_DIR \
  --max-seq-len $SEQ_LEN --no-aux-hidden-states --answer-only-loss --chat-template ./template.jinja
```

### Cross-tokenizer vocabulary swap (`external_vocab_swap`)

In general, standalone draft models have to share the same vocabulary/embedding space as their
target model. This allows for both the proposal of tokens in the target's native vocabulary, and
for direct alignment of the draft via logit distillation. However, a target does not always have a
small model in its own family, and sometimes a standalone draft must be produced from another
source. Instead of a costly process of training a standalone draft from scratch, we use a
"vocab-swap": taking an existing draft model candidate and transplanting the target model's
vocabulary and embeddings onto it, in a way that is not totally destructive. Set
`external.external_vocab_swap=true` to enable it. On a high level the process is to:

1. **Create new embedding tables** for the draft at the target's vocabulary size, filled with
   random rows drawn from the draft's original embedding statistics.
2. **Carry over every token that both tokenizers spell identically**, copying the draft's trained
   embedding row to the token's position in the target's vocabulary.
3. **Leave the remaining rows at those random values.** Draft-target alignment then trains them.
4. **Rebuild the output head the same way** when it is not tied to the embeddings.
5. **Point the special tokens** (BOS, EOS, padding) at the target tokenizer's ids.

After the swap the new resulting draft model undergoes the same draft-target alignment process as
an in-family draft would. The run reports what carried over, typically a minority of the table and
nearly all of the most frequent ids, since the rare tail is where tokenizers disagree.

> **Note on judging a swap:** the match percentage describes the swap, not the draft.
> Overlap figures far apart have behaved similarly, so do not read the coverage number as a
> quality score. Prefer a vocabulary-matched draft where one exists: the replacement matrix
> is `base_vocab_size × hidden_size` parameters, a large fraction of a small draft, and a
> swapped draft stays behind a matched one of similar size.

A swapped draft starts with a large untrained fraction and wants a higher learning rate than
a matched draft of comparable size.

### Checkpoint resume

A resumed draft keeps the embeddings it was saved with. The swap reads
`external_vocab_swap` out of the checkpoint's own ModelOpt state, so re-running with the
flag on does not rewrite rows that are already base-indexed.

### Export

Training writes an ordinary HuggingFace checkpoint, shipped with the **target's** tokenizer
when the vocabulary was swapped, since the draft's rows are indexed by the target's ids from
that point on. Nothing in the saved artifact depends on ModelOpt at load time.

**There is no export step for this mode.** `scripts/export_hf_checkpoint.py` restructures a
grafted head into a servable checkpoint; an external draft has no head to restructure, so the
script rejects it. The training output is the artifact.

`training.output_dir` also holds training residue that `from_pretrained` ignores:
`modelopt_state.pth`, `trainer_state.json`, `training_args.bin` and the `checkpoint-*`
directories. Ship `config.json`, `generation_config.json`, the weights and the tokenizer
files.

## Evaluation: offline acceptance length

[`scripts/evaluate_external_draft.py`](../scripts/evaluate_external_draft.py) measures the acceptance length (AL) of a
standalone draft without serving it. This is how the acceptance lengths for the `Qwen/Qwen3.8-27B` standalone drafts
were measured. It needs no serving backend for the draft, so it also works for tracking checkpoints during training.

It only works for standalone drafts, which see nothing but the token ids. Drafts conditioned on the target's hidden
states (EAGLE, MTP heads) cannot be scored this way, see [Standalone drafts only](#standalone-drafts-only). The
draft must use the target's vocabulary, so a draft from another model family needs the vocabulary swap above first.

### Usage

The prompts come from SPEED-Bench, prepared with SpecDec Bench (see
[`examples/specdec_bench`](../../specdec_bench/README.md)):

```bash
cd examples/specdec_bench
python3 prepare_data.py --dataset speed --config qualitative
```

Then sample the target once with vLLM. This saves the generated tokens and each token's logprob under the target's
sampling distribution after temperature, top-k and top-p. Only the first turn of each conversation is used, and the
temperature must be above 0:

```bash
cd ../speculative_decoding
python3 scripts/evaluate_external_draft.py trace \
    --target Qwen/Qwen3.8-27B \
    --dataset_path ../specdec_bench/data/speed/qualitative \
    --output qwen38_qualitative.jsonl \
    --temperature 1.0 --top_k 20 --top_p 0.95 \
    --max_tokens 4096 --tp_size 8
```

Then score any number of drafts on that trace. One draft forward pass per sequence gives the AL at every draft length,
and `inf` is unbounded drafting. The draft's temperature, top-k and top-p default to the target's, as recorded in the
trace; pass `--temperature`, `--top_k` and `--top_p` if the draft is served with others:

```bash
python3 scripts/evaluate_external_draft.py score \
    --draft nvidia/Llama-3.2-1B-Qwen3.8-27B-Draft \
    --trace qwen38_qualitative.jsonl \
    --draft_lengths 7,11,16,inf \
    --output llama1b.json
```

### How it works

For each generated token $x_i$, the trace has the target's logprob $\log p(x_i)$ and `score` gets the draft's
$\log q(x_i)$ from one teacher-forced pass. Under rejection sampling, the probability that $x_i$ came from an accepted
draft proposal is

$$a_i = \min\left(1, \frac{q(x_i)}{p(x_i)}\right).$$

Given the sequence, each proposal is accepted or rejected independently, so the expected number of verification rounds
for each output follows exactly from the $a_i$. At draft length $k$, a round ends at a rejection or after $k$ accepted
proposals. AL is the number of generated tokens divided by the expected number of rounds, pooled within each category.
The script reports AL per category, the mean over categories (the figure quoted for Qwen3.8-27B), and AL pooled over all
tokens.

That assumes the draft samples its proposals from $q$ (probabilistic drafting), which is how the Qwen3.8-27B numbers
were measured. vLLM drafts greedily unless the speculative config sets `draft_sample_method: probabilistic`. A greedy
draft proposes its most likely token, and a position is then accepted exactly when $x_i$ is that token. Pass
`--draft_sampling greedy` to score that mode; greedy drafting usually gives a lower AL against a sampled target.

$p$ and $q$ must be the distributions actually sampled from in deployment. `trace` records $p$ after the target's
temperature, top-k and top-p, and `score` should use the draft's serving settings. Scoring a model against its own trace
accepts about 99.4% of tokens, because of small bf16 differences between vLLM and transformers.

### Standalone drafts only

This needs $q(x_i)$ to depend only on the tokens before $x_i$, which holds for a standalone draft. EAGLE and MTP heads
also read the target's hidden state at the start of each round, so their proposals depend on where rounds start. Use
the live [SpecDec Bench](../../specdec_bench/README.md) for those.

## Reference Configuration (Llama-3.2-1B drafting for Qwen3.8-27B)

A cross-tokenizer draft: Llama-3.2-1B-Instruct re-indexed onto Qwen3.8-27B's
248,320-token vocabulary. Trained on a sparse teacher policy dumped once from the target,
8 GPUs, two epochs.

### Teacher policy

The [teacher policy data](#teacher-policy-data) dump, with `--max-seq-len 12288` to match
`training.training_seq_len` below.

### Training

```bash
torchrun --nproc_per_node 8 main.py \
  --config ../../modelopt_recipes/general/speculative_decoding/external_draft.yaml \
  model.model_name_or_path=$TARGET \
  draft_model_name_or_path=meta-llama/Llama-3.2-1B-Instruct \
  external.external_vocab_swap=true \
  external.external_loss=tvd_ce \
  external.external_top_k=20 external.external_top_p=0.95 \
  data.sparse_data_path=$POLICY_DIR \
  data.sparse_cache_dir=$CACHE_DIR \
  training.training_seq_len=12288 \
  training.per_device_train_batch_size=1 \
  training.gradient_accumulation_steps=2 \
  training.learning_rate=5.0e-5 \
  training.warmup_steps=250 \
  training.max_grad_norm=1.0 \
  training.num_train_epochs=2 \
  training.seed=42 \
  training.output_dir=$OUTPUT_DIR
```

### Configuration

| Parameter | Value |
|-----------|-------|
| Objective | `tvd_ce` |
| Vocabulary swap | yes (Llama tokenizer onto Qwen's) |
| Sequence length | 12,288 |
| Effective batch | 16 (1 per device × 2 accumulation × 8 GPUs) |
| Learning rate | 5.0e-5 |
| Warmup steps | 250 |
| Epochs | 2 |
| Serving policy | top-k 20, top-p 0.95, temperature 1.0 |

> **Note on the learning rate:** we recommend sweeping to find the best rate for your own
> draft and target. The hyperparameters chosen here came from a sweep over learning rate and
> loss, scored on acceptance length.

## Open Items

### Validated end-to-end

- Sparse teacher-policy training with `tvd` and `tvd_ce`, from dump through training to a
  loadable checkpoint.
- The cross-tokenizer vocabulary swap, on a draft trained this way.

### Covered by tests, not yet exercised in a full run

- `soft_ce`, `tvd_deploy`, and the dense hidden-states data path.
- Resume, with and without a swap.
- Untied output heads, and heads carrying a bias.

### Not yet validated

- Streaming the teacher data from a live `vllm serve`. It is accepted for this mode but has
  not been exercised. Online training is rejected outright, since it produces no cached
  target outputs for the draft to be scored against.
