# SoloSpec training

SoloSpec drafts with the target model itself. The drafter is the base model plus a LoRA adapter
that fills a block of masked positions in one bidirectional pass; the verifier is the same base
with the adapter off, so the adapter is all that is trained. Every step runs the verifier over the
training text, then drafts, verifies and carries over several passes per window. The objective is
TV + CE against the verifier on the accepted rows plus the first rejected one, or the
expected-length loss in place of TV.

The training text is a corpus of the base model's own continuations, which is what the SoloSpec
authors call offline training; their online trainer decodes the continuation inside the training
loop instead. A block sees the same inputs either way: a prefix the verifier generated, a carry
from the verify of the block before, and rows supervised up to the first rejection, which condition
only on accepted tokens. Only how often each kind of block occurs differs.

Training runs through `examples/speculative_decoding/main.py` with a model's recipe,
`modelopt_recipes/models/*/*/speculative_decoding/solospec.yaml` (see [Recipes](#recipes)).

## Environment

SoloSpec needs `peft` and transformers 5.18, whose decoders take a mask per layer type and whose
recurrent mixers (NemotronH's Mamba, Qwen3.5's Gated DeltaNet) scan a block of rows from a cached
state. Converting refuses an older transformers, and a newer one is not validated, as draft mode
relies on transformers internals. Install `requirements-solospec.txt` (transformers 5.18.x) on top
of ModelOpt instead of `requirements.txt`, which pins an older transformers:

```bash
cd examples/speculative_decoding
pip install -r requirements-solospec.txt
```

NemotronH's Mamba layers run the `mamba-ssm` and `causal-conv1d` kernels when both are installed,
and transformers' slower PyTorch reference otherwise. SoloSpec is validated with both.

## Data

`data.data_path` is a JSONL file, a glob or a directory of `*.jsonl` files. Every completion must
be the base model's own output, token for token, decoded greedily: a window's accepted rows are
those that match the corpus. The completion tokens a record trains on must not be the MASK id
(`solospec_mask_token_id`), which the drafter never proposes (prompts may hold it); training
refuses such a corpus and names the first records that hold it. A corpus whose prompts differ in
chat-template options, such as thinking on for some prompts, must be pre-tokenized. A corpus holds
one kind of record:

- **Pre-tokenized** (recommended): `prompt_ids`, the prompt as fed to the model, and
  `completion_ids`, its greedy continuation, both as the engine returned them; whether the
  completion keeps the stop token that ended it depends on the family (see
  [Preparing the base and the corpus](#preparing-the-base-and-the-corpus)). Other fields are
  ignored.

  ```json
  {"prompt_ids": [10, 25708, ...], "completion_ids": [1010, 11, ...]}
  ```

- **Chat**, as for EAGLE and DFlash: `messages` (or `conversations`) in OpenAI format, ending with
  the assistant response. The prompt is the messages before the last, rendered with the generation
  prompt by the tokenizer's chat template or by the template file `data.chat_template`; the
  completion is the response's content, tokenized. This reproduces the generated tokens only if the
  template and its defaults render the prompt the engine read, and the content is the generated text
  as it was: no reasoning or tool parser, no stripping. The validated NemotronH checkpoint's
  template renders thinking on by default, so a chat corpus generated with thinking off, as its
  recipe's corpus is, needs a `data.chat_template` whose generation prompt ends in
  `<think></think>`. `scripts/server_generate.py` strips responses and, behind a reasoning parser,
  moves the reasoning out of the content, so its output does not qualify. A response with reasoning
  or tool calls is refused; a chat without an assistant response at the end, or without a message
  before it, is not trained on.

  ```json
  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
  ```

`data.max_completion_tokens` (2048 in the NemotronH recipe) caps the completion tokens a record
trains on, and `data.sample_size` keeps only the first records. The corpus loads through
`datasets`, which caches it under `HF_DATASETS_CACHE`; with several nodes, put the cache on a
shared filesystem so that it is built once. The first process builds it while the others wait up to
`training.ddp_timeout` (1800 s in the recipes), which 1.5M pre-tokenized records take about 3
minutes of. Tokenizing chats is much slower: build the cache of a large chat corpus beforehand, with
`load_solospec_records` from `modelopt.torch.speculative.solospec.data` and the same tokenizer and
template.

Each sequence of an update is a draw from the corpus (`LengthWeightedRandomSampler` in
`modelopt.torch.utils.plugins.transformers_dataset`) with probability proportional to its anchor
positions: the completion positions with at least `solospec_min_remaining` tokens left in the
capped completion, none in a record without a prompt. The draw then picks up to
`solospec_windows_per_seq` of them uniformly, so every anchor position is equally likely to start a
window, except in records with fewer of them than `solospec_windows_per_seq`, where each is less
likely. One epoch of draws spans the run's `training.max_steps` updates. Draws and anchors depend
only on the seed (`training.data_seed`, else `training.seed`) and the draw's number, so an update
trains on the same sequences on any number of processes with the same number of sequences per
update.

## Preparing the base and the corpus

Build a recipe's base first and generate the corpus with that base: the completions must be its
own greedy output, and those of another base, even another quantization of the same model, are not.

Qwen3.8-27B and Gemma-4-31B train the published `Qwen/Qwen3.8-27B` and `google/gemma-4-31B-it`.
The other four train bases derived from published checkpoints, as the authors did:

- **Nemotron-3.5-Lightning-30B-A3B, Qwen3.6-35B-A3B and Gemma-4-26B-A4B**: their NVFP4 checkpoint
  (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@cc84af2f`,
  `nvidia/Qwen3.6-35B-A3B-NVFP4@1355db6a`, `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00`) dequantized into
  the layout of the BF16 release (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16@a9904d24`,
  `Qwen/Qwen3.6-35B-A3B@995ad96e`, `google/gemma-4-26B-A4B-it@b2a81a03`). Each quantized weight is
  dequantized in FP32 and rounded once to BF16 (NVFP4: E2M1 value x (FP8 block scale x FP32
  `weight_scale_2`); FP8: value x `weight_scale`), and every other tensor is kept. Where the release
  fuses the experts, their weights are stacked into its tensors, gate rows before up rows in
  `gate_up_proj`. Gemma-4-26B-A4B's NVFP4 checkpoint quantizes only the routed experts, yet the
  stock release cannot stand in for it: the recipe drafts with `solospec_draft_weight_quant: nvfp4`,
  which fake-quantizes linear layers but not fused experts, so only this base gives the draft NVFP4
  experts. `python solospec_tools/dequantize_base.py --base <BF16 release> --quantized <NVFP4
  checkpoint> --output <dir>` builds such a base. It rebuilds NemotronH's validated base value for
  value; Qwen3.6's and Gemma-4-26B's validated bases multiplied the E2M1 value by the block scale
  first, so about 0.1% of their expert values differ from its output by one BF16 rounding step.
- **DiffusionGemma-26B-A4B**: its decoder rewrapped as Gemma-4, which decodes causally. The base
  takes `google/gemma-4-26B-A4B-it@b2a81a03`'s config, tokenizer, processor and every tensor outside
  `model.language_model.`, and each `model.language_model.<k>` from `model.decoder.<k>` of
  `google/diffusiongemma-26B-A4B-it@0f28bc42`; the decoder's `self_conditioning` tensors are
  dropped. SoloSpec refuses the `diffusion_gemma` checkpoint itself, by its model type, so rewrap
  it first: `python solospec_tools/rewrap_diffusiongemma.py --gemma4 <gemma-4-26B-A4B-it>
  --diffusiongemma <diffusiongemma-26B-A4B-it> --output <dir>` rebuilds the validated base tensor
  for tensor.

The recipes' corpora were decoded greedily (temperature 0) from prompts that the base's chat
template rendered with the generation prompt, passed to the engine as token ids; each record holds
`prompt_ids` and `completion_ids` as the engine returned them. `solospec_tools/generate_corpus.py`
generates such a corpus with vLLM, which it needs, one process per GPU, with the thinking fraction
and lengths that the bullets below give per recipe as its flags. Greedy decoding is not
batch-invariant, so a rerun reproduces only some completions token for token, each still the
base's own greedy output.

- **Thinking** is off for NemotronH, Qwen3.8-27B and Gemma-4-26B-A4B, and on for half of the
  prompts of the other three, chosen by a hash of the prompt's messages, so that the choice does
  not depend on how generation is split across processes. With thinking off, NemotronH's and
  Qwen's templates end the prompt in an empty think block, which the records keep.
- **Stop token**: a completion leaves out the stop token that ended it, except on Gemma-4, whose
  completions keep it as their last target. The Gemma-4 corpora stopped at `<turn|>`, `<eos>` or
  `<|tool_response>`; the authors' rollouts stop only at `<turn|>`. A chat record's completion
  never holds the stop token, so write a Gemma-4 corpus pre-tokenized.
- **Lengths**: prompts of 8 to 4096 tokens (10500 for Gemma-4-26B-A4B), and completions of at
  least 128 tokens, generated up to 4096 (NemotronH, Qwen3.8-27B, Gemma-4-26B-A4B) or 8192 (the
  other three); `data.max_completion_tokens` then caps the tokens a record trains on.
- **MASK**: a record whose prompt or completion holds the MASK token is dropped; training refuses
  it only in the completion.

The prompts are drawn with the authors' weights: 5% each from Nemotron-Post-Training-Dataset-v2's
math, code, chat and STEM prompts and 40% each from Nemotron-Cascade-2's non-coding and coding
prompts; for Gemma-4-26B-A4B, 10% each from the same four Nemotron-Post-Training-Dataset-v2 sets,
50% from Nemotron-Cascade-2 and 10% from long SWE prompts. These are draw weights: sources run out
and filters drop records, so a corpus's shares differ. The prompt sets are not shipped.

## Train

```bash
cd examples/speculative_decoding
torchrun --nnodes $NODES --nproc_per_node 4 ... main.py --config <solospec.yaml> \
    model.model_name_or_path=<checkpoint> \
    data.data_path=<corpus> \
    training.output_dir=<run dir> \
    training.gradient_accumulation_steps=<sequences per update in the recipe / processes>
```

`MIXED_PRECISION=no ./launch_train.sh --config <solospec.yaml> ...` works too. SoloSpec refuses
the BF16 autocast that `launch_train.sh` turns on by default; `main.py` checks the training setup
before it loads the base model, so such a launch fails within seconds.

- **Update.** Every process holds the whole BF16 base and trains the FP32 adapter with DDP. An
  update trains world size x `training.per_device_train_batch_size` x
  `training.gradient_accumulation_steps` sequences, 64 or 128 in the recipes; one forward trains a
  process's `per_device_train_batch_size` sequences together. The summed gradient is divided by the
  global number of (window, pass) units. `training.ddp_broadcast_buffers` defaults to false: no
  buffer changes in training, and the NVFP4 draft-weight copies are buffers as large as the weights.
- **Attention.** With SDPA attention, on a GPU with flash attention (sm80 or later), the draft and
  verify passes run packed flash attention on the attention layers it takes (a BF16 or FP16 base,
  head dims of at most 256 and a multiple of 8) and masks on the others, such as Gemma-4's global
  layers.
- **Schedule.** `training.max_steps` is the length of the schedule, a linear warmup over
  `training.warmup_steps` and then a cosine to 0. `training.stop_step` ends a job earlier with a
  checkpoint.
- **Rows.** Every `training.logging_steps` updates (every update in the recipes), the first process
  prints one JSON line, also kept in `trainer_state.json`; SoloSpec removes HF's log printer or
  progress bar, which would print it again, rounded. A row covers the updates since the one before:
  `loss`, `tv`, `ce` and `commit` (committed tokens, i.e. accepted + 1) per (window, pass) unit,
  `units`, per pass `accept<t>`, `commit<t>`, `loss<t>` and `windows<t>`, `sec` (seconds per update)
  and, on GPUs, `mem_gib` (the process's peak allocated memory so far). `grad_norm` (before
  clipping) and `learning_rate` are the last update's.

| Field | Default | Meaning |
|---|---|---|
| `solospec_lora_rank`, `solospec_lora_alpha` | 512, 1024 | adapter on the family's targets (see [Model families](#model-families)) |
| `solospec_init_adapter` | | start from a PEFT adapter, whose rank and alpha replace the two above, with a warning when they differ |
| `solospec_mask_token_id` | | token of the MASK rows, which no completion token a record trains on may be; unset, `main.py` takes the tokenizer's mask token |
| `solospec_block_len`, `solospec_passes`, `solospec_windows_per_seq` | 32, 3, 8 | window geometry |
| `solospec_min_remaining` | 2 | rows a window needs left in its sequence, from 2 (its pending token and a target) to `solospec_block_len` |
| `solospec_carry_topk` | 8 | a carry row embeds the verifier's top k tokens for its position, weighted by their probabilities, renormalized without MASK |
| `solospec_temperature` | 1 | temperature of the drafter's and verifier's distributions in TV (and so EL) and of the carry's probabilities; CE is not tempered |
| `solospec_loss_rows` | online | supervised rows: the accepted ones plus the first rejected one (`online`), or every drafted row (`all`) |
| `solospec_tv_weight`, `solospec_ce_weight` | 2.7, 0.3 | loss weights |
| `solospec_out_k` | 8 | TV and CE on the union of the drafter's and the verifier's top-k tokens; null takes the full vocabulary |
| `solospec_objective` | tv | `el` puts the expected-length loss in place of TV |
| `solospec_tv_pos_decay`, `solospec_ce_pos_decay` | 0, 0 | block row r weighs exp(-gamma * r) in a window's TV and CE means |
| `solospec_pool_windows` | false | pools a pass's TV and CE means over the rows of a forward's windows, as the authors' online trainer pools the blocks of one forward; EL stays per window. The pool spans `training.per_device_train_batch_size` sequences, which a resumed run must keep |
| `solospec_anchor_weight` | 0 | weight of the anchor terms on row 0, the pending token: its TV to the verifier's distribution over that token plus its CE on it (the authors' online trainer: 0.1) |
| `solospec_draft_moe_topk`, `solospec_draft_moe_shared_topk` | | draft-only MoE routing, while the verifier routes as the model does: each token to its top k experts (NemotronH, Gemma-4, Qwen3.5-MoE), or all rows of a block to the same k experts (Qwen3.5-MoE: those of the authors' vote, which weighs the rows' router probabilities 10, 8, 7, ... from row 1 and leaves the pending row out) |
| `solospec_draft_weight_quant` | | `nvfp4` drafts from NVFP4 fake-quantized copies of the decoder's linear weights and the output head, as a drafter served from quantized copies reads them; converting refuses a linear layer whose input width 16 does not divide. Fused MoE experts (3-D parameters: NemotronH's, Qwen3.5-MoE's, Gemma-4's) are read as loaded, so they draft at NVFP4 only from a base whose experts hold NVFP4 values, as Gemma-4-26B-A4B's does (see [Preparing the base and the corpus](#preparing-the-base-and-the-corpus)) |
| `solospec_serving_dt_limit` | true | NemotronH only: drop transformers' Mamba `dt >= time_step_min` clamp, which vLLM and SGLang do not apply; the NemotronH recipe keeps the clamp, as it was validated |
| `solospec_cuda_graphs` | true | on GPU, replay the draft and verify passes from CUDA graphs, captured in the first update, when every attention layer runs packed flash attention (see **Attention** above); on Gemma-4, whose global layers take masks, the passes run eagerly and the setting costs nothing |

`SoloSpecConfig` refuses a value without a meaning: a rank, pass count, window count or top-k below
1, a block of fewer than 2 rows, an alpha or temperature not above 0, a negative weight or decay, or
a `solospec_min_remaining` outside 2 to `solospec_block_len`.

## Checkpoints and output

`<run dir>/checkpoint-N/` holds the adapter, `solospec_run.json` and the Trainer's optimizer,
scheduler, RNG and trainer state, but no copy of the base model. The recipes save one every 500
updates and keep them all, for acceptance-length curves along the run; at rank 512 on NemotronH,
each takes about 3.3 GiB, the FP32 adapter and its two AdamW moments.
`training.save_total_limit: N` keeps only the newest N. `solospec_run.json` records what a resumed
run must share: the corpus's records and lengths, `data.max_completion_tokens`, the sampling seed,
the SoloSpec config, the sequences per update (and `per_device_train_batch_size` with
`solospec_pool_windows`), and the optimizer, schedule and clipping settings.

Restarting with the same `training.output_dir` resumes from the newest complete checkpoint, one
whose `trainer_state.json` (written last) is whole, and skips the draws it trained on, so
`training.ignore_data_skip` is refused. It refuses a checkpoint whose `solospec_run.json` differs
from the recipe and names the settings; a SoloSpec config field that the checkpoint predates counts
as unchanged at its default. The number of processes and `per_device_train_batch_size` (except with
`solospec_pool_windows`), with `gradient_accumulation_steps` keeping the sequences per update,
`stop_step` and `solospec_cuda_graphs` may change between jobs. The logging and saving cadence
comes from the checkpoint; to change it, train into a new output directory.

The drafter in `<run dir>`, and in every checkpoint, is a LoRA adapter in PEFT's file format:
`adapter_config.json`, PEFT's own `LoraConfig` with every field, and `adapter_model.safetensors`,
whose FP32 tensors are named `base_model.model.<module>.lora_{A,B}.weight`, for example
`base_model.model.model.layers.<N>.mixer.<X>_proj.lora_A.weight` on NemotronH. `main.py` loads the
base through `AutoModelForCausalLM`, as `AutoPeftModelForCausalLM` does, and
`base_model_name_or_path` names it as loaded (`model.model_name_or_path`), so on a family that PEFT
accepts, `AutoPeftModelForCausalLM.from_pretrained(<run dir>)` loads the base and the adapter
together; point the field at the published base before sharing an adapter trained from a local copy.
To start from the adapter, set `solospec.solospec_init_adapter` to its directory, which `main.py`
passes to `mtsp.convert(model, [("solospec", {"solospec_init_adapter": <dir>, ...})])`. Stock PEFT
rejects it on NemotronH, because PEFT refuses LoRA on the Mamba `out_proj`. `--dry_run` writes only
the untrained adapter.

## Measuring acceptance length

`solospec_tools/measure_acceptance.py` measures an adapter's acceptance length (AL) by SoloSpec
decoding in PyTorch, one chat at a time. Each step drafts a block with the LoRA on; the verifier
(the LoRA off) keeps the longest prefix of the proposals that it would choose itself and adds its
own next token, which the next block starts from, its other rows carrying the verifier's top-k
distributions as in training. So the completion is the base model's own: its greedy decode at
temperature 0, otherwise a sample of its distribution cut by `--top_k` and `--top_p`, the drafter's
proposals cut alike and accepted by speculative sampling. The script loads the base and the adapter
through the recipe that trained the adapter, so the draft pass routes and quantizes as in training.
The shipped recipes' `tree_head` section makes it decode by trees (see
[below](#tree-decoding-and-the-re-scorer-head)); `--tree_nodes 0` decodes chains:

```bash
CUDA_VISIBLE_DEVICES=0 python solospec_tools/measure_acceptance.py --recipe <recipe> \
    --adapter <run dir or checkpoint> --model <base> --prompts <chats.jsonl> --output_dir <dir> \
    --rank 0 --world_size 4 --max_new_tokens 1024 --tree_nodes 0
python solospec_tools/measure_acceptance.py --summarize <dir>
```

AL is tokens per draft-verify step, the pending token counted in its step. Pooled AL divides all
tokens by all steps, as the authors' tables do; the mean of the chats' AL differs from it. The
decoding is the authors' PyTorch evaluator's, not a server's: two passes per block, a chain of
`solospec_block_len` rows (trees: see below), batch 1, eager, and no speed measured. It differs from
that evaluator in details that real models barely feel: the verifier may choose MASK, as the base
model does, and the carry drops MASK from the top-k after taking it, as training does; at
temperature above 0 the first token is drawn from the cut distribution too; the stop tokens are all
of the generation config's EOS tokens; and the adapter runs in FP32, as trained, where the evaluator
casts it to BF16.

## Tree decoding and the re-scorer head

A recipe's `tree_head` section makes `measure_acceptance.py` decode by trees with `tree_generate`
(`modelopt/torch/speculative/tree_decoding.py`), which drives a block drafter and its verifier
through a `TreeBackend`; `SoloSpecTreeBackend` is SoloSpec's. One draft pass gives each block row a
marginal distribution; the tree's root is the pending token, and a node at depth j offers the top
`candidates` candidates of row j + 1 as its children. A best-first builder pops the best path
score until the tree has `n_nodes` nodes, root included. Stock scores renormalize each row's top
`stock_candidates` log-probs, the same for every parent. Each root-to-leaf branch verifies as one
window of a batch, so recurrent families verify as attention ones do. `--tree_nodes`,
`--tree_candidates` and `--tree_stock_candidates` override these three fields; `--tree_nodes 0`,
or a recipe without the section, decodes chains.

Trees verify by sample-and-match: at every position the verifier commits its own sample, the argmax
of its logits at the temperature, cut by top-k and top-p, plus Gumbel noise keyed by the chat's
seed, the position and the token; a node is accepted if it holds that sample, and at temperature 0
the sample is the greedy token. The completion so does not depend on the trees: trees of any scores
decode the same tokens, and a recorded step replays exactly under any other tree. On GPU the
verifier's numerics depend on the batch of branches, as any batch does, so two trees can still part
at a near-tie sample, which MoE routing makes common; trees therefore compare best by replaying the
same recorded steps.

A parallel drafter gives every parent the same children, ranked by marginals. The re-scorer head,
`TreeHead` (`modelopt/torch/speculative/tree_head.py`), re-scores the drafter's own top candidates
of each row conditioned on the parent: `S[j, s, c]`, the log-probability that the child of the
parent in slot s (its rank in row j, or the root) is candidate c of row j + 1, from the
candidates' and the parent's input embeddings and the drafter's log-probs and final hidden states.
It is the SoloSpec authors' tree re-scorer head, without the inputs particular to their serving
stack, of a few million parameters; at initialization it scores as the drafter does. A trained
head names the kind of drafter (`TreeBackend.name`) whose steps it trained on, and a drafter of
another kind refuses it; that it belongs to the drafter which recorded its steps is not checked.
The section's other fields (`TreeHeadConfig` in `modelopt/torch/speculative/config.py`) set the
head and its training: `train_tree_head.py --recipe <recipe>` takes them, recipe overrides
included, for the flags it is not given, and trains for the recorded tree size and stock
candidates. The shipped recipes set trees of 12 nodes over the top 20 candidates, stock trees of the
top 6, and the head's defaults, as validated on NemotronH. Train the head on steps of the drafter's
own training prompts, decoded at the sampling settings it will serve, then measure:

```bash
# Record tree steps (one process per GPU); a prompt may be a corpus record's templated prompt_ids.
CUDA_VISIBLE_DEVICES=0 python solospec_tools/measure_acceptance.py --recipe <recipe> \
    --adapter <adapter> --prompts <corpus prompts> --output_dir <records> --rank 0 --world_size 4 \
    --temperature 1 --top_p 0.95 --max_new_tokens 2048 --record_topk 64
# Train; the steps of a tenth of the prompts validate.
python solospec_tools/train_tree_head.py --recipe <recipe> --data <records> --output_dir <head>
# Decode other chats with stock trees, then with the head's.
CUDA_VISIBLE_DEVICES=0 python solospec_tools/measure_acceptance.py ... \
    [--tree_head <head>/tree_head.pt]
```

`tools/launcher/examples/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/hf_solospec_tree_head.yaml`
runs the whole pipeline with the ModelOpt launcher, in four single-node tasks: it trains the
drafter with the NemotronH recipe, records tree steps on prompts of its corpus, trains the head and
measures with it.

A recorded step (`TreeStepRecorder`) holds each row's top drafter candidates and final hidden
state, the tree, the verifier's sampled distribution at every node, and the committed tokens after
the root; the first shard saves the input embeddings the head reads. Every node is a target: the
verifier's probabilities of the node's candidate children and of the rest, weighted by the
probability that sample-and-match reaches the node. `train_tree_head.py` minimizes that weighted
cross-entropy with AdamW, warmup and cosine decay, averages the epochs from the second on, and
keeps the average whose trees accept the most tokens on the validation prompts, by exact replay of
their steps. It holds the data in device memory, hidden states included: about 65 KB per step at 11
rows of a 2688-wide model.

The implementation reproduces the reference's tree builder and replay (its trees, ties included),
head, targets and loss, and training loop, as checked against its code and held-out data. It leaves
out the additions of the reference's serving stack; its learning rate decays by steps, not wall
time; it trains on the distribution sample-and-match draws from at the recorded settings, where the
reference uses the verifier's raw distribution at temperature 1; and it validates on one split,
where the reference splits validation in three (early stopping, selection, reporting).

## Model families

SoloSpec knows each model family by its `model_type`, and refuses other models before converting
them. What it knows about a model is the `solospec_spec` section of the model's spec in
`modelopt/torch/models/<model_type>/specs.py`: where the adapter goes and which mixer the recurrent
layers have. Recurrent layers advance their state by replaying their mixer, unless the model's
`modeling_solospec.py` registers its own advance, as NemotronH's does. That file also registers how
the draft pass routes the MoE layers, if the model supports `solospec_draft_moe_topk` or
`solospec_draft_moe_shared_topk`, and the numerics that every forward of the converted model runs
under, such as NemotronH's FP32 Mamba step size, or a warning about kernels SoloSpec is not
validated with, as Qwen3.5's does. List its model type in `_MODELING_MODEL_TYPES` in
`modelopt/torch/speculative/plugins/solospec_families.py`, which imports every
`modeling_solospec.py` (`test_solospec_families.py` fails until it is listed), and register the
behaviour for every model type that shares its `solospec_spec`.

| Family (`model_type`) | Adapter on | MASK | Validated |
|---|---|---|---|
| NemotronH (`nemotron_h`) | attention q/k/v/o, Mamba in/out projections | 18 | Nemotron-3.5-Lightning-30B-A3B, as its NVFP4 checkpoint dequantized to BF16; the BF16 release is not validated |
| Qwen3 (`qwen3`) | attention q/k/v/o | `<\|fim_pad\|>` (151662): the tokenizer has no mask token | Qwen3-8B |
| Qwen3.5 (`qwen3_5`, `qwen3_5_text`) | attention o, Gated DeltaNet out | `<\|fim_pad\|>` (248063) | Qwen3.5-9B, Qwen3.8-27B |
| Qwen3.5-MoE (`qwen3_5_moe`, `qwen3_5_moe_text`) | attention q/k/v/o, Gated DeltaNet in/out projections | `<\|fim_pad\|>` (248063) | Qwen3.6-35B-A3B |
| Gemma-4 (`gemma4`, `gemma4_text`) | attention q/k/v/o | `<mask>` (4), the tokenizer's mask token | Gemma-4-31B, Gemma-4-26B-A4B, DiffusionGemma-26B-A4B |

Qwen3-8B and Qwen3.5-9B were validated on GPU, where the draft pass, run in FP32 with a causal mask
and the adapter off, matched the verifier to within the error of HF's own chunked prefill; the
other checkpoints through their [recipes](#recipes).

Loaded through `AutoModelForCausalLM`, Qwen3.5 and Qwen3.5-MoE checkpoints, which hold a
vision-language model, train as their text-only causal LM (`qwen3_5_text`, `qwen3_5_moe_text`),
and Gemma-4 checkpoints as their vision-language model. The saved adapter therefore names the
decoder layers as the SoloSpec authors' adapters do: `model.layers.<N>`, or
`model.language_model.layers.<N>` on Gemma-4. An adapter in the other layout, such as one trained
on a Qwen3.5 checkpoint's vision-language class, still loads as `solospec_init_adapter` or when its
run resumes; PEFT and the authors' evaluation harness would load it as an all-zero LoRA with only a
warning, so rename the decoder prefix of its keys for them (`model.language_model.layers.` to
`model.layers.`).

## Recipes

The recipes follow the SoloSpec authors' runs, and each header says what it leaves out. Each
recipe was validated by training it, or an earlier version of it, and measuring its adapter's
acceptance length next to that of the authors' adapter, in the authors' PyTorch evaluation
harnesses, which are not shipped; `measure_acceptance.py` decodes as they do (see
[Measuring acceptance length](#measuring-acceptance-length)). The recipes' main settings:

| | Nemotron-3.5-Lightning-30B-A3B | Qwen3.8-27B | Qwen3.6-35B-A3B | Gemma-4-31B | Gemma-4-26B-A4B | DiffusionGemma-26B-A4B |
|---|---|---|---|---|---|---|
| LoRA rank, alpha | 512, 1024 | 512, 1024 | 512, 1024 | 128, 256 | 512, 1024 | 128, 256 |
| `solospec_out_k` | 8 | null | null | null | null | null |
| `solospec_objective` | tv | tv | el | tv | tv | tv |
| TV, CE position decay | 0, 0 | 0.043, 0.043 | 0, 0.043 | 0.043, 0.043 | 0, 0 | 0.043, 0.043 |
| Draft pass | | | shared top 8 experts | | top 4 experts, NVFP4 weights | |
| Windows per sequence | 8 | 8 | 8 | 4 | 8 | 8 |
| Sequences per update | 64 | 64 | 128 | 128 | 64 | 64 |
| `data.max_completion_tokens` | 2048 | 4096 | 8192 | 6144 | 4096 | 8192 |
| `training.max_steps` | 50000 | 50000 | 30000 | 30000 | 20000 | 30000 |
| Learning rate | 1e-4, 20 warmup updates | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 3e-5 |
| Peak `mem_gib` | 71 | 90 | 92 | 239 | 191 | 153 |

The validated runs trained one sequence per GB300 GPU (288 GB), with packed flash attention and CUDA
graphs where the model takes them; the last row is the largest `mem_gib` each run logged. As
written, the five recipes other than NemotronH's need more than an 80 GB GPU, and NemotronH's is not
validated on one. Fewer windows per sequence, with proportionally more sequences per update, lower
peak memory, as Gemma-4-31B's recipe does; the other recipes are not validated that way. Launch
Gemma-4-31B's recipe with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, the setting it was
validated with and the authors' too. Without it, fragmentation ran a GB300 out of memory at the
authors' 8192 completion tokens; with it, 8192 still ran out on the longest records, hence the
recipe's 6144.

## Limitations

- The families above, loaded as transformers' own classes (`trust_remote_code: false`) without hub
  kernels (`use_kernels`), with full- and sliding-window attention, recurrent (NemotronH's Mamba,
  Qwen3.5's Gated DeltaNet), MoE and MLP layers, and SDPA or eager attention only, as a draft takes
  an arbitrary mask. A sliding window must be at least `solospec_block_len`. Per-layer embeddings
  and K/V shared across layers (as on Gemma-4 E2B and E4B) are refused, and so is bidirectional
  attention over text (`use_bidirectional_attention: all`); Gemma-4's `vision` keeps text causal.
- Qwen3.5 and Qwen3.5-MoE are validated with transformers' torch reference of the gated delta rule,
  which transformers warns is slower, and with `causal-conv1d`'s kernel for the short convolution.
  With `fla-core` installed (it holds flash-linear-attention's kernels), transformers runs those
  kernels instead, which are faster but not yet validated for SoloSpec; converting such a model
  warns.
- No attention dropout, which would make the verifier's passes random: a model whose
  `attention_dropout` is above 0 is refused; load it with `attention_dropout: 0` in
  `model.config_overrides`.
- DDP only, one GPU per process: no FSDP, DeepSpeed (also when the accelerate config turns them on)
  or context parallelism, and no gradient checkpointing, `torch.compile`, autocast or NEFTune.
