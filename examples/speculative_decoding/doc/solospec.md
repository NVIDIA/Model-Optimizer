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

Training runs through `examples/speculative_decoding/main.py` with the recipe
`modelopt_recipes/models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/speculative_decoding/solospec.yaml`.

## Environment

SoloSpec needs `peft` and transformers 5.18 or newer. Draft mode uses per-layer-type masks
and scans a block of rows from cached recurrent state (NemotronH's Mamba or Qwen3.5's Gated
DeltaNet). Install ModelOpt with its `hf` extra and `requirements-solospec.txt` together.
The resolver then applies ModelOpt's transformers upper bound.

```bash
cd examples/speculative_decoding
pip install 'nvidia-modelopt[hf]' -r requirements-solospec.txt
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
  [Model families](#model-families)). Other fields are ignored.

  ```json
  {"prompt_ids": [10, 25708, ...], "completion_ids": [1010, 11, ...]}
  ```

- **Chat**, as for EAGLE and DFlash: `messages` (or `conversations`) in OpenAI format, ending with
  the assistant response. The prompt is the messages before the last, rendered with the generation
  prompt by the tokenizer's chat template or by the template file `data.chat_template`; the
  completion is the response's content, tokenized. This reproduces the generated tokens only if the
  template and its defaults render the prompt the engine read, and the content is the generated text
  as it was: no reasoning or tool parser, no stripping. The validated NemotronH checkpoint's
  template renders thinking on by default, so a chat corpus generated with thinking off, as the
  recipe's corpus is, needs a `data.chat_template` whose generation prompt ends in
  `<think></think>`. `scripts/server_generate.py` strips responses and, behind a reasoning parser,
  moves the reasoning out of the content, so its output does not qualify. A response with reasoning
  or tool calls is refused; a chat without an assistant response at the end, or without a message
  before it, is not trained on.

  ```json
  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
  ```

`data.max_completion_tokens` (2048 in the recipe) caps the completion tokens a record trains on,
and `data.sample_size` keeps only the first records. The corpus loads through `datasets`, which
caches it under `HF_DATASETS_CACHE`; with several nodes, put the cache on a shared filesystem so
that it is built once. The first process builds it while the others wait up to
`training.ddp_timeout` (1800 s in the recipe), which 1.5M pre-tokenized records take about 3
minutes of. Tokenizing chats is much slower: build the cache of a large chat corpus beforehand, with
`load_solospec_records` from `modelopt.torch.speculative.solospec.data` and the same tokenizer and
template.

SoloSpec always draws training sequences with `LengthWeightedRandomSampler` in
`modelopt.torch.utils.plugins.transformers_dataset`, regardless of `training.train_sampling_strategy`.
The draw probability of each record is proportional to its anchor positions: the completion positions with at least `solospec_min_remaining` tokens left in the
capped completion, none in a record without a prompt. The draw then picks up to
`solospec_windows_per_seq` of them uniformly, so every anchor position is equally likely to start a
window, except in records with fewer of them than `solospec_windows_per_seq`, where each is less
likely. One epoch of draws spans the run's `training.max_steps` updates. Draws and anchors depend
only on the seed (`training.data_seed`, else `training.seed`) and the draw's number, so an update
trains on the same sequences on any number of processes with the same number of sequences per
update.

## Train

```bash
cd examples/speculative_decoding
torchrun --nnodes $NODES --nproc_per_node 4 ... main.py --config <solospec.yaml> \
    model.model_name_or_path=<checkpoint> \
    data.data_path=<corpus> \
    training.output_dir=<run dir> training.gradient_accumulation_steps=<64 / processes>
```

`MIXED_PRECISION=no ./launch_train.sh --config <solospec.yaml> ...` works too. SoloSpec refuses
the BF16 autocast that `launch_train.sh` turns on by default; `main.py` checks the training setup
before it loads the base model, so such a launch fails within seconds.

- **Update.** Every process holds the whole BF16 base and trains the FP32 adapter with DDP. An
  update trains world size x `training.per_device_train_batch_size` x
  `training.gradient_accumulation_steps` sequences, 64 in the recipe's setup; one forward trains a
  process's `per_device_train_batch_size` sequences together. The summed gradient is divided by the
  global number of (window, pass) units. `training.ddp_broadcast_buffers` defaults to false: no
  buffer changes in training, and the NVFP4 draft-weight copies are buffers as large as the weights.
- **Schedule.** `training.max_steps` is the length of the schedule, a linear warmup over
  `training.warmup_steps` and then a cosine to 0. `training.stop_step` ends a job earlier with a
  checkpoint.
- **Rows.** Every `training.logging_steps` updates (every update in the recipe), the first process
  prints one JSON line, also kept in `trainer_state.json`; SoloSpec removes HF's log printer or
  progress bar, which would print it again, rounded. A row covers the updates since the one before:
  `loss`, `tv`, `ce` and `commit` (committed tokens, i.e. accepted + 1) per (window, pass) unit,
  `units`, per pass `accept<t>`, `commit<t>`, `loss<t>` and `windows<t>`, `sec` (seconds per update)
  and, on GPUs, `mem_gib` (the process's peak allocated memory so far). `grad_norm` (before
  clipping) and `learning_rate` are the last update's.

| Field | Recipe | Meaning |
|---|---|---|
| `solospec_lora_rank`, `solospec_lora_alpha` | 512, 1024 | adapter on the family's targets (see [Model families](#model-families)) |
| `solospec_init_adapter` | | start from a PEFT adapter, whose rank and alpha replace the two above, with a warning when they differ |
| `solospec_mask_token_id` | 18 | token of the MASK rows, which no completion token a record trains on may be; unset, `main.py` takes the tokenizer's mask token |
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
| `solospec_draft_weight_quant` | | `nvfp4` drafts from NVFP4 fake-quantized copies of the decoder's linear weights and the output head, as a drafter served from quantized copies reads them; converting refuses a linear layer whose input width 16 does not divide. Fused MoE experts (3-D parameters, such as NemotronH's) are read as loaded, so they draft at NVFP4 only from a base whose experts hold NVFP4 values, such as a dequantized NVFP4 checkpoint |
| `solospec_serving_dt_limit` | false | NemotronH only: true (the default) drops transformers' Mamba `dt >= time_step_min` clamp, which vLLM and SGLang do not apply |

`SoloSpecConfig` refuses a value without a meaning: a rank, pass count, window count or top-k below
1, a block of fewer than 2 rows, an alpha or temperature not above 0, a negative weight or decay, or
a `solospec_min_remaining` outside 2 to `solospec_block_len`.

## Checkpoints and output

`<run dir>/checkpoint-N/` holds the adapter, `solospec_run.json` and the Trainer's optimizer,
scheduler, RNG and trainer state, but no copy of the base model. The recipe saves one every 500
updates and keeps them all, for acceptance-length curves along the run; at rank 512 on NemotronH,
each takes about 3.3 GiB, the FP32 adapter and its two AdamW moments.
`training.save_total_limit: N` keeps only the newest N. `solospec_run.json` records what a resumed
run must share: a corpus fingerprint, `data.max_completion_tokens`, the sampling seed, the
SoloSpec config, the sequences per update (and `per_device_train_batch_size` with
`solospec_pool_windows`), and the optimizer, schedule and clipping settings. The fingerprint checks
each record's prompt and completion lengths in order and the token IDs in the first and last 256
records. Same-length token edits outside those records can pass the check. Reuse the original
corpus when resuming.

Restarting with the same `training.output_dir` resumes from the newest complete checkpoint, one
whose `trainer_state.json` (written last) is whole, and skips the draws it trained on, so
`training.ignore_data_skip` is refused. It refuses a checkpoint whose `solospec_run.json` differs
from the recipe and names the settings that differ. Resume using the same base model weights.
The number of processes and `per_device_train_batch_size` (except with `solospec_pool_windows`), with
`gradient_accumulation_steps` keeping the sequences per update, and `stop_step` may change between
jobs. The logging and saving cadence comes from the checkpoint; to change it, train into a new
output directory. For development checkpoints written with an earlier fingerprint format, use
`solospec.solospec_init_adapter` to start a new run from the saved weights.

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
the untrained adapter and requires an output directory without a training run.

## Model families

SoloSpec knows each model family by its `model_type`, and refuses other models before converting
them. What it knows about a model is the `solospec_spec` section of the model's spec in
`modelopt/torch/models/<model_type>/specs.py`: where the adapter goes and which mixer the recurrent
layers have. Recurrent layers advance their state by replaying their mixer, unless the model's
`modeling_solospec.py` registers its own advance, as NemotronH's does. That file also registers how
the draft pass routes the MoE layers, if the model supports `solospec_draft_moe_topk` or
`solospec_draft_moe_shared_topk`, and the numerics that every forward of the converted model runs
under, such as NemotronH's FP32 Mamba step size. List its model type in `_MODELING_MODEL_TYPES` in
`modelopt/torch/speculative/plugins/solospec_families.py`, which imports every
`modeling_solospec.py` (`test_solospec_families.py` fails until it is listed), and register the
behaviour for every model type that shares its `solospec_spec`.

| Family (`model_type`) | Adapter on | MASK | Validated |
|---|---|---|---|
| NemotronH (`nemotron_h`) | attention q/k/v/o, Mamba in/out projections | 18 | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@cc84af2f` dequantized to BF16, with the recipe above; the BF16 release is not validated |
| Qwen3 (`qwen3`) | attention q/k/v/o | `<\|fim_pad\|>` (151662): the tokenizer has no mask token | |
| Qwen3.5 (`qwen3_5`, `qwen3_5_text`) | attention o, Gated DeltaNet out | `<\|fim_pad\|>` (248063) | |
| Qwen3.5-MoE (`qwen3_5_moe`, `qwen3_5_moe_text`) | attention q/k/v/o, Gated DeltaNet in/out projections | `<\|fim_pad\|>` (248063) | |
| Gemma-4 (`gemma4`, `gemma4_text`) | attention q/k/v/o | `<mask>` (4), the tokenizer's mask token | |

A corpus must render prompts as its generation did: Qwen3, Qwen3.5 and Qwen3.5-MoE generated with
`enable_thinking=False` read an empty think block after the generation prompt, which pre-tokenized
records keep. Pre-tokenized completions leave out the stop token that ended them, except on
Gemma-4, whose completions keep it as their last token: a target like the others, unless
`data.max_completion_tokens` cuts the completion. A chat record's completion never holds the stop
token, so write a Gemma-4 corpus pre-tokenized to train on it. Qwen3.5 and Qwen3.5-MoE checkpoints
train as their text-only causal LM (`qwen3_5_text`, `qwen3_5_moe_text`), the class
`AutoModelForCausalLM` loads; Gemma-4 checkpoints load as the vision-language class it gives them,
with the adapter in the language model.

## Limitations

- The families above, loaded as transformers' own classes (`trust_remote_code: false`) without hub
  kernels (`use_kernels`), with full- and sliding-window attention, recurrent (NemotronH's Mamba,
  Qwen3.5's Gated DeltaNet), MoE and MLP layers, and SDPA or eager attention only, as a draft takes
  an arbitrary mask. A sliding window must be at least `solospec_block_len`. Per-layer embeddings
  and K/V shared across layers (as on Gemma-4 E2B and E4B) are refused, and so is bidirectional
  attention over text (`use_bidirectional_attention: all`); Gemma-4's `vision` keeps text causal.
- Qwen3.5 and Qwen3.5-MoE are validated with transformers' torch reference of their Gated DeltaNet
  layers. With `flash-linear-attention` installed, transformers runs its kernels instead, which are
  faster but not yet validated for SoloSpec.
- No attention dropout, which would make the verifier's passes random: a model whose
  `attention_dropout` is above 0 is refused; load it with `attention_dropout: 0` in
  `model.config_overrides`.
- DDP only, one GPU per process: no FSDP, DeepSpeed (also when the accelerate config turns them on)
  or context parallelism, and no gradient checkpointing, `torch.compile`, autocast or NEFTune.
