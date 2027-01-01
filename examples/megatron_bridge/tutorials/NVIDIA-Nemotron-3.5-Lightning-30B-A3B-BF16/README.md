# Nemotron-3.5-Lightning-30B-A3B: Prune + Distill

Compress [NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) (31.6B total / 3.6B active) to a **22.3B total / 3.0B active** student with Minitron structured pruning, then recover accuracy with Megatron-Bridge knowledge distillation (100B tokens). This document covers:

1. **[Pruning](#1-pruning)**: Minitron pruning with `prune_minitron.py`
2. **[Evaluating the teacher and the pruned model](#2-evaluating-the-teacher-and-the-pruned-model)**
3. **[Data Preparation](#3-data-preparation)**: tokenizing the distillation blend from [data_blend.yaml](data_blend.yaml)
4. **[Distillation](#4-distillation)**: 80B tokens at 8K, then 20B tokens at 32K, with `distill.py`
5. **[Export](#5-export)**: Megatron checkpoints to Hugging Face
6. **[Evaluation](#6-evaluation)**: NeMo Evaluator with [nemo_evaluator.yaml](nemo_evaluator.yaml)

The studies behind each choice (calibration data, KD loss, sequence-length schedule, data blend, learning rate and batch size) are in [ABLATIONS.md](ABLATIONS.md). To quantize the distilled model, use the generic [PTQ](../../README.md#post-training-quantization) and [QAD](../../README.md#quantization-aware-distillation-qad) flows of the Megatron-Bridge example; we have not validated a quantization recipe for it.

## Results

All models are served and evaluated with the same [setup](#6-evaluation). Values are `mean ± SE` across in-run repeats.

| Model | MMLU-Pro | GPQA Diamond | SciCode (Subtask, test) | AA-LCR |
| --- | --- | --- | --- | --- |
| Nemotron-3.5-Lightning-30B-A3B (model card) | 81.94 | 75.44 | 32.60 | 52.00 |
| Nemotron-3.5-Lightning-30B-A3B (ours, 31.6B/A3.6B) | 81.64 ± 0.07 | 74.27 ± 0.52 | 33.77 ± 0.73 | 58.19 ± 1.16 |
| Pruned 22.3B/A3.0B, no distillation<sup>1</sup> | 45.85 | 21.59 | 4.65 ± 0.54 | – |
| Distilled, end of phase 1 (80B tokens @ 8K)<sup>2</sup> | 79.33 | 70.74 ± 0.36 | 32.86 ± 0.83 | 46.62 ± 1.26 |
| **Distilled, end of phase 2 (+20B tokens @ 32K)** | **79.43** | **72.29 ± 0.44** | **34.33 ± 0.62** | **54.75 ± 1.34** |

| Model | IFBench (prompt-loose) | AA-Omniscience (accuracy) | tau3-bench Banking |
| --- | --- | --- | --- |
| Nemotron-3.5-Lightning-30B-A3B (model card) | 71.88 | 17.50 | 9.28 |
| Nemotron-3.5-Lightning-30B-A3B (ours) | 70.42 ± 0.75 | 17.88 ± 0.32 | 9.99 ± 0.40 |
| Distilled, end of phase 1 (80B tokens @ 8K) | 66.75 ± 0.70 | 13.78 ± 0.25 | 7.35 ± 0.36 |
| **Distilled, end of phase 2 (+20B tokens @ 32K)** | **67.38 ± 0.83** | **14.25 ± 0.26** | **7.73 ± 0.58** |

Both distilled rows use the full datasets and repeat counts in [Section 6](#6-evaluation). The teacher differs only in MMLU-Pro ×2.

<sup>1</sup> The exact checkpoint from Section 1 that phase 1 starts from. A lighter profile than Section 6, for speed: MMLU-Pro on a fixed random 2,000-question subset, GPQA ×8; SciCode as in Section 6. 24% (MMLU-Pro) and 46% (GPQA) of its generations loop until the 98,304-token cap, and GPQA is below chance. AA-LCR has no score: the model never ends its reasoning, so no answer reaches the judge.

<sup>2</sup> See [ABLATIONS.md](ABLATIONS.md#final-recipe) for the learning curve, with checkpoints every 5–30B tokens and the choice of data blend.

> [!NOTE]
> Our teacher numbers are within 1.5 points of the model card except AA-LCR (+6.2). The card uses the NeMo Gym harness; we use NeMo Skills tasks through NeMo Evaluator, so compare models only within one setup.

**Compute.** Pruning takes about 20 minutes on one 4× GB300 node. Distillation ran on 96 GB300 nodes (384 GPUs). Measured on 8 nodes, phase 1 trains at about 16.2K tokens/s/GPU and phase 2 at about 12.5K, so 100B tokens take roughly 1,800 GB300 GPU-hours plus startup and validation. On 96 nodes we measured about 13.1K tokens/s/GPU in phase 1 and 9.3K in phase 2. The final run took 5.1 h (phase 1) + 1.9 h (phase 2) of wall-clock including startup, validation and HF export, about 2,700 GB300 GPU-hours.

**Throughput.** vLLM 0.28.0 on one GB300 GPU, BF16, output tokens/s ([command](#5-export)). Each model runs its fastest MoE kernel: FlashInfer TRT-LLM (vLLM's default) for the teacher and FlashInfer CUTLASS for the distilled model, since the default kernel crashes on the pruned shapes. The distilled model needs 41.6 GiB for weights, against 60.8 GiB for the teacher.

| GPU memory for vLLM | Input / output tokens | Requests (max concurrent) | Teacher | Distilled | Speedup |
| --- | --- | --- | --- | --- | --- |
| 80 GB | 1,024 / 8,192 | 300 (768) | 7,897 | 15,505 | **1.96×** |
| 80 GB | 8,192 / 1,024 | 500 (768) | 4,762 | 7,337 | **1.54×** |
| 80 GB | 32,768 / 1,024 | 300 (768) | 1,857 | 2,707 | **1.46×** |
| Full GB300 (~250 GiB) | 1,024 / 1,024 | 512 (64) | 6,037 | 7,061 | 1.17× |
| Full GB300 (~250 GiB) | 32,768 / 1,024 | 1,000 (1,024) | 3,537 | 3,615 | 1.02× |

The gain comes from memory. With 80 GB, as on an H100, the teacher's weights leave 10 GiB for the KV cache and Mamba state, against 27 GiB for the distilled model, so the distilled model keeps more requests in flight and is 1.5–2.0× faster. These rows cap vLLM on a GB300 with `--gpu-memory-utilization 0.27` (74.7 GiB) and `--max-num-seqs 768`, the most the teacher's Mamba state allows at that size; the compute is still a GB300's. With a full GB300 the teacher has enough room for the KV cache, so only the 17% fewer active parameters remain: up to 1.17× at moderate concurrency and about even at 32K input. At 8 concurrent requests the two are about even, since width pruning keeps all 52 layers.

**Output length.** The rows above fix the output length, but the distilled model writes somewhat longer answers on reasoning tasks. On the evaluation questions in [Results](#results), it generates 1.13× the teacher's tokens on MMLU-Pro, 1.11× on GPQA, 1.46× on SciCode, 1.14× on IFBench, 1.15× on tau3-bench, 1.01× on AA-Omniscience and 0.90× on AA-LCR. It hits the 98,304-token cap about as rarely as the teacher (at most 3% of answers, on IFBench). Per task, divide the speedups above by about 1.1–1.5 on reasoning-heavy work: 1.96× becomes about 1.8× on GPQA-like prompts.

---

## Steps to Reproduce

**Environment:** container `nvcr.io/nvidia/nemo:26.12` on GB300 (4 GPUs per node, aarch64), with this repository mounted at `/opt/Model-Optimizer` as in the [Megatron-Bridge README](../../README.md#pre-requisites). `nemo:26.12` has no vLLM: serve and evaluate in a vLLM environment. Evaluation uses `nemo-evaluator-launcher` 0.2.6 and vLLM 0.28.0.

The commands use these placeholders:

```bash
export WORKDIR=/path/to/shared/workdir   # visible from every node
export TEACHER=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
```

### 1. Pruning

Prune the teacher to 3.0B active parameters. The output is a pruned Hugging Face checkpoint, the student for distillation.

Run on **1 node with 4× GB300** (about 20 minutes).

```bash
torchrun --nproc_per_node 4 /opt/Model-Optimizer/examples/megatron_bridge/prune_minitron.py \
    --hf_model_name_or_path ${TEACHER} \
    --trust_remote_code \
    --pp_size 4 \
    --calib_num_samples 1024 \
    --seq_length 4096 \
    --calib_batch_size 8 \
    --prune_target_active_params 3e9 \
    --prune_target_params 24e9 \
    --prune_score_func mmlu_10pct_bs32 \
    --max_width_pruning 0.30 \
    --max_depth_pruning 0.15 \
    --hparams_to_skip num_attention_heads \
    --top_k 10 \
    --output_hf_path ${WORKDIR}/Lightning-Pruned-22B-A3B
```

**Calibration data:** the default, [`nemotron-post-training-dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2), 1,024 samples × 4,096 tokens (both defaults, shown for clarity). The loader shuffles each split with a fixed seed, truncates documents to four rows (16K tokens here), and packs each source into its own rows. Our run used an earlier version of the loader that skipped longer documents instead of truncating them. Several diverse calibration mixes tied with this default after a short KD, so the tutorial keeps it ([ABLATIONS.md](ABLATIONS.md#pruning-calibration-dataset-samples-seq-length)).

Non-default arguments:

- `--pp_size 4`: one pipeline stage per GPU. On 8-GPU nodes use `torchrun --nproc_per_node 8` with `--pp_size 8 --num_layers_in_first_pipeline_stage 5 --num_layers_in_last_pipeline_stage 5` (52 layers).
- `--calib_batch_size 8` (default 1): faster calibration.
- `--prune_target_active_params 3e9`: the main constraint for an MoE model. `--prune_target_params 24e9` only caps the total.
- `--prune_score_func mmlu_10pct_bs32` (default `mmlu_10pct_bs1`): faster candidate scoring.
- `--max_width_pruning 0.30 --max_depth_pruning 0.15` (defaults 0.40 / 0.20) and `--hparams_to_skip num_attention_heads`: a narrower search space than the defaults, so no candidate removes more than 30% of any width or 15% of the layers.

The pruned checkpoint has no MTP head: `prune_minitron.py` drops MTP. Autoregressive inference is unaffected.

<details>
<summary>Pruning log: search space, top 10 candidates and best subnet (click to expand)</summary>

```text
                   (≤30% width / ≤15% depth pruning)
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Hyperparameter                      ┃ Choices                        ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ num_layers                          │ [46, 48, 50, 52]               │
│ hidden_size                         │ [2048, 2304, 2560, 2688]       │
│ mamba_num_heads                     │ [48, 56, 64]                   │
│ mamba_head_dim                      │ [48, 56, 64]                   │
│ num_moe_experts                     │ [96, 104, 112, 120, 128]       │
│ moe_ffn_hidden_size                 │ [1536, 1792, 1856]             │
│ moe_shared_expert_intermediate_size │ [2816, 3072, 3328, 3584, 3712] │
├─────────────────────────────────────┼────────────────────────────────┤
│ Search space size                   │ 10800                          │
└─────────────────────────────────────┴────────────────────────────────┘

┏━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┓
┃  # ┃ export_config                                                                                                         ┃ active_params ┃ params ┃  score ┃
┡━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━┩
│  1 │ {'num_layers': 46, 'hidden_size': 2688, 'mamba_num_heads': 56, 'mamba_head_dim': 56, 'num_moe_experts': 96,           │         3.00B │ 21.21B │ 0.4322 │
│    │ 'moe_ffn_hidden_size': 1792, 'moe_shared_expert_intermediate_size': 3072}                                             │               │        │        │
│  2 │ {'num_layers': 52, 'hidden_size': 2688, 'mamba_num_heads': 56, 'mamba_head_dim': 48, 'num_moe_experts': 96,           │         3.00B │ 20.09B │ 0.2664 │
│    │ 'moe_ffn_hidden_size': 1536, 'moe_shared_expert_intermediate_size': 3072}                                             │               │        │        │
│  3 │ {'num_layers': 52, 'hidden_size': 2688, 'mamba_num_heads': 48, 'mamba_head_dim': 56, 'num_moe_experts': 104,          │         3.00B │ 21.61B │ 0.2448 │
│    │ 'moe_ffn_hidden_size': 1536, 'moe_shared_expert_intermediate_size': 3072}                                             │               │        │        │
│  4 │ {'num_layers': 52, 'hidden_size': 2560, 'mamba_num_heads': 48, 'mamba_head_dim': 64, 'num_moe_experts': 96,           │         3.00B │ 19.28B │ 0.4427 │
│    │ 'moe_ffn_hidden_size': 1536, 'moe_shared_expert_intermediate_size': 3712}                                             │               │        │        │
│  5 │ {'num_layers': 52, 'hidden_size': 2304, 'mamba_num_heads': 64, 'mamba_head_dim': 64, 'num_moe_experts': 104,          │         3.00B │ 22.28B │ 0.5811 │
│    │ 'moe_ffn_hidden_size': 1856, 'moe_shared_expert_intermediate_size': 3072}                                             │               │        │        │
│  6 │ {'num_layers': 52, 'hidden_size': 2560, 'mamba_num_heads': 48, 'mamba_head_dim': 48, 'num_moe_experts': 96,           │         3.00B │ 21.99B │ 0.2490 │
│    │ 'moe_ffn_hidden_size': 1792, 'moe_shared_expert_intermediate_size': 3328}                                             │               │        │        │
│  7 │ {'num_layers': 48, 'hidden_size': 2560, 'mamba_num_heads': 56, 'mamba_head_dim': 56, 'num_moe_experts': 104,          │         3.00B │ 23.68B │ 0.4699 │
│    │ 'moe_ffn_hidden_size': 1792, 'moe_shared_expert_intermediate_size': 3072}                                             │               │        │        │
│  8 │ {'num_layers': 52, 'hidden_size': 2688, 'mamba_num_heads': 48, 'mamba_head_dim': 56, 'num_moe_experts': 96,           │         3.00B │ 20.09B │ 0.2706 │
│    │ 'moe_ffn_hidden_size': 1536, 'moe_shared_expert_intermediate_size': 3072}                                             │               │        │        │
│  9 │ {'num_layers': 52, 'hidden_size': 2304, 'mamba_num_heads': 64, 'mamba_head_dim': 64, 'num_moe_experts': 96,           │         3.00B │ 20.70B │ 0.5769 │
│    │ 'moe_ffn_hidden_size': 1856, 'moe_shared_expert_intermediate_size': 3072}                                             │               │        │        │
│ 10 │ {'num_layers': 50, 'hidden_size': 2560, 'mamba_num_heads': 48, 'mamba_head_dim': 48, 'num_moe_experts': 104,          │         3.00B │ 23.68B │ 0.2483 │
│    │ 'moe_ffn_hidden_size': 1792, 'moe_shared_expert_intermediate_size': 3712}                                             │               │        │        │
└────┴───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┴───────────────┴────────┴────────┘

╭──────────────────────────────────────────────────────────────────────── Best Subnet ─────────────────────────────────────────────────────────────────────────╮
│ export_config  {'num_layers': 52, 'hidden_size': 2304, 'mamba_num_heads': 64, 'mamba_head_dim': 64, 'num_moe_experts': 104, 'moe_ffn_hidden_size': 1856,     │
│                'moe_shared_expert_intermediate_size': 3072}                                                                                                  │
│ active_params  3.00B                                                                                                                                         │
│ params         22.28B                                                                                                                                        │
│ score          0.5811                                                                                                                                        │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
```

</details>

Every calibration setting we tried picked this same architecture. The pruning-log MMLU score is useful for choosing among candidates within one run, but not for comparing calibration datasets: for that, compare the iteration-0 KD loss (`distill.py --validate_only`) and then a short KD ([ABLATIONS.md](ABLATIONS.md#how-well-do-the-cheap-signals-predict-the-post-kd-result)).

---

### 2. Evaluating the teacher and the pruned model

Evaluate the teacher (`CKPT` = a local copy of `${TEACHER}`) and the pruned checkpoint (`CKPT=${WORKDIR}/Lightning-Pruned-22B-A3B`) with [nemo_evaluator.yaml](nemo_evaluator.yaml), as described in [Section 6](#6-evaluation). Two settings exist for the pruned model:

- `--moe-backend triton`, passed as a launch override (`-o "deployment.extra_args='--moe-backend triton'"`): vLLM's default MoE kernel, FlashInfer TRT-LLM, crashes with an illegal memory access on the pruned expert shapes. FlashInfer CUTLASS (`--moe-backend flashinfer_cutlass`) also works and is faster ([Throughput](#results)); our evaluations used Triton for every model, including the teacher. The yaml keeps vLLM's default so it can be reused for pruned variants the default kernel supports.
- `max_new_tokens: 98304`: without distillation about a third of the generations loop until they hit the cap, so evals are slow (tens of thousands of tokens per sample) and near chance. Uncapped, they run to the 262K context.

Neither setting moves the teacher's scores. For a quick pre-distillation check, run GPQA with 4 repeats (`-o evaluation.tasks.1.nemo_evaluator_config.config.params.extra.num_repeats=4`) and skip SciCode and AA-LCR.

---

### 3. Data Preparation

The blend in [data_blend.yaml](data_blend.yaml) is 30% pretraining-style text and 70% post-training data: math, code, science, instruction following, tool calling and agents. It uses the newer Math-v4, Science-v2, Instruction-Following-Chat-v4 and Agentic-v4 datasets, which beat their older Nemotron 3 counterparts on all four benchmarks in a 5B-token study, plus two agentic sources from full 100B-token runs ([ABLATIONS.md](ABLATIONS.md#data-blend)). Several sources have fewer unique tokens than a 100B run draws, so the weights sum to 100 and each is the billions of tokens the source contributes, chosen so no source repeats more than about 3 epochs (the small syn_mcq about 4).

| Dataset | Weight | Unique tokens (our run) | Epochs in 100B |
| --- | --- | --- | --- |
| Nemotron-Pretraining-SFT-v1 / General (10M docs) | 15 | 16B | 0.9 |
| Nemotron-Pretraining-SFT-v1 / Code (10M docs) | 5 | 7B | 0.7 |
| Nemotron-Pretraining-SFT-v1 / MATH (10M docs) | 10 | 13B | 0.8 |
| Nemotron-SFT-Math-v4 | 18 | 6.7B | 2.7 |
| Nemotron-SFT-Competitive-Programming-v2 / python_00 | 12 | 7B | 1.7 |
| Nemotron-SFT-Competitive-Programming-v2 / cpp_00 | 6 | 7B | 0.9 |
| Nemotron-SFT-Science-v2 / rqa | 3 | 3.0B | 1.0 |
| Nemotron-SFT-Science-v2 / so | 6.5 | 3.8B | 1.7 |
| Nemotron-SFT-Science-v2 / syn_mcq | 0.5 | 0.13B | 3.8 |
| Nemotron-SFT-Science-v2 / vendor | 1 | 1.0B | 1.0 |
| Nemotron-SFT-Instruction-Following-Chat-v4 / chat | 5 | 3.0B | 1.7 |
| Nemotron-SFT-Instruction-Following-Chat-v4 / multi_turn | 3 | 2.0B | 1.5 |
| Nemotron-SFT-Agentic-v4 / tool_calling | 6 | 3.1B | 1.9 |
| Nemotron-SFT-Agentic-v4 / knowledge_agent | 5 | 1.6B | 3.1 |
| Nemotron-SFT-Agentic-v2 / interactive_agent | 4 | 1.5B | 2.7 |

Categories: pretraining-style 30 (general 15, math 10, code 5); post-training 70 (math 18, code 18, science 11, instruction following 8, tool calling and agents 15). About 76B unique tokens in all.

Our run capped four sources while tokenizing (Science-v2 rqa and vendor, both Instruction-Following-Chat-v4 files) at the unique-token counts above. [data_blend.yaml](data_blend.yaml) tokenizes them in full, so at the same weights it repeats them less: a close public approximation of our blend, not an exact copy.

Set `output_dir` in [data_blend.yaml](data_blend.yaml), then tokenize with the [token-budgeted blend workflow](../../../dataset/MEGATRON_DATA_PREP.md#prepare-token-budgeted-data-blends) (CPU only, several hours for the full blend):

```bash
python -m modelopt.torch.utils.plugins.prepare_megatron_data_blend \
    --config /opt/Model-Optimizer/examples/megatron_bridge/tutorials/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/data_blend.yaml
```

The output directory has the `.bin`/`.idx` files and a `data_blend.txt` with the weighted paths that `distill.py --data_paths` takes.

> [!TIP]
> Nemotron 3 and Nemotron 3.5 Lightning share the tokenizer (same vocabulary and chat template), so data already tokenized for a Nemotron 3 model can be reused for the pretraining and competitive-programming sources.

---

### 4. Distillation

Distillation runs in two phases, launched as separate runs: 80B tokens at 8K sequence length from the pruned model, then 20B tokens at 32K from the Hugging Face export of phase 1. Phase 2 changes `seq_length`, `gbs` and `cp_size`, which Megatron's checkpoint resume does not handle mid-run. In the final run, AA-LCR climbed slowly during phase 1, to 46.6 at 80B tokens, and the 32K phase added about 8 points, to 54.8. The other benchmarks change little after about 50B tokens. See the learning curve in [ABLATIONS.md](ABLATIONS.md#final-recipe).

Both phases use full-vocabulary logit KL (the default; no `--logit_kl_top_k`), which beat top-k on GPQA ([ABLATIONS.md](ABLATIONS.md#kd-loss-full-vocab-vs-top-k--top-p)).

| Phase | Tokens | Student | Parallelism | seq × gbs | Iterations | LR (cosine) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 80B | Pruned model | TP1 EP4, mbs 2 | 8,192 × 768 | 12,716 | 1e-4 → 1e-5, 50 warmup |
| 2 | 20B | Phase 1 HF export | TP1 CP2 EP4, mbs 1 | 32,768 × 192 | 3,179 | 2e-5 → 1e-5, 10 warmup |

Both phases fit on one 4× GB300 node; more nodes add data parallelism. `gbs` must be a multiple of data-parallel size × `mbs` (at 96 nodes, 384 × 2 = 768 in phase 1 and 192 × 1 = 192 in phase 2). With fewer nodes, the same `gbs` is reached with gradient accumulation. The batch size and learning rate come from a grid over gbs {768, 3072} × lr {1e-4, 2e-4} ([ABLATIONS.md](ABLATIONS.md#learning-rate-and-batch-size)).

Each phase runs as a chain of 4-hour Slurm jobs. `--exit_duration_in_mins` makes a job save and exit before its time limit, and the next job resumes from `<output_dir>/checkpoints`.

<details>
<summary>Phase 1 Slurm script: 80B tokens @ 8K (click to expand)</summary>

`srun` starts one task per GPU, and each task maps its Slurm rank variables to the `RANK` / `WORLD_SIZE` / `LOCAL_RANK` that `torch.distributed` reads, with a shared `MASTER_ADDR` / `MASTER_PORT`. Add the container options your cluster needs (image `nvcr.io/nvidia/nemo:26.12`, mounts as in the Environment note) to `srun`.

```bash
#!/bin/bash
#SBATCH --nodes=96 --ntasks-per-node=4 --gpus-per-node=4 --exclusive --time=04:00:00
#SBATCH --account=<your_account> --partition=<your_partition> --job-name=lightning-kd-phase1

OUT=${WORKDIR}/distill_phase1_8k
TRAIN_ITERS=12716   # 80B tokens / (768 x 8192)
# Skip if an earlier job in the chain already finished and exported this phase.
[ "$(cat ${OUT}/checkpoints/latest_checkpointed_iteration.txt 2>/dev/null)" = "${TRAIN_ITERS}" ] \
    && [ -f ${OUT}/hf_export/model.safetensors.index.json ] && exit 0
export DATA_BLEND=$(cat /path/to/tokenized_lightning_blend/data_blend.txt) OUT TRAIN_ITERS
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1) MASTER_PORT=29500

srun <container options> bash -c 'export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
python -u /opt/Model-Optimizer/examples/megatron_bridge/distill.py \
    --teacher_hf_path ${TEACHER} \
    --student_hf_path ${WORKDIR}/Lightning-Pruned-22B-A3B \
    --trust_remote_code \
    --tp_size 1 --pp_size 1 --cp_size 1 --ep_size 4 \
    --data_paths ${DATA_BLEND} \
    --data_path_to_cache ${WORKDIR}/data_cache \
    --seq_length 8192 \
    --mbs 2 \
    --gbs 768 \
    --train_iters ${TRAIN_ITERS} \
    --lr 1e-4 --min_lr 1e-5 --lr_warmup_iters 50 \
    --eval_interval 1590 --save_interval 1590 --eval_iters 8 \
    --checkpoint_keep_last -1 \
    --exit_duration_in_mins 215 \
    --log_interval 10 \
    --output_dir ${OUT} \
    --hf_export_path ${OUT}/hf_export'
```

- `TEACHER` and `WORKDIR` must be exported too, since the `srun` body is a new shell.
- `--data_paths ${DATA_BLEND}` is unquoted on purpose: it must split into `weight path` pairs.
- `--eval_interval 1590 --save_interval 1590`: a checkpoint about every 10B tokens. `--checkpoint_keep_last -1` keeps all of them for [export](#5-export) and evaluation, plus the one each job saves at its time limit. Each holds weights and optimizer state (about 0.3 TB); to cap storage, set it to at least the number of scheduled saves plus chained jobs.
- `--hf_export_path`: exports the final checkpoint to Hugging Face, the student for phase 2.
- `--lr 1e-4 --min_lr 1e-5 --lr_warmup_iters 50` and `--gbs 768` are the defaults, shown for clarity.

Submit the chain; `afterok` stops it if a job fails. Size it to the training time plus a spare job: 3 jobs for phase 1 and 2 for phase 2 at 96 nodes; at 8 nodes (about 43 h and 14 h of training), about 14 and 5.

```bash
J=$(sbatch --parsable phase1.sbatch)
for i in 2 3; do J=$(sbatch --parsable --dependency=afterok:${J} phase1.sbatch); done
```

</details>

<details>
<summary>Phase 2 Slurm script: 20B tokens @ 32K (click to expand)</summary>

Same script as phase 1, with these lines changed:

```bash
OUT=${WORKDIR}/distill_phase2_32k
TRAIN_ITERS=3179    # 20B tokens / (192 x 32768)
# Fail, and so stop the chain, if phase 1 has not finished and exported.
[ -f ${WORKDIR}/distill_phase1_8k/hf_export/model.safetensors.index.json ] \
    || { echo "phase 1 export missing" >&2; exit 1; }
...
srun <container options> bash -c 'export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
python -u /opt/Model-Optimizer/examples/megatron_bridge/distill.py \
    --teacher_hf_path ${TEACHER} \
    --student_hf_path ${WORKDIR}/distill_phase1_8k/hf_export \
    --trust_remote_code \
    --tp_size 1 --pp_size 1 --cp_size 2 --ep_size 4 \
    --seed 5678 \
    --data_paths ${DATA_BLEND} \
    --data_path_to_cache ${WORKDIR}/data_cache \
    --seq_length 32768 \
    --mbs 1 \
    --gbs 192 \
    --train_iters ${TRAIN_ITERS} \
    --lr 2e-5 --min_lr 1e-5 --lr_warmup_iters 10 \
    --eval_interval 795 --save_interval 795 --eval_iters 8 \
    --checkpoint_keep_last -1 \
    --exit_duration_in_mins 215 \
    --log_interval 10 \
    --output_dir ${OUT} \
    --hf_export_path ${OUT}/hf_export'
```

Changes from phase 1:

- `--student_hf_path`: the phase 1 Hugging Face export. `--output_dir` must be a new directory, or the run resumes phase 1's checkpoints.
- `--cp_size 2 --seq_length 32768 --mbs 1 --gbs 192`: context parallelism for 32K; tokens per iteration are unchanged (6.3M).
- `--lr 2e-5 --min_lr 1e-5 --lr_warmup_iters 10`: phase 1 ends at 1e-5; the short warmup rebuilds the optimizer state, which restarts from zero.
- `--seed 5678` (default 1234): reshuffles the blend so phase 2 does not repeat phase 1's first samples.
- Checkpoint about every 5B tokens.

Start the phase 2 chain after the phase 1 chain (`--dependency=afterok:<last phase 1 job>`). A phase 1 job that reaches its time limit also exits 0, so the guard at the top of the script, not `afterok`, keeps phase 2 from starting without the phase 1 export.

</details>

> [!NOTE]
> We did not add a 64K phase. 5B extra tokens at 64K on top of the 100B-token model did not improve AA-LCR or any other benchmark, neither did 5B more at 32K, and 64K costs about 30% more time per token ([ABLATIONS.md](ABLATIONS.md#sequence-length-direct-32k-vs-8k32k-64k-phase)).

---

### 5. Export

`--hf_export_path` already writes the final checkpoint of each phase to Hugging Face format. To evaluate the intermediate checkpoints, export them with `export_distilled_megatron_to_hf.py` (one Hugging Face checkpoint per `iter_*` directory):

```bash
torchrun --nproc_per_node 1 /opt/Model-Optimizer/examples/megatron_bridge/export_distilled_megatron_to_hf.py \
    --student_hf_path ${WORKDIR}/Lightning-Pruned-22B-A3B \
    --megatron_path ${WORKDIR}/distill_phase1_8k/checkpoints \
    --hf_export_path ${WORKDIR}/distill_phase1_8k/hf_iters \
    --export_iterations all \
    --trust_remote_code
```

Use `--export_iterations 3180 6360` to export selected iterations, or pass a single `iter_*` directory as `--megatron_path` without `--export_iterations`. For phase 2 checkpoints, set `--student_hf_path` to the phase 1 export.

Sanity-check a checkpoint in a vLLM environment:

```bash
python3 /opt/Model-Optimizer/examples/megatron_bridge/generate_vllm.py \
    --model ${WORKDIR}/distill_phase2_32k/hf_export \
    --trust_remote_code \
    --moe_backend triton
```

When serving the pruned or distilled model with vLLM yourself, add `--moe-backend flashinfer_cutlass` or `--moe-backend triton` (see [Section 2](#2-evaluating-the-teacher-and-the-pruned-model)).

Measure throughput on one GPU (the first 80 GB row in [Results](#results); drop the last two lines for a full GPU, and the `--moe-backend` line for the teacher):

```bash
vllm bench throughput \
    --model ${WORKDIR}/distill_phase2_32k/hf_export \
    --random-input-len 1024 \
    --random-output-len 8192 \
    --num-prompts 300 \
    --trust-remote-code \
    --mamba_ssm_cache_dtype float32 \
    --load-format safetensors \
    --moe-backend flashinfer_cutlass \
    --gpu-memory-utilization 0.27 \
    --max-num-seqs 768
```

---

### 6. Evaluation

[nemo_evaluator.yaml](nemo_evaluator.yaml) is a Slurm config for the [NeMo Evaluator Launcher](https://github.com/NVIDIA-NeMo/evaluator): it serves the checkpoint with vLLM on one 4-GPU node and runs the benchmarks against it. The same file serves the teacher, the pruned model and the distilled checkpoints.

| Benchmark | Task | Repeats | Metric |
| --- | --- | --- | --- |
| MMLU-Pro | `ns_mmlu_pro` | 1 | `mmlu-pro_pass_at_1_symbolic_correct` |
| GPQA Diamond (no tools) | `ns_gpqa` | 16 | `gpqa_pass_at_1_avg-of-16_symbolic_correct` |
| SciCode (Subtask), test split | `ns_scicode` | 8 | `scicode_pass_at_1_avg-of-8_subtask_accuracy` |
| AA-LCR | `ns_aa_lcr` | 16 | `aalcr_pass_at_1_avg-of-16_judge_correct` |
| IFBench | `ns_ifbench` | 8 | `ifbench_pass_at_1_avg-of-8_prompt_loose_accuracy` |
| AA-Omniscience | `ns_omniscience` | 10 | `omniscience_pass_at_1_avg-of-10_judge_correct` |
| tau3-bench Banking | `nemo_gym` | 16 | `.../banking_knowledge/reward` (× 100) |

Settings that matter (set in the yaml unless noted):

- Reasoning on, `temperature 1.0`, `top_p 0.95` as on the model card; AA-LCR uses `top_p 1.0` as in the Gym recipe.
- Output cap of 98,304 tokens for every model, and `--moe-backend triton` passed as a launch override ([Section 2](#2-evaluating-the-teacher-and-the-pruned-model)).
- SciCode on the 65-problem test split (`--split=test`), as on the model card. The default split adds 15 easier validation problems and scores about 3.5 points higher.
- Response caching off, so repeats are independent samples. Repeat counts come from the standard error versus the number of repeats on the teacher; with 4 repeats, AA-LCR swings of 3 to 5 points between models were noise ([ABLATIONS.md](ABLATIONS.md#pruning-calibration-dataset-samples-seq-length)).
- Judges: AA-LCR uses a Qwen3-235B-A22B-Instruct-2507 class model, AA-Omniscience uses Gemini 3 Flash (T=0), and the tau3-bench user simulator is GPT-5.4-mini.

<details>
<summary>Evaluation launch steps (click to expand)</summary>

Set `execution.hostname` and `execution.account` in the yaml, or override them with `-o <key>=<value>`. `CKPT` below selects the checkpoint to evaluate.

```bash
pip install "nemo-evaluator-launcher[all]==0.2.6"

export HF_TOKEN=<your_huggingface_token>
export SLURM_JOB_DIR=<path_to_slurm_job_output_dir>
# Judges (AA-LCR, AA-Omniscience) and the tau3-bench user simulator:
export INFERENCE_API_KEY=<key_for_those_endpoints>
export NS_JUDGE_URL=<judge_endpoint_url>
export LCR_JUDGE_MODEL_ID=<aa_lcr_judge_model>
export OMNI_JUDGE_MODEL_ID=<omniscience_judge_model>
export TAU3_USER_URL=<user_simulator_endpoint_url>
export TAU3_USER_MODEL_ID=<user_simulator_model>

# Checkpoint to evaluate: a local copy of ${TEACHER} (teacher), ${WORKDIR}/Lightning-Pruned-22B-A3B (pruned),
# or ${WORKDIR}/distill_phase2_32k/hf_export (final student).
export CKPT=${WORKDIR}/distill_phase2_32k/hf_export

# The config path is relative: run from this tutorial's directory.
cd /path/to/Model-Optimizer/examples/megatron_bridge/tutorials/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16

# One task per launch, so each gets its own job and walltime.
# To check the pipeline first, add `-o ++evaluation.nemo_evaluator_config.config.params.limit_samples=8`.
for task in ns_mmlu_pro ns_gpqa ns_scicode ns_aa_lcr ns_ifbench ns_omniscience; do
    nemo-evaluator-launcher run --config nemo_evaluator.yaml -t ${task} \
        -o deployment.checkpoint_path=${CKPT} \
        -o "deployment.extra_args='--moe-backend triton'"  # pruned shapes crash vLLM's default MoE kernel
done
```

**tau3-bench Banking** has no built-in launcher task. It runs the NeMo Gym recipe `nemotron_recipes/lightning-3.5/instruct/gym/tau3.sh` from the [NeMo Gym repository](https://github.com/NVIDIA-NeMo/Gym) as a `nemo_gym` task. Before launching it:

1. Run [setup_gym_tau3.sh](setup_gym_tau3.sh) once in the `nvcr.io/nvidia/eval-factory/nemo-gym:26.05` container (the image the yaml runs this task in), with a shared directory `<gym_pin>` mounted at `/gym-pin`. It clones Gym at commit `e590c4f` into `/gym-pin/Gym`, installs it into `/gym-pin/Gym/.venv`, pins tau2 as the recipe does and prepares the benchmark data.
2. Uncomment the `/gym-pin` mount in the yaml and point it at `<gym_pin>`, the directory that contains `Gym/`, not at the checkout itself.
3. `nemo_gym` is not a listed launcher task, so opt in for this launch: `NEMO_EVALUATOR_TRUST_UNLISTED_TASKS=1 nemo-evaluator-launcher run --config nemo_evaluator.yaml -t nemo_gym -o deployment.checkpoint_path=${CKPT} -o "deployment.extra_args='--moe-backend triton'"`

</details>

For more details on NeMo Evaluator, see the [GitHub repository](https://github.com/NVIDIA-NeMo/evaluator) and [documentation](https://docs.nvidia.com/nemo/evaluator/latest/).
