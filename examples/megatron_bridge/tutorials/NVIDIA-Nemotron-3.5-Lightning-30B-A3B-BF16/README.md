# Nemotron-3.5-Lightning-30B-A3B: Prune + Distill

This tutorial compresses [NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) (31.6B total / 3.6B active) to a **22.3B total / 3.0B active** student with Minitron structured pruning, then recovers accuracy with 100B tokens of Megatron-Bridge knowledge distillation. It has four parts:

- **[Results](#results)**: accuracy, speed and cost.
- **[Recipe at a glance](#recipe-at-a-glance)**: each setting and the study that chose it.
- **[Steps to reproduce](#steps-to-reproduce)**: prune, prepare the data, distill, export, evaluate, and deploy.
- **[Adapting this recipe to another model](#adapting-this-recipe-to-another-model)**: what carries over.

The studies behind the recipe are in [ABLATIONS.md](ABLATIONS.md). To quantize the distilled model, use the generic [PTQ](../../README.md#post-training-quantization) and [QAD](../../README.md#quantization-aware-distillation-qad) flows of the Megatron-Bridge example; we have not validated a quantization recipe for it.

## Results

- **Accuracy:** the distilled model is within about 2 points of the teacher on MMLU-Pro and GPQA Diamond, level on SciCode, and 2–4 points behind on the other four benchmarks. Relative to the teacher's score, the largest drops are on tau3-bench Banking (−23%) and AA-Omniscience (−20%).
- **Speed:** 1.5–2.0× the teacher's output tokens/s with 80 GB of GPU memory, and up to 1.17× on a full GB300. The weights take 41.6 GiB, against 60.8 GiB for the teacher ([details](#6-deploy-and-measure-throughput)).
- **Cost:** pruning takes about 20 minutes on one 4× GB300 node. Distillation took about 2,700 GB300 GPU-hours, 7 hours on 96 nodes.

| Benchmark (repeats) | Teacher, model card | Teacher, ours | Pruned, no distillation<sup>1</sup> | Distilled, 80B tokens @ 8K<sup>2</sup> | **Distilled, +20B @ 32K (final)** | Final − teacher |
| --- | --- | --- | --- | --- | --- | --- |
| MMLU-Pro (×1) | 81.94 | 81.64 ± 0.07 | 45.85 | 79.33 | **79.43** | −2.2 |
| GPQA Diamond (×16) | 75.44 | 74.27 ± 0.52 | 21.59 | 70.74 ± 0.36 | **72.29 ± 0.44** | −2.0 |
| SciCode, Subtask, test split (×8) | 32.60 | 33.77 ± 0.73 | 4.65 ± 0.54 | 32.86 ± 0.83 | **34.33 ± 0.62** | +0.6 |
| AA-LCR (×16) | 52.00 | 58.19 ± 1.16 | no score | 46.62 ± 1.26 | **54.75 ± 1.34** | −3.4 |
| IFBench, prompt-loose (×8) | 71.88 | 70.42 ± 0.75 | – | 66.75 ± 0.70 | **67.38 ± 0.83** | −3.0 |
| AA-Omniscience, accuracy (×10) | 17.50 | 17.88 ± 0.32 | – | 13.78 ± 0.25 | **14.25 ± 0.26** | −3.6 |
| tau3-bench Banking (×16) | 9.28 | 9.99 ± 0.40 | – | 7.35 ± 0.36 | **7.73 ± 0.58** | −2.3 |

Values are `mean ± SE` across in-run repeats, with the evaluation setup in [Section 5](#5-evaluate). Both distilled columns use the full datasets and the repeat counts in the first column. The teacher differs only in MMLU-Pro ×2. Its MMLU-Pro and GPQA come from an earlier run with vLLM's default MoE kernel and no output cap; rescored at the cap, each moves by less than 0.1.

<sup>1</sup> The exact checkpoint from Section 1 that phase 1 starts from. A lighter profile, for speed: MMLU-Pro on a fixed random 2,000-question subset, GPQA ×8; SciCode as above; IFBench, AA-Omniscience and tau3-bench were not run. 24% (MMLU-Pro) and 46% (GPQA) of its generations loop until the 98,304-token cap, and GPQA is below chance. AA-LCR has no score: the model never ends its reasoning, so no answer reaches the judge.

<sup>2</sup> See the [learning curve](ABLATIONS.md#learning-curve) for checkpoints every 5–30B tokens.

> [!NOTE]
> Our teacher numbers are within 1.5 points of the model card except AA-LCR (+6.2). The card uses the NeMo Gym harness; we use NeMo Skills tasks through NeMo Evaluator, so compare models only within one setup.

## Recipe at a glance

Each choice comes from a controlled study; the link goes to it.

| Stage | Setting | Why |
| --- | --- | --- |
| Pruning target | 3.0B active parameters (the total ends at 22.3B); at most 30% of any width and 15% of the layers removed; attention heads kept | Active parameters set an MoE model's per-token cost. |
| Calibration data | The default, `nemotron-post-training-dataset-v2`, 1,024 samples × 4,096 tokens | Diverse calibration mixes tied with it after a short distillation ([study](ABLATIONS.md#pruning-calibration)). |
| KD loss | Full-vocabulary logit KL | Top-k is 6% faster but about 1.5 points lower on GPQA ([study](ABLATIONS.md#kd-loss)). |
| Sequence length | 80B tokens at 8K, then 20B at 32K | The 32K phase adds about 8 points of AA-LCR. Training at 32K throughout is no better and needs about 30% more time per token, and a 64K phase added nothing ([study](ABLATIONS.md#sequence-length)). |
| Data blend | 30% pretraining-style, 70% post-training; each weight is the billions of tokens the source contributes, at most about 3 epochs | The newer Nemotron post-training datasets beat the older ones, and three 100B-token blends tied within noise ([new datasets](ABLATIONS.md#data-blend), [final blend](ABLATIONS.md#blends-a-b-and-c-at-100b-tokens)). |
| Batch and learning rate | gbs 768 (6.3M tokens), lr 1e-4 → 1e-5 cosine | Best or tied in a gbs {768, 3072} × lr {1e-4, 2e-4} grid ([study](ABLATIONS.md#learning-rate-and-batch-size)). |
| Evaluation | 7 benchmarks, 1–16 repeats each, 98,304-token output cap | With 4 repeats, 3–5-point AA-LCR gaps between models were noise ([method](ABLATIONS.md#evaluation-method)). |

In the final run, MMLU-Pro, IFBench, AA-Omniscience and tau3-bench changed little after about 50B tokens, GPQA and SciCode gained about 2 more points, and AA-LCR needed the whole schedule ([learning curve](ABLATIONS.md#learning-curve)).

---

## Steps to Reproduce

**Environment:** container `nvcr.io/nvidia/nemo:26.12` on GB300 (4 GPUs per node, aarch64), with this repository mounted at `/opt/Model-Optimizer` as in the [Megatron-Bridge README](../../README.md#pre-requisites). `nemo:26.12` has no vLLM: serve and evaluate in a vLLM environment. Evaluation uses `nemo-evaluator-launcher` 0.2.6 and vLLM 0.28.0.

The commands use these placeholders:

```bash
export WORKDIR=/path/to/shared/workdir   # visible from every node
export TEACHER=${WORKDIR}/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --local-dir ${TEACHER}
```

### 1. Prune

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

**Calibration data:** the default, [`nemotron-post-training-dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2), 1,024 samples × 4,096 tokens (both defaults, shown for clarity). The loader shuffles each split with a fixed seed, truncates documents to four rows (16K tokens here), and packs each source into its own rows. Our run used an earlier version of the loader that skipped longer documents instead of truncating them.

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

┏━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┓
┃  # ┃ export_config                                                                                                         ┃ active_params ┃ params ┃  score ┃
┡━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━┩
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

To check the pruned model before distillation, see [Section 5](#5-evaluate).

---

### 2. Prepare the data

The blend in [data_blend.yaml](data_blend.yaml) is 30% pretraining-style text and 70% post-training data: math, code, science, instruction following, tool calling and agents. Several sources have fewer unique tokens than a 100B run draws, so the weights sum to 100 and each is the billions of tokens the source contributes, chosen so no source repeats more than about 3 epochs (the small syn_mcq about 4).

| Dataset | Weight | Unique tokens (our run) | Epochs in 100B |
| --- | --- | --- | --- |
| Nemotron-Pretraining-SFT-v1 / General (10M docs) | 15 | 16B | 0.9 |
| Nemotron-Pretraining-SFT-v1 / Code (10M docs) | 5 | 6.7B | 0.8 |
| Nemotron-Pretraining-SFT-v1 / MATH (10M docs) | 10 | 12B | 0.8 |
| Nemotron-SFT-Math-v4 | 18 | 6.7B | 2.7 |
| Nemotron-SFT-Competitive-Programming-v2 / python_00 | 12 | 6.7B | 1.8 |
| Nemotron-SFT-Competitive-Programming-v2 / cpp_00 | 6 | 6.7B | 0.9 |
| Nemotron-SFT-Science-v2 / rqa | 3 | 3.0B | 1.0 |
| Nemotron-SFT-Science-v2 / so | 6.5 | 3.8B | 1.7 |
| Nemotron-SFT-Science-v2 / syn_mcq | 0.5 | 0.13B | 3.9 |
| Nemotron-SFT-Science-v2 / vendor | 1 | 1.0B | 1.0 |
| Nemotron-SFT-Instruction-Following-Chat-v4 / chat | 5 | 3.0B | 1.7 |
| Nemotron-SFT-Instruction-Following-Chat-v4 / multi_turn | 3 | 2.0B | 1.5 |
| Nemotron-SFT-Agentic-v4 / tool_calling | 6 | 3.1B | 1.9 |
| Nemotron-SFT-Agentic-v4 / knowledge_agent | 5 | 1.6B | 3.2 |
| Nemotron-SFT-Agentic-v2 / interactive_agent | 4 | 1.5B | 2.7 |

Categories: pretraining-style 30 (general 15, math 10, code 5); post-training 70 (math 18, code 18, science 11, instruction following 8, tool calling and agents 15). About 74B unique tokens in all.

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

### 3. Distill

Distillation runs in two phases, launched as separate runs: 80B tokens at 8K sequence length from the pruned model, then 20B tokens at 32K from the Hugging Face export of phase 1. Phase 2 changes `seq_length`, `gbs` and `cp_size`, which Megatron's checkpoint resume does not handle mid-run. Both phases use full-vocabulary logit KL (the default; no `--logit_kl_top_k`).

| Phase | Tokens | Student | Parallelism | seq × gbs | Iterations | LR (cosine) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 80B | Pruned model | TP1 EP4, mbs 2 | 8,192 × 768 | 12,716 | 1e-4 → 1e-5, 50 warmup |
| 2 | 20B | Phase 1 HF export | TP1 CP2 EP4, mbs 1 | 32,768 × 192 | 3,179 | 2e-5 → 1e-5, 10 warmup |

Both phases fit on one 4× GB300 node; more nodes add data parallelism. `gbs` must be a multiple of data-parallel size × `mbs` (at 96 nodes, 384 × 2 = 768 in phase 1 and 192 × 1 = 192 in phase 2). With fewer nodes, the same `gbs` is reached with gradient accumulation.

**Compute.** Measured on 8 nodes, phase 1 trains at about 16.2K tokens/s/GPU and phase 2 at about 12.5K, so 100B tokens take roughly 1,800 GB300 GPU-hours plus startup and validation. On 96 nodes we measured about 13.1K tokens/s/GPU in phase 1 and 9.3K in phase 2. The final run took 5.1 h (phase 1) + 1.9 h (phase 2) of wall-clock including startup, validation and HF export, about 2,700 GB300 GPU-hours.

[distill.sh](distill.sh) runs one Slurm job of either phase (`PHASE=1` or `PHASE=2`). Each phase runs as a chain of 4-hour jobs: `--exit_duration_in_mins` makes a job save and exit before its time limit, and the next job resumes from `<output_dir>/checkpoints`. Set `CONTAINER_ARGS` to the `srun` options that start the container on your cluster, then submit both chains:

```bash
export DATA_BLEND=<output_dir>/data_blend.txt   # from Section 2
export CONTAINER_ARGS="--container-image=nvcr.io/nvidia/nemo:26.12 --container-mounts=<mounts>"   # mounts must include ${WORKDIR}, the data output_dir and the repo at /opt/Model-Optimizer
SUBMIT="sbatch --parsable --account=<your_account> --partition=<your_partition>"
cd /path/to/Model-Optimizer/examples/megatron_bridge/tutorials/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16

J=$(PHASE=1 ${SUBMIT} distill.sh)
for i in 2 3; do J=$(PHASE=1 ${SUBMIT} --dependency=afterok:${J} distill.sh); done
for i in 1 2; do J=$(PHASE=2 ${SUBMIT} --dependency=afterok:${J} distill.sh); done
```

- **Chain length:** the training time plus a spare job: 3 jobs for phase 1 and 2 for phase 2 at 96 nodes. At 8 nodes (`--nodes=8`; about 43 h and 14 h of training), use about 14 and 6. `afterok` stops the chain if a job fails, and a job that finds its phase already done exits at once.
- **Checkpoints:** about every 10B tokens in phase 1 and 5B in phase 2. `--checkpoint_keep_last -1` keeps all of them for [export](#4-export) and evaluation, plus the one each job saves at its time limit. Each holds weights and optimizer state (about 0.3 TB); to cap storage, set it to at least the number of scheduled saves plus chained jobs.
- **Phase 2** starts from phase 1's `hf_export` and writes to a new directory, so it does not resume phase 1's checkpoints. Its lr starts at 2e-5, near where phase 1 ends (1e-5), with a short warmup because the optimizer state restarts from zero. `--seed 5678` (default 1234) reshuffles the blend so phase 2 does not repeat phase 1's first samples. A phase 1 job that reaches its time limit also exits 0, so the script, not `afterok`, checks that the phase 1 export exists.

> [!NOTE]
> We did not add a 64K phase. 5B extra tokens at 64K on top of the 100B-token models of the two earlier blends (A and B) did not improve AA-LCR or any other benchmark, neither did 5B more at 32K, and 64K costs about 20–30% more time per token ([ABLATIONS.md](ABLATIONS.md#sequence-length)).

---

### 4. Export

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

---

### 5. Evaluate

[nemo_evaluator.yaml](nemo_evaluator.yaml) is a Slurm config for the [NeMo Evaluator Launcher](https://github.com/NVIDIA-NeMo/evaluator): it serves a checkpoint with vLLM on one 4-GPU node and runs the benchmarks against it. The same file evaluates the teacher (`${TEACHER}`), the pruned model and the distilled checkpoints.

| Benchmark | Task | Repeats | Metric |
| --- | --- | --- | --- |
| MMLU-Pro | `ns_mmlu_pro` | 1 | `mmlu-pro_pass_at_1_symbolic_correct` |
| GPQA Diamond (no tools) | `ns_gpqa` | 16 | `gpqa_pass_at_1_avg-of-16_symbolic_correct` |
| SciCode (Subtask), test split | `ns_scicode` | 8 | `scicode_pass_at_1_avg-of-8_subtask_accuracy` |
| AA-LCR | `ns_aa_lcr` | 16 | `aalcr_pass_at_1_avg-of-16_judge_correct` |
| IFBench | `ns_ifbench` | 8 | `ifbench_pass_at_1_avg-of-8_prompt_loose_accuracy` |
| AA-Omniscience | `ns_omniscience` | 10 | `omniscience_pass_at_1_avg-of-10_judge_correct` |
| tau3-bench Banking | `nemo_gym` | 16 | `.../banking_knowledge/reward` (× 100) |

Settings that matter (set in the yaml unless noted; keep them the same for every compared model):

- **MoE kernel:** pass `--moe-backend triton` as a launch override (`-o "deployment.extra_args='--moe-backend triton'"`). vLLM's default MoE kernel, FlashInfer TRT-LLM, crashes with an illegal memory access on the pruned expert shapes. FlashInfer CUTLASS (`--moe-backend flashinfer_cutlass`) also works and is faster ([Section 6](#6-deploy-and-measure-throughput)). Our evaluations used Triton for every model, including the teacher (except its MMLU-Pro and GPQA, see [Results](#results)). The yaml keeps vLLM's default so it can be reused for pruned variants the default kernel supports.
- **Output cap** of 98,304 tokens for every model. Without distillation about a third of the generations loop until they hit the cap, so evals are slow (tens of thousands of tokens per sample) and near chance. Uncapped, they run to the 262K context. Neither the cap nor the kernel moves the teacher's scores.
- **Sampling:** reasoning on, `temperature 1.0`, `top_p 0.95` as on the model card; AA-LCR uses `top_p 1.0` as in the Gym recipe.
- **SciCode** on the 65-problem test split (`--split=test`), as on the model card. The default split adds 15 easier validation problems and scores about 3.5 points higher.
- **Repeats:** response caching is off, so repeats are independent samples. Repeat counts come from the standard error versus the number of repeats on the teacher; with 4 repeats, AA-LCR swings of 3 to 5 points between models were noise ([ABLATIONS.md](ABLATIONS.md#evaluation-method)).
- **Judges:** AA-LCR uses a Qwen3-235B-A22B-Instruct-2507 class model, AA-Omniscience uses Gemini 3 Flash (T=0), and the tau3-bench user simulator is GPT-5.4-mini.

To confirm the pruned model serves and answers before distillation, run GPQA with 4 repeats (`-o evaluation.tasks.1.nemo_evaluator_config.config.params.extra.num_repeats=4`) and skip SciCode and AA-LCR. Expect a score near or below chance: it checks the pipeline, not the pruning choice ([why](ABLATIONS.md#how-well-do-the-cheap-signals-predict-the-post-kd-result)).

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

# Checkpoint to evaluate: ${TEACHER} (teacher), ${WORKDIR}/Lightning-Pruned-22B-A3B (pruned),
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

1. Run [setup_gym_tau3.sh](setup_gym_tau3.sh) once in the `nvcr.io/nvidia/eval-factory/nemo-gym:26.05` container (the image the yaml runs this task in), with a shared directory `<gym_pin>` mounted at `/gym-pin`. It clones Gym at commit `e590c4f`, the commit the recipe pins, into `/gym-pin/Gym`, installs it into `/gym-pin/Gym/.venv`, pins tau2 as the recipe does and prepares the benchmark data.
2. Uncomment the `/gym-pin` mount in the yaml and point it at `<gym_pin>`, the directory that contains `Gym/`, not at the checkout itself.
3. Launch it. The launcher reads the `nemo_gym` task from the Gym container's own task list, so it needs no `NEMO_EVALUATOR_TRUST_UNLISTED_TASKS` opt-in: `nemo-evaluator-launcher run --config nemo_evaluator.yaml -t nemo_gym -o deployment.checkpoint_path=${CKPT} -o "deployment.extra_args='--moe-backend triton'"`

</details>

For more details on NeMo Evaluator, see the [GitHub repository](https://github.com/NVIDIA-NeMo/evaluator) and [documentation](https://docs.nvidia.com/nemo/evaluator/latest/).

---

### 6. Deploy and measure throughput

Serve the distilled model with vLLM as you would the teacher, adding `--moe-backend flashinfer_cutlass` (fastest) or `--moe-backend triton`: the default MoE kernel crashes on the pruned shapes ([Section 5](#5-evaluate)).

**Throughput.** vLLM 0.28.0 on one GB300 GPU, BF16, output tokens/s. Each model runs its fastest MoE kernel: FlashInfer TRT-LLM (vLLM's default) for the teacher and FlashInfer CUTLASS for the distilled model. The distilled model needs 41.6 GiB for weights, against 60.8 GiB for the teacher.

| GPU memory for vLLM | Input / output tokens | Requests (max concurrent) | Teacher | Distilled | Speedup |
| --- | --- | --- | --- | --- | --- |
| 80 GB | 1,024 / 8,192 | 300 (768) | 7,897 | 15,505 | **1.96×** |
| 80 GB | 8,192 / 1,024 | 500 (768) | 4,762 | 7,337 | **1.54×** |
| 80 GB | 32,768 / 1,024 | 300 (768) | 1,857 | 2,707 | **1.46×** |
| Full GB300 (~250 GiB) | 1,024 / 1,024 | 512 (64) | 6,037 | 7,061 | 1.17× |
| Full GB300 (~250 GiB) | 32,768 / 1,024 | 1,000 (1,024) | 3,537 | 3,615 | 1.02× |

The gain comes from memory. With 80 GB, the memory of an H100, the teacher's weights leave 10 GiB for the KV cache and Mamba state, against 27 GiB for the distilled model, so the distilled model keeps more requests in flight and is 1.5–2.0× faster. These rows cap vLLM on a GB300 with `--gpu-memory-utilization 0.27` (74.7 GiB) and `--max-num-seqs 768`, the most the teacher's Mamba state allows at that size; the compute is still a GB300's. The benchmark keeps the Mamba SSM cache in float32; [nemo_evaluator.yaml](nemo_evaluator.yaml) uses float16 with stochastic rounding, which halves the Mamba state. With a full GB300 the teacher has enough room for the KV cache, so only the 17% fewer active parameters remain: up to 1.17× at moderate concurrency and about even at 32K input. At 8 concurrent requests the two are about even, since width pruning keeps all 52 layers.

**Output length.** The rows above fix the output length, but the distilled model writes somewhat longer answers on reasoning tasks. On the evaluation questions in [Results](#results), it generates 1.13× the teacher's tokens on MMLU-Pro, 1.11× on GPQA, 1.46× on SciCode, 1.14× on IFBench, 1.15× on tau3-bench, 1.01× on AA-Omniscience and 0.90× on AA-LCR. It hits the 98,304-token cap about as rarely as the teacher (about 3% of answers at most, on IFBench). Per task, divide the speedups above by about 1.1–1.5 on reasoning-heavy work: 1.96× becomes about 1.8× on GPQA-like prompts.

To measure the first row (for a full GPU, drop `--gpu-memory-utilization` and set `--max-num-seqs` to the row's max concurrency; for the teacher, drop `--moe-backend`):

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

## Adapting this recipe to another model

What we would carry over to pruning and distilling another model, with the evidence in [ABLATIONS.md](ABLATIONS.md):

1. **Check the pruned model's MoE kernel first.** Pruned expert shapes can crash kernels the original model runs on. Try the default, `triton` and `flashinfer_cutlass` with [generate_vllm.py](../../generate_vllm.py) before launching evals or benchmarks.
2. **Choose calibration data by iteration-0 KD loss**, not by the pruning script's MMLU score or by evals of the undistilled model, which picked the wrong data here. Shortlist with `distill.py --validate_only`, distill the top 2–3 candidates for about 2B tokens, and decide on long-context and reasoning benchmarks ([study](ABLATIONS.md#how-well-do-the-cheap-signals-predict-the-post-kd-result)).
3. **Size the blend by unique tokens.** Count each source's tokens after tokenizing, set its weight to the tokens it should contribute, and keep repeats to about 3 epochs.
4. **Train at 8K, then add a short 32K phase.** Long context recovers last, so judge it only at the end of the schedule.
5. **Expect most of the gains by about 50B tokens.** A schedule of about 60B tokens (50B at 8K, 10B at 32K) looks possible here but was not tested end to end ([learning curve](ABLATIONS.md#learning-curve)).
6. **Confirm blend changes at full length.** Blend B's 2.3-point tau3-bench lead over blend A in a 5B-token probe shrank to 0.8 at 100B ([study](ABLATIONS.md#blends-a-b-and-c-at-100b-tokens)).
7. **Use enough eval repeats and one fixed eval setup.** AA-LCR needs 16 repeats to separate final models; 4 repeats made noise look like 3–5-point gaps. Keep the output cap, MoE kernel and judges the same for every compared model.
