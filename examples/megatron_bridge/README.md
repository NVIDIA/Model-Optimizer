# Megatron Bridge

This directory contains examples of using Model Optimizer with the [NeMo Megatron-Bridge](https://github.com/NVIDIA-Nemo/Megatron-Bridge) framework for quantization, pruning, and distillation. These workflows can be used on their own or combined.

<div align="center">

| **Section** | **Description** | **Link** |
| :------------: | :------------: | :------------: |
| Pre-Requisites | Development environment setup | \[[Link](#pre-requisites)\] |
| Post-Training Quantization | Quantizing a model | \[[Link](#post-training-quantization)\] |
| Distillation | Distilling a pruned or quantized model | \[[Link](#distillation)\] |
| Pruning | Pruning a model using Minitron algorithm | \[[Link](#pruning)\] |
| Sanity-Check Generation | Quick generation check with vLLM | \[[Link](#sanity-check-generation)\] |
| Resources | Extra links to relevant resources | \[[Link](#resources)\] |

</div>

This README is the getting-started guide, with each workflow shown on small models (mostly Qwen3-8B).

> [!TIP]
> For complete end-to-end workflows on larger models, see the [tutorials](tutorials/README.md): [Nemotron-3-Nano-30B-A3B](tutorials/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/README.md) pruning + distillation + quantization, [Qwen3.6-35B-A3B](tutorials/Qwen3.6-35B-A3B/README.md) W4A4 NVFP4 + QAD, and [NVIDIA Nemotron 3.5 Super VL](tutorials/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/README.md) W4A4 + QAD.

## Pre-Requisites

Running these examples requires many additional dependencies to be installed (e.g., Megatron-Bridge, Megatron-core, etc.), hence we strongly recommend directly using the NeMo container (e.g., `nvcr.io/nvidia/nemo:26.12`) which has all the dependencies installed.

To get the ModelOpt examples scripts, mount your Model-Optimizer repo to the container as follows:

<!-- modelopt-snippet: bridge-docker -->
```bash
export MODELOPT_DIR=${PWD}/Model-Optimizer # or set to your local Model-Optimizer repository path if you have cloned it
if [ ! -d "${MODELOPT_DIR}" ]; then
  git clone https://github.com/NVIDIA/Model-Optimizer.git ${MODELOPT_DIR}
fi

export DOCKER_IMAGE=nvcr.io/nvidia/nemo:26.12
docker run \
  --gpus all \
  --shm-size=16GB \
  --net=host \
  --ulimit memlock=-1 \
  --rm -it \
  -v ${MODELOPT_DIR}:/opt/Model-Optimizer \
  -v ${MODELOPT_DIR}/modelopt:/opt/venv/lib/python3.12/site-packages/modelopt \
  -v ${MODELOPT_DIR}/modelopt_recipes:/opt/venv/lib/python3.12/site-packages/modelopt_recipes \
  -w /opt/Model-Optimizer/examples/megatron_bridge \
  ${DOCKER_IMAGE} bash
```

> [!NOTE]
> `nemo:26.12` doesn't ship vLLM. Run the vLLM steps ([sanity-check generation](#sanity-check-generation), [fake-quant serving](#evaluating-a-qad-checkpoint-in-vllm-with-fake-quantization), and the tutorials' vLLM checks and benchmarks) in a separate vLLM environment, such as the [vLLM fake-quant serving image](../vllm_serve/README.md#prepare-environment). To share checkpoints between the two containers, mount one host directory in both and point `OUTPUT_ROOT` at it (the commands below otherwise write to the container's `/tmp`):
>
> ```bash
> mkdir -p ${PWD}/outputs
> # Also add `-v ${PWD}/outputs:/output -e OUTPUT_ROOT=/output` to the NeMo `docker run` above.
> docker run --gpus all --shm-size=16GB --net=host --rm -it --name modelopt-vllm \
>   -v ${MODELOPT_DIR}:/opt/Model-Optimizer \
>   -v ${PWD}/outputs:/output -e OUTPUT_ROOT=/output \
>   -w /opt/Model-Optimizer/examples/megatron_bridge \
>   vllm-modelopt:v0.30.0 bash
> ```

> [!WARNING]
> Use `python -m pip` instead of `pip` to avoid conflicts with the system-wide installed packages in the NeMo containers. You may also refer to this [doc](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/docker/common/README.md#installing-packages-inside-the-container) on how to correctly install packages in the NeMo containers without breaking existing torch installation.

You also need to login with your HuggingFace token to download gated datasets / models.
Note that the default dataset for pruning and quantization is [`nemotron-post-training-dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2), which is gated.

<!-- modelopt-snippet: bridge-login -->
```bash
hf auth login --token "$HF_TOKEN"
```

### Importing a HuggingFace Checkpoint (optional)

The scripts below take a HuggingFace checkpoint directly, but if you want a Megatron distributed
checkpoint (e.g. to reuse across runs), convert it with Megatron-Bridge's conversion script — use
`--tp` / `--pp` / `--ep` to shard a model that does not fit on one GPU (`--ep` for MoE models), or
`--device cpu` to convert in a single process without GPUs:

<!-- modelopt-snippet: bridge-import -->
```bash
bash /opt/Megatron-Bridge/scripts/conversion/convert.sh import \
    --executor local \
    --device gpu \
    --gpus-per-node 8 \
    --hf-model Qwen/Qwen3-8B \
    --megatron-path "${OUTPUT_ROOT:-/tmp}/Qwen3-8B-megatron"
```

The commands accept optional environment overrides for `MODEL`, `OUTPUT_ROOT`,
`CALIB_DATA`, `CALIB_SAMPLES`, `SEQ_LENGTH`, `GPUS`, `GLOBAL_BATCH`, `TRAIN_ITERS`,
`EVAL_INTERVAL`, `EVAL_ITERS`, `WARMUP_ITERS`, and `PRUNE_CONFIG` where shown.
Unset variables retain the full-scale defaults. README tests use local tiny models
and data through these same variables; see the [test contract](../../tests/_test_utils/doc_tests/README.md).

## Post-Training Quantization

This section shows how to quantize a HuggingFace model using ModelOpt in the Megatron-Bridge framework. Quantization is a two-step flow:

1. [quantize.py](quantize.py) applies post-training quantization (PTQ) with calibration and saves a **Megatron checkpoint** (with ModelOpt state). Tensor / pipeline / expert parallelism are all supported, and the checkpoint can be reloaded for further training (Quantization Aware Training / Quantization Aware Distillation).
2. [export_quantized_megatron_to_hf.py](export_quantized_megatron_to_hf.py) converts that Megatron checkpoint to a **HuggingFace (unified) checkpoint** that deploys directly with TensorRT-LLM, vLLM, or SGLang.

`quantize.py` supports the following formats via `--quant_cfg` (e.g. `fp8`, `nvfp4`, `int8_smoothquant`, `int4_awq`, `w4a8_awq_beta`, ...). You can also pass any full config name exposed by ModelOpt (e.g. `NVFP4_DEFAULT_CFG`) or a YAML `--recipe` (e.g. `general/ptq/nvfp4_default-kv_fp8`, authoritative for quant_cfg + algorithm + KV-cache). KV-cache quantization can be enabled on top via `--kv_cache_quant` (e.g. `fp8`, `nvfp4`).

**Step 1 — quantize** Qwen3-8B to NVFP4 on 2 GPUs (Tensor Parallelism = 2) using 1024 samples from default dataset (Mix of [`cnn_dailymail`](https://huggingface.co/datasets/abisee/cnn_dailymail) and [`nemotron-post-training-dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2)) for calibration (sequence length = 4096):

<!-- modelopt-snippet: bridge-quantize -->
```bash
torchrun --nproc_per_node 2 quantize.py \
    --hf_model_name_or_path "${MODEL:-Qwen/Qwen3-8B}" \
    --quant_cfg nvfp4 \
    --tp_size 2 \
    --calib_batch_size 1 \
    --seq_length "${SEQ_LENGTH:-4096}" \
    --calib_dataset_name "${CALIB_DATA:-cnn_nemotron_v2_mix}" \
    --calib_num_samples "${CALIB_SAMPLES:-1024}" \
    --export_megatron_path "${OUTPUT_ROOT:-/tmp}/Qwen3-8B-NVFP4-megatron"
```

> [!NOTE]
> Data parallelism is implicit: `DP = world_size / (tp_size * pp_size * cp_size)`. Launching with more GPUs than `tp_size * pp_size * cp_size` shards calibration across the extra data-parallel ranks (e.g. `torchrun --nproc_per_node 8 quantize.py --tp_size 2` runs with DP=4).

**Step 2 — export** the Megatron checkpoint to a deployable HuggingFace checkpoint:

Set `--megatron_path` to the PTQ checkpoint or saved QAD iteration, including its
ModelOpt reconstruction state and tensor shards.
For MoE models, keep the iteration's `run_config.yaml` when copying a checkpoint.
Megatron can save grouped and sequential expert weights under identical names.
If a sequential checkpoint lacks this file and the expert names are ambiguous,
pass `--no_moe_grouped_gemm` to QAD or export.

Packed deployment uses `AutoBridge.save_hf_pretrained_modelopt()` when the installed
Megatron-Bridge supports the checkpoint. ModelOpt's deprecated native exporter remains
a compatibility fallback for unsupported formats, layouts, or extra modules.

| Purpose | Export option | Quantized weight storage |
| --- | --- | --- |
| **Deployment** | Omit `--vllm_fakequant_export` | Packed weights and format metadata (**packed IQ2_XXS** for IQ2_XXS checkpoints). |
| **Evaluation** | Add `--vllm_fakequant_export` | **Fake-quantized** values folded into floating-point tensors. |

<!-- modelopt-snippet: bridge-export -->
```bash
torchrun --nproc_per_node 2 export_quantized_megatron_to_hf.py \
    --hf_model_name_or_path "${MODEL:-Qwen/Qwen3-8B}" \
    --megatron_path "${OUTPUT_ROOT:-/tmp}/Qwen3-8B-NVFP4-megatron" \
    --pp_size 2 \
    --export_unified_hf_path "${OUTPUT_ROOT:-/tmp}/Qwen3-8B-NVFP4-hf"
```

> [!NOTE]
> Megatron-Bridge writes the export at any `--tp_size` / `--ep_size` / `--pp_size`, with the quantization config inline in `config.json`, when it can export every enabled quantizer, KV-cache ones (e.g. `--kv_cache_quant fp8` or a `*-kv_fp8*` recipe) included. A VLM's language-model-only QAD checkpoint is loaded over the HF weights, so the export carries the HF vision tower. GGML / IQ formats export through Megatron-Bridge too, at any `--tp_size` that leaves each tensor-parallel shard whole 256-value (IQ) or 32-value (`q8_0`) blocks along its input dimension. Otherwise, and for a model whose bridge post-processes exported weights (e.g. Nemotron 3.5 Super VL), ModelOpt's Megatron exporter writes it and `--tp_size` above 1 raises: use `--pp_size` (or `--ep_size`) to shard a large model across GPUs instead, except for GGML / IQ formats, which it exports at `--tp_size 1 --pp_size 1` only. ModelOpt's Megatron exporter refuses Megatron-Bridge 0.8's hybrid Qwen3.5 models, so these fallbacks don't apply to them.

For a model with an EAGLE-3 draft (trained after `mtsp.convert`), `--export_extra_modules` writes only the draft, at any `--tp_size` / `--pp_size`, to `--export_unified_hf_path` with `modelopt.torch.export.export_megatron_speculative_draft`, in the Hugging Face format of drafts trained with Hugging Face; export the base model in a separate run without the flag.

Use `--exclude_mtp` to omit auxiliary MTP blocks from the constructed model and HF
configuration with either writer. It does not force the native fallback or restrict
Bridge-compatible tensor/pipeline parallelism. Native mapping constraints apply only
when that fallback is selected; explicit native requests are checked before loading.
For native mappings that require an empty output directory, use a new destination
after an interrupted export.

> [!TIP]
> To recover the accuracy lost during quantization, fine-tune the quantized Megatron checkpoint (from step 1) with [Quantization Aware Distillation (QAD)](#quantization-aware-distillation-qad) before running the step 2 export.

To see the full usage for advanced configurations, run `torchrun --nproc_per_node 1 quantize.py --help` (or `export_quantized_megatron_to_hf.py --help`).

### MoE FC2 calibration

Megatron MoE PTQ and AutoQuantize calibrate unweighted FC2 inputs and apply router
probabilities after FC2, matching vLLM's placement.

QAD restores placement from ModelOpt state; legacy checkpoints keep pre-FC2
weighting. Changing placement requires fresh PTQ on an unquantized model and
a fresh layerwise directory.

Supports SequentialMLP and TEGroupedMLP. Models using the TE operation fuser or
`moe_apply_probs_on_input` retain native placement. Post-FC2 weighting does not
support zero-copy buffers.

### Vision-Language Models (VLMs)

For a vision-language model (e.g. Qwen3.5-VL, Gemma3-VL), `quantize.py` automatically quantizes only the **language model** and leaves the vision tower and vision-language projector in full precision, then saves the full VLM back as a Megatron checkpoint. The calibration modality is inferred from `--calib_dataset_name`:

- An **image-text** dataset (the default for VLMs, `nemotron_vlm_dataset_v2`) drives the full VLM forward, so the language model is calibrated on vision-conditioned activations.
- A **text** dataset runs text-only calibration of the language model (vision tower idle).

> [!NOTE]
> HuggingFace unified export (`export_quantized_megatron_to_hf.py`) of a quantized VLM covers **Qwen3-VL** and **Qwen3.5-VL**. Other VLMs such as Gemma3-VL are saved in Megatron checkpoint format only.

### Tracking runs with MLflow

Set MLflow's own `MLFLOW_TRACKING_URI`, or pass `--mlflow <tracking-uri>`, to record a run on an MLflow server. Every script here that writes a checkpoint takes the flag — [`prune_minitron.py`](#pruning), `quantize.py`, [`distill.py`](#distillation), `export_quantized_megatron_to_hf.py` and `export_distilled_megatron_to_hf.py` — and they share one experiment-name convention, so a pruning, a quantization, the distillation that refines its checkpoint and the export that deploys it can be found together. (One gap remains: `distill.py --hf_export_path` writes its HuggingFace checkpoint from rank 0, which is not the rank that owns that run, so it carries no pointer.)

<!-- modelopt-snippet: bridge-mlflow -->
```bash
torchrun --nproc_per_node 2 quantize.py \
    --hf_model_name_or_path "${MODEL:-Qwen/Qwen3-8B}" \
    --recipe general/ptq/nvfp4_default-kv_fp8 \
    --tp_size 2 \
    --export_megatron_path "${OUTPUT_ROOT:-/tmp}/Qwen3-8B-NVFP4-megatron" \
    --mlflow "${MLFLOW_TRACKING_URI:?set the tracking URI}"
```

The run opens *before* the model loads, so a bad URI fails in seconds rather than after a full calibration. Only the master rank uploads: the invocation, every argument as a searchable param, the resolved recipe, that rank's log and the quantizer summary — plus `.experiment.json` written into `--export_megatron_path` once the checkpoint is saved, so a checkpoint on disk names the run that produced it. A failed run is still recorded, with its traceback.

`--mlflow_experiment` defaults to `$USER/<script>/<model basename>-<variant>` — the variant being the pruning target for `prune_minitron.py`, the recipe name for `quantize.py`, the student checkpoint for `distill.py`, and the Megatron checkpoint for the export — and `--mlflow_run_name` to the UTC start time. Authentication uses MLflow's own environment variables. See the [`hf_ptq` README](../hf_ptq/README.md#tracking-runs-with-mlflow) for the full artifact list and the `$MLFLOW_TRACKING_URI` semantics.

`distill.py` — whether it is distilling a pruned BF16 student or running [QAD](#quantization-aware-distillation-qad) from a quantized one — works differently under the hood. It is a training loop, and Megatron-Bridge logs to MLflow from inside it, so the run is opened here and Megatron-Bridge joins it: you get the invocation, every argument and a run log, plus the per-iteration training metrics and the full resolved config that only Megatron-Bridge can see, alongside the existing `--wandb_project` and TensorBoard logging. Two differences worth knowing:

- Uploading checkpoints as MLflow artifacts is **off** by default here, where Megatron-Bridge turns it on: a distilled checkpoint is tens to hundreds of GB and would be pushed over HTTP on every save. Pass `--mlflow_log_checkpoints` to opt in.
- The run is opened on the last rank, because that is the rank Megatron-Bridge looks at for one to join. The uploaded `logs/distill.log` is therefore that rank's output; `print_rank_0` lines, which is most of what the script itself prints, stay on rank 0 and do not reach it.

## Distillation

This section shows how to distill a student model from a teacher model in the Megatron-Bridge framework.

This can be used stand-alone or after [Pruning](#pruning) / [Post-Training Quantization](#post-training-quantization) to recover accuracy of the model by distilling from the original model (teacher).

The [distill.py](distill.py) script supports both standard HuggingFace checkpoints and [Puzzletron AnyModel](../puzzletron/README.md) checkpoints as student/teacher inputs. Just pass the checkpoint path via `--student_hf_path` / `--teacher_hf_path`. The distilled model is saved to `<output_dir>/checkpoints` in Megatron distributed checkpoint format.

To distill a student whose weights live in a **Megatron checkpoint** (e.g. a quantized checkpoint from [quantize.py](quantize.py) for [Quantization Aware Distillation](#quantization-aware-distillation-qad), or a pruned checkpoint), additionally pass `--student_megatron_path` — `--student_hf_path` is still required to build the student architecture.

### Data Preparation

The distillation script expects pre-tokenized data in Megatron's binary format (`.bin` / `.idx` files).

See the **[Dataset Preparation README](../dataset/README.md#tokenizing-for-megatron-frameworks)**
for full instructions on tokenizing JSONL files and Hugging Face datasets and get the list of output prefixes that you can use for `--data_paths` argument.

Alternatively, pass `--sft --sft_dataset_root <dir>` to distill on **raw prompt-completion JSONL**
with the loss masked to the completion. The directory must hold `training.jsonl` (and
`validation.jsonl` when `--eval_iters > 0`) of `{"input": <prompt>, "output": <response>}` records, which are tokenized with
the model's own HuggingFace tokenizer. Both fields are tokenized **as written**, except that
leading and trailing spaces on each field are stripped — no chat template is applied. So if your
model expects role/turn markers, include them in the `"input"` field yourself, and express any
significant separator as a newline rather than a trailing space. A BOS token is prepended
automatically when the tokenizer prepends one at inference, so do not add it yourself; an EOS
token is appended after the response. A record longer than `--seq_length` is truncated from the
**start** of `"input"`, which drops any system prompt or opening role marker baked in there, so
pre-filter or pre-truncate the corpus if that matters.

To distill on **chat data** instead, pass `--sft --sft_hf_dataset <spec>`, where `<spec>` is a
local `<file>.jsonl` of `{"messages": [{"role": ..., "content": ...}, ...]}` records or a Hugging
Face Hub dataset `<hub_id>[:<split>]` (split defaults to `train`, and may be a slice such as
`train[:1000]`). Each conversation is rendered with the model's own chat template, and
`--sft_loss_mode` picks the trained tokens: every assistant turn (`assistant`, the default), only
the last one (`last_turn`), or the whole conversation (`full`). With `--eval_iters > 0`, also pass
`--sft_hf_validation` in the same format. This path needs a Megatron-Bridge with
`DirectHFSFTDatasetConfig`.

Megatron-Bridge pads every conversation to `--seq_length` when `--ep_size` > 1, so for MoE models
add `--sft_in_batch_packing --mbs 2 --moe_aux_loss_coeff 0`: each micro-batch packs two
conversations into one unpadded THD sequence, and the MoE load-balancing loss, which would also
run over padding, is dropped. Order the rows as pairs that fit together with the chat-blend
`pack_max_tokens` option ([Dataset Preparation README](../dataset/MEGATRON_DATA_PREP.md#chat-jsonl-blends-for-assistant-only-loss)).
Megatron-Bridge holds every row in host memory on each rank, so keep `train.jsonl` to the rows
the run needs.

With pre-tokenized data, `--document_boundaries` (`--mbs 1`, `--cp_size 1`) restricts attention to
each EOD-separated document of a window instead of the whole window. Tokenize the data with
`--append_eod`: the student tokenizer's EOS marks each document's end. Chat-template data has no
EOD between conversations, so distill.py rejects it.

Teacher and student must share a tokenizer — distillation scores the teacher on the student's
token ids, and the KD losses compare the two models' logits elementwise over the vocab dimension.

### Distillation with Real Data

Example usage to distill a 4B student (HF) from an 8B teacher (HF) on 8 GPUs (TP=8, PP=1):

<!-- modelopt-snippet: bridge-real-data -->
```bash
torchrun --nnodes 1 --nproc_per_node 8 distill.py \
    --tp_size 8 \
    --teacher_hf_path Qwen/Qwen3-8B \
    --student_hf_path Qwen/Qwen3-4B \
    --data_paths 1.0 "${DATA_PREFIX_1:?set a prepared Megatron data prefix}" 1.0 "${DATA_PREFIX_2:?set a prepared Megatron data prefix}" \
    --data_path_to_cache "${OUTPUT_ROOT:-/tmp}/dataset_indices_qwen3" \
    --seq_length 8192 \
    --mbs 1 \
    --gbs 768 \
    --train_iters 15000 \
    --lr 1e-4 \
    --min_lr 1e-5 \
    --lr_warmup_iters 50 \
    --eval_interval 100 \
    --eval_iters 32 \
    --log_interval 10 \
    --output_dir "${OUTPUT_ROOT:-/output}/qwen3_8b_to_4b_distill"
```

Tensorboard logging is enabled by default and logs are saved to `<output_dir>/tensorboard` directory.
To use Weights & Biases for logging, set the `WANDB_API_KEY` environment variable and pass the `--wandb_project` argument.
Optionally, you can also pass `--wandb_entity` and `--wandb_exp_name` arguments to group runs under a project and experiment name.

To measure the initial student's CE and distillation losses, add `--validate_only` to the command.
This skips training and evaluates the student at iteration 0.

To see all available arguments:

<!-- modelopt-snippet: bridge-distill-help -->
```bash
torchrun --nproc_per_node 1 distill.py --help
```

### Quick Test with Mock Data

Example usage with mock data for quick testing (no pre-tokenized data needed):

<!-- modelopt-snippet: bridge-distill -->
```bash
torchrun --nproc_per_node "${GPUS:-8}" distill.py \
    --tp_size "${GPUS:-8}" \
    --teacher_hf_path "${MODEL:-Qwen/Qwen3-0.6B}" \
    --student_hf_path "${MODEL:-Qwen/Qwen3-0.6B}" \
    --use_mock_data \
    --seq_length "${SEQ_LENGTH:-512}" \
    --mbs 1 \
    --gbs "${GLOBAL_BATCH:-8}" \
    --train_iters "${TRAIN_ITERS:-100}" \
    --eval_interval "${EVAL_INTERVAL:-10}" \
    --eval_iters "${EVAL_ITERS:-4}" \
    --lr_warmup_iters "${WARMUP_ITERS:-50}" \
    --output_dir "${OUTPUT_ROOT:-/tmp}/test_distill"
```

### Vision-Language Models (VLMs)

For a vision-language model (e.g. Qwen3.5-VL, Gemma3-VL), `distill.py` distills only the **language model** (on text data) and leaves the vision tower and projector untouched — matching the pruning and quantization behavior. It composes with pruning and QAD (`--student_megatron_path`) exactly as for LLMs, and the HF export reuses `--student_hf_path` (no `--student_hf_model` needed).

<!-- modelopt-snippet: bridge-vlm-template -->
```bash
torchrun --nproc_per_node 8 distill.py \
    --tp_size 8 \
    --teacher_hf_path Qwen/Qwen3-VL-2B-Thinking \
    --student_hf_path Qwen/Qwen3-VL-2B-Thinking \
    ...
```

### Converting to Hugging Face format (optional)

A **non-quantized** distilled checkpoint (LLM or VLM) is saved in Megatron distributed format. If you need a HuggingFace checkpoint, there are two ways to convert it (for a **QAD** checkpoint, which retains quantization state, use [export_quantized_megatron_to_hf.py](export_quantized_megatron_to_hf.py) instead — see [QAD](#quantization-aware-distillation-qad)):

**Inline** -- add `--hf_export_path` to the `distill.py` command to automatically convert the **final** checkpoint after distillation:

<!-- modelopt-snippet: bridge-inline-export-template -->
```bash
torchrun --nnodes 1 --nproc_per_node 8 distill.py \
    ... \
    --hf_export_path /path/to/save/distilled_hf_ckpt
```

`--student_hf_path` builds the student and provides the exported config / tokenizer. `--student_hf_model` is a reference HF model with a **homogeneous** architecture, used as the export template only for **heterogeneous** (Puzzletron/NAS) students; for homogeneous models and VLMs, omit it -- it defaults to `--student_hf_path`.

**Separate conversion** -- convert **any** saved iteration (intermediate or final) with [export_distilled_megatron_to_hf.py](export_distilled_megatron_to_hf.py):

<!-- modelopt-snippet: bridge-single-export-template -->
```bash
torchrun --nproc_per_node 1 export_distilled_megatron_to_hf.py \
    --student_hf_path <student_hf_model_or_path> \
    --megatron_path <distill_output_dir>/checkpoints/iter_<iter_number> \
    --hf_export_path /path/to/save/distilled_hf_ckpt
```

Use `--export_iterations` to export multiple saved checkpoints, for example to evaluate how model
quality changes during distillation. To export multiple iterations, keep those Megatron checkpoints
during distillation. The default is to keep the last 5 checkpoints; set `--checkpoint_keep_last -1`
to keep all saved checkpoints.

Then export all retained checkpoints, with one Hugging Face checkpoint written per
`iter_<iteration>` subdirectory:

<!-- modelopt-snippet: bridge-distill-export -->
```bash
torchrun --nproc_per_node 1 export_distilled_megatron_to_hf.py \
    --student_hf_path "${MODEL:-Qwen/Qwen3-0.6B}" \
    --megatron_path "${OUTPUT_ROOT:-/tmp}/test_distill/checkpoints" \
    --hf_export_path "${OUTPUT_ROOT:-/tmp}/hf_validation" \
    --export_iterations all
```

The export path contains one loadable Hugging Face checkpoint per exported iteration:

<!-- modelopt-snippet: bridge-output-tree -->
```text
hf_validation/
├── iter_0000100/
├── iter_0000200/
└── iter_0000300/
```

To export selected iterations instead, use `--export_iterations 200 400 600`.

### Quantization Aware Distillation (QAD)

To recover the accuracy lost during [Post-Training Quantization](#post-training-quantization), distill the quantized model (student) from the original, unquantized model (teacher). Pass the quantized **Megatron checkpoint** produced by `quantize.py` via `--student_megatron_path` (the ModelOpt quantizers are restored automatically, so distillation trains the fake-quantized student), while `--student_hf_path` provides the student architecture and `--teacher_hf_path` points to the original unquantized model.

If you do not already have a suitable QAD dataset, start with
[data/nemotron-cascade-2-blend.yaml](data/nemotron-cascade-2-blend.yaml). It defines a general-purpose
mixture of SFT data for QAD. Copy it, set the tokenizer for the target model, and adjust the output directory,
sources, and weights as needed before preparing data. Its default 17.3-billion-token budget covers 1000
iterations at global batch size 512 and sequence length 32768, including a 1% validation holdout and margin.
Recalculate the budget when changing those settings, and keep the prepared data unchanged when resuming.

We also use a smaller learning rate for QAD:

<!-- modelopt-snippet: bridge-qad -->
```bash
torchrun --nproc_per_node 8 distill.py \
    --tp_size 8 \
    --teacher_hf_path Qwen/Qwen3-8B \
    --student_hf_path Qwen/Qwen3-8B \
    --student_megatron_path "${QUANTIZED_CHECKPOINT:?set the PTQ Megatron checkpoint path}" \
    --data_paths 1.0 "${DATA_PREFIX_1:?set a prepared Megatron data prefix}" 1.0 "${DATA_PREFIX_2:?set a prepared Megatron data prefix}" \
    --data_path_to_cache "${OUTPUT_ROOT:-/tmp}/dataset_indices_qwen3" \
    --seq_length 8192 \
    --gbs 768 \
    --train_iters 1000 \
    --lr 1e-5 \
    --min_lr 5e-6 \
    --output_dir "${OUTPUT_ROOT:-/output}/qwen3_8b_nvfp4_qad"
```

For full-vocabulary KL with tensor parallel size 1, optionally add
`--logit_kl_chunk_size 128` to bound FP32 temporary memory in both forward and backward.
The size counts sequence positions. Each chunk processes up to
`chunk size * micro-batch size` token rows, retaining the full vocabulary and the same loss objective.
For example, `--logit_kl_chunk_size 128 --mbs 8` processes up to 1024 token rows per chunk.
Omitting the flag leaves chunking disabled (`None`). It cannot be combined with
`--logit_kl_top_k`.

With pipeline parallelism, the last stage also runs the teacher and student output layers and the KD loss, and
stage `k` holds `pp_size - k` micro-batches of activations in flight. An even layer split with uniform full
recompute therefore leaves the other stages idle while they wait for the last one. Balance the pipeline by giving the
last stage fewer layers, and recompute fewer layers on later stages, which have memory to spare. For example, for
Qwen3-8B (36 layers) on 4 pipeline stages, this places 10/10/10/6 layers:

```bash
    --pp_size 4 \
    --num_layers_in_first_pipeline_stage 10 --num_layers_in_last_pipeline_stage 6 \
    --recompute_granularity full --recompute_method block \
    --recompute_num_layers_per_stage 7 5 2 2
```

The split applies to both student and teacher, so it must be valid for each. The best values depend on the model,
sequence length, and GPU memory: measure per-stage time and memory over a few iterations before choosing them.

Each micro-batch forward, and each activation recomputation, fake-quantizes all student weights again, although they
only change at the optimizer step. `--fake_quant_weight_cache` fake-quantizes each weight once per step and reuses it.
This keeps an extra BF16 copy of the student's quantized weights on every GPU. The step is bit-identical to an
uncached one. It needs a straight-through weight gradient (`pass_through_bwd`, the default). The more micro-batches
per step, and the more expensive the weight format, the more it saves.

A frozen MTP head (`--freeze_mtp`, or by default with `--kd_loss_alpha 1.0` and the MTP head left out of quantization)
still runs at every training micro-batch, in the student and in the teacher: its layers and an extra pass through the
output layer. `--skip_frozen_mtp` skips it in training. Evaluation still runs it, and its weights are saved and exported
unchanged. The KD loss is unchanged. The gradients lose only what the MTP layers add through MoE auxiliary losses, and
the MTP loss and acceptance-rate metrics are no longer logged, so check MTP acceptance after export. The logged
TFLOP/s still counts the MTP head and the MoE load-balancing loss reads slightly lower, so compare step times instead.
It supports GPTModel-based models such as Qwen3.5 / Qwen3.6 with `--pp_size 1`.

The distilled checkpoint retains the ModelOpt quantization state, so it can be converted to a deployable HuggingFace checkpoint with [export_quantized_megatron_to_hf.py](export_quantized_megatron_to_hf.py) (point `--megatron_path` at `${OUTPUT_ROOT:-/output}/qwen3_8b_nvfp4_qad/checkpoints`), exactly like the PTQ checkpoint in [step 2 above](#post-training-quantization).

#### FP4 recurrent-state QAD

Use `distill.py` for a Qwen Gated DeltaNet (GDN) or Kimi-Linear (KDA) language model. For
Qwen3.5, use a vision-language checkpoint. Its vision tower stays unchanged. Megatron-Bridge 0.8
cannot build a text-only Qwen3.5 checkpoint for `distill.py`. Select one of these recipes for the
student. The teacher keeps its original state precision.

| Layer | State normalization (SN) | Zero-biased stochastic rounding (ZBSR) |
| --- | --- | --- |
| GDN | `general/ptq/gdn_state_e2m1_k128_rne_norm` | `general/ptq/gdn_state_e2m1_k128_zbsr` |
| KDA | `general/ptq/kda_state_e2m1_k128_rne_norm` | `general/ptq/kda_state_e2m1_k128_zbsr` |

Each recipe simulates E2M1 with one FP32 scale across 128 keys per head and value row.
The prompt stays in full precision. Each recurrent step produces its output before rounding
the updated state for the next token. Backward uses a straight-through estimator and reuses
the forward random draws. This simulates accuracy in floating-point buffers. It does not pack
the state into four-bit storage.

State QAD needs `vllm==0.30.0` for the native prefill kernels and `fla-core>=0.5.2,<0.6.1` for
backward. Megatron-Core 0.21 cannot import its FLA modules from 0.6.1 or later. The
`nemo:26.12` container has a matching FLA but no vLLM. Install vLLM without its dependencies,
which would change the container's PyTorch. Add `cbor2`, which the kernels import, and Triton
3.8, because the kernels use block pointers, which Triton 3.9 removed:

```bash
python -m pip install --no-deps vllm==0.30.0 cbor2 triton==3.8.0
```

Only the prefill kernels are used from this installation. Serve the exported model from a vLLM
0.30.0 container instead.

The state policy must be the only enabled quantization of the student. `distill.py` refuses a
recipe that also quantizes weights or activations, because the export cannot preserve both.

Use `--sft_dataset_root` with prompt-completion JSONL data. This example uses a Qwen3.5
checkpoint, four GPUs and a maximum of 8,192 recurrent steps per response.

```bash
torchrun --nproc_per_node=4 distill.py \
    --student_hf_path "$MODEL" --teacher_hf_path "$MODEL" \
    --linear_attention_recipe general/ptq/gdn_state_e2m1_k128_rne_norm \
    --sft --sft_dataset_root "$DATA" --seq_length 16384 \
    --decode_tokens 8192 --decode_window_position random \
    --tp_size 4 --pp_size 1 --cp_size 1 --mbs 1 --gbs 32 \
    --kd_loss_alpha 1.0 --logit_kl_top_k 256 --recompute_gdn \
    --lr 1e-5 --min_lr 1e-6 --lr_warmup_iters 0 --train_iters 200 \
    --eval_iters 0 --save_interval 20 --output_dir "$RUN"
```

The random window is deterministic for each tokenized row and seed, including across
tensor-parallel ranks and resumes. The prefix extends up to the selected window. Loss
includes the shifted label at its start and excludes later tokens. The default `end` selects
the response suffix. Omit `--decode_tokens` for the full response, or use `--prefill_tokens`
for a fixed split with token-only data. SFT requires PP=1. All state runs require CP=1.

Pass `--teacher_serving_arithmetic` to use the student's recurrence arithmetic with disabled
quantizers on the teacher. To resume, keep the same recipe and output directory. To start
from a PTQ Megatron checkpoint, add `--student_megatron_path`.

Export into a fresh directory. For a GDN model that does not fit on one GPU, raise
`--nproc_per_node` and `--tp_size` together. Kimi-Linear exports on **one rank**. The state
recipe in `linear_attention_recipe.yaml` is required for
[vLLM evaluation](../vllm_serve/README.md#fp4-gdn-and-kda-state-simulation).

```bash
torchrun --nproc_per_node=1 export_quantized_megatron_to_hf.py \
    --hf_model_name_or_path "$MODEL" --megatron_path "$RUN/checkpoints/iter_0000200" \
    --vllm_fakequant_export --export_unified_hf_path "$EXPORT"
```

#### Evaluating a QAD checkpoint in vLLM with fake quantization

For **fake-quantized evaluation** of a format vLLM has no kernels for (e.g. NVFP4 on Hopper, GGML IQ2, or a custom research format), export with `--vllm_fakequant_export`. ModelOpt folds weight quantizers into floating-point weights, then saves them with Megatron-Bridge. Use a matching HF reference for `--hf_model_name_or_path`; encoded references need the dtype-preserving Bridge API described below. Trained weights and ModelOpt state come from `--megatron_path`; the reference is not a GPTQ parent checkpoint. This supports TP / EP / PP and VLMs. Enabled activation and KV-cache quantizers go to `quantizer_state.pth` (ranges) and `quant_recipe.yaml` (settings), both under HF names:

```bash
torchrun --nproc_per_node 8 export_quantized_megatron_to_hf.py \
    --hf_model_name_or_path Qwen/Qwen3-8B \
    --megatron_path /output/qwen3_8b_nvfp4_qad/checkpoints \
    --tp_size 8 \
    --vllm_fakequant_export \
    --export_unified_hf_path "${OUTPUT_ROOT:-/tmp}/Qwen3-8B-NVFP4-QAD-vllm-fq"
```

Serve the export with [vllm_serve_fakequant.py](../vllm_serve/vllm_serve_fakequant.py), which loads both sidecars automatically, then run your evaluations against the server:

```bash
python3 ../vllm_serve/vllm_serve_fakequant.py "${OUTPUT_ROOT:-/tmp}/Qwen3-8B-NVFP4-QAD-vllm-fq" -tp 8 --port 8000
```

Weight-only formats leave no quantizer enabled after folding, so no sidecars are
written and stock `vllm serve` loads the floating-point HF checkpoint. A matching
reference keeps BF16, FP32 and integer tensors in their respective formats.

ModelOpt selects `weight_dtype="megatron"` to retain the converted tensor values
and dtypes. Encoded HF references require this API in
[Megatron-LM #10249](https://github.com/NVIDIA/Megatron-LM/pull/10249) and support
for the model and source format. Use the
[consolidated Bridge environment](https://github.com/NVIDIA/Megatron-LM/tree/main/examples/bridge#environment)
with the `bridge` extra for export, separate from the standalone training
environment. Older Bridge versions require a matching floating-point reference.

This evaluation path does not call the deprecated native writer, which remains
available only as a packed-export fallback.
`--modelopt_megatron_exporter` selects the packed compatibility writer and cannot
be combined with `--vllm_fakequant_export`. Packed deployment continues to prefer
`AutoBridge.save_hf_pretrained_modelopt()`.

### Full-rank routed-expert QAD

Use an adapter-free, fake-quantized student with uncompressed floating weights.
The standard distillation command accepts `--trainable_params` (alias `--trainable_parameter_patterns`); for
DeepSeek-V4-Flash with SequentialMLP experts, append:

```bash
--no_moe_grouped_gemm \
--trainable_params \
  '*.local_experts.*.linear_fc1.weight' \
  '*.local_experts.*.linear_fc2.weight'
```

Every pattern must match each local model chunk; stages without matches are unsupported.
Only selected parameters in the distilled student train; the teacher stays frozen.
For VLMs, names are relative to `language_model`; vision/projector settings are untouched.
Quantizers and activation gradients remain enabled; unsupported activation stacks are rejected.

Reuse the selection and `--student_megatron_path` with ModelOpt state on native resume;
selection fails if that state has not been restored before wrapping. Native checkpointing
restores FP32 masters, Adam state, and training counters afterward.
Use Bridge/Core versions with HybridModel support.

### QDQ weights from PTQ

Prepare QDQ-initialized weights during PTQ, before QAD starts:

```bash
torchrun --nproc_per_node 2 quantize.py \
    --hf_model_name_or_path Qwen/Qwen3-8B \
    --recipe general/ptq/fp8_default-kv_fp8 \
    --tp_size 2 --output_qdq_weight \
    --export_megatron_path /output/qwen3_qdq
```

`--output_qdq_weight` saves decoded floating-point weights and quantization state for QAD.
Use an uncompressed, adapter-free checkpoint and load it with
`distill.py --student_megatron_path /output/qwen3_qdq`.
PTQ prepares all enabled quantized weights; choose trainable parameters during QAD.

- **GGML IQ PTQ:** keep the original super-block scales fixed during QAD; local scale indices,
  codes, and signs can change.
- **GPTQ / imatrix:** preserve the existing fixed super-block scales and FP32 importance.

Shared or sequential GGML PTQ quantizers are unsupported.

> **Note:** Super-block scale pinning applies to GGML IQ formats. Other formats retain their existing
> quantization behavior; for example, dynamic NVFP4 reuses its calibrated global scale but
> recomputes local scales for each 16-weight block. Exact round-trip equality is not guaranteed
> for these formats or BF16 transforms.

For custom PTQ, call `mtq.initialize_qdq_weights(model)` once after calibration or restoration,
before saving the checkpoint. Do not repeat it during training or resume.

### LoRA QAD

Add `--lora_rank` to PTQ to train low-rank weight updates with the usual QAD flow:

<!-- modelopt-snippet: bridge-lora-ptq -->
```bash
torchrun --nproc_per_node 2 quantize.py \
    --hf_model_name_or_path Qwen/Qwen3-0.6B \
    --recipe general/ptq/nvfp4_default-kv_fp8 \
    --tp_size 2 --lora_rank 8 --lora_alpha 16 \
    --export_megatron_path /output/qwen3_06b_nvfp4_lora
```

PTQ calibrates the quantizers before adding the adapters. The backbone is frozen; `A` starts
random and `B` starts at zero. Each linear layer quantizes `W + (alpha / rank) B @ A` before
its matrix multiplication. The default targets are `linear_qkv`, `linear_proj`, `linear_fc1`,
and `linear_fc2`; select other module-name globs with `--lora_target_modules`.

Run `distill.py` with this checkpoint as `--student_megatron_path`, just as for regular QAD.
ModelOpt reconstructs the quantizers and factors before DDP and optimizer setup, then loads
the distributed checkpoint tensors. Resuming the output directory also restores the optimizer.

`export_quantized_megatron_to_hf.py` merges the factors into the backbone before exporting a
standalone quantized checkpoint. Deployment does not require a LoRA adapter. The Python APIs
are `modelopt.torch.quantization.enable_quant_lora` and `merge_quant_lora`.

Supported targets are fake-quantized dense PyTorch and Megatron/Transformer Engine linear
layers, including tensor-parallel row/column and fused layer-normalization linear layers.
Grouped MoE experts, shared target weights, and compressed quantized weights are unsupported.
On MoE architectures without a ModelOpt export mapping, PTQ keeps sequential experts
for the default LoRA targets and for wildcards in the final module name.
To keep the provider's layout for attention-only LoRA,
use `--lora_target_modules '*.linear_qkv' '*.linear_proj'`.
Merge adapters with `merge_quant_lora` before using weight-folding APIs. Full activation
recomputation is supported without unfreezing the backbone. The backbone remains
in floating point and the implementation forms dense weight updates, so memory savings come
primarily from the smaller optimizer state rather than compressed backbone storage.

### Slurm Usage

To run the distillation script on a Slurm cluster for multi-node training, you just need use `python` instead of `torchrun` and set the number of nodes using `#SBATCH --nodes=<num_nodes>` clause in your Slurm script.

### Distillation Results

See [examples/pruning/](../pruning/README.md#tutorials--results) for distillation experiment results covering Minitron and Puzzletron pruning algorithms.

## Pruning

This section shows how to prune a HuggingFace model using Minitron algorithm in Megatron-Bridge framework. Checkout other available pruning algorithms, supported frameworks and models, and general pruning getting-started in the [pruning README](../pruning/README.md).

The script supports three NAS-based pruning targets and one manual export mode:

| Mode | Flag | Description |
| :---: | :---: | :--- |
| NAS | `--prune_target_params` | Prune to a target total parameter count |
| NAS | `--prune_target_active_params` | Prune to a target active parameter count (useful for MoE models). For non-MoE models, this is equivalent to `--prune_target_params`. |
| NAS | `--prune_target_memory_mb` | Prune to a target memory footprint in MB (weights + KV-cache) for a given batch size and sequence length assuming BF16 precision |
| Manual | `--prune_export_config` | Prune directly to a specified architecture config (no NAS). Useful if you want to take top K candidates and do a short knowledge distillation before selecting the best model. |

Multiple NAS targets can be combined — e.g. `--prune_target_params 6e9 --prune_target_memory_mb 12288` finds the best model with under 6B params and under 12GB memory footprint at (default) batch size 1 and sequence length 4096 assuming BF16 precision.

**Prune by total parameter count** — prune Qwen3-8B to 6B on 2-GPUs (Pipeline Parallelism = 2) while skipping pruning of `num_attention_heads` using following defaults:
    1024 samples from [`nemotron-post-training-dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2) for calibration,
    at-most 20% depth (`num_layers`) and 40% width is pruned per prunable hparam (`hidden_size`, `ffn_hidden_size`, ...),
    top-10 candidates are evaluated for MMLU score (5% sampled data) to select the best model.

<!-- modelopt-snippet: bridge-prune-params -->
```bash
torchrun --nproc_per_node 2 prune_minitron.py \
    --pp_size 2 \
    --hf_model_name_or_path "${MODEL:-Qwen/Qwen3-8B}" \
    --prune_target_params 6e9 \
    --hparams_to_skip num_attention_heads \
    --output_hf_path "${OUTPUT_ROOT:-/tmp}/Qwen3-8B-Pruned-6B"
```

**Prune by active parameter count** — useful for MoE models where most experts are inactive per token (e.g. prune Nemotron-3-Nano-30B-A3B-BF16 (3.6B active params) to 3B active params):

<!-- modelopt-snippet: bridge-prune-active -->
```bash
torchrun --nproc_per_node 2 prune_minitron.py \
    --pp_size 2 \
    --hf_model_name_or_path nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 \
    --prune_target_active_params 3e9 \
    --output_hf_path "${OUTPUT_ROOT:-/tmp}/Nemotron-3-Nano-30B-A3B-BF16-Pruned-3B-Active"
```

**Prune by memory footprint** — prune to fit a target GPU memory budget (weights + KV-cache at the given sequence length and batch size, assuming BF16):

<!-- modelopt-snippet: bridge-prune-memory -->
```bash
torchrun --nproc_per_node 2 prune_minitron.py \
    --pp_size 2 \
    --hf_model_name_or_path "${MODEL:-Qwen/Qwen3-8B}" \
    --prune_target_memory_mb 12288 \
    --seq_length 4096 \
    --calib_batch_size 1 \
    --output_hf_path "${OUTPUT_ROOT:-/tmp}/Qwen3-8B-Pruned-12GB"
```

**Manual pruning** — prune directly to a specified architecture (no NAS, no score evaluation):

<!-- modelopt-snippet: bridge-prune-manual -->
```bash
PRUNE_CONFIG=${PRUNE_CONFIG:-'{"hidden_size":3584,"ffn_hidden_size":9216}'}
torchrun --nproc_per_node 2 prune_minitron.py \
    --pp_size 2 \
    --hf_model_name_or_path "${MODEL:-Qwen/Qwen3-8B}" \
    --prune_export_config "$PRUNE_CONFIG" \
    --calib_dataset_name "${CALIB_DATA:-nemotron-post-training-dataset-v2}" \
    --calib_num_samples "${CALIB_SAMPLES:-1024}" \
    --seq_length "${SEQ_LENGTH:-4096}" \
    --output_hf_path "${OUTPUT_ROOT:-/tmp}/Qwen3-8B-Pruned-6B-manual"
```

To see the full usage for advanced configurations, run:

<!-- modelopt-snippet: bridge-prune-minitron-help -->
```bash
torchrun --nproc_per_node 1 prune_minitron.py --help
```

> [!TIP]
> If number of layers in the model is not divisible by number of GPUs i.e. pipeline parallel (PP) size, you can configure
> uneven PP by setting `--num_layers_in_first_pipeline_stage` and `--num_layers_in_last_pipeline_stage`.
> E.g. for Qwen3-8B with 36 layers and 8 GPUs, you can set both to 3 to get 3-5-5-5-5-5-5-3 layers per GPU.

> [!NOTE]
> NAS-based pruning requires ~2x the GPU memory of Manual pruning because it needs to simultaneously hold original model while evaluating each pruned candidate.

> [!NOTE]
> Multi-token-prediction (MTP) heads (e.g. Qwen3.5) are not pruned yet — they are dropped for the prune run and the saved checkpoint has no MTP. Autoregressive inference is unaffected; for speculative decoding, run a short MTP SFT on the pruned model.

### Vision-Language Models (VLMs)

For a vision-language model (e.g. Qwen3.5-VL, Gemma3-VL), `prune_minitron.py` automatically prunes only the **language model** and leaves the vision tower intact, then saves the full VLM back. All the pruning modes above (parameter count, active parameter count, memory footprint, and manual `export_config`) work unchanged, with two VLM-specific caveats:

- The `--prune_target_params` / `--prune_target_active_params` / `--prune_target_memory_mb` targets (and `export_config` dimensions) apply to the **language model only** — the (unpruned) vision tower's parameters are *not* counted, so the full saved VLM will be larger than the target.
- `hidden_size` is never pruned for VLMs (it is shared with the vision projector).

<!-- modelopt-snippet: bridge-prune-vlm -->
```bash
torchrun --nproc_per_node 2 prune_minitron.py \
    --pp_size 2 \
    --hf_model_name_or_path Qwen/Qwen3.5-4B \
    --prune_target_params 3e9 \
    --output_hf_path "${OUTPUT_ROOT:-/tmp}/Qwen3.5-4B-Pruned-3B"
```

## Sanity-Check Generation

[generate_vllm.py](generate_vllm.py) runs a quick generation check on an exported HuggingFace checkpoint using vLLM — a useful smoke test for a **quantized**, **pruned**, or **distilled** model to confirm it still produces coherent text. For quantized checkpoints, vLLM auto-detects the ModelOpt quantization from the `quantization_config` in the exported `config.json` (ModelOpt's Megatron exporter also writes `hf_quant_config.json`), so no extra flags are needed. Run it in a vLLM environment (see [Pre-Requisites](#pre-requisites)):

<!-- modelopt-snippet: bridge-generation -->
```bash
# Quantized model
python3 generate_vllm.py --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 --trust_remote_code

# Pruned model
python3 generate_vllm.py --model "${PRUNED_CHECKPOINT:?set the pruned Hugging Face checkpoint path}"
```

> [!NOTE]
> `--trust_remote_code` is only needed for models that ship custom modeling code (e.g. Nemotron); Qwen models don't require it.

## Resources

- 📅 [Roadmap](https://github.com/NVIDIA/Model-Optimizer/issues/1699)
- 📖 [Documentation](https://nvidia.github.io/Model-Optimizer)
- 💡 [Release Notes](https://nvidia.github.io/Model-Optimizer/reference/0_changelog.html)
- 🐛 [File a bug](https://github.com/NVIDIA/Model-Optimizer/issues/new?template=1_bug_report.md)
- ✨ [File a Feature Request](https://github.com/NVIDIA/Model-Optimizer/issues/new?template=2_feature_request.md)
