# Post-training quantization (PTQ)

Quantization is an effective model optimization technique that compresses your models. Quantization with Model Optimizer can compress model size by 2x-4x, speeding up inference while preserving model quality.

Model Optimizer enables highly performant quantization formats including NVFP4, FP8, INT8, INT4 and supports advanced algorithms such as SmoothQuant, AWQ, SVDQuant, and Double Quantization with easy-to-use Python APIs.

This section focuses on Post-training quantization, a technique that reduces model precision after training to improve inference efficiency without requiring retraining.

<div align="center">

| **Section** | **Description** | **Link** | **Docs** |
| :------------: | :------------: | :------------: | :------------: |
| Pre-Requisites | Required & optional packages to use this technique | \[[Link](#pre-requisites)\] | |
| Getting Started | Learn how to optimize your models using PTQ to reduce precision and improve inference efficiency | \[[Link](#getting-started)\] | \[[docs](https://nvidia.github.io/Model-Optimizer/guides/1_quantization.html)\] |
| Support Matrix | View the support matrix to see quantization compatibility and feature availability across different models | \[[Link](#support-matrix)\] | |
| AutoQuantize | Automatically chooses layers/precisions for mixed precision quantization to enhanced inference performance and accuracy tradeoffs | \[[Link](#autoquantize)\] | \[[docs](https://nvidia.github.io/Model-Optimizer/guides/_pytorch_quantization.html#optimal-partial-quantization-using-auto-quantize)\] |
| Real Quant | Real Quant compresses model weights in a low-precision format to reduce memory requirements of quantization. | \[[Link](https://nvidia.github.io/Model-Optimizer/guides/_compress_quantized_models.html)\] | |
| Framework Scripts | Example scripts demonstrating quantization techniques for optimizing Hugging Face / Megatron-Bridge / Megatron-LM models | \[[Link](#framework-scripts)\] | |
| Evaluate Accuracy | Evaluate your model's accuracy! | \[[Link](#evaluate-accuracy)\] | |
| Exporting Checkpoints | Export to Hugging Face Unified Checkpoint and deploy on TRT-LLM/vLLM/SGLang | \[[Link](#exporting-checkpoints)\] | \[[docs](https://nvidia.github.io/Model-Optimizer/deployment/3_unified_hf.html)\] |
| Pre-Quantized Checkpoints | Ready to deploy Hugging Face pre-quantized checkpoints | \[[Link](#pre-quantized-checkpoints)\] | |
| Tracking runs with MLflow | Record a PTQ run on an MLflow server so it can be reproduced from its entry alone | \[[Link](#tracking-runs-with-mlflow)\] | |
| Resources | Extra links to relevant resources | \[[Link](#resources)\] | |

</div>

## Pre-Requisites

### Docker

For Hugging Face models, please use the TensorRT-LLM docker image (e.g., `nvcr.io/nvidia/tensorrt-llm/release:1.2.0`).
Visit our [installation docs](https://nvidia.github.io/Model-Optimizer/getting_started/2_installation.html) for more information.

Also follow the installation steps below to upgrade to the latest version of Model Optimizer and install example-specific dependencies.

### Local Installation

For Hugging Face models, install Model Optimizer with `hf` dependencies using `pip` from [PyPI](https://pypi.org/project/nvidia-modelopt/) and install the requirements for the example:

```bash
pip install -U nvidia-modelopt[hf]
pip install -r requirements.txt
```

For TensorRT-LLM deployment, please use the TensorRT-LLM docker image or follow their [installation docs](https://nvidia.github.io/TensorRT-LLM/installation/index.html).
Similarly, for vLLM or SGLang deployment, please use their installation docs.

## Getting Started

### 1. Quantize (Post Training Quantization)

With the simple API below, you can very easily use Model Optimizer to quantize your model. Model Optimizer achieves this by converting the precision of your model to the desired precision, and then using a small dataset (typically 128-512 samples) to [calibrate](https://nvidia.github.io/Model-Optimizer/guides/_basic_quantization.html) the quantization scaling factors. The accuracy of PTQ is typically robust across different choices of calibration data, by default Model Optimizer uses a mix of [`cnn_dailymail`](https://huggingface.co/datasets/abisee/cnn_dailymail) and [`nemotron-post-training-dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2). Users can try other datasets by easily modifying the `calib_set`.

```python
import modelopt.torch.quantization as mtq

# Setup the model
model = AutoModelForCausalLM.from_pretrained("...")

# Simplified example set up a calibration data loader with the desired calib_size
calib_set = get_dataloader(num_samples=calib_size)

# Prepare the calibration set and define a forward loop
def forward_loop(model):
    for batch in calib_set:
        model(batch)

# PTQ with in-place replacement to quantized modules
model = mtq.quantize(model, mtq.NVFP4_DEFAULT_CFG, forward_loop)
```

> *For higher NVFP4 PTQ accuracy, we recommend using `mtq.NVFP4_MLP_ONLY_CFG`, `mtq.NVFP4_EXPERTS_ONLY_CFG`, or `mtq.NVFP4_OMLP_ONLY_CFG` instead of `mtq.NVFP4_DEFAULT_CFG`. `NVFP4_MLP_ONLY_CFG` applies NVFP4 quantization to MLP (and MoE) layers, leaving attention layers unquantized. `NVFP4_EXPERTS_ONLY_CFG` quantizes only expert layers (`*mlp.experts*` and `*block_sparse_moe*`), useful for MoE models where dense MLP and attention stay in higher precision. `NVFP4_OMLP_ONLY_CFG` additionally quantizes the `o_proj` layer. All preserve accuracy in the sensitive attention QKV projections while still providing significant compression.*

### 2. Export Quantized Model

Once your model is quantized, you can now export that model to a checkpoint for easy deployment. \
We provide two APIs to export the quantized model:

- Unified Hugging Face checkpoints, which can be deployed on TensorRT-LLM (Pytorch and C++ backends), [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang).
- (Legacy) TensorRT-LLM checkpoints, a format that works with TensorRT-LLM C++ backend only.

#### Unified Hugging Face Checkpoints

```python
from modelopt.torch.export import export_hf_checkpoint

with torch.inference_mode():
    export_hf_checkpoint(
        model,  # The quantized model.
        export_dir,  # The directory where the exported files will be stored.
    )
```

Please reference our [framework scripts](#framework-scripts) and our [docs](https://nvidia.github.io/Model-Optimizer/guides/1_quantization.html) for more details.

## Support Matrix

### Hugging Face Supported Models

| Model | fp8 | int8_smoothquant | int4_awq | w4a8_awq_beta<sup>1</sup> | nvfp4<sup>5</sup> |
| :---: | :---: | :---: | :---: | :---: | :---: |
| LLAMA 3.x | ✅ | ❌ | ✅ | ✅<sup>3</sup> | ✅ |
| LLAMA 4 <sup>6</sup> | ✅ | ❌ | ❌ | ❌ | ✅ |
| Mixtral | ✅ | ❌ | ✅<sup>2</sup> | ❌ | ✅ |
| Phi-3,4 | ✅ | ✅ | ✅ | ✅<sup>3</sup> | - |
| Phi-3.5 MOE | ✅ | ❌ | ❌ | ❌ | - |
| Llama-Nemotron Super | ✅ | ❌ | ❌ | ❌ | ✅ |
| Llama-Nemotron Ultra | ✅ | ❌ | ❌ | ❌ | ❌ |
| Gemma 3 | ✅<sup>2</sup> | - | ✅ | - | - |
| QWen 2, 2.5 <sup>4</sup> | ✅ | ✅ | ✅ | ✅ | ✅ |
| QWen3, 3.5 MOE, Next <sup>6</sup> | ✅ | - | - | - | ✅ |
| QwQ | ✅ | - | - | - | ✅ |
| DeepSeek V3, R1, V3.1, V3.2<sup>7</sup> | - | - | - | - | ✅ |
| Kimi K3<sup>15</sup> | - | - | - | - | ✅ |
| GLM-4.7<sup>8</sup> | ✅ | - | - | - | ✅ |
| Kimi K2 | - | - | - | - | ✅ |
| MiniMax M2.1 | - | - | - | - | ✅ |
| GPT-OSS<sup>10</sup> | - | - | - | - | ✅ |
| T5 | ✅ | ✅ | ✅ | ✅ | - |
| Whisper<sup>9</sup> | ✅ | ❌ | ❌ | ❌ | - |
| Nemotron-3 | ✅ | ❌ | ❌ | ❌ | ✅ |
| Llava (VLM)<sup>11</sup> | ✅ | ✅<sup>12</sup> | ✅ | ✅ | - |
| Qwen2, 2.5-VL (VLM)<sup>11</sup> | ✅ | ✅<sup>12</sup> | ✅ | ✅ | ✅ |
| Qwen3-VL, Qwen3.5 (VLM)<sup>11,14</sup> | ✅ | - | - | - | - |
| Gemma 3 (VLM)<sup>11</sup> | ✅ | - | - | - | - |
| Nemotron VL (VLM)<sup>11,13</sup> | ✅ | - | - | - | ✅ |

> *This is a subset of the models supported. For the full list please check the [TensorRT-LLM support matrix](https://nvidia.github.io/TensorRT-LLM/reference/precision.html#support-matrix)*

> *<sup>1.</sup>The w4a8_awq_beta is an experimental quantization scheme that may result in a higher accuracy penalty.* \
> *<sup>2.</sup>For some models, there is only support for exporting quantized checkpoints.* \
> *<sup>3.</sup>W4A8_AWQ is only available on some models but not all* \
> *<sup>4.</sup>For some models, KV cache quantization may result in a higher accuracy penalty.* \
> *<sup>5.</sup>A selective set of the popular models are internally tested. The actual model support list may be longer. NVFP4 inference requires Blackwell GPUs and TensorRT-LLM v1.2 or later* \
> *<sup>6.</sup>Some models currently support export to HF format only.* \
> *<sup>7.</sup>[PTQ for DeepSeek](../deepseek/README.md)* \
> *<sup>8.</sup>GLM-4.7 has MTP (Multi-Token Prediction) layers that are automatically loaded and excluded from quantization.* \
> *<sup>9.</sup>Running Whisper model requires [torchcodec](https://github.com/meta-pytorch/torchcodec?tab=readme-ov-file#installing-cuda-enabled-torchcodec) and other system packages (e.g. ffmpeg).* \
> *<sup>10.</sup>GPT-OSS ships with native MXFP4 weights; NVFP4 export is produced via the closed-form `--cast_mxfp4_to_nvfp4` cast (see [MXFP4 → NVFP4 cast](#mxfp4--nvfp4-cast-for-gpt-oss)).* \
> *<sup>11.</sup>Vision-language model (VLM): by default, only the language model is quantized while the vision encoder is kept in high precision. Pass `--vlm` to the shell script (see [VLM quantization](#vlm-quantization)).* \
> *<sup>12.</sup>For VLMs, `int8_smoothquant` only supports TensorRT-LLM checkpoint export and is not compatible with the TensorRT-LLM torch backend.* \
> *<sup>13.</sup>The Nemotron VL model types `NemotronH_Nano_VL_V2`, `NemotronH_Nano_Omni_Reasoning_V3`, `nemotron_h_omni`, `Llama_Nemotron_Nano_VL` and `nemotron_parse` calibrate with image-text pairs by default; other VLMs need `--calib_with_images`. The default does not apply with `--use_fsdp2`, where these types need the flag too, or with an AutoQuantize recipe, whose calibration is text-only. See [VLM calibration with image-text pairs](#vlm-calibration-with-image-text-pairs-eg-nemotron-vl).* \
> *<sup>14.</sup>Qwen3-VL and dense Qwen3.5 VLM checkpoints support opt-in FP8 vision encoder quantization through model-specific recipes. Vision Linear layers, including primary and deepstack merger Linears where present, are quantized; patch embedding and vision-attention BMMs remain in high precision. MoE variants are not validated by these recipes.* \
> *<sup>15.</sup>Kimi K3's routed experts are released as packed MXFP4 tensors. The calibration-free [streaming converter](../kimi/README.md) casts them to NVFP4 without loading the model; `hf_ptq.py` quantizes Kimi K3 expert-parallel under `torchrun` (see [Kimi K3](#kimi-k3)).*

> *The accuracy loss after PTQ may vary depending on the actual model and the quantization method. Different models may have different accuracy loss and usually the accuracy loss is more significant when the base model is small. If the accuracy after PTQ is not meeting the requirement, please try either modifying [hf_ptq.py](./hf_ptq.py) and disabling the KV cache quantization or using the [QAT](./../llm_qat/README.md) instead. For NVFP4 quantization specifically, we recommend `nvfp4_mlp_only`, `nvfp4_experts_only`, or `nvfp4_omlp_only` to achieve higher accuracy by restricting quantization to the MLP/expert layers (and optionally the `o_proj` layer) while keeping the attention QKV projections unquantized.*

> You can also create your own custom config using [this](https://nvidia.github.io/Model-Optimizer/guides/_pytorch_quantization.html#custom-calibration-algorithm) guide.

> *Vision-language models (VLMs) are listed in the support matrix above (rows marked `(VLM)`). PTQ for
> VLMs is handled by the same `hf_ptq.py` entry point and shell script as LLMs. By default, the
> language model is quantized while the vision branch remains in high precision. Dense Qwen3-VL
> and dense Qwen3.5 VLM checkpoints additionally support the opt-in FP8 recipes documented under
> [VLM quantization](#vlm-quantization). For detailed TensorRT-LLM torch backend multimodal support,
> please refer to [this doc](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/models/supported-models.md#multimodal-feature-support-matrix-pytorch-backend).*

## Framework Scripts

### Hugging Face Example [Script](./scripts/huggingface_example.sh)

For LLM models like [Llama-3](https://huggingface.co/meta-llama):

```bash
# Install model specific pip dependencies if needed

export HF_PATH=<the downloaded LLaMA checkpoint from the Hugging Face hub, or simply the model card>
scripts/huggingface_example.sh --model $HF_PATH --quant <QFORMAT> --tp [1|2|4|8]
```

`QFORMAT` accepts any preset basename under [`modelopt_recipes/configs/ptq/presets/model/`](../../modelopt_recipes/configs/ptq/presets/model) — e.g. `fp8`, `fp8_per_channel_per_token`, `fp8_2d_blockwise_weight_only`, `int8`, `int8_smoothquant`, `int8_weight_only`, `int4_awq`, `w4a8_awq_beta`, `nvfp4`, `nvfp4_awq_lite`, `nvfp4_w4a4_weight_mse_fp8_sweep`, `nvfp4_mlp_only`, `nvfp4_experts_only`, `nvfp4_omlp_only`, `nvfp4_svdquant`, `nvfp4_w4a4_weight_local_hessian`, `w4a8_nvfp4_fp8`, `w4a8_mxfp4_fp8`, `mxfp8`.

> *By default `trust_remote_code` is set to false. Please turn it on if model calibration and eval requires it using `--trust_remote_code`.*

> *If the Huggingface model calibration fails on a multi-GPU system due to mismatched tensor placement, please try setting CUDA_VISIBLE_DEVICES to a smaller number.*

> *FP8 calibration over a large model with limited GPU memory is not recommended but possible with the [accelerate](https://huggingface.co/docs/accelerate/en/usage_guides/big_modeling) package. Please tune the device_map setting in [`get_model`](../../modelopt/torch/utils/plugins/model_load_utils.py) if needed for model loading and the calibration process can be slow.*

> *Models with linear-attention layers (Qwen3-Next, Qwen3.5, Qwen3.8, GLM-5.x Flash, Kimi Linear, OLMo Hybrid) run those layers through Transformers' slow PyTorch reference kernels unless the [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) kernels are installed: `pip install "fla-core>=0.5.2"` (earlier versions compute packed Gated DeltaNet sequences wrongly). Install it only where these models run on GPU, since Transformers then uses the kernels for CPU tensors too, and they fail there. On GLM-5.3-Flash over 4x GB300 they more than halved layerwise GPTQ calibration, mostly because the fused kernels need far less memory per sample, so a larger calibration batch fits.*

> *Huggingface models trained with `modelopt.torch.speculative` can be used as regular Huggingface models in PTQ. Note: there is a known issue with Huggingface models loaded across multiple GPUs for inference (i.e., "Expected all tensors to be on the same device, but found at least two devices..."). When encountered this error in PTQ of speculative decoding models, try reducing the number of GPUs used.*

> *Calibration by default uses left padding_side for the Huggingface tokenizer as it usually leads to lower accuracy loss. The exported tokenizer files restores the default padding_side.*

> *If a GPU OOM error occurs during model quantization despite sufficient memory, setting the --use_seq_device_map flag can help. This enforces sequential device mapping, distributing the model across GPUs and utilizing up to 80% of each GPU's memory.*

> *You can add `--low_memory_mode` to the command to lower the memory requirements of the PTQ process. With this mode, the script will compress model weights to low precision before calibration. This mode is only supported for FP8 and NVFP4 with max calibration.*

#### Recipe-based Quantization

Instead of specifying `--qformat` and `--kv_cache_qformat` separately, you can use a **recipe** — a declarative YAML file that bundles the full quantization configuration. Recipes are loaded via `--recipe` and take precedence over `--qformat`.

```bash
# Using a built-in recipe name (without .yaml suffix)
python hf_ptq.py \
  --pyt_ckpt_path <huggingface_model_card> \
  --recipe general/ptq/nvfp4_default-kv_fp8_cast \
  --export_path <quantized_ckpt_path>

# Using a custom recipe YAML file path
python hf_ptq.py \
  --pyt_ckpt_path <huggingface_model_card> \
  --recipe /path/to/my_ptq.yaml \
  --export_path <quantized_ckpt_path>
```

Built-in recipes are located in `modelopt_recipes/general/ptq/` for model-agnostic recipes and in `modelopt_recipes/model_type/<model_type>/ptq/` for recipes tuned to a specific Hugging Face `model_type` (see [`modelopt_recipes/model_type/README.md`](../../modelopt_recipes/model_type/README.md)). You can also provide a path to your own custom YAML recipe file or directory. See the [recipe documentation](https://nvidia.github.io/Model-Optimizer) for details on the YAML schema and available recipes.

> *When `--recipe` is specified, `--qformat` is ignored. KV cache handling depends on the recipe type: a **PTQ** recipe bakes KV cache into its config and ignores `--kv_cache_qformat`; an **AutoQuantize** recipe falls back to `--kv_cache_qformat` unless it sets an explicit `kv_cache` field or `kv_auto_quantize` follow-up.*

#### KV Cache Quantization

KV cache quantization reduces memory usage during inference by quantizing the key-value cache. This is controlled via the `--kv_cache_qformat` flag (default: `fp8_cast`).

```bash
# FP8 KV cache with cast (no calibration needed, fast)
python hf_ptq.py --pyt_ckpt_path <model> --qformat fp8 --kv_cache_qformat fp8_cast --export_path <path>

# NVFP4 KV cache with data-driven calibration
python hf_ptq.py --pyt_ckpt_path <model> --qformat nvfp4 --kv_cache_qformat nvfp4 --export_path <path>

# Disable KV cache quantization
python hf_ptq.py --pyt_ckpt_path <model> --qformat fp8 --kv_cache_qformat none --export_path <path>
```

Via the shell script:

```bash
scripts/huggingface_example.sh --model $HF_PATH --quant fp8 --kv_cache_quant nvfp4
```

Available KV cache formats:

| Format | Description |
| :---: | :--- |
| `fp8_cast` (default) | FP8 KV cache without data-driven calibration (amax set to FP8 range) |
| `fp8` | FP8 KV cache with data-driven calibration |
| `fp8_affine` | FP8 KV cache with affine quantization |
| `nvfp4_cast` | NVFP4 KV cache without data-driven calibration |
| `nvfp4` | NVFP4 KV cache with data-driven calibration |
| `nvfp4_affine` | NVFP4 KV cache with affine quantization |
| `nvfp4_rotate` | NVFP4 KV cache with rotation |
| `none` | Disable KV cache quantization |

> *Formats ending in `_cast` (fp8_cast, nvfp4_cast) are fast — they set the amax to the format's full range without data-driven calibration. Other formats use data-driven calibration for potentially better accuracy.*

#### MXFP4 → NVFP4 cast (for GPT-OSS)

GPT-OSS checkpoints (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`) ship with native MXFP4 weights (`*_blocks` + `*_scales` in the checkpoint, `quantization_config.quant_method == "mxfp4"`). Passing `--cast_mxfp4_to_nvfp4` tells `hf_ptq.py` to read the source MXFP4 scales and produce a closed-form, bit-exact NVFP4 weight export — no GEMM-level recalibration of the weights needed.

```bash
python hf_ptq.py \
  --pyt_ckpt_path openai/gpt-oss-20b \
  --qformat nvfp4_mlp_only \
  --cast_mxfp4_to_nvfp4 \
  --export_path <quantized_ckpt_path>
```

The cast pins each NVFP4 block's `scale_2 = 2^(k_max - 8)` and `_amax = 6 * 2^k_j`, both derived from the source MXFP4 E8M0 scales. For blocks whose `k_j` lands in E4M3's representable window (`k_max - k_j ≤ 17`), NVFP4 dequant matches MXFP4 dequant bit-for-bit; out-of-range blocks fall back to a data-derived per-block amax.

> *`--cast_mxfp4_to_nvfp4` requires an NVFP4-family `--qformat` (e.g. `nvfp4_mlp_only`, `nvfp4_experts_only`, `nvfp4`) and is incompatible with AutoQuantize recipes (multi-format search).*

#### Deepseek R1

[PTQ for DeepSeek](../deepseek/README.md) shows how to quantize the DeepSeek model with FP4 and export to TensorRT-LLM.

#### Kimi K3

Kimi K3's routed experts ship packed as MXFP4. There are two ways to quantize it:

- [PTQ for Kimi K3](../kimi/README.md) shows how to cast the source MXFP4 routed
  experts to NVFP4 and quantize KDA/MLA attention weights to 128x128 block FP8
  without loading the full model or running calibration. This is the layout of
  `nvidia/Kimi-K3-NVFP4`.
- Under `torchrun`, `hf_ptq.py` runs Kimi K3
  [expert-parallel](#expert-parallel-post-training-quantization-for-moe-models).
  Each rank decompresses only its own routed experts to bf16 as they load; the
  model is then calibrated with the `--recipe` you pass, and each rank writes
  its share of the checkpoint. The experts are quantized again from bf16, not
  cast from MXFP4. This flow needs:
  - `--trust_remote_code`, since Kimi K3 runs the checkpoint's own modeling
    code, which ModelOpt patches for expert parallelism;
  - transformers 5.13 or newer, compressed-tensors 0.16 or newer to decompress
    the experts, and flash-linear-attention for the KDA layers;
  - an expert-parallel degree that divides the 896 routed experts, on enough
    GPUs to hold each rank's share in bf16: about 85 GB per GPU at EP64. The
    dense part is FSDP2-sharded when it is large (`MODELOPT_FSDP_SIZE`).

#### VLM quantization

Vision-language models are quantized through the same script. Add `--vlm` so the script runs the
TensorRT-LLM multimodal quickstart as the deploy smoke test instead of the text-only one:

```bash
scripts/huggingface_example.sh --model <Hugging Face model card or checkpoint> --quant fp8 --vlm
```

Supported `--quant` values for VLMs are `fp8`, `nvfp4`, `int8_smoothquant`, `int4_awq`, and
`w4a8_awq_beta` (see the `(VLM)` rows in the [Support Matrix](#hugging-face-supported-models)).

By default, `hf_ptq.py` applies `--qformat` only to the language model. Model-specific recipes
add FP8 quantization of the vision branch for validated Qwen3-VL and dense Qwen3.5 checkpoints.
Use the recipe directory matching the checkpoint's `model_type`: `qwen3_vl` or `qwen3_5`.

```bash
# Vision encoder only: FP8 vision Linears and merger, BF16 LLM and KV cache.
python hf_ptq.py \
  --pyt_ckpt_path <Qwen3-VL-or-Qwen3.5-checkpoint> \
  --recipe model_type/qwen3_vl/ptq/fp8_vision-kv_none \
  --calib_with_images \
  --calib_size 512 \
  --skip_generate \
  --export_path <quantized-checkpoint>

# Joint vision encoder + language model FP8 with FP8 KV-cache cast.
python hf_ptq.py \
  --pyt_ckpt_path <Qwen3-VL-or-Qwen3.5-checkpoint> \
  --recipe model_type/qwen3_vl/ptq/fp8_vision_lm-kv_fp8_cast \
  --calib_with_images \
  --calib_size 512 \
  --skip_generate \
  --export_path <quantized-checkpoint>
```

`fp8_vision-kv_none` starts from all quantizers disabled and enables FP8 only for `nn.Linear`
weights and inputs under the `visual` branch, including the primary merger and any deepstack
mergers. The language model, KV cache, patch embedding, and vision-attention QK/softmax/AV
operations stay in high precision.
`fp8_vision_lm-kv_fp8_cast` applies the standard FP8 model recipe to both model branches and enables FP8
KV-cache cast, while keeping patch embedding and vision-attention operands in high precision.
Other precision combinations can be expressed by composing the same recipe units in a custom
recipe; no model-specific Python path is required.

The exported checkpoint requires an inference runtime that supports quantized vision encoder
Linears. Runtime-specific vision-attention quantization is separate from this ModelOpt checkpoint.
Use the direct `hf_ptq.py` commands above for these recipes; the generic multimodal quickstart is
not a serving validation for a vision-quantized checkpoint. Both examples pass `--skip_generate`
because the script's text-only preview does not forward the image tensors used during calibration.
For a Qwen3.5 checkpoint, replace `qwen3_vl` with `qwen3_5` in the recipe path.

#### VLM calibration with image-text pairs (e.g., Nemotron VL)

For vision-language models, calibration quality can likely improve by using image-text pairs instead of text-only data, especially on visual understanding tasks:

```bash
python hf_ptq.py \
  --pyt_ckpt_path <huggingface_model_card> \
  --qformat nvfp4 \
  --export_path <quantized_ckpt_path> \
  --trust_remote_code \
  --calib_with_images \
  --calib_size 512
```

The same flag is exposed by the shell script:

```bash
scripts/huggingface_example.sh --model <model> --quant nvfp4 --vlm --calib_with_images --trust_remote_code
```

With `--calib_with_images`, calibration batches always pass through the complete VLM so image
features reach the component selected by the preset or recipe. This also applies to the default
language-model-only path: its quantizers are exercised by the complete multimodal forward.

> Note: when `--calib_with_images` is set, `--calib_size` must be a single value, and the calibration dataset is nvidia/nemotron_vlm_dataset_v2.
This functionality is currently in beta and has been tested on `nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16`.

### Megatron-Bridge Example Script

Please refer to [examples/megatron_bridge/README.md](../megatron_bridge/README.md) for example scripts for PTQ / QAD with Megatron-Bridge which is generally more performant than the Hugging Face scripts.

### Megatron-LM Example Script

Megatron-LM framework PTQ and TensorRT-LLM deployment examples are maintained in the Megatron-LM GitHub repo. Please refer to the examples [here](https://github.com/NVIDIA/Megatron-LM/tree/main/examples/post_training/modelopt).

## AutoQuantize

[AutoQuantize (`mtq.auto_quantize`)](https://nvidia.github.io/Model-Optimizer/reference/generated/modelopt.torch.quantization.model_quant.html#modelopt.torch.quantization.model_quant.auto_quantize) is a PTQ algorithm which quantizes a model by searching for the best quantization format per-layer while meeting performance constraints specified by the user. `AutoQuantize` streamlines the trade-off of model accuracy and performance.

`AutoQuantize` uses an effective-bits target (`effective_bits`) as the performance constraint (for both
weight-only and weight & activation quantization) — the effective number of bits for the quantized model.

You may specify an `effective_bits` target such as 5.4 for mixed precision quantization using `NVFP4_DEFAULT_CFG` & `FP8_DEFAULT_CFG`.
`AutoQuantize` will automatically quantize highly sensitive layers in `FP8_DEFAULT_CFG` while keeping less sensitive layers in `NVFP4_DEFAULT_CFG` (and even skip quantization for any extremely sensitive layers) so that
the final mixed precision quantized model has an effective quantized bits of 5.4. This model would give a better accuracy than the model quantized with vanilla `NVFP4_DEFAULT_CFG` configuration since the more aggressive `NVFP4_DEFAULT_CFG` quantization was not applied for the highly sensitive layers.

Here is an example usage for `AutoQuantize` algorithm (Please see [auto_quantize](https://nvidia.github.io/Model-Optimizer/reference/generated/modelopt.torch.quantization.model_quant.html#modelopt.torch.quantization.model_quant.auto_quantize) API for more details):

```python

    import modelopt.torch.quantization as mtq

    # Define the model & calibration dataloader
    model = ...
    calib_dataloader = ...

    # Define forward_step function.
    # forward_step should take the model and data as input and return the output
    def forward_step(model, data):
        output =  model(data)
        return output

    # Define loss function which takes the model output and data as input and returns the loss
    def loss_func(output, data):
        loss = ...
        return loss


    # Perform AutoQuantize
    model, search_state_dict = mtq.auto_quantize(
        model,
        constraints = {"effective_bits": 5.4},
        # supported quantization formats are listed in `modelopt.torch.quantization.config.choices`
        quantization_formats = ["NVFP4_DEFAULT_CFG", "FP8_DEFAULT_CFG"]
        data_loader = calib_dataloader,
        forward_step=forward_step,
        loss_func=loss_func,
        ...
        )
```

### AutoQuantize for Hugging Face models

`AutoQuantize` can be performed for Huggingface LLM models like [Qwen](https://huggingface.co/Qwen/Qwen3-8B) / [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16) as shown below:

`AutoQuantize` is driven by an **AutoQuantize recipe** passed with `--recipe`. The recipe defines the
candidate formats, optional fixed PTQ baseline, `effective_bits` target, cost model, scoring method,
search-disabled layers, and cost-excluded layers — see
[`AutoQuantizeConfig`](../../modelopt/recipe/config.py). Shipped recipes live in
[`modelopt_recipes/general/auto_quantize/`](../../modelopt_recipes/general/auto_quantize); model-specific
recipes (carrying architecture-specific disabled layers — e.g. VL vision towers) live under
`modelopt_recipes/model_type/<model>/auto_quantize/`.

For dense Qwen3.5 on TensorRT-LLM, use
`--recipe model_type/qwen3_5/auto_quantize/w4a8_awq_beta_fp8_at_6p0bits-decoder_only`.
The linear-attention QKV and Z projections share a choice of FP8 or BF16 so TensorRT-LLM can
fuse them. They count toward the 6-bit decoder target; the unquantized output head does not.
When switching from the general recipe or an earlier version of this recipe, start from the
original weights and omit `--auto_quantize_checkpoint` or give it a fresh path.

For single-process runs without `--use_fsdp2`, automatic sizing with `--batch_size 0` probes the
recipe's scoring workload.
Gradient recipes retain gradient activations; KL recipes instead retain reference logits and
FP32 log-probabilities across candidate forwards and KL computation. Composed recipes probe both
stages. KL batch sizes can therefore differ from the previous gradient-enabled probe, changing
the number of scoring batches derived from `score_size`. Set `--batch_size` explicitly when
comparing runs with an identical batching schedule.
Encoder-decoder models retain generation-based batch-size probing.

[Script](./scripts/huggingface_example.sh)

```bash
export HF_PATH=<the downloaded checkpoint from the Hugging Face hub, or simply the model card>
# --recipe selects an AutoQuantize recipe; the recipe defines the candidate formats and the
# effective-bits target (here NVFP4 + FP8 at 5.4 effective bits).
scripts/huggingface_example.sh --model $HF_PATH --recipe general/auto_quantize/nvfp4_fp8_at_5p4bits --calib_batch_size 4
```

The recipe quantizes the less accuracy-sensitive layers with the more aggressive format (e.g. NVFP4)
and keeps the more sensitive ones at higher precision (or unquantized), so the model meets the recipe's
`effective_bits` target. To author your own, copy a shipped recipe and adjust `candidate_formats`,
`constraints.effective_bits`, `auto_quantize_method` (`gradient`, `kl_div`, or `aumann_shapley`),
`method_options`, `score_size`, `module_search_spaces` (optional per-module candidate overrides),
`disabled_layers` (excluded from the search), `cost_excluded_layers` (kept out of the bit-budget
accounting — e.g. VL vision towers), and `finalize_algorithm` (see
[below](#scoring-and-finalizing-autoquantize-in-separate-runs)). Recipes can splice a shared base
`disabled_layers` set via `$import` (see `modelopt_recipes/configs/auto_quantize/units/base_disabled_layers`).

An Aumann-Shapley recipe can target effective bits:

```yaml
auto_quantize:
  constraints:
    effective_bits: 5.4
  auto_quantize_method: aumann_shapley
  method_options:
    num_path_nodes: 2
    damage_link: coverage
```

Or it can minimize weight cost while keeping predicted damage under a bound:

```yaml
auto_quantize:
  constraints: {}
  auto_quantize_method: aumann_shapley
  method_options:
    num_path_nodes: 2
    max_predicted_damage: 0.01
```

These fragments omit the candidate formats and other shared recipe fields. Choose either
`constraints.effective_bits` or `method_options.max_predicted_damage`; recipes that set both are rejected.

AutoQuantize recipes support two mutually exclusive search-space styles:

1. Set top-level `auto_quantize.candidate_formats` to search every unmatched quantizable module, with
   optional `module_search_spaces` overrides.
2. Set a normal top-level `quantize` config as the fixed PTQ baseline, omit top-level
   `candidate_formats`, and use `module_search_spaces` to list only the modules AutoQuantize should
   search. The fixed and searched modules still run through one integrated calibration, scoring, cost,
   and export flow.

For example, this keeps unmatched modules at the normal W4A16 NVFP4 PTQ setting while searching only
attention between W4A16 and FP8:

```yaml
imports:
  w4a16_nvfp4: configs/ptq/presets/model/w4a16_nvfp4
  fp8: configs/ptq/presets/model/fp8

quantize:
  $import: w4a16_nvfp4

auto_quantize:
  constraints:
    effective_bits: 6.0
  module_search_spaces:
    - module_name_patterns: ["*self_attn*", "*linear_attn*"]
      candidate_formats:
        - $import: w4a16_nvfp4
        - $import: fp8
      allow_no_quant: false
```

bf16 (no quantization) is an implicit per-layer choice for the top-level `candidate_formats`, so a
single format (e.g. `[fp8]`) gives a `{fp8, bf16}` per-layer search. A `module_search_spaces` rule can
set `allow_no_quant: false` to exclude bf16 from the solver choices for matching modules. Use the
top-level `quantize` baseline, rather than a one-candidate search rule, for modules that are fixed and
not actually searched.

The fixed baseline may also reuse a model-specific PTQ configuration. For example, the Qwen3.6 MoE
AutoQuantize recipe imports the same model-specific `quant_cfg` used by
`model_type/qwen3_5_moe/ptq/w4a16_nvfp4-fp8_attn-kv_fp8_cast`, reproduces that recipe's `quantize`
section, and lists only shared experts, attention, and `lm_head` under `module_search_spaces`. A
loader test asserts that the inherited fixed baseline remains equal to the original PTQ recipe while
leaving the original recipe unchanged.

For models without backprop support (e.g. Llama-4), use the `kl_div` scoring method — see the shipped
`general/auto_quantize/nvfp4_fp8_kl_div_at_5p4bits` recipe.

Weight AutoQuantize recipes still apply KV cache as a uniform post-step and fall back to
`--kv_cache_qformat` (default `fp8_cast`) unless they set an explicit `kv_cache` field.

To optimize GEMM and KV cache in one invocation, compose ordered stages in the same recipe. A fixed
`quantize` block followed by a KV-domain `auto_quantize` first calibrates the GEMM weight/activation
configuration, then searches K/V while the existing GEMM QDQ remains enabled with calibration
frozen. See `general/auto_quantize/fp8_ptq_then_kv_fp8_nvfp4_cast_kl_div_at_5p4bits`.

A weight-domain `auto_quantize` can instead add a `kv_auto_quantize` follow-up with its own method,
constraints, candidates, score size, and disabled layers. This supports, for example, a
gradient-based GEMM search followed by a KL-divergence KV search; see
`general/auto_quantize/nvfp4_fp8_gradient_then_kv_fp8_nvfp4_cast_kl_div_at_5p4bits`. When the
follow-up is present, the recipe owns KV configuration and suppresses the CLI's uniform
`--kv_cache_qformat` fallback. Use `--auto_quantize_checkpoint` for the weight search and
`--kv_auto_quantize_checkpoint` for the KV search.

KV-cache AutoQuantize recipes use the same `mtq.auto_quantize` API and set
`constraints.cost_model: kv_cache` with an `effective_bits` target. Their
`candidate_formats` are complete K/V cache configs whose config-level `effective_bits` includes
packed scale overhead. The width-weighted budget covers eligible layers; `disabled_layers` are
preserved and excluded. BF16 is used only as the isolated-KL reference, not as a solver choice.
The shipped recipe searches FP8-cast K/V (8.0 bits/scalar) and NVFP4-cast K/V
(4.5 bits/scalar) at 5.4 bits/scalar. It intentionally excludes FP8-K/NVFP4-V because the
companion vLLM implementation does not support that asymmetric per-layer format:

```bash
python hf_ptq.py \
  --pyt_ckpt_path Qwen/Qwen3.8-27B \
  --recipe general/auto_quantize/kv_fp8_nvfp4_cast_kl_div_at_5p4bits \
  --kv_auto_quantize_checkpoint /path/to/kv_autoquant.pth \
  --export_path /path/to/qwen3.8-27b-mixed-kv
```

Each candidate uses an explicit constant scale, avoiding an additional calibration pass while
keeping persistent K/V scales in the unified HF checkpoint. Unified export records the selected
formats in `kv_cache_quantized_layers`. `mtq.auto_quantize` returns the sensitivity scores and
selected recipe in its search state; `--kv_auto_quantize_checkpoint` stores that resumable state,
including the candidate quantizer tensors needed for replay.

KV-only recipes leave weights in their original precision, so `hf_quant_config.json` contains
`quantization.quant_algo: null` and `quantized_layers: {}`. Validate their quantization through
`kv_cache_quant_algo`, `kv_cache_quantized_layers`, and the exported K/V scaling tensors.

KV sensitivity scoring runs one reference forward plus one forward per eligible-layer candidate
for every scoring step. Choose the recipe's `auto_quantize.score_size` with the number of eligible
layers and candidates in mind. Peak scoring memory also grows with the number of selected tokens
times the model vocabulary because reference and candidate log probabilities are computed in FP32.

> [!NOTE]
> Layer-wise KV checkpoints require the companion
> [vLLM mixed-KV metadata consumer](https://github.com/vllm-project/vllm/pull/52813) or a later
> vLLM release containing it. The repository's currently pinned vLLM 0.26.0 does not consume
> `kv_cache_quantized_layers`, so these checkpoints are export-only in that stock environment.
> The companion consumer also does not yet apply the layer map when uniform FP8/NVFP4 weights are
> present; export warns for that composed combination and records
> `kv_cache_deployment_supported: false`. Do not deploy either unsupported case. Full FP8 K/V and
> full NVFP4 K/V use existing vLLM kernels once the relevant metadata path is available.

`--auto_quantize_checkpoint` saves/restores weight-search state. Every KV-domain search uses
`--kv_auto_quantize_checkpoint`; a KV-primary recipe temporarily accepts the former flag as a
deprecated fallback. Composed recipes therefore keep the weight and KV search states separate. A
KV checkpoint is compatible only with the exact preceding non-K/V quantizer configuration and
calibrated state; if that state cannot be reproduced exactly, use a new checkpoint path to recompute
the KV sensitivities:

```bash
scripts/huggingface_example.sh --model $HF_PATH --recipe general/auto_quantize/nvfp4_fp8_at_5p4bits \
  --auto_quantize_checkpoint /path/to/auto_quantize.pth --calib_batch_size 4
```

The example scripts above also have an additional flag `--tasks`, where the actual tasks run in the script can be customized. The allowed tasks are `quant,mmlu,lm_eval,livecodebench,simple_eval` specified in the script [parser](./scripts/parser.sh). The tasks combo can be specified with a comma-separated task list. Some tasks like mmlu can take a long time to run. To run lm_eval tasks, please also specify the `--lm_eval_tasks` flag with comma separated lm_eval tasks [here](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks).

> *If GPU out-of-memory error is reported running the scripts, please try editing the scripts and reducing the max batch size to save GPU memory.*

> *NOTE: AutoQuantize requires backpropagation of the model. Models without backpropagation support (e.g., Llama-4) will not work with AutoQuantize when using the `gradient` or `aumann_shapley` methods. Aumann-Shapley does not need labels, but it still backpropagates its comparison loss. The `kl_div` method does not require backpropagation.*

### Scoring and finalizing AutoQuantize in separate runs

Sequential (layerwise) GPTQ makes each layer's result depend on the formats chosen for the layers
before it, which a per-layer search cannot score. Set `auto_quantize.finalize_algorithm` to run such
an algorithm once the formats are chosen; the search still scores each candidate with its own
algorithm:

```yaml
auto_quantize:
  # candidate_formats, constraints.effective_bits, ... as above
  finalize_algorithm:
    method: gptq
    layerwise:
      enable: true
```

The first run then saves the scores to `--auto_quantize_checkpoint` and stops without exporting.
Rerun the same command: it re-solves for `constraints.effective_bits`, quantizes the freshly loaded
source weights with the selected formats, `finalize_algorithm` and the KV-cache config, and exports.
When `finalize_algorithm` is layerwise, the rerun's default batch is sized for one decoder layer.
Changing only `effective_bits` finalizes the same scores at another budget; the disabled layers and
cost model come from the checkpoint, so change those with a new one. From Python,
`mtq.get_auto_quantize_config(search_state, constraints, algorithm=...)` returns the finalized config.

A search that resumes on the model solves with its candidates' costs recomputed from the model
(keeping the scores); the cost refresh itself does not write the checkpoint, though a search may still
save it (to finish calibration or scoring, or after solving with `aumann_shapley` or the `kv_cache` cost
model). A checkpoint saved before ModelOpt 0.50 may
count non-gated fused experts at half size, and the finalize rerun, which re-solves it without the
model, warns about it; to finalize with corrected costs, rerun the search with a new
`--auto_quantize_checkpoint` (format shards included: rescore each shard, then merge). Counting the experts in full shifts the smallest `constraints.effective_bits` the search can meet
(up or down, depending on how cheap the experts' cheapest format is); if a value that fit before is now
refused as infeasible, raise it to a feasible value.

Gradient and `kl_div` searches can also score their formats in parallel processes, at most one
*format shard* per searched format. Give every shard the same explicit `--batch_size` and its own
checkpoint, then merge them into a new checkpoint. The merge run solves and exports like the
unsharded search, or finalizes if the recipe sets `finalize_algorithm`:

```bash
RECIPE=general/auto_quantize/nvfp4_fp8_at_5p4bits  # searches two formats
for i in 0 1; do  # one shard per GPU
  CUDA_VISIBLE_DEVICES=$i python hf_ptq.py --pyt_ckpt_path $HF_PATH --recipe $RECIPE --batch_size 4 \
    --auto_quantize_checkpoint /path/to/shard$i.pth --auto_quantize_format_shard $i/2 &
done; wait
python hf_ptq.py --pyt_ckpt_path $HF_PATH --recipe $RECIPE \
  --auto_quantize_merge_shards /path/to/shard0.pth,/path/to/shard1.pth \
  --auto_quantize_checkpoint /path/to/merged.pth --export_path /path/to/export
```

Both need `--auto_quantize_checkpoint` and a weight search for `constraints.effective_bits` without
a KV-cache search, in a single `hf_ptq.py` process: not under `torchrun` or with `--use_fsdp2`.

### Sub-4-bit AutoQuantize (GGML formats)

Below 4 bits (IQ2 and similar GGML formats), the default search does no better than uniform
quantization. The
[Qwen3.6-35B-A3B](../../modelopt_recipes/models/Qwen/Qwen3.6-35B-A3B/auto_quantize/README.md) and
[Nemotron 3.5 Bolt](../../modelopt_recipes/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16/auto_quantize/README.md)
recipes use this setup:

- **Score KL in a low-bit context:** `auto_quantize_method: kl_div` with
  `method_options: {context_quant_level: lowest}`. Default scoring prices each layer with every
  other layer in BF16. At 2 bits, that rates early layers ~30× more sensitive than late ones and
  starves the late layers. A context scores every candidate with the other searched layers at their
  lowest-bit format, or at the `k`-th from the lowest with `context_quant_level: k`. The Bolt
  recipe uses `1` (IQ2_XXS), since its lowest candidate is IQ1_M. At NVFP4/FP8 budgets, context
  scoring did not beat the default gradient scoring in our tests.
- **Finalize with sequential GPTQ:** calibrate the IQ candidates with local GPTQ + imatrix and set
  `finalize_algorithm` to sequential GPTQ + imatrix. That gives ~20% lower KL than imatrix alone.
- **Search the MoE experts, and keep the other layers fixed**, as single-candidate search spaces
  with `allow_no_quant: false` (the Bolt recipe holds them at its release's formats). On Nemotron
  3.5 Bolt, also searching the non-expert layers in the same context measured 6–17% worse. Their
  single-layer scores vary more than the gaps between their formats.
- **Score the formats in parallel** with format shards, as above.

## Real Quant

When working with large language models, memory constraints can be a significant challenge. ModelOpt provides a workflow for initializing HF models with compressed weights across multiple GPUs to dramatically reduce memory usage. Check `--low_memory_mode` option in hf_ptq.py for more details.

```python
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.plugins import init_quantized_weights
from transformers import AutoModelForCausalLM, AutoConfig

# Step 1: Initialize the model with compressed weights
with init_quantized_weights(mtq.NVFP4_DEFAULT_CFG):
    model = AutoModelForCausalLM.from_pretrained(ckpt_path)

# Step 2: Calibrate the model
mtq.calibrate(model, algorithm="max", forward_loop=calibrate_loop)
```

## Multi-Node Post-Training Quantization with FSDP2

ModelOpt enables quantization of LLMs across multiple GPU nodes using FSDP2 for distributed model sharding and calibration, exposed via the `--use_fsdp2` flag on the standard `hf_ptq.py` entry point.

> *Weight and KV-cache AutoQuantize with `--use_fsdp2` are experimental, and refused when a candidate format is one of those refused below.*

> *Nemotron-H checkpoints containing MTP weights are not supported with `--use_fsdp2` and are rejected before distributed model loading. Remove `--use_fsdp2` to load and calibrate the MTP modules; the distributed loader does not construct them.*

> *AWQ calibration (`awq_lite`, `awq_full`), as the AWQ formats and recipes use, AutoQuantize candidates included, is not supported with `--use_fsdp2` on more than one rank and is rejected before distributed model loading: each rank would fold its own smoothing scale into its weight shard. Drop `--use_fsdp2` (the single-process `device_map` still spreads the model over all the GPUs), run on one rank, or use a non-AWQ format.*

> *With `--use_fsdp2` on more than one GPU, calibration other than AWQ that keeps its statistics on each rank is refused when quantization starts: SVDQuant (`--qformat nvfp4_svdquant`), local Hessian (`nvfp4_w4a4_weight_local_hessian`), imatrix (the `iq*` formats), the recipes that use them, and AutoQuantize recipes with such a candidate format. Each rank calibrates on its own share of the data, so the ranks would calibrate their shards of a weight differently. Run these without `--use_fsdp2`. For AWQ, see the note above.*

> *`nvfp4_awq_clip` still works with `--use_fsdp2` on more than one GPU: it calibrates with AWQ-Clip alone, which folds no smoothing scale into the weights, and its clip search averages each candidate clip's loss over the ranks, so every rank takes the same clip.*

> *On more than one GPU, with `--use_fsdp2` or in any other `torchrun` launch of several ranks, a calibration batch that runs out of memory is not retried in smaller pieces, since a rank that runs out of memory partway through a forward would leave the others waiting in its collectives. With `--batch_size 0`, each rank estimates the batch size from one forward and the ranks use the smallest, which is not probed for out-of-memory either: set `--batch_size` if calibration runs out of memory.*

### Usage

#### Slurm (recommended)

Slurm orchestrates launching the job on every node for you, so this is the easiest way to run a multi-node PTQ. A ready-to-run example that quantizes Nemotron-3-Super to NVFP4 is provided in [`slurm/multinode_fsdp2_ptq.slurm`](./slurm/multinode_fsdp2_ptq.slurm). Edit the `CONFIG` block (container image, model path, export path, recipe) and submit:

```bash
sbatch --nodes=2 slurm/multinode_fsdp2_ptq.slurm
```

#### Manual (run on each node)

Without Slurm, start `torchrun` on every node yourself:

```bash
torchrun \
    --nnodes=<num_nodes> --node_rank=<current_node_rank> \
    --master_addr=<node0_ip_addr> --master_port=<port> \
    --nproc_per_node=<num_gpus_per_node> \
    hf_ptq.py \
    --pyt_ckpt_path <path_to_model> \
    --recipe general/ptq/nvfp4_default-kv_fp8_cast \
    --batch_size <calib_batch_size> \
    --calib_size <num_calib_samples> \
    --export_path <export_path> \
    --use_fsdp2
```

See [Recipe-based Quantization](#recipe-based-quantization) for the recipe format and built-in recipe names. The exported checkpoint can be deployed using TensorRT-LLM/ vLLM/ SGLang. For more details refer to the [deployment section](#deployment) of this document.

[AutoQuantize recipes](#autoquantize) use the same `torchrun` launch. With FSDP2 or on more than one rank, `--batch_size` is per rank and defaults to 1; recipe `score_size` is global. Use shared checkpoint directories and restore all `rank<N>.pth` files together, with the same world size, model, recipe, and data.

Vision-language checkpoints keep their conditional-generation architecture and vision tower on this path. They calibrate on text by default; `--calib_with_images` calibrates the full model on image-text samples split across ranks, and is required for a model whose forward needs images. The vision tower is quantized only if the recipe enables it. For Qwen3.5 (`qwen3_5`, `qwen3_5_moe`) mixed-format export, linear-attention QKV/Z and B/A projections retain their separate runtime-fusion groups. Weight AutoQuantize with FSDP2 remains experimental.

> *Performance Note: FSDP2 is designed for training workloads and may result in longer calibration and export times. For faster calibration, maximize the batch size based on available GPU memory and choose the right number of GPUs to avoid unnecessary communication.*

> *Set `MODELOPT_FSDP2_EXPORT=nogather` to move each tensor once, to the one rank that writes it, instead of all-gathering each FSDP2 unit on every rank as the default export does. Fused MoE experts then stay sharded, and a conversion mapping that splits or merges tensors, which the default export refuses, is reversed as a single-process export reverses it. It does not overwrite a checkpoint already in the export directory.*

## Expert-Parallel Post-Training Quantization for MoE Models

Under `torchrun`, `hf_ptq.py` shards an MoE model's routed experts across the ranks (expert parallelism) instead of loading the whole model on every GPU. Each rank holds `num_experts / ep_degree` experts and calibrates on its own shard of the calibration data. An all-to-all sends every token to the rank that owns its expert, so each expert's quantizers see the tokens routed to it from all ranks. The dense (non-expert) part is replicated on every rank, or FSDP2-sharded when it does not fit one GPU. Each rank then writes its share of the unified HF checkpoint, without gathering the model onto one GPU.

A model can be expert-parallel when its config declares a `base_model_ep_plan`. transformers ships one for several MoEs, and ModelOpt supplies the plan or an adapter for others (see the `ep_spec` entries in `modelopt/torch/models/*/specs.py`). Expert parallelism needs transformers 5.7 or newer, and some models a newer release; a run that cannot be expert-parallel is refused before loading.

```bash
torchrun --nproc_per_node=<num_gpus_per_node> \
    hf_ptq.py \
    --pyt_ckpt_path <path_to_moe_model> \
    --recipe general/ptq/nvfp4_default-kv_fp8 \
    --calib_size <num_calib_samples> \
    --export_path <export_path>
```

To run across nodes, add the `--nnodes`, `--node_rank`, `--master_addr` and `--master_port` flags shown in [Manual (run on each node)](#manual-run-on-each-node). `--calib_size` is the total over all ranks. The export directory and the Hugging Face cache (`HF_HOME`) must be on storage every node can see: every rank writes its share of the checkpoint, and rank 0 downloads a Hub model for the others to read.

Under Slurm, [`slurm/multinode_ep_ptq.slurm`](./slurm/multinode_ep_ptq.slurm) is a ready-to-run example that quantizes Qwen3-235B-A22B to NVFP4 across nodes. Edit its `CONFIG` block and submit:

```bash
sbatch --nodes=2 slurm/multinode_ep_ptq.slurm
```

Two environment variables override the automatic distribution plan:

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `MODELOPT_EP_DEGREE` | `auto` | Expert-parallel degree. `auto` picks the largest degree that divides both the routed-expert count and the world size, or 1 for a model whose spec refuses expert parallelism or needs a newer transformers. Below the world size, each group of `MODELOPT_EP_DEGREE` ranks holds a full set of experts, and the groups calibrate on different data. |
| `MODELOPT_FSDP_SIZE` | `auto` | Whether to FSDP2-shard the dense part. `auto` shards it when it would take more than 60% of one GPU's memory; `world` always shards it; `1` replicates it. With `MODELOPT_EP_DEGREE` below the world size the export cannot write a sharded dense part yet, so such a run fails before loading. |

On more than one rank, `max` and `mse` calibration have run on GPUs; `gptq`, `smoothquant`, `awq_clip` and `nvfp4_act_headroom` are supported but not yet run on GPUs; `awq_lite`, `awq_full`, `svdquant`, `local_hessian` and `imatrix`, and `max` or `mse` with `distributed_sync` off, are refused before quantizing; and an LSQ recipe runs with a warning, since nothing has checked its learnable scales across ranks yet.

[AutoQuantize recipes](#autoquantize), KV-cache searches included, run expert-parallel too, and on a model replicated on every rank: each rank scores its own share of the calibration data, the scores are summed over the ranks, and every rank picks the same format per layer. A candidate that rewrites the weights (GPTQ or imatrix calibration) cannot search the routed experts an expert-parallel load shards over the ranks. Before loading the model, hf_ptq cannot tell which weights a candidate rewrites, so it refuses any such candidate there, also one confined to dense layers: run GPTQ with `MODELOPT_EP_DEGREE=1 MODELOPT_FSDP_SIZE=1` if the whole model fits on each GPU, as FSDP2 shards the weights into DTensors too, and imatrix, or a model that does not fit, in a single process. A weight search on several ranks also refuses the calibrations refused above, such as `awq_lite`, which keep their calibration on each rank, and an activation quantizer using a static bias; on an expert-parallel load, both searches refuse routed experts' inputs with a static bias, or with scales kept per token or in static blocks, whose shape routing changes. [Finalizing saved scores and format shards](#scoring-and-finalizing-autoquantize-in-separate-runs) need a single process, and a launch of several ranks refuses them before loading the model. With `--auto_quantize_checkpoint`, each rank saves and restores a file of its own, named with its rank: resume with the same world size, `MODELOPT_EP_DEGREE`, `MODELOPT_FSDP_SIZE` and transformers release. The KV-cache search's files hold the K/V scales and scores every rank shares, and each rank checks the quantizers before them against its own model, so `--kv_auto_quantize_checkpoint` needs the same world size, and the same `MODELOPT_EP_DEGREE` once a weight search or quantization before it has quantized the experts.

A recipe that quantizes with a custom backend registered with an export converter (`register_quant_backend(..., export_converter=...)`) exports under expert parallelism and FSDP2 alike. The Hugging Face checkpoint export refuses it on a model that accelerate offloads to the CPU or disk (such as with `--offload_folder`), and hf_ptq refuses that before calibrating, apart from an AutoQuantize search. `--vllm_fakequant_export` and the TensorRT-LLM checkpoint export run no converter, so hf_ptq does not refuse them.

A run that cannot shard the model the way the plan asks fails before loading, rather than loading the whole model on every rank. `--use_fsdp2` skips expert parallelism and uses the [FSDP2 path](#multi-node-post-training-quantization-with-fsdp2) instead. Expert parallelism refuses GPT-OSS and Llama-4: their experts are stored transposed, which the expert-parallel export cannot write yet. `--use_fsdp2` refuses their released checkpoints too (GPT-OSS's carry an MXFP4 `quantization_config`, and Llama-4's are multimodal), so quantize those in a single process (without `torchrun`), which spreads the model over the node's GPUs.

## Evaluate Accuracy

### Conditional top-k KL before export

`--kld_eval` computes, inside `hf_ptq.py` and on the calibrated model before export, the score that [`examples/llm_eval/kld_eval_vllm.py`](../llm_eval/README.md#conditional-top-k-kl-in-vllm) computes on the exported checkpoint in vLLM, with the same `--kld_*` options:

```bash
python hf_ptq.py --pyt_ckpt_path <model> --recipe general/ptq/nvfp4_default-kv_fp8_cast --kld_eval
# ... Conditional top-k KL: <score> nats
```

Before calibration, the original model writes its greedy continuations in batches of `--kld_generation_batch_size` (64) and keeps its top-k log-probabilities in host memory, up to 2.5 GB at the defaults; after calibration, the quantized model is scored against them. The score measures the quantization as `hf_ptq.py` simulates it, not the kernels a serving engine runs. The evaluation writes no artifact of its own, though Hugging Face may cache the dataset, and the flag does not change the exported checkpoint. If scoring fails, the run exports without a score and then warns.

The evaluation runs in a single process (the model may span several GPUs) on text-only, decoder-only models. It refuses `torchrun` launches, layerwise calibration (from `--recipe` or a `--qformat` preset such as `iq2_s`), `--low_memory_mode`, `--offload_folder`, sparsity and offline speculative decoding.

### TensorRT-LLM Validation

A list of accuracy validation benchmarks are provided in the [llm_eval](../llm_eval/README.md) directory. Right now MMLU is supported in this example by specifying the `--tasks` flag running the scripts mentioned above.

The `benchmark_suite.py` script is used as a fast performance benchmark. For details, please refer to the [TensorRT-LLM documentation](https://github.com/NVIDIA/TensorRT-LLM/blob/main/benchmarks/)

This example also covers the [lm_evaluation_harness](https://github.com/EleutherAI/lm-evaluation-harness), MMLU and the human eval accuracy benchmarks, whose details can be found [here](../llm_eval/README.md). The supported lm_eval evaluation tasks are listed [here](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks)

## Exporting Checkpoints

Model Optimizer supports provide two paths to export the quantized model:

- Unified Hugging Face checkpoints, which can be deployed on TensorRT-LLM (Pytorch and C++ backends), [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang).
- (Legacy) TensorRT-LLM checkpoints, a format that works with TensorRT-LLM C++ backend only.

The unified checkpoint<sup>1</sup> format design reflects two key characteristics: 1. The layer structures and tensor names remain aligned with the original Hugging Face checkpoint, and 2. The same checkpoint can be deployed across multiple inference frameworks without modification. A unified checkpoint can be exported using the following commands:

> *<sup>1.</sup>Unified checkpoint export currently does not support sparsity. Speculative decoding is only supported in unified checkpoint export. For legacy deployment, exported unified checkpoint then needs a TensorRT-LLM checkpoint converter (e.g., [this](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/eagle/convert_checkpoint.py)) to convert and build the TensorRT engine(s) for deployment. Alternatively, call TensorRT-LLM LLM-API to deploy the unified checkpoints e.g., check examples [here](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/llm-api/README.md).*

### API

```python
from modelopt.torch.export import export_hf_checkpoint

with torch.inference_mode():
    export_hf_checkpoint(
        model,  # The quantized model.
        export_dir,  # The directory where the exported files will be stored.
    )
```

### Quantize and Export

```bash
python hf_ptq.py --pyt_ckpt_path <huggingface_model_card> --qformat fp8 --export_path <quantized_ckpt_path> --trust_remote_code
```

> *For exporting fake-quantized models for vLLM serving (e.g., for research or kernels not yet supported in real-quant), use the `--vllm_fakequant_export` flag. See [vllm_serve/README.md](../vllm_serve/README.md) for details. When every quantizer is a weight quantizer, as in the GGML recipes (IQ, Q8_0), the export is a plain BF16 checkpoint that a stock vLLM image serves directly.*

### Save the calibrated model before export

Use `--save_pretrained_path DIR` to keep a copy of the calibrated model for training or
evaluation. HF PTQ saves the checkpoint before deployment export packs the weights in place.
If you used AutoQuantize, the checkpoint preserves the selected formats so you can reuse
them without repeating the search.

| What you want | Flags to add to `hf_ptq.py` |
| --- | --- |
| Save only the calibrated checkpoint | `--save_pretrained_path ./calibrated --skip_export` |
| Save both checkpoints | `--save_pretrained_path ./calibrated --export_path ./deployed` |
| Export for deployment only | `--export_path ./deployed` |
| Skip generation previews with any of the above | `--skip_generate` |

Choose a new or empty directory for `--save_pretrained_path`. Keep both output directories
outside the source checkpoint and separate from each other.

> [!WARNING]
> Both intermediate saves and HF deployment exports copy non-model files from the source
> checkpoint, including files in subdirectories. Keep calibration data, logs and other
> private files outside the source directory and check the output before sharing it.

Keep the source checkpoint unchanged until the command finishes. The original tokenizer
files must be readable within the checkpoint or its Hugging Face cache. For a local folder,
replace links to external tokenizer files with local copies.

For example, this command saves only the calibrated checkpoint.

```bash
python hf_ptq.py --pyt_ckpt_path Qwen/Qwen3-0.6B \
    --recipe general/ptq/nvfp4_default-kv_fp8_cast \
    --save_pretrained_path ./calibrated --skip_export
```

To reuse the checkpoint, replace `DIR` with the absolute path to `./calibrated` in the flags below.

| What you want | Script | Flags to use |
| --- | --- | --- |
| Start [QAT](../llm_qat/README.md#qat) from a supported causal LM | `train.py` | `--model_name_or_path DIR` |
| [Evaluate](../llm_qat/README.md#native-fake-quantized-evaluation) without deployment export | `lm_eval_hf.py` | `--model hf --model_args pretrained=DIR` |
| Use the checkpoint as the [QAD](../llm_qat/README.md#qad) student | `train.py` | `--model_name_or_path DIR --teacher_model TEACHER` |
| Export later without the calibration dataset | `hf_ptq.py` | `--pyt_ckpt_path DIR --recipe PTQ_RECIPE --skip_generate --export_path ./deployed` |

For QAT and QAD, start at the training step in the linked example and keep its `--config`.
Only the QAT training path has been validated end to end with a checkpoint from `hf_ptq.py`.

For later export, use a PTQ recipe even if you used AutoQuantize to produce the checkpoint.
Repeat the flags that selected the original export format. For example, keep
`--qformat int8_smoothquant` for TensorRT-LLM SmoothQuant or `--vllm_fakequant_export` for
vLLM fake quantization. The recipe alone does not select these formats.

```bash
python hf_ptq.py --pyt_ckpt_path ./calibrated \
    --recipe general/ptq/nvfp4_default-kv_fp8_cast --skip_generate --export_path ./deployed
```

The folder holds the calibrated floating-point weights and quantizer buffers in safetensors,
ModelOpt settings in `modelopt_state.pth`, the model configuration and tokenizer files.
Allow space for a full copy of the model. Algorithms such as GPTQ can change the weights
during calibration.

The intermediate checkpoint also preserves the original chat templates, parser plugins
and other model-specific files so they remain available for offline re-export.

Saving supports single-process text models, including models spread over multiple GPUs.
It excludes offload, low-memory mode, layerwise export, sparsity, speculative decoding,
pre-quantized sources and checkpoints with MTP or other weights the model did not load.
AutoQuantize runs that only save scores or a format shard cannot write this checkpoint.

### Hugging Face framework [Script](./scripts/huggingface_example.sh)

Alternatively, the framework script `huggingface_example.sh` also supports quantize and export:

```bash
scripts/huggingface_example.sh --model <huggingface_model_card> --quant fp8
```

### Deployment

______________________________________________________________________

#### TRT-LLM

```python
from tensorrt_llm import LLM

llm_fp8 = LLM(model="<the exported model path>")
print(llm_fp8.generate(["What's the age of the earth? "]))
```

#### vLLM

```python
from vllm import LLM

llm_fp8 = LLM(model="<the exported model path>", quantization="modelopt")
print(llm_fp8.generate(["What's the age of the earth? "]))
```

#### vLLM with GGML recipes (IQ, Q8_0)

vLLM cannot load the GGML checkpoints ModelOpt exports, which are Hugging Face checkpoints holding packed GGML blocks. To serve one on vLLM's integer kernels, expand it into an INT8 weight-only checkpoint with [convert_ggml_to_int8.py](./convert_ggml_to_int8.py).

```bash
python hf_ptq.py --pyt_ckpt_path <huggingface_model_card> --recipe general/ptq/iq1_s --export_path <ggml_ckpt_path>
python convert_ggml_to_int8.py <ggml_ckpt_path> <int8_ckpt_path>
vllm serve <int8_ckpt_path>
```

Each weight keeps its GGML integer level as int8, and the step of its 16- or 32-weight sub-block becomes its group scale. The INT8 checkpoint therefore holds the same weights up to rounding the scales to the model dtype, at about half the BF16 weight memory. The GGML checkpoint is left unchanged. The script picks the checkpoint format from the export:

- **Only GGML layers** (IQ formats or `q8_0`, plus unquantized layers): a compressed-tensors checkpoint of pack-quantized INT8 group layers, which released vLLM serves.
- **GGML layers beside other formats** (FP8, NVFP4, KV cache quantization), which compressed-tensors cannot hold: a ModelOpt checkpoint. Each GGML layer becomes `{"quant_algo": "INT8_PB_WO", "group_size": 16 or 32}`, and every other layer and its config entry are copied as they are. vLLM serves `INT8_PB_WO` in versions newer than 0.34.0: linear layers from [vllm-project/vllm#65272](https://github.com/vllm-project/vllm/pull/65272), and MoE experts, on NVIDIA GPUs, from [vllm-project/vllm#66717](https://github.com/vllm-project/vllm/pull/66717).

vLLM serves group-32 layers (IQ1_S, IQ2_XXS, Q8_0) with Marlin and group-16 layers (IQ1_M, IQ2_XS, IQ2_S) with Humming. On Blackwell GPUs, Marlin is much slower at large batch sizes, so set `VLLM_DISABLED_KERNELS=MarlinLinearKernel` to use Humming for group 32 as well.

#### SGLang

```python
import sglang as sgl

llm_fp8 = sgl.Engine(model_path="<the exported model path>", quantization="modelopt")
print(llm_fp8.generate(["What's the age of the earth? "]))
```

### Unified HF Checkpoint Deployment Model Support Matrix

The deployment support matrix — which model families and quantization formats are covered on
TRT-LLM, vLLM, and SGLang, including vision-language models, speculative decoding drafters, and
diffusion models — lives in the documentation so there is a single copy to keep current:

**[Unified HF Checkpoint → Model Support Matrix](https://nvidia.github.io/Model-Optimizer/deployment/3_unified_hf.html#model-support-matrix)**

Each entry there is drawn from the per-checkpoint configurations in
[`tests/examples/hf_ptq/deploy_cases/`](../../tests/examples/hf_ptq/deploy_cases), which list the
checkpoint, default tensor-parallel size, hardware requirements and backend settings.
[`test_deploy.py`](../../tests/examples/hf_ptq/test_deploy.py) consumes those configurations to load
the checkpoint in each framework and generate from short text prompts. See the
[test configuration guide](../../tests/examples/README.md#hugging-face-checkpoint-deployment) for
run overrides.

> *Note: those cases are marked `release` and run out-of-band — no workflow currently passes
> `--run-release` — and each is a load-and-generate smoke check on the text path. Read the legend in
> the docs before treating an entry as verified support.*

> *Note: the matrix records what modelopt validates, not the full set of what will run. vLLM, SGLang,
> and TRT-LLM load unified HF checkpoints generically, so unlisted models frequently deploy without
> any modelopt change — check the serving framework's own model support list and try it.*

### (Legacy) TensorRT-LLM Checkpoints

The user can specify the inference time TP and PP size and the export API will organize the weights to fit the target GPUs.

```python
from modelopt.torch.export.trtllm import export_tensorrt_llm_checkpoint

with torch.inference_mode():
    export_tensorrt_llm_checkpoint(
        model,  # The quantized model.
        decoder_type,  # The TensorRT-LLM model type, e.g gpt, gptj, or llama. Detected from the model class if None.
        dtype,  # The exported weights data type.
        export_dir,  # The directory where the exported files will be stored.
        inference_tensor_parallel,  # The number of GPUs used in the inference time tensor parallel.
        inference_pipeline_parallel,  # The number of GPUs used in the inference time pipeline parallel.
        use_nfs_workspace,  # If exporting in a multi-node setup, please specify a shared directory like NFS for cross-node communication.
    )
```

### Build the TensorRT-LLM engines

After the TensorRT-LLM checkpoint export, you can use the `trtllm-build` build command to build the engines from the exported checkpoints. Please check the [TensorRT-LLM Build API](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/legacy/architecture/workflow.md#build-apis) documentation for reference.

## Pre-Quantized Checkpoints

- Ready-to-deploy checkpoints \[[🤗 Hugging Face - Nvidia Model Optimizer Collection](https://huggingface.co/collections/nvidia/inference-optimized-checkpoints-with-model-optimizer)\]
- Deployable on [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM), [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang)
- More models coming soon!

## Tracking runs with MLflow

Set MLflow's own `MLFLOW_TRACKING_URI`, or pass `--mlflow <tracking-uri>`, to record a PTQ
run on an MLflow server so it can be reproduced later from its MLflow entry alone:

```bash
python hf_ptq.py \
  --pyt_ckpt_path <huggingface_model_card> \
  --recipe general/ptq/nvfp4_default-kv_fp8_cast \
  --export_path <quantized_ckpt_path> \
  --mlflow https://<your-mlflow-server>/
```

The run is opened *before* the model loads, so a bad URI or a missing token fails within
seconds rather than after a full calibration.

<details>
<summary>Uploaded artifacts</summary>

| Artifact | Contents |
| --- | --- |
| `command.txt` | The full invocation, copy-pasteable, with credentials masked |
| `version.txt` | The ModelOpt version that ran |
| `experiment.json` | The experiment name, run id and run URL — the same file written into the output directory |
| `recipe/resolved_recipe.yaml` | The `--recipe` with its `$import`s expanded, so it stands alone |
| `logs/hf_ptq.log` | The run's Python stdout/stderr, including the traceback if it crashed |
| `summary/quant_summary.txt` | The per-quantizer summary (unless `--no-verbose`) |
| `summary/moe.html` | Per-expert calibration token counts, when the run produces them |

</details>

Every command-line argument is also logged as a searchable param, alongside
`user` / `hostname` / `modelopt_version` / `git_sha` tags. A run that fails is
still recorded, with status `FAILED` and its log attached.

A tracked run writes `.experiment.json` and the summaries to `--export_path`, or to
`--save_pretrained_path` with `--skip_export`. This lets you identify the run from the checkpoint.

```bash
cat <quantized_ckpt_path>/.experiment.json
# {"tracking_uri": ..., "experiment_name": ..., "experiment_id": ..., "run_id": ...,
#  "run_name": ..., "run_url": ...}
```

The local pointer is written only once the output checkpoint is complete.
The `experiment.json` artifact is uploaded for every run that opened, so a
failed run stays traceable from the server. An export that is *not* tracked removes any
pointer it would otherwise inherit, from a reused `--export_path` or from a tracked source
checkpoint.

Other flags:

- `--mlflow_experiment` — defaults to `$USER/hf_ptq/<checkpoint basename>-<recipe name>`,
  falling back to `--qformat` when no `--recipe` is used.
- `--mlflow_run_name` — defaults to the UTC start time, `YYYYmmdd-HHMMSS`.
- `$MLFLOW_TRACKING_URI` enables tracking on its own; `--mlflow` overrides it. A URI taken
  from the environment is best-effort — if the client is missing or the server is
  unreachable the run warns and continues untracked, since the variable is often exported
  for other tooling. An explicit `--mlflow` fails loudly instead.

Authentication uses MLflow's own environment variables (`MLFLOW_TRACKING_TOKEN`, or
`MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD`).

The tracking itself lives in `modelopt.torch.utils.mlflow`
([`MlflowRunLogger`](../../modelopt/torch/utils/mlflow.py)), so other example scripts can
record runs the same way; `hf_ptq.py` only supplies the params and artifacts specific to PTQ.

> Note: only the main rank uploads, so `--use_fsdp2` runs produce a single run. The log
> captures Python output; output written directly by native libraries (NCCL, CUDA) goes to
> the terminal only. On SLURM, keep the job's own `.out` file for those.

## Resources

- 📅 [Roadmap](https://github.com/NVIDIA/Model-Optimizer/issues/1699)
- 📖 [Documentation](https://nvidia.github.io/Model-Optimizer)
- 🎯 [Benchmarks](../benchmark.md)
- 💡 [Release Notes](https://nvidia.github.io/Model-Optimizer/reference/0_changelog.html)
- 🐛 [File a bug](https://github.com/NVIDIA/Model-Optimizer/issues/new?template=1_bug_report.md)
- ✨ [File a Feature Request](https://github.com/NVIDIA/Model-Optimizer/issues/new?template=2_feature_request.md)

### Technical Resources

There are many quantization schemes supported in the example scripts:

1. The [FP8 format](https://developer.nvidia.com/blog/nvidia-arm-and-intel-publish-fp8-specification-for-standardization-as-an-interchange-format-for-ai/) is available on the Hopper and Ada GPUs with [CUDA compute capability](https://developer.nvidia.com/cuda-gpus) greater than or equal to 8.9.

1. The [INT8 SmoothQuant](https://arxiv.org/abs/2211.10438), developed by MIT HAN Lab and NVIDIA, is designed to reduce both the GPU memory footprint and inference latency of LLM inference.

1. The [INT4 AWQ](https://arxiv.org/abs/2306.00978) is an INT4 weight only quantization and calibration method. INT4 AWQ is particularly effective for low batch inference where inference latency is dominated by weight loading time rather than the computation time itself. For low batch inference, INT4 AWQ could give lower latency than FP8/INT8 and lower accuracy degradation than INT8.

1. The W4A8 AWQ is an extension of the INT4 AWQ quantization that it also uses FP8 for activation for more speed up and acceleration.

1. The [NVFP4](https://blogs.nvidia.com/blog/generative-ai-studio-ces-geforce-rtx-50-series/) is one of the new FP4 formats supported by NVIDIA Blackwell GPU and demonstrates good accuracy compared with other 4-bit alternatives. NVFP4 can be applied to both model weights as well as activations, providing the potential for both a significant increase in math throughput and reductions in memory footprint and memory bandwidth usage compared to the FP8 data format on Blackwell. For higher accuracy with NVFP4 PTQ, we recommend `nvfp4_mlp_only`, `nvfp4_experts_only`, or `nvfp4_omlp_only`. `nvfp4_mlp_only` restricts NVFP4 quantization to MLP (and MoE) layers only, leaving attention layers in higher precision. `nvfp4_experts_only` quantizes only expert layers (`*mlp.experts*` and `*block_sparse_moe*`), ideal for MoE models. `nvfp4_omlp_only` extends MLP-only by also quantizing the `o_proj` layer, providing a middle ground between full NVFP4 and MLP-only quantization.

## Experimental IQ GSQ refinement

GPTQ-initialized GSQ supports dense linear weights in a single process. Fused and grouped
expert weights are unsupported. Calibration uses the GPTQ prefix; refinement preserves
the native IQ format and stored bit rate.

Run from `examples/hf_ptq` on a CUDA allocation, with ModelOpt and the example dependencies
installed. The GPUs must hold the whole BF16 model (about 54 GB) plus calibration and GSQ working
memory; the script refuses a model that Accelerate offloaded.

```bash
python gsq_iq.py \
  --model-path /path/to/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
  --model-revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
  --num-steps 200 500 --output-dir /path/to/experiment
```

Use `--dry-run` first to check the inputs without loading the model or writing anything. It
fingerprints the cached snapshot, checks each weight shard against the SHA256 its cache entry is
named after, and prepares the data. It does not ask the Hub whether those files belong to the
revision. The full command runs all five formats; `--formats iq2_s` runs one.

Reusing an output directory resumes it, and may add formats. It is refused unless the source files,
data, settings, recipes, library versions and installed ModelOpt code all match `results.json`.
Finished formats are left as they are.

Calibration uses 128 packed rows of 2,048 tokens from `cnn_nemotron_v2_mix`, the default mix of
`hf_ptq.py`, sampled with `--seed`. GPTQ and GSQ are compared by the
[conditional top-k KL](#conditional-top-k-kl-before-export) to the original model on the first
`--kld_num_examples` (300) prompts of `--kld_dataset`; lower is better. With both update budgets,
the next 300 prompts choose between them. These are benchmark prompts, so do not calibrate on them.
Both `nvidia/Nemotron-Post-Training-Dataset-v2` and the default prompts need Hugging Face access.

The library entrypoint is `modelopt.torch.quantization.ggml.gsq.quantize_iq_gsq`. It uses an
existing IQ GPTQ recipe, returns native states for each requested budget, and leaves the model
at GPTQ. `result.activate(model, 200)` activates GSQ; `result.activate(model, 0)` restores GPTQ.
The driver saves these native states in `result.pt` and paired measurements in `results.json`.
