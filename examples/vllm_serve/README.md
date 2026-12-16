# Serve fakequant models with vLLM

This is a simple example to demonstrate calibrating and serving ModelOpt fakequant models in vLLM.

Compared with realquant, fakequant is 2-5x slower, but doesn't require dedicated kernel support and facilitates research.

The general fakequant example is tested with vLLM 0.19.1, 0.26.0, 0.28.0, 0.29.0 and 0.30.0. The
compact NVFP4 attention worker documented below requires vLLM 0.15.0 or newer. The Kimi K3
low-latency fakequant path needs `KimiK3LowLatencyLinearMethod`, which is present in stock vLLM
0.28.0, 0.29.0 and 0.30.0 but absent from some older releases. For BF16 Kimi K3 weights, it
supports dense and shared-expert MLP projections; attention projections need separate support.
On vLLM 0.28.0, ModelOpt bypasses Kimi's fused GEMM-RS MLP path when down-projection
fake quantizers are enabled and retains it when they are disabled.

The fakequant launcher does not support vLLM 0.9.0. Use one of the tested releases above.

See [Layer and quantizer support](#layer-and-quantizer-support) for available hooks and backend limitations.

For GDN/KDA recurrent-state QDQ before native prefill and decode, see the
[linear-attention example](#linear-attention-state-quantization), which
documents the vLLM 0.30.x runtime requirements and state-only NVFP4 recipe.

## Prepare environment

Run the commands below from the ModelOpt repository root (`/workspace/Model-Optimizer`
in the Docker image).

Use the Dockerfile to build an environment with vLLM 0.30.0:

```bash
docker build -f examples/vllm_serve/Dockerfile -t vllm-modelopt:v0.30.0 .
```

The Dockerfile defaults to vLLM 0.30.0. Override `VLLM_VERSION` only when
building for a different tested release.

The image runs as the `vllm` user, which owns `/workspace`. To run it as a different user, point
`TORCH_EXTENSIONS_DIR` at a directory that user can write, for example a mounted volume. ModelOpt
then builds its CUDA extensions there on first use rather than under `/workspace`; without it,
ModelOpt warns and falls back to slower eager fake quantization.

```bash
mkdir -p ext_cache
docker run --user $(id -u) -v "$PWD/ext_cache:/ext_cache" -e TORCH_EXTENSIONS_DIR=/ext_cache \
  <your usual docker run options> vllm-modelopt:v0.30.0
```

For a direct installation from the ModelOpt repository root, install the tested vLLM
release and the ModelOpt extras used by this example:

```bash
python3 -m pip install "vllm==0.30.0"
python3 -m pip install -e ".[all,mlflow]"
```

See the [ModelOpt installation guide](../../docs/source/getting_started/_installation_for_Linux.rst)
for details about installing partial dependency sets.

## Calibrate and serve fake quant model in vLLM

Step 1: Configure quantization with the ModelOpt CLI flags below. Each flag falls back to its corresponding environment variable when omitted:

| CLI flag | Environment fallback | Description | Default / auto-detection |
| --- | --- | --- | --- |
| `--modelopt-quant-cfg` | `QUANT_CFG` | Weight/activation config (planned deprecation) | Unset |
| `--modelopt-kv-quant-cfg` | `KV_QUANT_CFG` | KV-cache config (planned deprecation) | Unset |
| `--modelopt-quant-file-path` | `QUANT_FILE_PATH` | Megatron export's `quantizer_state.pth`; requires a config or recipe | `<model_dir>/quantizer_state.pth` when present with a recipe |
| `--modelopt-state-path` | `MODELOPT_STATE_PATH` | HF export's full ModelOpt state | `<model_dir>/vllm_fq_modelopt_state.pth` when present |
| `--modelopt-recipe-path` | `RECIPE_PATH` | PTQ recipe YAML or exported Megatron `quant_recipe.yaml` | `<model_dir>/quant_recipe.yaml` when present |
| `--modelopt-quant-dataset` | `QUANT_DATASET` | Calibration dataset | `cnn_dailymail` |
| `--modelopt-quant-calib-size` | `QUANT_CALIB_SIZE` | Calibration sample count | `512` |
| `--modelopt-calib-batch-size` | `CALIB_BATCH_SIZE` | Calibration batch size | `1` |

CLI values take precedence over their environment fallbacks. `--modelopt-quant-cfg` /
`--modelopt-kv-quant-cfg` and `--modelopt-recipe-path` are mutually exclusive because a
recipe already carries its quantization configuration. With no explicit ModelOpt quantization
settings, HF full state takes precedence over Megatron sidecars in a local model directory.

`QUANT_CFG` and `KV_QUANT_CFG` (and their CLI flags) will be deprecated in a future
release. They still work today. For new runs, use a PTQ recipe through `RECIPE_PATH` or
`--modelopt-recipe-path`; the recipe can include both model and KV-cache quantization.
Unset `QUANT_CFG` and `KV_QUANT_CFG` when switching to a recipe, since the launcher
rejects mixing them.

Run the launcher directly from the repository checkout; the example does not
need a separate package installation.

Step 2: Serve with the launcher. It accepts every stock vLLM flag plus the ModelOpt flags above:

```bash
python3 examples/vllm_serve/vllm_serve_fakequant.py <model_path> \
  -tp 8 --host 0.0.0.0 --port 8000 \
  --modelopt-quant-cfg NVFP4_DEFAULT_CFG \
  --modelopt-quant-dataset cnn_dailymail \
  --modelopt-quant-calib-size 512
```

The launcher assumes the vLLM `serve` subcommand when given a model path; spelling out
`serve` is optional. For an exported HF or Megatron fakequant directory containing the
standard sidecars, no ModelOpt path flags are required:

```bash
python3 examples/vllm_serve/vllm_serve_fakequant.py <export_dir> \
  -tp 8 --host 0.0.0.0 --port 8000
```

When fakequant is requested explicitly or auto-detected, the launcher selects
`fakequant_worker.FakeQuantWorker` unless `--worker-cls` is supplied. Without ModelOpt
settings or recognized sidecars, it delegates to stock vLLM. ModelOpt flags belong to
this launcher; stock `vllm serve` does not recognize them.

Hybrid attention/Mamba models such as Nemotron 3 Nano are supported on vLLM 0.26.0, 0.28.0, 0.29.0 and
0.30.0. For example, calibrate and serve with NVFP4 KV-cache fakequant as follows:

```bash
python3 examples/vllm_serve/vllm_serve_fakequant.py <nemotron3_nano_model_path> \
  -tp 8 --modelopt-kv-quant-cfg NVFP4_KV_CFG \
  --modelopt-quant-calib-size 512 \
  --max-model-len 8192 --enforce-eager --host 0.0.0.0 --port 8000
```

Calibration uses dedicated scratch KV-cache blocks, so reducing `--max-num-batched-tokens`
is not required to avoid NaNs.

For vLLM versions that expose `--moe-backend`, this launcher defaults to `--moe-backend triton`.
ModelOpt expert fakequant needs a decomposed MoE backend so both expert GEMMs are visible during
calibration.

A pre-quantized checkpoint (for example FP8) can be served with a recipe that leaves its quantized
layers alone, such as a KV-cache-only recipe: those layers run unchanged, and a recipe that
fake-quantizes their weights or activations raises an error instead. Pass `--moe-backend auto` for
such MoE checkpoints: the `triton` default is only needed to fake-quantize experts, and vLLM
rejects it for NVFP4 experts.

Step 3: test the API server with curl:

```bash
curl -X POST "http://127.0.0.1:8000/v1/chat/completions"     -H "Content-Type: application/json"     -d '{
          "model": "<model_path>",
          "messages": [
              {"role": "user", "content": "Hi, what is your name"}
          ],
          "max_tokens": 8
        }'

```

Step 4 (Optional): using lm_eval to run evaluation

```bash
lm_eval --model local-completions --tasks gsm8k --model_args model=<model_name>,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=1,max_retries=3,tokenized_requests=False,batch_size=128,tokenizer_backend=None
```

## Fake-quantize the MLA KV cache

MLA models such as DeepSeek-V3 and GLM-5.3-Flash cache one latent vector per token instead of
separate keys and values; RoPE models such as DeepSeek-V3 also cache a small RoPE key. Their fake
quantizers are `kv_c_bmm_quantizer` and `k_pe_bmm_quantizer` on vLLM's `MLAAttention`.
`KV_QUANT_CFG` presets (e.g. `NVFP4_KV_CFG`) are extended to both automatically, with the same
format for both. vLLM reads the NVFP4 MLA cache as BF16, so it stays plain NVFP4, without the
`fp8_upcast` (FP8 read) of the per-head K/V presets. The KV-cache units in a recipe
(`*[kv]_bmm_quantizer`) do not match them, so a
recipe imports the `configs/ptq/units/kv_nvfp4_mla` unit instead, which uses NVFP4 for the latent
and FP8 for the RoPE key. For example, `kv_nvfp4_mla_only.yaml` quantizes the MLA KV cache alone
(weights and activations stay unquantized):

```yaml
# modelopt-schema: modelopt.recipe.config.ModelOptPTQRecipe
imports:
  base_disable_all: configs/ptq/units/base_disable_all
  kv_nvfp4_mla: configs/ptq/units/kv_nvfp4_mla

metadata:
  description: Fake quantization of the MLA KV cache only (NVFP4 latent, FP8 RoPE key).
quantize:
  algorithm: max
  quant_cfg:
    - $import: base_disable_all
    - $import: kv_nvfp4_mla
```

```bash
RECIPE_PATH=kv_nvfp4_mla_only.yaml python vllm_serve_fakequant.py <model_path> -tp 8 \
  --host 0.0.0.0 --port 8000
```

This recipe also runs on the FP8 GLM-5.3-Flash release, since it leaves the FP8 layers alone (add
`--moe-backend auto`, see above).

Notes:

- The latent and RoPE key are fake-quantized before vLLM writes them to the cache, so attention
  over the tokens of the current step sees the quantized values too.
- Serve with a BF16 KV cache: an FP8 cache would quantize the fake-quantized latent a second time.
  `--kv-cache-dtype auto` is BF16 unless the checkpoint declares a quantized KV cache (e.g. a
  ModelOpt export with an FP8 KV cache); then pass `--kv-cache-dtype bfloat16`.

## Tracking a serve with MLflow

Pass `--mlflow <tracking-uri>`, or set MLflow's own `MLFLOW_TRACKING_URI`, to record what
this server actually quantized, so the numbers an evaluation produces can be traced back to
a recipe:

```bash
python3 examples/vllm_serve/vllm_serve_fakequant.py <model_path> \
  -tp 8 --modelopt-recipe-path <PATH_TO_RECIPE> \
  --host 0.0.0.0 --port 8000 \
  --mlflow https://<your-mlflow-server>/
```

This is the *quantization* tracking server. It is unrelated to any tracking server an
evaluation harness exports its scores to — NeMo Evaluator Launcher, for instance, has its
own `export.mlflow.tracking_uri`. Keep the two separate.

Quantization runs in the vLLM **worker**, not in the launcher, so that is where
the run is recorded: the launcher validates the URI and hands the settings to the workers
through the environment, and global rank 0 opens the run. It opens *before the weights
load*, so a bad URI or a missing token fails within seconds rather than after a load and a
full calibration, and it closes `FINISHED` once the model is quantized and warmed up —
serving itself is not tracked.

<details>
<summary>Uploaded artifacts</summary>

| Artifact | Contents |
| --- | --- |
| `command.txt` | The launcher's full invocation, copy-pasteable, with credentials masked |
| `version.txt` | The ModelOpt version that ran |
| `recipe/resolved_recipe.yaml` | `RECIPE_PATH` with its `$import`s expanded, so it stands alone |
| `recipe/quant_cfg.yaml` | `QUANT_CFG` and `KV_QUANT_CFG` merged, plus any MLA fixup — only when no recipe is used, since a recipe's config is already in `resolved_recipe.yaml` |
| `logs/<script>.log` | The rank-0 worker's Python stdout/stderr, including the traceback if it crashed |
| `summary/quant_summary.txt` | The per-quantizer summary |

</details>

The quantization settings from the table above are logged as searchable params, alongside
the serving settings (`tensor_parallel_size`, `max_model_len`, `dtype`, `kv_cache_dtype`, …)
and `user` / `hostname` / `modelopt_version` / `git_sha` / `vllm_version` tags. The
`checkpoint_path` tag is the checkpoint being served, which is the same key
`examples/hf_ptq/hf_ptq.py` tags its runs with — so the PTQ run that produced a checkpoint
and every serve of it can be found together.

Other flags:

- `--mlflow-experiment` — defaults to
  `$USER/vllm_serve_fakequant/<model basename>-<recipe name>`, falling back to
  `$QUANT_CFG`/`$KV_QUANT_CFG` when no recipe is used.
- `--mlflow-run-name` — defaults to the UTC start time, `YYYYmmdd-HHMMSS`.
- `$MLFLOW_TRACKING_URI` enables tracking on its own; `--mlflow` overrides it. A URI taken
  from the environment is best-effort — if the client is missing or the server is
  unreachable the server warns and serves untracked. An explicit `--mlflow` fails loudly
  instead.

Tracking needs the client: `pip install nvidia-modelopt[mlflow]` (already in this example's
`Dockerfile`). Authentication uses MLflow's own environment variables
(`MLFLOW_TRACKING_TOKEN`, or `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD`); with
`--distributed-executor-backend ray` those are forwarded to the workers along with the
tracking settings, since a Ray worker starts with a clean environment.

## Load QAT/PTQ model and serve in vLLM (WIP)

Step 1: export the model with bf16 weights and quantizer state. To export the model:

- For **HF** models, use `examples/hf_ptq/hf_ptq.py` with `--vllm_fakequant_export`:

```bash
python3 examples/hf_ptq/hf_ptq.py \
  --pyt_ckpt_path <MODEL_PATH> \
  --recipe <PATH_TO_RECIPE> \
  --calib_size 512 \
  --export_path <EXPORT_DIR> \
  --vllm_fakequant_export \
  --trust_remote_code
```

  This creates `<EXPORT_DIR>/vllm_fq_modelopt_state.pth` (ModelOpt quantizer state for vLLM fake-quant reload) and saves the HF-exported model under `<EXPORT_DIR>` (config/tokenizer/weights).

  Note: `--pyt_ckpt_path` can point to either an HF checkpoint or a ModelOpt-saved checkpoint (e.g., a QAT/QAD checkpoint produced by `examples/llm_qat/train.py`). If the input checkpoint is already quantized, the script will **skip re-quantization** and only export artifacts for vLLM fakequant reload.

- For **Megatron-Bridge** models, export with `export_quantized_megatron_to_hf.py --vllm_fakequant_export` as described in the [Megatron-Bridge example README](../megatron_bridge/README.md#evaluating-a-qad-checkpoint-in-vllm-with-fake-quantization). This generates `quant_recipe.yaml` (versioned, one ModelOpt quantizer state per HF quantizer name) and `quantizer_state.pth` for vLLM fakequant reload.
- For **MCore** models, export the model with flag `--export-vllm-fq` as described in [Megatron-LM README](https://github.com/NVIDIA/Megatron-LM/tree/main/examples/post_training/modelopt#-nvfp4-quantization-qauntization-aware-training-and-model-export). This generates `quant_recipe.yaml` and `quantizer_state.pth` for vLLM fakequant reload.

Step 2: use the exported artifacts when serving:

- **HF export**: pass the exported `vllm_fq_modelopt_state.pth` via `--modelopt-state-path`

```bash
# HF
python3 examples/vllm_serve/vllm_serve_fakequant.py <model_path> \
  -tp 8 --modelopt-state-path <vllm_fq_modelopt_state.pth> \
  --host 0.0.0.0 --port 8000
```

- **MCore export**: pass the exported recipe and quantizer tensors directly. The loader maps HF quantizer names to vLLM and keeps folded weight quantizers disabled. Custom quantization backends must be registered in the serving environment; the recipe preserves their names and arguments.

```bash
# MCore
python3 examples/vllm_serve/vllm_serve_fakequant.py <model_path> \
  -tp 8 --modelopt-recipe-path <model_path>/quant_recipe.yaml \
  --modelopt-quant-file-path <model_path>/quantizer_state.pth \
  --host 0.0.0.0 --port 8000
```

Megatron-LM fakequant export rejects MTP quantization and effective activation pre-quantization
scales, including SmoothQuant/AWQ smoothing scales. Weight-quantizer transforms are folded into
backbone weights; MTP weights remain unquantized.

For Nemotron-H with BF16 MTP, add
`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` and keep MTP quantizers disabled.

## Fake-quantize the sparse-attention indexer query and K cache

The sparse-attention models DeepSeek-V4 and GLM-5.3-Flash keep a separate indexer key cache next
to the attention KV cache and score it against an indexer query. Their fake quantizers are
`indexer_k_quantizer` and `indexer_q_quantizer` on the indexer module; the KV-cache presets
(`*[kv]_bmm_quantizer`) leave them disabled, so enable them by importing the
`configs/ptq/units/indexer_k_nvfp4` and `configs/ptq/units/indexer_q_nvfp4` units into a recipe.
For example, `indexer_nvfp4_only.yaml` quantizes the indexer key cache and query alone (weights,
activations and the attention KV cache stay unquantized):

```yaml
# modelopt-schema: modelopt.recipe.config.ModelOptPTQRecipe
imports:
  base_disable_all: configs/ptq/units/base_disable_all
  indexer_k_nvfp4: configs/ptq/units/indexer_k_nvfp4
  indexer_q_nvfp4: configs/ptq/units/indexer_q_nvfp4

metadata:
  description: NVFP4 fake quantization of the sparse-attention indexer key cache and query only.
quantize:
  algorithm: max
  quant_cfg:
    - $import: base_disable_all
    - $import: indexer_k_nvfp4
    - $import: indexer_q_nvfp4
```

Save the recipe above as `indexer_nvfp4_only.yaml` in the repository root, then serve:

```bash
python3 examples/vllm_serve/vllm_serve_fakequant.py <model_path> \
  -tp 8 --modelopt-recipe-path indexer_nvfp4_only.yaml \
  --host 0.0.0.0 --port 8000
```

Drop one of the two units to quantize only the key cache or only the query. To add them to an
existing recipe, append the imports and their `$import` entries to that recipe's `quant_cfg`.

Notes:

- vLLM computes the indexer key and query inside fused kernels that quantize them to FP8, so the
  FP8 results (the cache entries each step wrote, and the query) are dequantized, fake-quantized
  and quantized to FP8 again. The QDQ input therefore carries the FP8 rounding (at most 2^-4
  relative).
- This requires vLLM's FP8 indexer cache, the default (`indexer_kv_dtype` in the attention
  config); enabling the quantizers with DeepSeek-V4's MXFP4 indexer cache
  (`indexer_kv_dtype="mxfp4"`) is rejected.
- vLLM quantizes the DeepSeek-V4 indexer key and query without a Hadamard rotation and the
  GLM-5.3-Flash ones after one, so the fake quantization applies in that basis.

### Indexer scorer kernel arguments

GLM-5.3-Flash's indexer scores each key as `k_scale * sum_h W[h] * ReLU(q_h . k)` in DeepGEMM, from
the FP8 query and key and the effective head weights `W` (with the query scale folded in).
`indexer_scorer_kwargs_quantizer` passes keyword arguments to that scorer kernel, per layer, e.g. the
numerics options of a DeepGEMM build. It stays disabled unless a recipe enables it with
`backend: scorer_kwargs`; its `backend_extra_args` are the arguments. For example, this recipe sums
the heads in BF16:

```yaml
# modelopt-schema: modelopt.recipe.config.ModelOptPTQRecipe
imports:
  base_disable_all: configs/ptq/units/base_disable_all

metadata:
  description: BF16 head sum in the indexer scorer.
quantize:
  algorithm: max
  quant_cfg:
    - $import: base_disable_all
    - quantizer_name: '*indexer_scorer_kwargs_quantizer'
      cfg:
        backend: scorer_kwargs
        backend_extra_args: {logits_dtype: bfloat16}
```

Plugins can add quantizers that turn their own configs into such arguments with
`register_indexer_scorer_kwargs_quantizer` of `modelopt.torch.quantization.plugins.vllm_indexer`.
Stock DeepGEMM takes `logits_dtype`; BF16 scorer reduction requires a compatible DeepGEMM kernel
and GPU, and ModelOpt does not check GPU compatibility. Other arguments need a DeepGEMM build that takes
them and declares them, with their values, in `deep_gemm.MQA_LOGITS_NUMERICS`, such as a DeepGEMM
fork. ModelOpt ships none. vLLM imports an installed `deep_gemm` before its own copy, so install
such a build into the serving environment and serve:

```bash
pip install --no-deps --no-build-isolation <DeepGEMM source directory or git URL>
RECIPE_PATH=<recipe>.yaml \
  python3 examples/vllm_serve/vllm_serve_fakequant.py <model_path> -tp 8 --host 0.0.0.0 --port 8000
```

Notes:

- Scores that come out NaN, e.g. from overflowing reduced-precision arithmetic in the scorer, are set
  to `-inf` before top-k, as vLLM's prefill top-k mishandles NaN.
- DeepSeek-V4 rejects the scorer quantizers.

## Fake-quantize MoE expert-parallel communication

To study compressed expert-parallel (EP) communication, fake-quantize what the MoE layers send
between ranks. vLLM's routed-experts module (vLLM 0.24 or newer) gets two quantizers:
`dispatch_quantizer` sees the routed tokens entering the MoE kernel's prepare step, which sends them
to the expert ranks, and `combine_quantizer` sees the expert output entering its finalize step,
which sends it back. Both work for any MoE layer built on vLLM's fused-MoE layer and with any
all-to-all backend. Enable them by importing the `configs/ptq/units/moe_dispatch_nvfp4` and
`configs/ptq/units/moe_combine_nvfp4` units into a recipe, for example `moe_comm_nvfp4_only.yaml`:

```yaml
# modelopt-schema: modelopt.recipe.config.ModelOptPTQRecipe
imports:
  base_disable_all: configs/ptq/units/base_disable_all
  moe_dispatch_nvfp4: configs/ptq/units/moe_dispatch_nvfp4
  moe_combine_nvfp4: configs/ptq/units/moe_combine_nvfp4

metadata:
  description: NVFP4 fake quantization of the MoE expert-parallel dispatch and combine only.
quantize:
  algorithm: max
  quant_cfg:
    - $import: base_disable_all
    - $import: moe_dispatch_nvfp4
    - $import: moe_combine_nvfp4
```

```bash
RECIPE_PATH=moe_comm_nvfp4_only.yaml python vllm_serve_fakequant.py <model_path> \
  --data-parallel-size 8 --enable-expert-parallel --moe-backend auto --host 0.0.0.0 --port 8000
```

Drop one of the two units to quantize only the dispatch or only the combine. `algorithm: max`
calibrates one NVFP4 global scale per layer and direction, the max over all DP and EP ranks, so
serving clips larger values; with `algorithm: null` it is computed from each call's tensor. Pass
`--moe-backend auto` or your production backend: the launcher's `triton` default is only needed to
fake-quantize the experts themselves.

Notes:

- The combine quantizer sees what the all-to-all backend sends: router-weighted partial sums per
  token and rank for the default `allgather_reducescatter`, DeepEP high-throughput and the FlashInfer
  backends, and unweighted per-expert rows for DeepEP low-latency and NIXL. These two, FlashInfer
  one-sided and DeepEP v2 under CUDA graphs with the Humming indexed experts also send unused
  padding rows, which would enter a calibrated or per-call global scale, so they require a constant
  one (`constant_amax`).
- The router and the shared experts see the unquantized tokens, and the combine reduction (for
  example the reduce-scatter sum) and the residual add stay unquantized.
- Tokens handled by experts on their own rank are quantized too, although they are not sent.
- When the expert kernels quantize their inputs (for example FP8 or NVFP4 experts), vLLM quantizes
  the dispatched tokens again, so the expert inputs carry both roundings.
- Without data parallelism (`--enable-expert-parallel` with tensor parallelism only), vLLM runs no
  all-to-all; the quantizers then emulate one over the same expert partition.
- The DeepGEMM Mega-MoE backend of DeepSeek-V4 and Kimi-K3 (`--moe-backend deep_gemm_mega_moe`)
  fuses dispatch, expert GEMMs and combine into one kernel. The dispatch quantizer sees its input
  tokens. The combine quantizer sees the per-(token, expert) outputs, already weighted by the
  router, which the kernel leaves in its buffer; they are summed again after quantization. There,
  the combine needs a calibrated (`algorithm: max`) or constant global scale, and quantizing the
  dispatch needs `VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION=1` (the fused shared expert would
  read the quantized tokens too).
- The FlashInfer MoE-EP backends (`flashinfer_moe_ep_*`) combine inside their kernel, so a recipe
  enabling the combine quantizer raises an error there.

## Serve a model with sparse attention in vLLM

Apply ModelOpt sparse attention at serve time. Right after model load, the launcher replaces each native attention implementation with its matching ModelOpt adapter: `ModelOptSparseAttentionImpl` for FlashAttention or `ModelOptSparseFlashInferImpl` for FlashInfer. Both adapters use the same Triton kernel with paged KV cache support.

The configuration is read from the checkpoint's `config.json` `sparse_attention_config` block, written by ModelOpt's HF export. The launcher restores calibrated skip-softmax metadata and N:M sparse-softmax metadata (`sparsity_n`, `sparsity_m`, `dense_sink_tokens`, `dense_recent_tokens`). Checkpoints exported with both metadata entries use ModelOpt Triton for sparse prefill launches; launches without active sparse work delegate back to the native backend selected by vLLM.

Workflow:

1. Calibrate and export the model with `examples/llm_sparsity/attention_sparsity/hf_sa.py`. This writes `sparse_attention_config` into the exported checkpoint's `config.json`.
2. Serve the exported checkpoint with `--enforce-eager` (CUDA graph capture is not yet validated with the sparse attention kernel — see Known Problems):

   ```bash
   python3 examples/vllm_serve/vllm_serve_sparse_attn.py <EXPORT_DIR> --enforce-eager -tp 8 --host 0.0.0.0 --port 8000
   ```

If the checkpoint has no `sparse_attention_config`, the sparse-only installer passes through
and vLLM runs unchanged. Whole-model fakequant flows use the fakequant launcher with ModelOpt
flags; the compact attention-only path is below.

### Calibrate skip-softmax thresholds through vLLM

Instead of the HF path in step 1, thresholds can be calibrated directly through vLLM — over the paged KV cache, for both prefill and decode, with tensor parallelism. Pipeline and data parallelism are not supported by calibration.

```bash
# One-time: fetch the RULER essay haystack
bash examples/llm_sparsity/attention_sparsity/download_ruler_data.sh

python3 examples/vllm_serve/calibrate_sparse_attn.py <CKPT> \
  --calib_data_dir examples/llm_sparsity/attention_sparsity/data \
  --validation_prompts_file held_out.txt \
  --target_sparse_ratio 0.5 \
  --sparsity_tolerance 0.02 --output_dir calibration_run \
  --decode_tokens 32 --tensor_parallel_size 8 --update_checkpoint_config
```

Calibration exports `sparse_attention_config.json` into `--output_dir` only when
the measured sparsity passes validation on calibration and held-out prompts.
`--update_checkpoint_config` also merges that configuration into `<CKPT>/config.json` in
place, which lets `vllm_serve_sparse_attn.py` load it automatically. This option requires
`<CKPT>` to be a local checkpoint directory; without it, merge the generated configuration
into the checkpoint manually before serving.

Calibration prompts default to the **RULER dataset** via the same `RulerDatasetBuilder` the HF calibration path uses (`--calib_samples` / `--calib_max_seqlen` mirror the HF defaults of 24 / 32768), so vLLM- and PyTorch-calibrated thresholds are fit on identical data. `--prompts_file` (one prompt per line) substitutes custom calibration data.

`install_vllm_skip_softmax_calibration` (called by `sparse_attn_worker.SkipSoftmaxCalibWorker` at model load) swaps calibration adapters onto each attention layer not listed in the checkpoint's existing skip-softmax `ignore` policy after validating all selected layers. Eager execution is required, model and KV-cache dtypes must be fp16/bf16, and no attention Q/K/P/V fakequant may be active. The initial sweep computes dense attention while counting candidate tile skips. The driver merges raw counts across TP ranks and fits `scale_factor = a * exp(b * sparsity)` once per phase.

Recalibration preserves the sparse metadata resolved by vLLM, including Hub checkpoints and config overrides. With `--update_checkpoint_config`, sparse-attention policy values supplied through `hf_overrides` are also persisted in the local checkpoint. Before measuring a candidate, every layer it would enable in serving must have a calibration adapter; a selection mismatch fails before any counters or adapter settings are changed.

The fit is only an initial guess. The driver next executes actual sparse serving, measures total skipped tiles divided by total eligible tiles across selected layers and TP ranks, and refines the scale separately for prefill and decode. Sparse refinement can change activations and generated tokens, so the measured ratio need not be monotone and the search may fail even if a suitable threshold exists. Only calibration prompts drive the bounded search; `--max_refinement_steps` defaults to 10 per phase. Refinement adjusts `a` at the selected target, not the entire fitted curve.

Each candidate runs the full calibration set; changing thresholds can also trigger expensive Triton compilation. Runtime grows with prompt lengths, decode steps, and refinement steps. There is no resume support: an interrupted or failed run starts again from the initial sweep, although retaining the Triton cache can avoid repeated compilation. Do not tune thresholds against a failed held-out set; reserve a new held-out split if it informs further tuning.

`--validation_prompts_file` is required, contains one prompt per line, and must be disjoint from the calibration prompts. Before model loading, overlap checks collapse whitespace for comparison without changing inference inputs; they do not establish semantic independence or detect shared source documents. RULER prompts are built using the serving tokenizer before loading model weights. After calibration passes, the frozen candidate is measured once on these held-out prompts. Every requested phase must pass on both splits; the default tolerance is two percentage points, and missing measurements or unequal TP-rank launch counts fail. `--decode_tokens 0` requests prefill-only calibration and validation.

`sparse_attention_validation.json` retains candidate history, counts, prompt hashes, and pass/fail results. Failed validation exits nonzero without exporting a serving config or updating the checkpoint. Use a fresh output directory to avoid confusing an old export with a failed run. Successful exports preserve skip-softmax layer policy and N:M groups, and add a `validation` block to the skip-softmax group with the validated `target_sparsity`, `tolerance`, `metric`, and `scope`. At checkpoint load time, an advisory warning compares the group's `target_sparsity` with the recorded validation target. It detects target changes made before loading, but does not check edits to `a` or `b` or later runtime changes; older configs without this optional block still load. The tolerance describes measured sparsity error, not a range of validated target settings.

Validation fixes the schedule to one sequence at a time, disables prefix caching and chunked prefill, and uses eager execution. Different batching, hardware, TP sizes, targets, or context distributions require separate validation. Passing this sparsity gate is not a model-quality or speedup result.

Calibration and serving use the same 128-token KV-tile skip granularity and the same 128-row Q tile for prefill. One-token decode uses a 16-row Q compute tile because its padding rows cannot affect the decision. Serving autotunes only the execution schedule (`num_warps` / `num_stages`); measurement remains a single fixed launch because its counters have side effects.

The reusable serving policies live in `modelopt/torch/sparsity/attention_sparsity/plugins/vllm_runtime.py`. `install_vllm_sparse_attention_from_checkpoint` installs checkpoint-driven sparse-only attention, while `install_vllm_nvfp4_attention` installs fixed NVFP4 Q/K/P/V with optional checkpoint sparsity. Both validate every selected layer before publishing any replacement implementation and return a `VllmAttentionInstallReport` with the installed layer names and backend counts.

Calibration integrations reuse `refine_scales` and `summarize_validation` from `plugins/sparse_attn_calibration.py`. The runtime's `get_sparse_attention_metadata`, `enable_sparse_validation`, and `collect_sparse_validation` supply resolved metadata, candidate application, and counter collection; the example worker forwards those operations over RPC.

`sparse_attn_worker.py` only invokes these APIs after vLLM loads the model. It retains `SparseAttnWorker` as the launcher's default and provides `QuantSparseAttnWorker` for the compact NVFP4 policy. Other vLLM integrations can invoke the same library APIs directly:

```python
from modelopt.torch.sparsity.attention_sparsity.plugins.vllm_runtime import (
    install_vllm_nvfp4_attention,
)

report = install_vllm_nvfp4_attention(model_runner, sparse_cfg="checkpoint")
```

Limitations:

- vLLM V1 chunked prefill and prefix-cache suffix attention are supported by offsetting query positions into the longer KV span. This applies to sparse-only serving; quantized attention installs and skip-softmax calibration reject `enable_prefix_caching` (quantize-on-write and per-request measurement both require uncached prefills).
- Skip-softmax calibration requires pipeline- and data-parallel size 1 because raw count records align only across tensor-parallel head shards; data-parallel replicas serve different requests.
- `SparseAttnWorker` CUDA graph capture is not validated yet — use `--enforce-eager`. Checkpoints with a calibrated `decode` `threshold_scale_factor` are rejected at install under a FULL decode CUDA graph mode (including vLLM's default `FULL_AND_PIECEWISE`): the captured graph would replay one request's stale threshold.
- Sparse-only installs validate engine-level compatibility like quantized installs do: decode context parallelism, DBO, speculative decoding, and FULL mixed-batch CUDA graphs are rejected (prefix caching remains supported, per the bullet above).

### Compact NVFP4 attention worker

vLLM 0.15.0 or newer is required when either worker activates a ModelOpt attention transform. Importing `SparseAttnWorker`, or using it with no checkpoint sparse metadata, does not resolve quant-only APIs.

Use the same launcher with the compact worker. By default, vLLM selects the backend for the model and platform; NemotronH on Blackwell selects FlashInfer:

```bash
python3 examples/vllm_serve/vllm_serve_sparse_attn.py <MODEL_PATH> -tp 8 \
  --no-enable-prefix-caching \
  --worker-cls sparse_attn_worker.QuantSparseAttnWorker
```

The installer supports both FlashInfer and FlashAttention, and the worker prints the installed adapter counts. Pass `--attention-backend FLASHINFER` or `--attention-backend FLASH_ATTN` only when an explicit override is needed.

This attention-only path defaults to dynamic block-16 NVFP4 Q/DQ for Q/K/P/V. Each operand
can independently use `nvfp4` or per-tensor FP8 E4M3 through `--additional-config`.
For example, keep Q/K in NVFP4 and select FP8 for P/V:

```bash
python3 examples/vllm_serve/vllm_serve_sparse_attn.py <MODEL_PATH> -tp 8 \
  --no-enable-prefix-caching \
  --worker-cls sparse_attn_worker.QuantSparseAttnWorker \
  --additional-config '{"modelopt_attn_quant":{"q_format":"nvfp4","k_format":"nvfp4","p_format":"fp8","v_format":"fp8"}}'
```

The accepted keys are `q_format`, `k_format`, `p_format` and `v_format`; omitted keys
default to `nvfp4`. For NVFP4, Q is dynamic, missing K/V scales default to global scale
1.0, and P defaults to amax 1.0. For FP8, missing Q/K/V amax values default to 448 and
P to 1.0. Existing scalar attention amax values are preserved, but this worker does not
calibrate or restore them itself.

This worker does not re-quantize realquant Linear or MoE weights. Optional checkpoint
`sparse_attention_config` metadata is honored for N:M sparse softmax. Skip-softmax groups
are rejected with attention quantization because Q/K/P Q/DQ changes the score distribution
used to calibrate the skip thresholds.

When P or V uses NVFP4, decode uses a fixed 32-split, 128-key-tile schedule. P Q/DQ
consumes split-local, unnormalized online-softmax probabilities, so changing that schedule
can change quantized results. When both P and V use FP8, decode uses the general paged Triton path.

K is Q/DQ before its cache write. FP8 V is also Q/DQ before the cache write. NVFP4 V is
written pristine: complete 16-token groups are finalized once in cache, while an incomplete
tail remains pristine and is Q/DQ on read. This preserves consistent NVFP4 values for P@V
without re-quantizing the tail.

Supported configurations are regular decoder self-attention with FlashInfer or FlashAttention, fp16/bf16 model and KV cache, equal Q/K/V head dimensions that are multiples of 16, and DCP 1. The FlashInfer adapter preserves both NHD and HND cache strides and separates mixed decode/prefill launches so each phase keeps its own kernel contract. The default `FULL_AND_PIECEWISE` mode remains enabled for fixed N:M and attention-only NVFP4; checkpoints with calibrated decode `threshold_scale_factor` must use a non-`FULL` decode graph mode such as `--enforce-eager` because the live sequence length is not replayed as a Python scalar.

Unsupported features are sliding window, ALiBi, softcap, sinks, FP8 KV cache, cross/encoder/MLA attention, KV sharing or transfer, prefix caching, speculative decoding, DBO/ubatching, and `FULL` mixed/prefill CUDA graphs.

## Layer and quantizer support

The available hooks depend on the vLLM layer class and selected backend. ModelOpt recipes
enable the hooks listed below; a model is covered only where its layers use a supported
class and implementation. Q/DQ means quantize then dequantize.

| Layer / operation | vLLM layer class | Available quantizers | Limitations |
| --- | --- | --- | --- |
| Attention projections | `QKVParallelLinear`, `ColumnParallelLinear`, `MergedColumnParallelLinear`, `RowParallelLinear` | `input_quantizer`, `weight_quantizer` | Requires exactly `UnquantizedLinearMethod`. Other methods pass through only with these quantizers disabled, except for the Kimi MLP path below. |
| Dense MLP and shared-expert projections | `ColumnParallelLinear`, `MergedColumnParallelLinear`, `RowParallelLinear` | `input_quantizer`, `weight_quantizer` | Same linear-method restriction. Custom projection methods require separate integration. |
| Kimi K3 dense and shared-expert MLP projections | Parallel linear children of `KimiMLP` using `KimiK3LowLatencyLinearMethod` | `input_quantizer`, `weight_quantizer` | Requires BF16 strided 2D weights. ModelOpt bypasses fused GEMM collective shortcuts when needed. This exception does not cover Kimi custom attention projections. |
| Expert gate/up GEMM | `FusedMoE`, `SharedFusedMoE`, `RoutedExperts` | `w13_input_quantizer`, `w13_weight_quantizer` | Use `--moe-backend triton` with exactly `UnquantizedFusedMoEMethod` and unquantized expert weights. See [expert GEMM backend requirements](#expert-gemm-backend-requirements). |
| Expert down GEMM | `FusedMoE`, `SharedFusedMoE`, `RoutedExperts` | `w2_input_quantizer`, `w2_weight_quantizer` | Same backend and unquantized-method requirements as the gate/up GEMM above. |
| Regular attention Q/K/V | `Attention` | `q_bmm_quantizer`, `k_bmm_quantizer`, `v_bmm_quantizer` | Hooks operands before native attention. Does not expose P inside the native fused kernel. |
| Cross-attention and encoder attention Q/K/V | `CrossAttention`, `EncoderOnlyAttention` | `q_bmm_quantizer`, `k_bmm_quantizer`, `v_bmm_quantizer` | Registered only when the installed vLLM exposes these classes. The compact attention and sparse-attention adapters do not support these layouts. |
| Compact attention Q/K/P/V | `Attention` with `ModelOptSparseAttentionImpl` or `ModelOptSparseFlashInferImpl` | `q_bmm_quantizer`, `k_bmm_quantizer`, `p_bmm_quantizer`, `v_bmm_quantizer` | Each operand supports NVFP4 or FP8. Requires CUDA SM8.9+, regular decoder self-attention, FP16/BF16 model and KV cache, and equal Q/K/V head dimensions divisible by 16. Unsupported: sliding-window attention, cross-layer KV sharing, FP8 KV cache, ALiBi, logits soft cap, and attention sinks. See the [compact worker restrictions](#compact-nvfp4-attention-worker). |
| MLA query, compressed latent and positional key | `MLAAttention` | `q_bmm_quantizer`, `kv_c_bmm_quantizer`, `k_pe_bmm_quantizer` | Custom MLA/CSA implementations are not automatically covered. No P hook; the compact adapter does not support MLA. See [MLA KV-cache configuration](#fake-quantize-the-mla-kv-cache). |
| DeepSeek V4 indexer query and key cache | `DeepseekV4Indexer` from `vllm.models.deepseek_v4.attention` | `indexer_q_quantizer`, `indexer_k_quantizer` | Applies Q/DQ after native FP8 quantization and requantizes to FP8, retaining the original FP8 rounding. MXFP4 indexer cache is rejected. |
| GLM 5.3 Flash indexer query and key cache | `Indexer` from `vllm.models.glm5next.common.attention` or `vllm.models.glm5next.nvidia.attention` | `indexer_q_quantizer`, `indexer_k_quantizer` | Same FP8 round-trip restriction. Applied in the rotated basis used by the native indexer. |
| GLM indexer scorer | GLM `Indexer` | `indexer_scorer_kwargs_quantizer` | Defaults off. Passes options to the scorer through `backend: scorer_kwargs`. Stock DeepGEMM supports `logits_dtype`; BF16 scorer reduction requires a compatible DeepGEMM kernel and GPU. ModelOpt does not check GPU compatibility. Additional options require a compatible custom backend. DeepSeek V4 rejects scorer controls. |
| Expert-parallel dispatch and combine | `RoutedExperts` modular MoE path | `dispatch_quantizer`, `combine_quantizer` | Independent of expert GEMM quantizers. Combine needs an accessible modular finalize payload; padded backends require a constant global scale or MX format. `flashinfer_moe_ep_*` combine is rejected. Reduction and residual addition remain unquantized. |
| DeepGEMM Mega-MoE dispatch and combine | `DeepseekV4MegaMoEExperts`, `KimiK3MegaMoEExperts` | `dispatch_quantizer`, `combine_quantizer` | Supports communication Q/DQ with `--moe-backend deep_gemm_mega_moe`, not expert weight/GEMM Q/DQ. Dispatch requires `VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION=1`. Combine requires a calibrated (`algorithm: max`) or constant global scale, or an MX format; only `fp8xfp4` buffer layouts are supported. |

Linear and expert output quantizers are omitted from this table because they default to
disabled. Recipes can explicitly enable `output_quantizer`, `w13_output_quantizer`
and `w2_output_quantizer` after layer conversion.

### Expert GEMM backend requirements

The `w13_*` and `w2_*` quantizers on `FusedMoE`, `SharedFusedMoE` and `RoutedExperts`
intercept the decomposed Triton expert GEMMs. All three classes require the same expert
compute path; the layer class alone does not establish backend support.

| Expert compute backend selection | Expert input/weight fakequant | Requirement or limitation |
| --- | --- | --- |
| `--moe-backend triton` | Supported | Requires exactly `UnquantizedFusedMoEMethod`, unquantized expert weights, and the intercepted Triton kernel entry points. |
| `--moe-backend deep_gemm_mega_moe` | Not supported by the expert GEMM hooks | DeepSeek/Kimi construct dedicated Mega-MoE expert modules instead of the regular `RoutedExperts` path. Mega-MoE runs its existing FP8/FP4 expert kernel; ModelOpt adds separate dispatch/combine fakequant. |
| `--moe-backend flashinfer_moe_ep_*` | Not supported by the expert GEMM hooks | The fused expert kernel is not intercepted by the Triton hooks. Dispatch Q/DQ remains available through its registered path; combine Q/DQ is rejected. |
| Other expert compute backends | No dedicated expert GEMM fakequant integration | Their kernels are not intercepted unless execution actually falls back to the supported decomposed Triton path. |

ModelOpt does not verify that the intercepted expert GEMM kernels ran, so expert input
Q/DQ may be silently skipped. Do not rely on this path for expert activation fakequant
with an unsupported backend.

The expert compute backend is separate from the EP communication backend. DeepEP, NIXL
or another communication backend may be used with the supported modular expert path,
subject to the dispatch/combine restrictions above. Communication-only recipes do not
require Triton expert GEMMs. Separately executed shared-expert MLP projections use their
registered linear hooks rather than the routed-expert `w13_*`/`w2_*` hooks.

Additional limits:

- All `ReplicatedLinear` layers (including routers and some MLA latent projections),
  normalization, embeddings and LM-head layers have no dedicated
  runtime quantizer registration. The [GDN/KDA state adapter](#linear-attention-state-quantization)
  handles recurrent state. Decay gates use native arithmetic. Projection layers follow the
  linear-layer support above.
- N:M sparse softmax can combine with compact attention Q/DQ during prefill; N:M is not
  applied during decode. Skip-softmax cannot combine with active attention Q/K/P/V Q/DQ.
- Whole-model `FakeQuantWorker` and the sparse-attention workers are separate entry points.
  Combining live projection/expert fakequant with sparse attention requires a combined integration.

## Linear-attention state quantization

`FakeQuantWorker` applies ModelOpt `TensorQuantizer` to recurrent state before
native vLLM 0.30.x GDN/KDA layers run. It supports Qwen GDN and Kimi-Linear/Kimi-K3
KDA. The NVFP4 recipe scales each request and head independently, with
one E4M3 block scale per 16 values. The cache remains FP32. vLLM runs the native
kernels for projections, gates, recurrence and output.

### PTQ on a pretrained model

Point the existing fakequant launcher at the original pretrained checkpoint. This
state-only recipe leaves weights unchanged and requires no QAT/QAD or optimizer
steps. Dynamic scales are computed from the live recurrent state, so
`algorithm: null` needs no calibration dataset.

```bash
VLLM_GDN_DECODE_KERNEL=triton VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=1 \
python examples/vllm_serve/vllm_serve_fakequant.py /path/to/pretrained-model \
  --modelopt-recipe-path examples/vllm_serve/linear_attention_state_nvfp4.yaml \
  --dtype bfloat16 --tensor-parallel-size 1 --enforce-eager --no-async-scheduling \
  --no-enable-prefix-caching --mamba-cache-mode none --mamba-cache-dtype float32 \
  --additional-config '{"gdn_prefill_backend":"triton","kda_prefill_backend":"triton","kda_decode_backend":"triton"}'
```

Restart with the same pretrained checkpoint and recipe to reproduce the state
quantization setup; dynamic state scales do not need to be saved. Request caches
are transient and are not checkpointed. To compare against unquantized state,
run the same command without `--modelopt-recipe-path`, keeping all other settings
and prompts fixed. Weight/activation PTQ can use the worker's existing
calibration loop but is separate from this state-only example.

For FP8 E4M3, replace the state NVFP4 import with these quantizer entries:

```yaml
  - quantizer_name: '*gdn_state_quantizer'
    cfg: &state_fp8
      num_bits: [4, 3]
      axis: [0, 1]
      type: dynamic
      pass_through_bwd: true
  - quantizer_name: '*kda_state_quantizer'
    cfg: *state_fp8
```

Keep the disable-all entry and `algorithm: null`. FP8 uses one scale per head's
`[K, state_block_v]` tile (64 value channels by default); it does not accept the
NVFP4 `block_sizes` setting. Use the same format and grouping in training.

### Experimental K128 state simulation

The [GDN K128 export](../llm_qat/linear_attention/README.md#k128-export-and-simulation)
has its own `linear_attention_recipe.yaml`. Use full decode CUDA graphs with this
sidecar. The simulator leaves the prefill handoff in FP32 and applies E2M1
with norm restoration after each decode output. The following eager-mode
requirements and read boundaries apply to the standard NVFP4 and FP8 recipes.

### State boundaries and training alignment

- At layer entry, gather active initialized cache slots, transpose vLLM's
  `[slot, head, V, K]` state to `[slot, head, K, V]`, apply QDQ, and write it back.
  Fresh prefill and inactive slots are untouched.
- Native prefill/decode reads the rounded state and writes its result normally.
  Prompt-to-decode rounding happens before the first decode call; subsequent
  rounding happens before each state read.
- Scheduler-level chunked prefill adds one QDQ boundary per continuation call.
  Internal kernel chunks do not add QDQ boundaries. Match these boundaries when
  comparing with a training prefix.

Training rounds the state after an update; serving rounds it before the next
read. These produce the same input to the next recurrence. Terminal cache buffers
need not match until the same QDQ is applied. Matching the full training profile
also requires Triton backends as above, BF16 projections, unbounded Kimi gates,
and GDN Triton packed decode (both environment settings above). Mixed
prefill/decode batches remain native vLLM execution and are outside the training
profile's arithmetic guarantee. A saved training policy does not select the
server's kernels.

Use `--modelopt-state-path` with an HF fakequant export to reload its quantizers
and policy through the HF-to-vLLM name mapper. For the Megatron QAT/QAD example's
HF weight export, pass this state recipe explicitly; its Megatron metadata
sidecar is for Megatron reload, not the HF mapper.

The standard NVFP4 and FP8 adapter requires eager synchronous execution, an FP32 value-first recurrent
cache, and PP=DP=CP=1. The implementation quantizes TP-local heads, but the release
qualification covers TP=1 only. Speculative decoding, prefix caching, state transfer,
W/read-state quantization, ReplaySSM, and other multi-precision policies are unsupported.
Prefill GEMM QDQ remains a separate change requiring optimized kernels. This is
floating-point emulation, with no cache compression or serving speedup claim.

## Known Problems

1. **MCore reload uses export sidecars rather than `MODELOPT_STATE_PATH`**. Current exports write both `quantizer_state.pth` and `quant_recipe.yaml`; serving the export directory through this launcher auto-detects both. For a legacy export without the YAML sidecar, pass `QUANT_FILE_PATH` and set `QUANT_CFG` to match the original MCore quantization recipe.
2. **Channel-wise activation/KV ranges remain unsupported.** MCore KV fakequant export/reload is supported through the exported quantizer recipe and ranges described above.
3. **Keep vLLM's torch.compile cache off** (`VLLM_DISABLE_COMPILE_CACHE=1`, which the launcher sets when fakequant is requested). The cache is not keyed on the fake quant, so a graph compiled earlier for the same model without it is reused and the fake quant is silently skipped. If you run `FakeQuantWorker` without this launcher, set it yourself or pass `--enforce-eager`.
