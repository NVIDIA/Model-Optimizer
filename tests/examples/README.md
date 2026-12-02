# Model Optimizer End-to-End Tests

This directory contains end-to-end tests for the Model Optimizer's [examples](../../examples/).

## Adding new tests

To add a test for a new example, create a new example directory in `tests/examples` following the existing examples as guidance.
Make sure to use as small models and less data as possible to keep the tests fast. Unless needed, have tests finish under 15 minutes.

## Running the tests

To run a test, start from the recommended docker image from our [installation docs](https://nvidia.github.io/Model-Optimizer/getting_started/2_installation.html).
Then mount your local modelopt directory to `/workspace/Model-Optimizer` and run this from the root of the repository.

```bash
cd /workspace/Model-Optimizer
pip install -e ".[all,dev-test]"
pytest tests/examples/$TEST
```

### Hugging Face checkpoint deployment

`hf_ptq/deploy_cases/<family>/<checkpoint>.yaml` contains the deployment case
defaults. Each file describes one exact checkpoint and keeps its configured
vLLM, SGLang and TensorRT-LLM backends together. Top-level keys match functions
in `hf_ptq/test_deploy.py`, each containing a case list; one checkpoint can appear
under multiple test functions when their setup differs.
Add model cases there instead of adding Python parameter lists. This test
configuration is separate from the checkpoint's Hugging Face `config.json`.

Shared `engine_kwargs` and `sampling_kwargs` are defined per backend in
[templates.yaml](hf_ptq/deploy_cases/templates.yaml). A checkpoint opts in with
`template` and can override individual native parameters. For example, to use the
vLLM `modelopt_fp4` settings with a longer context for one checkpoint:

```yaml
backends:
  vllm:
    template: modelopt_fp4
    engine_kwargs:
      max_model_len: 8192
```

A backend block without `template` uses its inline settings; reserve full inline
blocks for bespoke model-card recipes (such as the multimodal, DFlash and
image-generation cases below) rather than standard smoke checks. Keep model paths,
hardware constraints, engine versions and chat options in the checkpoint file.
Case settings override template parameters by name; a run YAML can override
them again. A nested parameter such as `kv_cache_config` is replaced as a whole.
Options omitted from these maps use the installed engine's defaults; the Python
adapter does not supply context-length, quantization or sampling defaults.

Pytest discovers the catalog once per collection, in file path order.
Existing node IDs keep the `<model_id>_<backend>` parameter IDs for `-k` filtering.

Use an optional run YAML to override settings for the selected cases:

```yaml
run:
  backend: vllm
  tensor_parallel_size: 4
backends:
  vllm:
    engine_kwargs:
      max_model_len: 4096
    sampling_kwargs:
      temperature: 0
      max_tokens: 32
```

```bash
pytest tests/examples/hf_ptq/test_deploy.py --run-release \
  -k Llama-3.1-8B-Instruct-FP8 --deploy-config /path/to/deploy-run.yaml
```

`--deploy-backend` and `--deploy-tp` take precedence over YAML `run` settings.
Without overrides, case defaults and installed-backend discovery remain in
effect. An explicitly selected backend is collected even if its import is
broken, so missing engine support cannot silently remove those cases.
If the backend and `-k` filters together select zero cases, pytest exits with code 5.

TP belongs to the run: the resource check and engine constructor use the same
resolved value (`tensor_parallel_size` for vLLM/TensorRT-LLM, `tp_size` for
SGLang). The GPU allocation must cover it; GPU memory and model/engine support
still determine whether deployment succeeds. Model identity and TP cannot be
overridden inside `engine_kwargs`.
For image generation, TensorRT-LLM's VisualGen adapter binds the same resolved
TP to `parallel_config.tp_size` and checks the complete worker count, including
CFG and Ulysses parallelism, against the allocation. SGLang Diffusion uses the
resolved TP for `tp_size`. Its total worker count (`engine_kwargs.num_gpus`)
defaults to TP. For example, to split one TP1 image generation across two GPUs
with sequence parallelism, set `num_gpus: 2` and `sp_degree: 2`.

Each backend accepts its native `engine_kwargs` and `sampling_kwargs`.
`chat_kwargs.chat_template_kwargs` controls prompt rendering for all three engines;
additional native chat-call options are accepted by vLLM only. Overrides
apply to every selected case of that backend. Maps merge by parameter name;
nested parameter values replace the complete value, and explicit YAML `null`
is preserved. TensorRT-LLM's `kv_cache_config` and `cuda_graph_config` mappings,
and its EAGLE or DFlash `speculative_config`, are converted to the corresponding native
configuration objects before initialization.

Model paths and TP are bound at runtime. For paired draft checkpoints, use `base_model` for the
target and `model_id` for the drafter; the adapter supplies the draft path after
any local-checkpoint preparation. Do not duplicate that path inside
`engine_kwargs` or disable speculation: an EAGLE case must load its drafter.
For Kimi-K2.6-Eagle3, TRT-LLM and SGLang use the published model ID by default.
Setting `MODELOPT_LOCAL_EAGLE_MODEL` selects the staged drafter and skips the case
if the directory is missing.
The subprocess logs engine option names before initialization. The YAML
records their values. Transformers loaders follow the selected backend's
`trust_remote_code` setting, which defaults to `false`. With SGLang layernorm
sequence parallelism, override EP together with TP; their values must match.

`require_speculation: true` checks actual DFlash execution, in addition to
nonempty generation. The vLLM adapter requires `disable_log_stats: false` and
positive per-generation draft counter deltas. SGLang checks the batch's verify
and proposed-draft counts. TensorRT-LLM requires `return_perf_metrics: true` and
positive drafted-token counts from the generation results. Missing or zero counters fail the test; there is no
acceptance-rate or performance threshold. These cases retain the DFlash method
when run overrides are applied, so n-gram speculation cannot substitute for the
published draft checkpoint.

For image-text requests, set `input_config.prompt` and `input_config.image`
in the case YAML. Image paths are relative to that YAML file and must exist at
collection time. Each adapter passes the local image and the checkpoint's chat
template to its backend. It does not fetch an image from the network.
A prompt without an image selects a
single text request. Cases without `input_config` retain the existing text batch.

Image-generation checkpoints use `task: image-generation` in the same catalog.
The [Qwen-Image case](hf_ptq/deploy_cases/qwen/qwen-image-nvfp4.yaml) pins its HF
`revision`, `pipeline_class` and backend `engine_version`. Its image adapter
downloads the published pipeline, checks its static NVFP4
metadata and scales, then generates and decodes an RGB image of the configured
size. It does not run ModelOpt quantization or export. Engine and sampling
overrides use the same `--deploy-config` interface as the text cases; select
image cases separately because image-generation and LLM parameters differ.

```bash
pytest tests/examples/hf_ptq/test_deploy.py --run-release \
  -k Qwen-Image-NVFP4 --deploy-backend trtllm \
  --basetemp=test_artifacts/deploy_hf/pytest
```

The image, stage log, and numeric request and parallelism settings are saved in
the case's pytest temporary directory. The image worker reads its full configuration,
including private overrides, from a separate temporary file. Its raw output is
discarded when native engine or sampling overrides are present.
The command above keeps the artifacts in a directory suitable for archiving.
An insufficient GPU allocation or unsupported SM is reported as a skip. A job
qualifying a specific image checkpoint must require a passing result for its
selected case; a skip does not qualify the checkpoint.

Text deployment cases inherit the examples timeout (`MODELOPT_QA_TEST_TIMEOUT`,
300 seconds by default). Qwen-Image has its own 7200-second pytest timeout.

The newly added release cases have the following upstream recipe recommendations and B300 QA-validated images:

| Checkpoint | Backend | Upstream Recipe Image | QA-Validated Image (B300) | Default TP |
| --- | --- | --- | --- | --- |
| Muse-Spark-Open-816B-A42B-DFlash2 | SGLang | `lmsysorg/sglang:dev-muse-spark-open` | `lmsysorg/sglang:v0.5.23` | 4 (EP4) |
| Muse-Spark-Open-816B-A42B-DFlash2 | TRT-LLM | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3` | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3` | 4 (EP4) |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 | vLLM | `vllm/vllm-openai:v0.32.0` | `vllm/vllm-openai:v0.34.0` | 2 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | vLLM | `vllm/vllm-openai:v0.32.0` | `vllm/vllm-openai:v0.34.0` | 1 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr | vLLM | `vllm/vllm-openai:nightly-cf5cea2da37d3dfed27d2e0aa3041c3e553c2d57` | `vllm/vllm-openai:v0.34.0` | 1 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 | SGLang | `lmsysorg/sglang:nemotron3-5-super` | — | 2 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | SGLang | `lmsysorg/sglang:nemotron3-5-super` | — | 1 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr | SGLang | `lmsysorg/sglang:nemotron3-5-super` | — | 1 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 | TRT-LLM | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3` | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3` | 2 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | TRT-LLM | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3` | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3` | 1 |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr | TRT-LLM | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3` | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3` | 1 |
| Step-5-Preview-NVFP4 | vLLM | `vllm/vllm-openai:step-5-preview` | `vllm/vllm-openai:v0.34.0` | 4 |
| Step-5-Preview-NVFP4 | SGLang | `lmsysorg/sglang:step-5-preview` | `lmsysorg/sglang:step-5-preview` | 4 |
| Qwen-Image-NVFP4 | TRT-LLM VisualGen | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3` | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3` | 1 |
| Qwen-Image-NVFP4 | SGLang Diffusion | `lmsysorg/sglang:v0.5.23` | `lmsysorg/sglang:v0.5.23` | 1 |

Each YAML links its upstream recipe. Record the tested image, checkpoint revision
or snapshot, and GPU run when reporting a deployment result. LiLiCorr's vLLM
recipe allows data center Blackwell and DGX Spark candidates with
`sm_versions: [100, 103, 121]`; its TRT-LLM DFlash attention recipe requires
`sm_versions: [100, 103]`.
This does not qualify every device with that capability. Muse's layernorm SP
recipe needs TP4/EP4 or TP8/EP8 with NVLink/NVSwitch connectivity. The 8192-token
context and 128-token generation limits are bounded functional workloads, not
model capacity limits. Other engines listed by a model card remain separate
coverage work until their corresponding cases are implemented and executed.

Group models that use a compatible backend image in one sequential pytest run.
For example, the three Nemotron SGLang cases share an image and need at most two GPUs:

```bash
pytest tests/examples/hf_ptq/test_deploy.py --run-release \
  --deploy-backend sglang -k NVIDIA-Nemotron-3.5-Super-VL-120B-A12B
```

Leave `--deploy-tp` unset to retain each case's TP. Allocate enough GPUs and host
memory for the largest case, and do not use pytest-xdist to run these cases
concurrently on that allocation. Step-5 uses its own image and a separate run.
Each model runs in a fresh child process; engine shutdown and process-group
cleanup release its GPU resources before the next model starts. If the Linux
subreaper supervisor dies or times out before confirming worker exit, pytest
aborts (`pytest.exit(1)`) rather than risking PID-reuse kills or GPU reuse;
CI and shared-host runs must therefore execute inside an enclosing container or
Slurm job cgroup boundary that tears down remaining processes on non-zero exit.
Hugging Face
downloads in a default sequential run use a private directory on the Hub cache
volume. The suite keeps shared targets and drafters through their last selected
case and removes the private directory at teardown. Set `HF_HUB_CACHE` to reuse
caller-managed snapshots without eviction (relative paths are resolved before
launching workers). Offline runs, xdist workers, and explicit legacy Transformers
cache overrides also use caller-managed snapshots. Backend output is
discarded when native engine, sampling, or chat overrides are present because
backend logs and validation errors can echo their values. Use the normal Hugging
Face authentication environment or login cache for Hub access.

The run YAML customizes the checked-in cases; it is not another model catalog.
Existing GPU/SM skips, checkpoint preparation and shared ModelOpt pytest
dependencies still apply. Collection alone does not validate model execution.

These integration tests load the checkpoint and generate a batch through the
backend's Python API, including image input for the new VL cases. They require
one non-empty text output per prompt, or a decodable image of the configured size
for image-generation cases;
they do not measure model accuracy or exercise an HTTP serving endpoint.
GPU qualification requires actual passing cases, with the source revision,
backend image, checkpoint revision, resolved configuration and pytest results
recorded together. Configuration unit tests and collection previews do not
provide that execution evidence.

### Legacy Diffusers ONNX/TensorRT tests

Automatic example CI excludes `diffusers/test_diffusers_onnx_trt.py` while retaining
HF export, quantization, and PyTorch inference coverage. The legacy ONNX/TensorRT
tests remain available for manual validation during the deprecation transition:

```bash
pytest tests/examples/diffusers/test_diffusers_onnx_trt.py
```

## Environment variables

The following environment variables can be set to control the behavior of the tests:

- `MODELOPT_LOCAL_MODEL_ROOT`: If set, the tests will use the local model directory instead of downloading the model from the internet. Default is not set, which means the model will be downloaded.

## Executable README scenarios

The LLM QAT and Megatron Bridge examples reference ID-marked Markdown shell
and Python fences from standalone scenarios and existing end-to-end tests. Costly
integrations outside default CI are explicitly excluded. See
[the snippet contract and CPU/GPU commands](../_test_utils/doc_tests/README.md)
for local development, collection, reduced-scale inputs and acceptance checks.
