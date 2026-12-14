# ONNX Post-training quantization (PTQ)

This ONNX PTQ Toolkit provides a comprehensive suite of tools designed to optimize ONNX (Open Neural Network Exchange) models through quantization. Our toolkit is aimed at developers looking to enhance performance, reduce model size, and accelerate inference times without compromising the accuracy of their neural networks when deployed with TensorRT.

Quantization is an effective model optimization technique that compresses your models. Quantization with Model Optimizer can compress model size by 2x-4x, speeding up inference while preserving model quality.

Model Optimizer enables highly performant quantization formats including NVFP4, FP8, INT8, INT4 and supports advanced algorithms such as AWQ and Double Quantization with easy-to-use Python APIs.

<div align="center">

| **Section** | **Description** | **Link** | **Docs** |
| :------------: | :------------: | :------------: | :------------: |
| Pre-Requisites | Required & optional packages to use this technique | [Link](#pre-requisites) | |
| Getting Started | Learn how to optimize your models using PTQ to reduce precision and improve inference efficiency | [Link](#getting-started) | [docs](https://nvidia.github.io/Model-Optimizer/guides/_onnx_quantization.html) |
| PyTorch to ONNX | Example scripts demonstrating how to quantize with PyTorch and then convert to ONNX | [Link](../torch_onnx/) | |
| Advanced Features | Examples demonstrating use advanced ONNX quantization features | [Link](#advanced-features) | |
| Resources | Extra links to relevant resources | [Link](#resources) | |

</div>

## Pre-Requisites

### Docker

Please use the TensorRT docker image (e.g., `nvcr.io/nvidia/tensorrt:26.02-py3`) or visit our [installation docs](https://nvidia.github.io/Model-Optimizer/getting_started/2_installation.html) for more information.

> **Note:** On Linux x86-64 with Python 3.11 and later, the default `nvidia-modelopt[onnx]` install uses ONNX Runtime 1.30.x with CUDA 13. Use a CUDA 13 container such as `nvcr.io/nvidia/tensorrt:26.02-py3` for GPU calibration.

#### PETR and FAR3D containers

PETR and FAR3D share two targets from one Dockerfile. The `evaluator` target contains the legacy OpenMMLab stack used for data preparation, ONNX export, calibration, and final accuracy evaluation. The `modelopt` target uses the PyTorch 26.07 container for Model Optimizer, ONNX Runtime CUDA, and TensorRT 11.1 engine builds. Neither target creates a virtual environment.

From the Model Optimizer repository root:

```bash
docker build --target evaluator -f examples/onnx_ptq/Dockerfile -t modelopt-onnx-evaluator .
docker build --target modelopt -f examples/onnx_ptq/Dockerfile -t modelopt-onnx-trt11 .
```

Mount the same workspace into both containers to hand off ONNX models, calibration batches, and TensorRT engines:

```bash
docker run --rm -it --gpus=all --ipc=host \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
  -v /path/to/workspace:/workspace \
  modelopt-onnx-evaluator

docker run --rm -it --gpus=all --ipc=host \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
  -v /path/to/workspace:/workspace \
  modelopt-onnx-trt11
```

TensorRT engines must be built and evaluated with TensorRT 11.1.0.106 on the same GPU architecture. See the [PETR](./petr/) and [FAR3D](./far3d/) guides for their source and dataset mounts.

Set the following environment variables inside the TensorRT docker.

```bash
export CUDNN_LIB_DIR=/usr/lib/x86_64-linux-gnu/
export LD_LIBRARY_PATH="${CUDNN_LIB_DIR}:${LD_LIBRARY_PATH}"
```

Also follow the installation steps below to upgrade to the latest version of Model Optimizer and install example-specific dependencies.

### Local Installation

Install Model Optimizer with `onnx` dependencies using `pip` from [PyPI](https://pypi.org/project/nvidia-modelopt/) and install the requirements for the example:

```bash
pip install -U nvidia-modelopt[onnx]
pip install -r requirements.txt
```

For TensorRT Compiler framework workloads:

Install the latest [TensorRT](https://developer.nvidia.com/tensorrt) from [here](https://developer.nvidia.com/tensorrt/download).

## Getting Started

### Prepare the example model

Most of the examples in this doc use `vit_base_patch16_224.onnx` as the input model. The model can be downloaded with the following script:

```bash
python download_example_onnx.py \
    --timm_model_name=vit_base_patch16_224 \
    --onnx_save_path=vit_base_patch16_224.onnx \
    --fp16 # <Optional, if the desired output ONNX precision is FP16>
```

### Prepare calibration data

Calibration data is a representative subset of your training or validation dataset used during quantization. For FP8 and INT8, and for the INT4 AWQ methods, it determines the optimal scale factors for converting floating-point values to lower precision formats. This data helps maintain model accuracy after quantization by analyzing the distribution of activations throughout the network. INT4 `rtn_dq` does not use calibration data, so you can skip this step for it.

First, prepare some calibration data. TensorRT recommends calibration data size to be at least 500 for CNN and ViT models. The following command picks up 500 images from the [tiny-imagenet](https://huggingface.co/datasets/zh-plus/tiny-imagenet) dataset and converts them to a numpy-format calibration array. Reduce the calibration data size for resource constrained environments.

```bash
python image_prep.py \
    --calibration_data_size=500 \
    --output_path=calib.npy \
    --fp16 # <Optional, if the input ONNX is in FP16 precision>
```

> *There is no INT4-specific image-count requirement. The AWQ methods use calibration data: `awq_clip` searches weight-clipping parameters, `awq_lite` searches scaling parameters, and `awq_full` searches scaling with weight clipping. `rtn_dq` does not use calibration data. For AWQ, choose a representative dataset and validate the quantized model's accuracy for your model and resource constraints.*

### Quantize ONNX Model to FP8, INT8 or INT4

The model can be quantized as an FP8, INT8 or INT4 model using either the CLI or Python API. For FP8 and INT8 quantization, you have a choice between `max` and `entropy` calibration algorithms. For INT4 quantization, [awq_clip](https://arxiv.org/abs/2306.00978) or [rtn_dq](https://ar5iv.labs.arxiv.org/html/2301.12017) algorithms can be chosen.

> *For NVFP4 and MXFP8 ONNX, see the [PyTorch to ONNX example](../torch_onnx/).*

> *Minimum opset requirements: int8 (19+), fp8 (19+), int4 (21+). ModelOpt will automatically upgrade lower opset versions to meet these requirements.*

#### Option 1: Command-line interface

```bash
python -m modelopt.onnx.quantization \
    --onnx_path=vit_base_patch16_224.onnx \
    --quantize_mode=<fp8|int8|int4> \
    --calibration_data_path=calib.npy \
    --calibration_method=<max|entropy|awq_clip|rtn_dq> \
    --output_path=vit_base_patch16_224.quant.onnx
```

> *With `--calibration_method=rtn_dq`, `--calibration_data_path` (or `calibration_data` in the Python API) can be omitted; the calibration data is not used.*

#### Option 2: Python API

```python
import numpy as np

from modelopt.onnx.quantization import quantize

quantize(
    onnx_path="vit_base_patch16_224.onnx",
    quantize_mode="int8",       # fp8, int8, int4 etc.
    calibration_data=np.load("calib.npy"),
    calibration_method="max",   # max, entropy, awq_clip, rtn_dq etc.
    output_path="vit_base_patch16_224.quant.onnx",
)
```

### Evaluate the quantized ONNX model

The evaluation script automatically downloads and uses the [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k) dataset from Hugging Face. This gated repository requires authentication via Hugging Face access token. See <https://huggingface.co/docs/hub/en/security-tokens> for details. The quantized ONNX ViT model can be evaluated on the ImageNet dataset as follows:

```bash
python evaluate.py \
    --onnx_path=<path to classification model> \
    --imagenet_path=<HF dataset card or local path to the ImageNet dataset> \
    --engine_precision=stronglyTyped \
    --model_name=vit_base_patch16_224
```

This script converts the quantized ONNX model to a TensorRT engine and does the evaluation with that engine. Finally, the evaluation result will be reported as follows:

```bash
The top1 accuracy of the model is <accuracy score between 0-100%>
The top5 accuracy of the model is <accuracy score between 0-100%>
Inference latency of the model is <X> ms
```

### FAR3D 3D object detection

The [FAR3D example](./far3d/) exports and quantizes the FAR3D ONNX image encoder, builds TensorRT engines, and evaluates 3D object detection mAP on the Argoverse 2 validation set.

### BEVFormer 3D object detection

The [BEVFormer example](./bevformer/) exports BEVFormer-tiny to ONNX, generates temporal calibration data, quantizes the model to INT8 or FP8, builds TensorRT engines, and evaluates NDS and mAP on the nuScenes validation set.

### PETR 3D object detection

The [PETR example](./petr/) exports and quantizes the PETRv1 and PETRv2 ONNX backbones, builds TensorRT engines, and evaluates 3D object detection mAP on the nuScenes validation set.

## Advanced Features

### INT8 quantization for DLA

Use `--trt_runtime dla` (Python: `trt_runtime="dla"`) to export an INT8 Q/DQ model for DLA. It expands Q/DQ coverage while preserving scalar multiplication/division operands and padding fill values as constants.

Choose the deployment route for your TensorRT version and platform package:

| TensorRT deployment version | DLA workflow |
| --- | --- |
| 10.7 and earlier | On a supported DLA platform/build, use the separate Q/DQ Translator and a calibration cache matching the target TensorRT version. |
| After 10.7 through 11.3 | Not supported for this DLA workflow. |
| 11.4 and later | Deploy Q/DQ directly with a compatible build that enables strongly typed DLA. |

The legacy route was validated with TensorRT 10.7; direct deployment used a pre-release 11.4.1.22 build. Earlier releases and other platform packages are not covered by those checks. These are deployment requirements, not a TensorRT version requirement for ModelOpt export.

**Migration:** `--target_dla` (Python: `target_dla=True`) is a deprecated alias for `--trt_runtime dla`; replace `--target_dla iq` or `--target_dla eq` with `--trt_runtime dla`. The DLA runtime uses the constant-preserving DLA placement rules for both deployment routes. The default `--trt_runtime general` keeps the GPU-oriented quantization.

See the [DLA deployment guide](https://nvidia.github.io/Model-Optimizer/guides/_onnx_quantization.html#deploy-on-dla) for export commands and deployment steps.

### INT8 quantization for the TensorRT Safety runtime

Use `--trt_runtime safety` (Python: `trt_runtime="safety"`) to export an INT8 Q/DQ model for the TensorRT Safety runtime (`kSAFETY` engine capability). Safety mode is INT8-only. It changes two things:

- **Convs outside the Safety stride limit:** the Safety runtime accepts Conv strides of 1 to 8 only. A Conv with a larger stride whose kernel equals its stride, with no padding, such as the stride-16 ViT patch embedding, is rewritten into an equivalent Reshape → Transpose → Reshape → MatMul before calibration. The MatMul keeps the Conv's name, so `--nodes_to_exclude` and `--op_types_to_exclude Conv` still exclude it; `--op_types_to_quantize` sees it as a MatMul. Any other Conv with a stride above 8 is rejected with an error.
- **Residual stream:** in transformer blocks, the LayerNorm and residual-Add inputs on the residual stream stay unquantized. On the Safety runtime, quantizing them costs accuracy without a speedup. Residual Adds that TensorRT fuses into a Conv, as in ResNets, keep their INT8 input.

```bash
python -m modelopt.onnx.quantization \
    --onnx_path=vit_base_patch16_224.onnx \
    --quantize_mode=int8 \
    --trt_runtime=safety \
    --calibration_data_path=calib.npy \
    --output_path=vit_base_patch16_224.quant.onnx

trtexec --onnx=vit_base_patch16_224.quant.onnx --safe --stronglyTyped --saveEngine=vit.safety.engine
```

Building and running Safety engines needs the TensorRT Safety runtime package (`libnvinfer_safe`, `trtexec_safe`). With TensorRT 10.16 on an RTX 6000 Ada GPU at batch size 1, the INT8 Safety engines ran faster than the FP16 Safety engines of the same models:

| Model | Safety INT8 speedup over FP16 |
| --- | --- |
| `resnet50.tv_in1k` | 1.4× |
| `vit_base_patch16_224` | 1.1× |

Top-1 accuracy stayed within 1 point of FP16. The FP16 ViT baseline uses the same patch-embedding MatMul, since the stride-16 Conv does not build for the Safety runtime.

### Per node calibration of ONNX models

Per node calibration is a memory optimization feature designed to reduce memory consumption during quantization of large ONNX models. Instead of running inference over the entire network at once, this feature processes the model node-by-node, which can significantly reduce peak memory usage and prevent out-of-memory (OOM) errors.

#### How it works

When per node calibration is enabled, the quantization process:

1. **Decomposes the model**: Splits the original ONNX model into multiple single-node sub-models
1. **Manages dependencies**: Tracks input/output dependencies between nodes to ensure correct execution order
1. **Processes sequentially**: Runs calibration on each node individually using a topological processing order
1. **Manages memory**: Automatically cleans up intermediate results and manages reference counting to minimize memory usage
1. **Aggregates results**: Combines calibration data from all nodes to produce the final quantized model

#### When to use per node calibration

Per node calibration is particularly beneficial for:

- **Large models** that cause OOM errors during standard calibration
- **Memory-constrained environments** where GPU memory is limited
- **Models with complex architectures** that have high intermediate memory requirements

#### Usage

To enable per node calibration, add the `--calibrate_per_node` flag to your quantization command:

```bash
python -m modelopt.onnx.quantization \
    --onnx_path=vit_base_patch16_224.onnx \
    --quantize_mode=<int8/fp8> \
    --calibration_data_path=calib.npy \
    --calibrate_per_node \
    --output_path=vit_base_patch16_224.quant.onnx
```

> **Note**: Per node calibration is not available for INT4 quantization methods (`awq_clip`, `rtn_dq`)

### Quantize an ONNX model with custom op

This feature requires `TensorRT 10+` and `ORT>=1.20`. For proper usage, please make sure that the paths to `libcudnn*.so` and TensorRT `lib/` are in the `LD_LIBRARY_PATH` env variable and that the `tensorrt` python package is installed.

A self-contained example is provided in the [`custom_op_plugin/`](./custom_op_plugin/) subfolder, based on [leimao/TensorRT-Custom-Plugin-Example](https://github.com/leimao/TensorRT-Custom-Plugin-Example). Please see the steps below.

**Step 1**: Build the TensorRT plugin and create the sample ONNX model.

&#160; **1.1.** Compile the TensorRT plugin:

```bash
cmake -S custom_op_plugin/plugin -B /tmp/plugin_build
cmake --build /tmp/plugin_build --config Release --parallel
```

This generates `/tmp/plugin_build/libidentity_conv_plugin.so`.

&#160; **1.2.** Create the ONNX model with a custom `IdentityConv` operator:

```bash
python custom_op_plugin/create_identity_neural_network.py \
    --output_path=/tmp/identity_neural_network.onnx
```

**Step 2**: Quantize the ONNX model using the compiled plugin.

```bash
python -m modelopt.onnx.quantization \
    --onnx_path=/tmp/identity_neural_network.onnx \
    --trt_plugins=/tmp/plugin_build/libidentity_conv_plugin.so
```

**Step 3**: Deploy the quantized model with TensorRT.

```bash
trtexec --onnx=/tmp/identity_neural_network.quant.onnx \
    --staticPlugins=/tmp/plugin_build/libidentity_conv_plugin.so
```

### Optimize Q/DQ node placement with Autotune

This feature automates Q/DQ (Quantize/Dequantize) node placement optimization for ONNX models using TensorRT performance measurements.

To access this feature in the ONNX quantization workflow, simply add `--autotune` in your CLI:

```bash
python -m modelopt.onnx.quantization \
    --onnx_path=vit_base_patch16_224.onnx \
    --quantize_mode=<fp8|int8> \
    --calibration_data_path=calib.npy \
    --calibration_method=<max|entropy> \
    --output_path=vit_base_patch16_224.quant.onnx \
    --autotune=<quick,default,extensive>
```

For more fine-tuned Autotune flags, please refer to the [API guide](https://nvidia.github.io/Model-Optimizer/guides/_onnx_quantization.html) and the [Autotune guide](https://nvidia.github.io/Model-Optimizer/guides/9_autotune.html).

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

1. The [INT4 AWQ](https://arxiv.org/abs/2306.00978) is an INT4 weight only quantization and calibration method. INT4 AWQ is particularly effective for low batch inference where inference latency is dominated by weight loading time rather than the computation time itself. For low batch inference, INT4 AWQ could give lower latency than FP8/INT8 and lower accuracy degradation than INT8.

1. The [NVFP4](https://blogs.nvidia.com/blog/generative-ai-studio-ces-geforce-rtx-50-series/) is one of the new FP4 formats supported by NVIDIA Blackwell GPU and demonstrates good accuracy compared with other 4-bit alternatives. NVFP4 can be applied to both model weights as well as activations, providing the potential for both a significant increase in math throughput and reductions in memory footprint and memory bandwidth usage compared to the FP8 data format on Blackwell.
