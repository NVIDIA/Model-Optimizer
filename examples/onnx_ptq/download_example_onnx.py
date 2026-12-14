# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import os

import onnx
import timm
import torch

from modelopt.torch._deploy.utils import OnnxBytes, get_onnx_bytes_and_metadata
from modelopt.torch.quantization.nn import TensorQuantizer

# Lowest default-domain opsets whose standard Q/DQ can hold each format.
NVFP4_MIN_ONNX_OPSET = 23
FP8_MIN_ONNX_OPSET = 19
PER_CHANNEL_MIN_ONNX_OPSET = 13  # Q/DQ gained the axis attribute in opset 13


def min_onnx_opset(model):
    """Return the lowest opset that can represent the model's enabled quantizers, or None."""
    quantizers = [
        module
        for module in model.modules()
        if isinstance(module, TensorQuantizer) and module.is_enabled
    ]
    if any(quantizer.is_nvfp4_static or quantizer.is_nvfp4_dynamic for quantizer in quantizers):
        return NVFP4_MIN_ONNX_OPSET
    if any(quantizer.num_bits == (4, 3) and not quantizer.block_sizes for quantizer in quantizers):
        return FP8_MIN_ONNX_OPSET
    if any(quantizer.num_bits == 8 and quantizer.axis is not None for quantizer in quantizers):
        return PER_CHANNEL_MIN_ONNX_OPSET
    return None


def export_to_onnx(
    model,
    input_shape,
    onnx_save_path,
    device,
    weights_dtype="fp32",
    dynamo_export=False,
    onnx_opset=None,
):
    """Export the torch model to ONNX format.

    An explicit ``onnx_opset`` must be one the export can honor: the quantization format needs a
    minimum opset, and the FP16 conversion may raise it. Raise rather than write another opset.
    """
    required_opset = min_onnx_opset(model)
    if onnx_opset is not None and required_opset is not None and onnx_opset < required_opset:
        raise ValueError(
            f"The quantized model needs ONNX opset {required_opset} or newer, got {onnx_opset}."
        )

    # Create input tensor with same precision as model's first parameter
    input_dtype = model.parameters().__next__().dtype
    input_tensor = torch.randn(input_shape, dtype=input_dtype).to(device)
    model_name = os.path.basename(onnx_save_path).replace(".onnx", "")

    onnx_bytes, _ = get_onnx_bytes_and_metadata(
        model=model,
        dummy_input=(input_tensor,),
        weights_dtype=weights_dtype,
        model_name=model_name,
        dynamo_export=dynamo_export,
        onnx_opset=onnx_opset,
    )
    onnx_bytes_obj = OnnxBytes.from_bytes(onnx_bytes)
    if onnx_opset is not None:
        exported = onnx.load_model_from_string(onnx_bytes_obj.get_onnx_model_file_bytes())
        exported_opset = next(
            item.version for item in exported.opset_import if item.domain in ("", "ai.onnx")
        )
        if exported_opset != onnx_opset:
            raise ValueError(
                f"Requested ONNX opset {onnx_opset}, but the export needs opset {exported_opset}."
            )

    # Write the onnx model to the specified directory without cleaning the directory
    onnx_bytes_obj.write_to_disk(os.path.dirname(onnx_save_path), clean_dir=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and export example models to ONNX.")

    parser.add_argument(
        "--timm_model_name",
        type=str,
        required=True,
        help="Export any timm model to ONNX (e.g., vit_base_patch16_224, swin_tiny_patch4_window7_224).",
    )
    parser.add_argument(
        "--onnx_save_path", type=str, required=False, help="Path to save the final ONNX model."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for the exported model.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Whether to export the ONNX model in FP16.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(args.timm_model_name, pretrained=True, num_classes=1000).to(device)
    data_config = timm.data.resolve_model_data_config(model)
    input_shape = (args.batch_size,) + data_config["input_size"]

    save_path = args.onnx_save_path or f"{args.timm_model_name}.onnx"
    weights_dtype = "fp16" if args.fp16 else "fp32"
    export_to_onnx(
        model,
        input_shape,
        save_path,
        device,
        weights_dtype=weights_dtype,
    )
    print(f"{args.timm_model_name} model exported to {save_path}")
