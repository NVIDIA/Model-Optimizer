# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""The quantization and KV-cache format names shared by every export backend.

Backend-specific names live with their backend: the TensorRT-LLM checkpoint layout
constants, for example, are in :mod:`modelopt.torch.export.trtllm.model_config`.
"""

from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY, IQ_FORMAT_REGISTRY
from modelopt.torch.quantization.prq import PRQ_FORMATS as _PRQ_FORMAT_REGISTRY

QUANTIZATION_NONE = None
QUANTIZATION_FP8 = "fp8"
QUANTIZATION_INT8_SQ = "int8_sq"
QUANTIZATION_INT8_WO = "int8_wo"
QUANTIZATION_INT4_AWQ = "int4_awq"
QUANTIZATION_W4A8_AWQ = "w4a8_awq"
QUANTIZATION_NVFP4 = "nvfp4"
QUANTIZATION_NVFP4_SVDQUANT = "nvfp4_svdquant"
QUANTIZATION_W4A8_NVFP4_FP8 = "w4a8_nvfp4_fp8"
QUANTIZATION_MXFP4 = "mxfp4"
QUANTIZATION_W4A16_MXFP4 = "w4a16_mxfp4"
QUANTIZATION_MXFP8 = "mxfp8"
QUANTIZATION_W4A8_MXFP4_FP8 = "w4a8_mxfp4_fp8"
QUANTIZATION_W4A16_NVFP4 = "w4a16_nvfp4"
QUANTIZATION_NVFP4_AWQ = "nvfp4_awq"
QUANTIZATION_FP8_PB_REAL = "fp8_pb_real"
QUANTIZATION_FP8_PB_WO = "fp8_pb_wo"
QUANTIZATION_FP8_PC_PT = "fp8_pc_pt"
QUANTIZATION_IQ1_S = "iq1_s"
QUANTIZATION_IQ1_M = "iq1_m"
QUANTIZATION_IQ2_XXS = "iq2_xxs"
QUANTIZATION_IQ2_XS = "iq2_xs"
QUANTIZATION_IQ2_S = "iq2_s"
QUANTIZATION_Q8_0 = "q8_0"

# Every GGML format is derived from the registry the quantization backend dispatches through, so
# export and dispatch cannot disagree about which formats exist. A format's block geometry and
# packer are read from GGML_FORMAT_REGISTRY directly. IQ_FORMATS remains as the compatibility
# subset used by IQ-specific conformance tests.
#
# Registering a format therefore declares it exportable, and that is intended rather than a side
# effect: fake quant is dequantize(quantize(w)), so a format cannot be dispatched without the
# packer and block geometry that are all export reads.
IQ_FORMATS = frozenset(IQ_FORMAT_REGISTRY)
GGML_FORMATS = frozenset(GGML_FORMAT_REGISTRY)
# PRQ shares weight_scale_2 across a fusion group, like NVFP4, so it is not fusion-free.
PRQ_FORMATS = frozenset(_PRQ_FORMAT_REGISTRY)


# Formats whose scales are purely per-module, so export never merges them across the q/k/v
# and gate/up groups that share an input. Every other format unifies input_amax (and, for
# NVFP4, weight_scale_2) across such a group, which only a whole-model forward can discover.
FUSION_FREE_FORMATS = GGML_FORMATS | frozenset(
    {
        QUANTIZATION_FP8,
        QUANTIZATION_NONE,
        QUANTIZATION_FP8_PB_REAL,
    }
)

# Formats whose checkpoint declares a static input_scale, which export takes from calibration.
STATIC_INPUT_SCALE_FORMATS = frozenset(
    {
        QUANTIZATION_FP8,
        QUANTIZATION_INT8_SQ,
        QUANTIZATION_NVFP4,
        QUANTIZATION_NVFP4_AWQ,
        QUANTIZATION_NVFP4_SVDQUANT,
        QUANTIZATION_W4A8_AWQ,
        QUANTIZATION_W4A8_NVFP4_FP8,
        QUANTIZATION_W4A8_MXFP4_FP8,
    }
)

KV_CACHE_FP8 = "FP8"
KV_CACHE_FP8_K_NVFP4_V = "FP8_K_NVFP4_V"
KV_CACHE_INT8 = "INT8"
KV_CACHE_NVFP4 = "NVFP4"
KV_CACHE_NVFP4_AFFINE = "NVFP4_AFFINE"
