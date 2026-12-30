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


"""PRQ: vector formats whose codewords are pseudo-random E2M1 vectors regenerated from seeds."""

# Importing the backend installs the TensorQuantizer dispatch entry.
from . import backend as _backend
from . import gptq as _gptq
from .backend import fused_amax, is_prq_quantizer
from .codebook import PRQ_FORMATS, PRQFormat, codebook
from .packing import (
    check_weight_packable,
    decode_weight,
    encode_weight,
    iter_prq_weights,
    pack_weight,
)
from .pinning import pinned_encoding
from .quantize import prq_encode, prq_fake_quant

__all__ = [
    "PRQ_FORMATS",
    "PRQFormat",
    "check_weight_packable",
    "codebook",
    "decode_weight",
    "encode_weight",
    "fused_amax",
    "is_prq_quantizer",
    "iter_prq_weights",
    "pack_weight",
    "pinned_encoding",
    "prq_encode",
    "prq_fake_quant",
]
