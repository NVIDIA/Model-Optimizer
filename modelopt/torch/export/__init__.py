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

"""Export package for Hugging Face and Megatron-based models."""

from inspect import isroutine as _isroutine
from types import ModuleType as _ModuleType

# hf_checkpoint_utils lives under modelopt.torch.utils.plugins (general HF-checkpoint-file logic,
# not export-specific -- see its module docstring), but re-exported here since existing callers
# outside this package (e.g. modelopt.torch.puzzletron, examples/megatron_bridge) import these
# names from modelopt.torch.export directly.
from modelopt.torch.utils.plugins.hf_checkpoint_utils import (
    copy_hf_ckpt_remote_code,
    copy_non_model_files,
    copy_non_safetensor_files_from_ckpt,
    copy_off_index_safetensors,
    ensure_local_checkpoint,
    indexed_weight_map,
    load_multimodal_components,
    locate_source_keys,
    off_index_safetensors_files,
    resolve_checkpoint_file,
    sanitize_hf_config_for_deployment,
)

from .convert_hf_config import *
from .model_utils import *
from .moe_utils import *
from .plugins import *
from .quant_format import *
from .quantized_weight_export import *
from .registry import *
from .shard_cast_utils import *
from .transformer_engine import *

# Deprecated: kept only to satisfy the migration period in the deprecation policy (README.md),
# which requires a deprecated feature to keep working while warning for one release. The
# TensorRT-LLM checkpoint export moved to ``modelopt.torch.export.trtllm`` in 0.48.0; these two
# names are its previously documented import path. Both warn on call. Remove this re-export in
# 0.49.0 -- nothing inside this package may depend on it.
from .trtllm.model_config_export import (
    export_tensorrt_llm_checkpoint,
    torch_to_tensorrt_llm_checkpoint,
)
from .unified_export_hf import *

# Preserve existing imports without introducing new API deprecations.
_LEGACY_MEGATRON_EXPORTS = {
    # Deprecated since 0.50.0; removal planned for 0.51.0.
    "export_mcore_gpt_to_hf": ".unified_export_megatron",
    # Deprecated since 0.49.0; still available for compatibility.
    "import_mcore_gpt_from_hf": ".unified_export_megatron",
    # No explicit deprecation notice; uses the older native writer.
    "export_mcore_gpt_to_hf_vllm_fq": ".plugins.vllm_fakequant_megatron",
}


def __getattr__(name):
    # Bridge exports must remain importable after the deprecated Megatron writer is removed.
    if name in _LEGACY_MEGATRON_EXPORTS:
        from importlib import import_module

        return getattr(import_module(_LEGACY_MEGATRON_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Recursive API documentation must not follow incidental third-party imports.
__all__ = [
    name
    for name, value in globals().items()
    if not name.startswith("_")
    and (not isinstance(value, _ModuleType) or value.__name__.startswith(__name__ + "."))
    and (
        not (_isroutine(value) or isinstance(value, type))
        or getattr(value, "__module__", "").startswith("modelopt.")
    )
] + list(_LEGACY_MEGATRON_EXPORTS)
