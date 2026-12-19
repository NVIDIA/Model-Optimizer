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

"""Quantization package."""

from importlib import import_module as _import_module

from modelopt.torch.utils import import_plugin as _import_plugin

# Initialize mode and plugins
from . import mode, plugins, utils

# Add methods to mtq namespace
from .compress import *
from .config import *
from .conversion import *
from .graph_placement import *
from .lora import *
from .model_quant import *
from .nn.modules.quant_module import QuantModuleRegistry
from .utils import update_quant_cfg_with_kv_cache_quant

# LoRA modes depend on the quantization mode registry, which framework plugin
# initialization can reach before mode.py finishes importing.
with _import_plugin("megatron LoRA"):
    _import_module(".plugins.megatron_lora", __name__)
del _import_plugin

# Imported last to register the backend without cycling through quantization.qtensor.
# A dynamic import prevents isort from hoisting it into the import block above.
ggml = _import_module(".ggml", __name__)
globals().update({name: getattr(ggml, name) for name in ggml.__all__})
prq = _import_module(".prq", __name__)
del _import_module
