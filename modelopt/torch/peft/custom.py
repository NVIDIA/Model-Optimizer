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

"""Custom PEFT/LoRA plugins registry."""

from typing import Any

from modelopt.torch.utils.network import _call_plugins

# Registry for custom model plugins
CUSTOM_MODEL_PLUGINS = set()


def register_custom_model_plugins_on_the_fly(model, **facts: Any):
    """Registers custom PEFT/LoRA plugins on the fly.

    This is called before LoRAModule replacement to allow plugins
    to configure the model (e.g., for distributed checkpointing). Each callback gets those of the
    ``facts`` it names a parameter for.
    """
    _call_plugins(CUSTOM_MODEL_PLUGINS, model, facts)
