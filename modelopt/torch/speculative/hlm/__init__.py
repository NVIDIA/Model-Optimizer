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

"""Hierarchical LM head: route each draft step to a few vocabulary clusters.

A post-training step for an existing draft head. Its LM head stays frozen; only a
small router is fitted. Three stages:

1. :func:`balanced_spherical_kmeans` groups the LM-head rows into equal-sized clusters.
2. :class:`HierarchicalRouter` is trained with :func:`hierarchical_distillation_loss`
   on the draft head's hidden states.
3. :func:`export_hlm_draft` writes a draft checkpoint vLLM serves as-is.
"""

from .clustering import *
from .export import *
from .router import *
