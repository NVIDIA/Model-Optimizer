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

"""Stable hooks Megatron-LM calls to restore ModelOpt state from its distributed checkpoints.

Megatron-LM owns when and where checkpoints are read and written; these hooks own what ModelOpt
state means, so ModelOpt's restore fixes reach Megatron-LM without a Megatron-LM change. Import
this module lazily and feature-detect it (``ImportError`` on older ModelOpt).

Stability: the signatures below stay compatible. ``HOOKS_VERSION`` is bumped for additive changes
only (a new hook, or a new keyword argument with a default).
"""

from pathlib import Path
from typing import Any

import torch

from . import mcore_dist_checkpointing as _impl

__all__ = ["HOOKS_VERSION", "forget_checkpoint_layout", "restore_sharded", "strip_per_module_state"]

HOOKS_VERSION = 1


def restore_sharded(
    model_chunks: list[torch.nn.Module], checkpoint_dir: str | Path, *, prefix: str = ""
) -> None:
    """Restore ModelOpt state from a sharded checkpoint, before its weights are loaded.

    Collective: call it on every rank with the same checkpoint. An unconverted model is converted
    (``model_chunks[0]`` is replaced in place) and loads its modules' extra state; a converted one
    only reads how the checkpoint laid out that state. Raises on every rank, or on none; after it
    raises, build the model again before retrying. After the weight load, call
    :func:`forget_checkpoint_layout`.

    Args:
        model_chunks: the model, as exactly one chunk (virtual pipeline parallel isn't supported).
        checkpoint_dir: the checkpoint directory holding ``modelopt_state``.
        prefix: the prefix of the model's keys in the checkpoint (e.g. ``"model."``).
    """
    _impl.restore_sharded_modelopt_state.__wrapped__(model_chunks, checkpoint_dir, prefix)


def forget_checkpoint_layout(model_chunks: list[torch.nn.Module]) -> None:
    """Drop the checkpoint layout :func:`restore_sharded` read, so saves use the model's own again.

    Call it on every rank after the weight load the restore prepared for, even if the load failed.
    """
    _impl.forget_megatron_checkpoint_layout(model_chunks)


def strip_per_module_state(modelopt_state: dict[str, Any]) -> None:
    """Drop, in place, the metadata a sharded save stores per module with the weights instead."""
    _impl.remove_per_module_state.__wrapped__(modelopt_state)
