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

"""One-call Bypass repair of an existing IQ-quantized student."""

import logging
import sys

import torch
from torch import nn

from modelopt.torch.quantization.repair import plan_iq_repair

from ._bypass_capture import ModuleBypassAdapter
from ._bypass_runner import _BypassRunner
from .config import BypassConfig

__all__ = ["bypass"]


def bypass(
    student: nn.Module,
    teacher: nn.Module,
    train_dataloader,
    config=None,
    *,
    validation_dataloader=None,
    device_mesh=None,
) -> nn.Module:
    """Optimize IQ native scales on streamed frozen teacher boundary inputs.

    Finalization commits boundaries in order, so a failure there may leave earlier boundaries
    committed. Caller modes and teacher gradient flags are restored on every exit.

    Args:
        student: Existing ModelOpt IQ PTQ model; frozen formats may coexist.
        teacher: Separate original-weight callable with matching boundary paths.
        train_dataloader: Unique sample batches that exactly fill each global update. Dict
            batches may carry a boolean/integer ``valid_mask``, ``loss_mask`` or 2D
            ``attention_mask``; nonzero marks a valid token. The HF adapter also derives
            default validity from ``_packed_seq_ids``, where zero denotes padding.
        config: A :class:`BypassConfig`, a dict, or None for the defaults.
        validation_dataloader: Optional held-out batches for finalized-student valid-token MSE.
        device_mesh: Caller-owned placement mesh, adopted by supported integrations.

    For HF PTQ, use
    :meth:`TransformersBypassAdapter.weight_patterns
    <modelopt.torch.distill.plugins.transformers.TransformersBypassAdapter.weight_patterns>`
    with the same selectors to obtain ordinary ModelOpt ``weight_quantizer`` globs
    before quantizing the student. These patterns exclude frozen routing gates.

    Returns:
        The supplied student, finalized for ordinary ModelOpt save/export.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError("Bypass trains replay gradients; call it outside torch.inference_mode()")
    if config is None:
        config = BypassConfig()
    elif isinstance(config, dict):
        config = BypassConfig(**config)
    elif not isinstance(config, BypassConfig):
        raise TypeError("Bypass config must be a BypassConfig, a dict, or None")
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        raise ValueError("Distributed Bypass requires its native placement integration")
    adapter: ModuleBypassAdapter
    transformers = sys.modules.get("transformers")
    if transformers is not None and isinstance(student, transformers.PreTrainedModel):
        from .plugins.transformers import TransformersBypassAdapter

        adapter = TransformersBypassAdapter(device_mesh)
        adapter.adopt(student)
    else:
        if device_mesh is not None:
            raise ValueError("Generic Torch mesh adoption requires the distributed Bypass runtime")
        adapter = ModuleBypassAdapter()
    units = adapter.resolve_units(student, teacher, config)
    plan = plan_iq_repair(
        [student.get_submodule(u.student_path) for u in units], root_model=student
    )
    logging.getLogger(__name__).info("Bypass selected boundaries: %s", [u.name for u in units])
    if config.num_steps == 0:
        return student
    return _BypassRunner(student, teacher, units, plan, config, adapter).run(
        train_dataloader, validation_dataloader
    )
