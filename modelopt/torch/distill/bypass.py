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
        train_dataloader: Per-rank batches that exactly fill each update's sample budget:
            ``config.global_batch_size`` without a mesh, or ``global_batch_size // dp_size``
            with one, where ``dp_size`` counts data lanes (FSDP included; TP and CP
            excluded). TP and CP peers supply identical samples and masks. Dict batches may
            carry a boolean/integer ``valid_mask``, ``loss_mask`` or 2D ``attention_mask``;
            nonzero marks a valid token. The HF adapter also derives default validity from
            ``_packed_seq_ids``, where zero denotes padding.
        config: A :class:`BypassConfig`, a dict, or None for the defaults.
        validation_dataloader: Optional held-out batches for finalized-student valid-token MSE.
            Ranks must agree on batch presence and microbatch counts.
        device_mesh: Caller-owned placement mesh, adopted by supported integrations.
            It determines the per-rank data-lane budget and TP/CP replication contract
            described above; use a data-lane sampler, rather than sharding across TP/CP.
            TP DTensor boundary targets must be Replicate or sharded along the final
            feature dimension; token/batch shards and partial sums refuse before replay.
            Plain ordinary/composite TP outputs promise full replicated targets; custom
            local-shard/partial composites must preserve DTensor placement. This producer
            contract cannot be inferred from arbitrary Python output values. Exact native
            HF output declarations are honored. Generic directly distributed owners must
            keep DTensor outputs (use_local_output=False), including local-full owners
            whose erased output declaration is unavailable. Only the selected boundary
            module itself is checked; distributed descendants remain subject to the
            composite producer contract above.

    Serialize checkpoint loads and saves to the same directory: a save can retire
    the generation a concurrent reader has resolved. Use one writer per directory.
    An abruptly interrupted process can leave private ``.pending-*`` generations;
    reclaim them manually after confirming their writer has stopped. Resume only from
    trusted directories: shard hashes detect corruption, not deliberate tampering.
    For HF PTQ, use
    :meth:`TransformersBypassAdapter.weight_patterns
    <modelopt.torch.distill.plugins.transformers.TransformersBypassAdapter.weight_patterns>`
    with the same selectors to obtain ordinary ModelOpt ``weight_quantizer`` globs
    before quantizing the student. These patterns exclude frozen routing gates.

    Returns:
        The supplied student, finalized in its original placement. Unsharded students
        support ordinary ModelOpt save/export.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError("Bypass trains replay gradients; call it outside torch.inference_mode()")
    if (
        torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
        and device_mesh is None
    ):
        raise ValueError("Distributed Bypass requires the caller's actual device_mesh")
    context = None
    if device_mesh is not None:
        if callable(getattr(device_mesh, "get_mesh", None)):
            from .plugins.transformers.parallel import native_mesh_context

            context = native_mesh_context(device_mesh)
        else:
            from ._bypass_parallel import torch_mesh_context

            context = torch_mesh_context(device_mesh)
    adapter: ModuleBypassAdapter
    error, hf_adapter = None, False
    try:
        if config is None:
            config = BypassConfig()
        elif isinstance(config, dict):
            config = BypassConfig(**config)
        elif not isinstance(config, BypassConfig):
            raise TypeError("Bypass config must be a BypassConfig, a dict, or None")
        transformers = sys.modules.get("transformers")
        hf_adapter = transformers is not None and isinstance(student, transformers.PreTrainedModel)
        if hf_adapter:
            from .plugins.transformers import TransformersBypassAdapter

            adapter = TransformersBypassAdapter()
            adapter.device_mesh = device_mesh
        else:
            adapter = ModuleBypassAdapter()
        adapter.context = context
    except Exception as exc:
        if context is None:
            raise
        error = f"{type(exc).__name__}: {exc}"
    if context is not None:
        from ._bypass_parallel import _all_rank_values

        choices = _all_rank_values(context, (error, hf_adapter))
        errors = sorted({message for message, _ in choices if message})
        if errors:
            raise ValueError("; ".join(errors))
        if any(choice != hf_adapter for _, choice in choices):
            raise ValueError("Bypass adapter selection must agree across model ranks")
    if hf_adapter:
        assert isinstance(adapter, TransformersBypassAdapter)
        adapter.adopt(student)
    runtime = None
    error = None
    try:
        if context is not None:
            from ._bypass_runtime import DistributedBypassRuntime

            runtime = DistributedBypassRuntime(context, config)
        units = adapter.resolve_units(student, teacher, config)
        plan = plan_iq_repair(
            [student.get_submodule(u.student_path) for u in units], root_model=student
        )
    except Exception as exc:
        if context is None:
            raise
        error = f"{type(exc).__name__}: {exc}"
    if context is not None:
        from ._bypass_parallel import _all_rank_values

        # Constructor refusals must agree even on ranks that have no runtime yet.
        errors = sorted({value for value in _all_rank_values(context, error) if value})
        if errors:
            raise ValueError("; ".join(errors))
        assert runtime is not None
        schedules = runtime.gather_values(
            (config.model_dump(), [u.name for u in units], validation_dataloader is not None)
        )
        runtime.synchronize_error(
            "Bypass recipes, boundaries and validation presence must agree across model ranks"
            if any(value != schedules[0] for value in schedules)
            else None
        )
    logging.getLogger(__name__).info("Bypass selected boundaries: %s", [u.name for u in units])
    if config.num_steps == 0:
        return student
    return _BypassRunner(student, teacher, units, plan, config, adapter, runtime).run(
        train_dataloader, validation_dataloader
    )
