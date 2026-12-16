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

"""Import Hugging Face weights into the native checkpoint path used by PTQ."""

import os
from datetime import timedelta
from pathlib import Path

import torch.distributed as dist

__all__ = ["import_hf_checkpoint"]


def import_hf_checkpoint(
    hf_model_name_or_path: str | Path,
    checkpoint_path: str | Path,
    *,
    trust_remote_code: bool = False,
) -> Path:
    """Persist an unquantized checkpoint on a shared path before PTQ initializes its groups."""
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if dist.is_initialized():
        raise RuntimeError(
            "Import the Hugging Face checkpoint before initializing PTQ process groups."
        )

    if int(os.environ.get("WORLD_SIZE", "1")) == 1:
        _write_hf_checkpoint(hf_model_name_or_path, checkpoint, trust_remote_code)
        return checkpoint

    # Use torchrun's agent store to coordinate a single conversion. AutoBridge's temporary
    # single-rank process group is isolated from both this store and the later PTQ groups.
    if os.environ.get("TORCHELASTIC_USE_AGENT_STORE") != "True":
        raise RuntimeError("Launch multi-rank Hugging Face PTQ with torchrun's c10d rendezvous.")
    store, rank, _ = next(dist.rendezvous("env://", timeout=timedelta(minutes=30)))
    result_key = f"modelopt/megatron/hf-import/{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}"
    if rank == 0:
        try:
            _write_hf_checkpoint(hf_model_name_or_path, checkpoint, trust_remote_code)
        except Exception as error:
            store.set(result_key, f"{type(error).__name__}: {error}")
            raise
        store.set(result_key, "")
    elif failure := store.get(result_key).decode():
        raise RuntimeError(f"Hugging Face checkpoint import failed: {failure}")
    return checkpoint


def _write_hf_checkpoint(
    hf_model_name_or_path: str | Path, checkpoint: Path, trust_remote_code: bool
) -> None:
    if checkpoint.exists():
        raise FileExistsError(f"HF import requires a fresh checkpoint path: {checkpoint}")

    # The native checkpoint module belongs to Megatron-LM's embedded AutoBridge.
    # Defer these imports so native PTQ can run without the optional conversion dependencies.
    from megatron.bridge import AutoBridge
    from megatron.bridge.conversion.checkpoint import resolve_checkpoint_path

    AutoBridge.import_ckpt(hf_model_name_or_path, checkpoint, trust_remote_code=trust_remote_code)
    resolve_checkpoint_path(checkpoint)
