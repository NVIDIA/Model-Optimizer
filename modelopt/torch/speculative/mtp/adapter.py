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

"""Adapter dispatch for checkpoint-native MTP training and export."""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from ..config import MTPConfig

if TYPE_CHECKING:
    from ..plugins.modeling_mtp import MTPModule

__all__ = [
    "NativeMTPAdapter",
    "NativeMTPCheckpointError",
    "create_native_mtp_boost_model",
    "get_native_mtp_adapter",
    "load_native_mtp_for_export",
    "register_native_mtp_adapter",
]


class NativeMTPCheckpointError(ValueError):
    """An unsupported or inconsistent native MTP checkpoint."""


class NativeMTPAdapter(ABC):
    """Identify and load native MTP; FakeBase supplies the frozen target components."""

    name: str

    @classmethod
    @abstractmethod
    def supports(cls, model_path: str | Path) -> bool:
        """Identify the architecture from checkpoint metadata without loading weights."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load_mtp(
        cls,
        model_path: str | Path,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> nn.Module:
        """Load an MTPModule with native config, state layout and placement, without the backbone."""
        raise NotImplementedError

    @classmethod
    def create(
        cls,
        model_path: str | Path,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
        config: MTPConfig,
    ) -> nn.Module:
        """Load the partial target and attach native MTP to shared EAGLE training.

        Override for checkpoint layouts or distributed loading that need a specialized
        FakeBase construction. Never load the target backbone for offline training.
        """
        # Transformers is optional; dispatch and checkpoint detection do not require it.
        from ..plugins.modeling_fakebase import FakeBaseModel
        from ..plugins.modeling_mtp import create_mtp_model

        base_model = FakeBaseModel.from_source(str(model_path)).to(device=device, dtype=dtype)
        mtp = cls.load_mtp(model_path, dtype=dtype, device=device)
        return create_mtp_model(mtp, base_model, config)

    @classmethod
    def load_mtp_for_export(
        cls, base_config: dict, training_config: dict, layout: dict
    ) -> "MTPModule":
        """Validate the saved config and tensor layout and build an MTP module on meta."""
        raise NotImplementedError(f"Native checkpoint export is not implemented for {cls.name}")

    @classmethod
    def export_tensors(cls, mtp, state, layout, *, device):
        """Yield native ``(name, tensor)`` pairs from lazy training-checkpoint slices.

        ``mtp`` is the module loaded on meta for shape and configuration metadata.
        The export framework validates ``state`` against it and owns checkpoint writing.
        """
        raise NotImplementedError(f"Native checkpoint export is not implemented for {cls.name}")


@dataclass(frozen=True)
class _NativeMTPExportSource:
    """Checkpoint and native tensor layout used by a draft model's exporter."""

    checkpoint: Path
    adapter: type[NativeMTPAdapter]
    base_config_text: str
    layout: dict
    device: torch.device | str


_ADAPTERS: dict[str, type[NativeMTPAdapter]] = {}


def register_native_mtp_adapter(adapter: type[NativeMTPAdapter]) -> type[NativeMTPAdapter]:
    """Register one named checkpoint implementation; duplicate names are rejected."""
    if not getattr(adapter, "name", None):
        raise TypeError("Native MTP adapters must define a nonempty name")
    if adapter.name in _ADAPTERS:
        raise ValueError(f"Native MTP adapter {adapter.name!r} is already registered")
    _ADAPTERS[adapter.name] = adapter
    return adapter


def _get_named_adapter(name: str) -> type[NativeMTPAdapter]:
    selected = _ADAPTERS.get(name)
    if selected is None:
        raise NativeMTPCheckpointError(
            f"Unknown native MTP adapter {name!r}. Registered adapters: {sorted(_ADAPTERS)}"
        )
    return selected


def get_native_mtp_adapter(model_path: str | Path, adapter: str = "auto") -> type[NativeMTPAdapter]:
    """Resolve exactly one matching adapter, or validate the explicitly selected one."""
    if not _ADAPTERS:
        raise NativeMTPCheckpointError(
            "No native MTP adapters are registered. Import the adapter module before selecting one."
        )
    if adapter != "auto":
        selected = _get_named_adapter(adapter)
        if not selected.supports(model_path):
            raise NativeMTPCheckpointError(f"Adapter {adapter!r} does not support {model_path}")
        return selected
    matches = [candidate for candidate in _ADAPTERS.values() if candidate.supports(model_path)]
    if len(matches) != 1:
        raise NativeMTPCheckpointError(
            f"Expected one native MTP adapter for {model_path}; matched {[a.name for a in matches]}. "
            f"Registered adapters: {sorted(_ADAPTERS)}"
        )
    return matches[0]


def create_native_mtp_boost_model(
    model_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
    **config_kwargs,
) -> nn.Module:
    """Load native MTP weights for offline training through a registered adapter.

    Additional keyword arguments are validated by :class:`MTPConfig`, which defines their defaults.
    """
    config = MTPConfig(**config_kwargs)
    selected = get_native_mtp_adapter(model_path, config.mtp_adapter)
    config.mtp_adapter = selected.name
    return selected.create(model_path, dtype=dtype, device=device, config=config)


def load_native_mtp_for_export(
    training_checkpoint: str | Path, *, device: torch.device | str = "cpu"
) -> "MTPModule":
    """Build the native MTP module on meta from a consolidated HF training checkpoint.

    The module's exporter streams weights from the checkpoint and requantizes them on ``device``.
    """
    # The checkpoint helper depends on the optional Hugging Face packages.
    from modelopt.torch.utils.plugins.hf_checkpoint_utils import resolve_checkpoint_file

    checkpoint = Path(training_checkpoint).absolute()
    try:
        training_config_path = resolve_checkpoint_file(checkpoint, "config.json")
    except ValueError as exc:
        raise NativeMTPCheckpointError(
            f"{exc}. For a trusted checkpoint, place config.json inside the checkpoint directory."
        ) from exc
    config = json.loads(training_config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("mtp_boost"), dict):
        raise NativeMTPCheckpointError("Expected an MTP boosting training checkpoint")
    training_config = config.get("mtp_config")
    if not isinstance(training_config, dict):
        raise NativeMTPCheckpointError("Expected a saved mtp_config in the training checkpoint")
    adapter_name = config["mtp_boost"].get("mtp_adapter")
    if not isinstance(adapter_name, str) or adapter_name == "auto":
        raise NativeMTPCheckpointError("Expected a saved native MTP adapter name")
    metadata = config.get("mtp_export")
    if not isinstance(metadata, dict):
        raise NativeMTPCheckpointError(
            "Missing mtp_export metadata. Save the checkpoint with the current native MTP adapter."
        )
    version = metadata.get("version")
    if type(version) is not int or version != 1:
        raise NativeMTPCheckpointError("Unsupported mtp_export metadata version")
    base_config_text = metadata.get("base_config")
    layout = metadata.get("tensors")
    if not isinstance(base_config_text, str) or not isinstance(layout, dict):
        raise NativeMTPCheckpointError("Invalid config or tensor layout in mtp_export metadata")
    base_config = json.loads(base_config_text)
    if not isinstance(base_config, dict):
        raise NativeMTPCheckpointError("Expected a JSON object in the saved base configuration")
    adapter = _get_named_adapter(adapter_name)
    model = adapter.load_mtp_for_export(base_config, training_config, layout)
    model._native_mtp_export_source = _NativeMTPExportSource(
        checkpoint=checkpoint,
        adapter=adapter,
        base_config_text=base_config_text,
        layout=layout,
        device=device,
    )
    return model
