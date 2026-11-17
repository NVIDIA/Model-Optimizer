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

"""The SoloSpec drafter's LoRA: PEFT adapters in the decoder layers and their PEFT-format files."""

import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

__all__ = ["inject_lora", "load_lora_weights", "save_lora_weights", "set_lora_enabled"]

_ADAPTER_KEY = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])\.weight$")


def inject_lora(model, target_modules: str, rank: int, alpha: float):
    """Add PEFT LoRA adapters to the decoder layers and make them the only trainable parameters.

    ``target_modules`` is a PEFT regex over module names within the decoder's layer list. Injecting
    into that list keeps a vision tower out of reach and skips PEFT's checks keyed on the root model
    type.
    """
    from peft.mapping import inject_adapter_in_model

    inject_adapter_in_model(_lora_config(target_modules, rank, alpha), model.get_decoder().layers)
    for name, param in model.named_parameters():
        param.requires_grad = "lora_" in name
        # PEFT matches the base dtype; the drafter trains in FP32, and an FP32 adapter loaded into
        # BF16 adapters first would be rounded.
        if param.requires_grad:
            param.data = param.data.float()


def set_lora_enabled(model, enabled: bool):
    """Switch between the drafter (LoRA on) and the verifier (LoRA off); the LoRA stays trainable."""
    from peft.tuners.lora import LoraLayer

    for module in model.modules():
        if isinstance(module, LoraLayer):
            module.enable_adapters(enabled)
            # PEFT also freezes the adapters it disables.
            for name in module.adapter_layer_names:
                getattr(module, name).requires_grad_(True)


def save_lora_weights(model, path: str | Path, target_modules: str, rank: int, alpha: float):
    """Write the model's LoRA as a PEFT-format adapter, which :func:`load_lora_weights` reads.

    ``target_modules`` is the regex the LoRA was injected with; the adapter config states it.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    state = {
        "base_model.model." + n.replace(".default.", "."): p.detach().float().cpu().contiguous()
        for n, p in model.named_parameters()
        if "lora_" in n
    }
    save_file(state, str(path / "adapter_model.safetensors"))
    config = _lora_config(target_modules, rank, alpha)
    # As in PEFT's own adapters, so AutoPeftModelForCausalLM.from_pretrained(path) finds the base.
    config.base_model_name_or_path = model.name_or_path
    config.save_pretrained(path)


def _lora_config(target_modules: str, rank: int, alpha: float):
    """The drafter's LoRA, as :func:`inject_lora` adds it and :func:`save_lora_weights` states it."""
    from peft import LoraConfig

    return LoraConfig(
        r=rank, lora_alpha=alpha, target_modules=target_modules, bias="none", task_type="CAUSAL_LM"
    )


def _adapter_rank_alpha(adapter_dir: str | Path) -> tuple[int, float]:
    """The rank and alpha of the adapter in ``adapter_dir``, which must be one SoloSpec can load."""
    adapter_dir = Path(adapter_dir)
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    # SoloSpec's LoRA acts on every token, with plain LoRA's scaling and one rank and alpha for
    # every target.
    options = ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "alora_invocation_tokens")
    unsupported = [k for k in options if config.get(k)]
    if unsupported:
        raise ValueError(f"SoloSpec adapters use plain LoRA, but {adapter_dir} sets {unsupported}.")
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"{adapter_dir} holds no adapter_model.safetensors.")
    return config["r"], config["lora_alpha"]


def load_lora_weights(model, adapter_dir: str | Path):
    """Load a SoloSpec PEFT adapter into the model's LoRA, which must match its rank and alpha.

    Keys look like ``base_model.model.<module>.lora_{A,B}.weight`` and must cover the model's LoRA
    tensors exactly. An adapter saved from the checkpoint's other class, vision-language or
    text-only, also loads: its keys name the decoder layers under that class's decoder.
    """
    from peft.tuners.lora import LoraLayer

    adapter_dir = Path(adapter_dir)
    rank, alpha = _adapter_rank_alpha(adapter_dir)
    found = {
        (m.r["default"], m.lora_alpha["default"])
        for m in model.modules()
        if isinstance(m, LoraLayer)
    }
    if found != {(rank, alpha)}:
        raise ValueError(
            f"adapter {adapter_dir} has LoRA (rank, alpha) {(rank, alpha)}, the model "
            f"{sorted(found) or 'no LoRA'}."
        )
    state = {}
    for key, tensor in load_file(adapter_dir / "adapter_model.safetensors").items():
        match = _ADAPTER_KEY.match(key)
        if match is None:
            raise ValueError(f"unexpected adapter key {key!r}")
        state[f"{match[1]}.lora_{match[2]}.default.weight"] = tensor
    params = dict(model.named_parameters())
    expected = {n for n in params if "lora_" in n}
    prefixes = {n.partition(".layers.")[0] for n in state}
    # Only a single decoder prefix is renamed: renaming several onto one could merge tensors.
    if set(state) != expected and len(prefixes) == 1:
        decoder = next(n for n, m in model.named_modules() if m is model.get_decoder())
        (prefix,) = prefixes
        state = {decoder + n.removeprefix(prefix): tensor for n, tensor in state.items()}
    if set(state) != expected:
        raise ValueError(
            f"adapter covers {len(state)} tensors, model has {len(expected)} LoRA tensors; "
            f"missing {sorted(expected - set(state))[:4]}, extra {sorted(set(state) - expected)[:4]}"
        )
    # Before any copy: copy_ broadcasts a size-1 dimension, and a later mismatch would raise with
    # the earlier tensors already replaced.
    misshapen = [name for name, tensor in state.items() if tensor.shape != params[name].shape]
    if misshapen:
        name = misshapen[0]
        raise ValueError(
            f"adapter {adapter_dir} has {len(misshapen)} tensors of another shape than the "
            f"model's LoRA, such as {name}: {tuple(state[name].shape)}, not "
            f"{tuple(params[name].shape)}."
        )
    with torch.no_grad():
        for name, tensor in state.items():
            params[name].copy_(tensor)
