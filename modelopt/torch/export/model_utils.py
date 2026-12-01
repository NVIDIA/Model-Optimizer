# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Utility functions for model type detection and classification."""

import warnings
from contextlib import contextmanager

import torch.nn as nn

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.utils.layerwise_calib import LayerActivationCollector

__all__ = [
    "TiedWeightMap",
    "extract_and_prepare_language_model_from_vl",
    "get_language_model_from_vl",
    "get_model_type",
    "is_multimodal_model",
]

# Deprecated in 0.48.0, scheduled for removal in 0.49.0 together with the TensorRT-LLM checkpoint
# export, the only consumer of these TensorRT-LLM model names. The shims below import from
# .trtllm lazily: importing it here is circular, since trtllm/__init__ loads model_config_export,
# which imports ..quant_utils, which imports TiedWeightMap from this module before it is defined.
_MODEL_TYPE_DEPRECATION_MSG = (
    "{name} returns TensorRT-LLM model names and is deprecated as of 0.48.0; it will be removed "
    "in 0.49.0. Use the Hugging Face model type, model.config.model_type, instead. "
    "export_tensorrt_llm_checkpoint now detects its decoder_type when it is omitted."
)


@contextmanager
def _release_exported_tensors(root: nn.Module):
    """Drop what the export pass adds to ``root``, once the block has persisted it.

    The handlers register scale buffers on existing sub-modules and attach per-expert holder
    modules. Neither an accelerate offload window nor an FSDP2 reshard reclaims those, so a
    caller that runs the pass once per unit accumulates them. An export that raises releases
    nothing, leaving the unit intact to be inspected.
    """
    before = {name: (set(mod._modules), set(mod._buffers)) for name, mod in root.named_modules()}

    yield

    # list(): deleting a child mutates the _modules dict the traversal walks.
    for name, module in list(root.named_modules()):
        children_before, buffers_before = before.get(name, (set(), set()))
        for child_name in set(module._modules) - children_before:
            delattr(module, child_name)
        for buf_name in set(module._buffers) - buffers_before:
            module._buffers[buf_name] = None


def __getattr__(name: str):
    if name == "MODEL_NAME_TO_TYPE":
        from .trtllm.decoder_type import MODEL_NAME_TO_DECODER_TYPE

        warnings.warn(
            _MODEL_TYPE_DEPRECATION_MSG.format(name="MODEL_NAME_TO_TYPE"),
            DeprecationWarning,
            stacklevel=2,
        )
        return MODEL_NAME_TO_DECODER_TYPE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_model_type(model: nn.Module):
    """Try get the TensorRT-LLM model type from the model name. If not found, return None.

    .. deprecated:: 0.48.0
        Returns TensorRT-LLM model names and will be removed in 0.49.0. Use the Hugging Face
        model type, ``model.config.model_type``, instead.
    """
    from .trtllm.decoder_type import get_decoder_type

    warnings.warn(
        _MODEL_TYPE_DEPRECATION_MSG.format(name="get_model_type"),
        DeprecationWarning,
        stacklevel=2,
    )
    return get_decoder_type(model)


def is_multimodal_model(model):
    """Check if a model is a Vision-Language Model (VLM) or multimodal model.

    This function detects various multimodal model architectures by checking for:
    - Standard vision configurations (vision_config)
    - Language model attributes (language_model)
    - Nemotron-Parse conditional generation models

    Args:
        model: The HuggingFace model instance to check

    Returns:
        bool: True if the model is detected as multimodal, False otherwise

    Examples:
        >>> model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        >>> is_multimodal_model(model)
        True
    """
    config = model.config

    # Check for Nemotron-Parse encoder-decoder architecture. `or []` because a model built with
    # from_config has the attribute set to None rather than absent, so the default never applies.
    architectures = getattr(config, "architectures", None) or []
    is_nemotron_parse = any("nemotronparse" in arch.lower() for arch in architectures)

    return (
        hasattr(config, "vision_config")  # Standard vision config (e.g., Qwen2.5-VL)
        or hasattr(model, "language_model")  # Language model attribute (e.g., LLaVA)
        or is_nemotron_parse  # Nemotron-Parse conditional generation model
    )


def get_language_model_from_vl(model, *, strict: bool = False) -> list[nn.Module] | None:
    """Extract the language model lineage from a Vision-Language Model (VLM).

    This function handles the common patterns for accessing the language model component
    in various VLM architectures. It checks multiple possible locations where the
    language model might be stored.

    Args:
        model: The VLM model instance to extract the language model from
        strict: Raise if distinct direct and nested language-model roots are present. Generic
            export callers retain the historical nested-root preference by default; search
            boundaries can opt in to fail-closed ambiguity handling.

    Raises:
        ValueError: If ``strict`` is True and the model exposes competing language-model roots.

    Returns:
        list: the lineage path towards the language model

    Examples:
        >>> # For LLaVA-style models
        >>> lineage = get_language_model_from_vl(vlm_model)
        >>> # lineage[0] is vlm_model
        >>> # lineage[1] is vlm_model.language_model
    """
    nested_parent = getattr(model, "model", None)
    nested_language_model = getattr(nested_parent, "language_model", None)
    direct_language_model = getattr(model, "language_model", None)
    if (
        strict
        and nested_language_model is not None
        and direct_language_model is not None
        and nested_language_model is not direct_language_model
    ):
        raise ValueError(
            "Found multiple language-model roots; refusing to select one by traversal order."
        )
    if nested_language_model is not None:
        return [model, nested_parent, nested_language_model]
    if direct_language_model is not None:
        return [model, direct_language_model]

    # Pattern 3: For encoder-decoder VL models (e.g., Nemotron-Parse), the decoder is the language model.
    # Only match if the model is detected as multimodal to avoid matching non-VLM encoder-decoder
    # models like T5, Bart, Whisper which also have .decoder.
    if hasattr(model, "decoder") and is_multimodal_model(model):
        return [model, model.decoder]

    # Pattern 4: No language_model found
    return None


def extract_and_prepare_language_model_from_vl(full_model: nn.Module) -> nn.Module | None:
    """Extract language model from VL model and disable quantization for non-language components.

    Args:
        full_model: The full VLM model

    Returns:
        The language model, or None if not a VLM
    """
    language_model_lineage = get_language_model_from_vl(full_model, strict=True)
    if language_model_lineage is not None:
        language_model = language_model_lineage.pop(-1)
        ancestors = language_model_lineage
        # Apply disabled quant to all modules that are not part of language_model
        # This excludes them during HF export
        disabled_quant_cfg = {
            "quant_cfg": [{"quantizer_name": "*", "enable": False}],
            "algorithm": "max",
        }

        memo = set(ancestors) | {language_model}
        for ancestor in ancestors:
            for _, module in ancestor.named_children():
                if module not in memo:
                    mtq.quantize(module, disabled_quant_cfg, forward_loop=None)
                    memo.add(module)

        return language_model

    return None


def _owns_exported_state(module: nn.Module) -> bool:
    """Whether the module has parameters or persistent buffers of its own to export."""
    if next(module.parameters(recurse=False), None) is not None:
        return True
    non_persistent = getattr(module, "_non_persistent_buffers_set", frozenset())
    return any(name not in non_persistent for name, _ in module.named_buffers(recurse=False))


def get_export_units(model):
    """Split the model into groups that can be exported independently.

    One per decoder layer, plus one for everything else holding state. Every rank builds the same
    list.
    """
    decoder_layers = LayerActivationCollector.get_decoder_layers(model)
    if not decoder_layers:
        # Without layers everything lands in one unit, so a single rank would own the whole model
        # -- the host-RAM blow-up this split exists to avoid. The offloaded exporter refuses the
        # same case; do not silently degrade into it.
        raise RuntimeError(
            "Export requires discoverable decoder layers. The model architecture is not supported "
            "by LayerActivationCollector."
        )
    # A module object reused across layers (ALBERT-style sharing) would land in two units under one
    # name, so two ranks would emit the same keys and the merged index would reference only one of
    # the copies. Refuse rather than write a checkpoint whose index does not match its shards.
    if len({id(layer) for layer in decoder_layers}) != len(decoder_layers):
        raise NotImplementedError(
            "Export does not support models that reuse the same decoder layer object more than "
            "once: the shared layer has a single name, so its weights cannot be assigned to one "
            "owner. Export without FSDP2, which builds the state dict in one process."
        )
    in_layer = {id(sm) for layer in decoder_layers for sm in layer.modules()}
    owning = [m for m in model.modules() if id(m) not in in_layer and _owns_exported_state(m)]
    # Drop any module that another owning module already contains: its state_dict covers the
    # descendant, so keeping both would run the descendant's export handler twice.
    owning_ids = {id(m) for m in owning}
    covered = {
        id(descendant)
        for m in owning
        for descendant in m.modules()
        if descendant is not m and id(descendant) in owning_ids
    }
    root_leaves = [m for m in owning if id(m) not in covered]
    # `covered` only drops modules held by another *owning* module. A container that holds the
    # decoder layers and owns direct state of its own is not covered by anything, so it would land
    # here and its state_dict() would re-emit every layers.N.* key that the layer units already
    # own -- two ranks writing one key, and a merged index that references only one copy. No
    # supported architecture does this (causal-mask style buffers are non-persistent), so refuse
    # rather than guess how to split such a container's own state from its layers'.
    if any(id(sub) in in_layer for m in root_leaves for sub in m.modules()):
        raise NotImplementedError(
            "Export does not support models where a module holding the decoder layers also owns "
            "parameters or persistent buffers of its own: its state dict would duplicate every "
            "decoder-layer tensor. Export without FSDP2, which builds the state dict in one "
            "process."
        )
    return [[layer] for layer in decoder_layers] + [root_leaves]


class TiedWeightMap:
    """Name-based lookups over HF's ``{alias: canonical}`` tie map (``model.all_tied_weights_keys``).

    Export sites ask for a *group key*: both sides of a tie share one key, an untied parameter
    returns ``None``. The key is a name, so it survives packing / FSDP / offload, where a
    ``data_ptr`` would not.
    """

    def __init__(self, model: nn.Module) -> None:
        """Source the tie map from HF's ``all_tied_weights_keys``.

        HF's ``{target: source}`` == our ``{alias: canonical}``, resolved at load, config-gated,
        ``torch.equal``-pruned, and name-based so it survives FSDP shard / offload. Absent on a
        non-``PreTrainedModel`` -> empty map (the ``data_ptr`` backstop in postprocess is the net).
        """
        all_tied = getattr(model, "all_tied_weights_keys", None)
        # Warn whenever a tie is declared (embedding tie or any ``_tied_weights_keys`` entry, e.g.
        # encoder/decoder or fused-MoE) but the name-based map is missing, not just for embeddings.
        declares_tie = bool(
            getattr(getattr(model, "config", None), "tie_word_embeddings", False)
        ) or bool(getattr(model, "_tied_weights_keys", None))
        if all_tied is None and declares_tie:
            warnings.warn(
                "This model declares tied weights but has no model.all_tied_weights_keys, so the "
                "exported checkpoint may keep duplicate copies of the tied weights."
            )
        # Drop any self-entry (alias == canonical): HF should not emit one, but a target==source
        # pair would schedule the kept canonical for deletion, so filter it out defensively.
        self.alias_to_canonical: dict[str, str] = {
            alias: canonical for alias, canonical in (all_tied or {}).items() if alias != canonical
        }
        self.canonical_names: set[str] = set(self.alias_to_canonical.values())

    def group_key(self, param_full_name: str) -> str | None:
        """Canonical group key for a parameter name, or ``None`` if untied.

        Both sides of a tie return the same key, so it does not matter which side export
        visits first.
        """
        if param_full_name in self.alias_to_canonical:
            return self.alias_to_canonical[param_full_name]
        if param_full_name in self.canonical_names:
            return param_full_name
        return None

    def container_group_key(self, container_name: str, first_proj_attr: str) -> str | None:
        """Group key for a fused-experts container, or ``None`` if untied.

        The tie lives on the container's 3-D projection (e.g. ``…experts.gate_up_proj``);
        stripping that suffix gives one key shared by all the container's projections.
        """
        gk = self.group_key(f"{container_name}.{first_proj_attr}")
        if gk is None:
            return None
        return gk.removesuffix(f".{first_proj_attr}")
