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
"""Megatron-Bridge plugins for using with Model-Optimizer."""

from __future__ import annotations

import re
from functools import cache, partial
from importlib import import_module
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import yaml
from megatron.bridge import AutoBridge
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import (
    ShardedObject,
    ShardedTensor,
    ShardedTensorFactory,
)
from megatron.core.dist_checkpointing.strategies.common import COMMON_STATE_FNAME
from megatron.core.dist_checkpointing.validation import StrictHandling
from megatron.core.models.gpt import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.utils import unwrap_model
from torch.distributed.checkpoint import FileSystemReader
from transformers import AutoConfig, AutoTokenizer

import modelopt.torch.utils.distributed as dist
from modelopt.torch.opt.plugins.mcore_dist_checkpointing import (
    _converted_alike,
    _forget_checkpoint_layout,
    _read_checkpoint_layout,
    _refuse_partly_restored,
    forget_megatron_checkpoint_layout,
    restore_sharded_modelopt_state,
)
from modelopt.torch.utils import print_rank_0, safe_load, warn_rank_0
from modelopt.torch.utils.plugins.megatron_layer_specs import (
    hybrid_stack_spec_grouped_mlp,
    hybrid_stack_spec_sequential_mlp,
    te_hybrid_stack_spec_sequential_mlp,
)

if TYPE_CHECKING:
    from megatron.bridge.models.gpt_provider import GPTModelProvider
    from megatron.core.transformer.module import MegatronModule

# Some standalone releases also expose builders. Keep their existing provider route.
_BUILDER_BRIDGE = not callable(getattr(AutoBridge, "to_megatron_provider", None))
_BRIDGE_NAMESPACE = "megatron.bridge" if _BUILDER_BRIDGE else "megatron.bridge.models"

if _BUILDER_BRIDGE:
    from megatron.bridge.conversion.checkpoint import resolve_checkpoint_path
    from megatron.bridge.models.common.hybrid.hybrid_builder import (
        get_default_hybrid_stack_spec,
        transformer_engine_hybrid_stack_spec,
    )
    from megatron.training.config.instantiate_utils import target_allowlist

    register_allowed_target_prefix = target_allowlist.add_prefix
else:
    from megatron.bridge.models.hybrid.hybrid_provider import (
        HybridModelProvider,
        transformer_engine_hybrid_stack_spec,
    )
    from megatron.bridge.training.checkpointing import _load_model_weights_from_checkpoint
    from megatron.bridge.training.post_training.checkpointing import (
        _get_modelopt_checkpoint_path,
        has_modelopt_state,
        load_modelopt_state,
    )
    from megatron.bridge.training.utils.checkpoint_utils import (
        get_checkpoint_name,
        is_checkpoint_iteration_directory,
    )
    from megatron.bridge.utils.instantiate_utils import (
        register_allowed_target_prefix as _standalone_register_allowed_target_prefix,
    )

    register_allowed_target_prefix = _standalone_register_allowed_target_prefix

is_safe_repo = import_module(f"{_BRIDGE_NAMESPACE}.hf_pretrained.utils").is_safe_repo

# ``set_moe_expert_layout`` records ModelOpt factories in hybrid checkpoints' ``run_config.yaml``,
# and rebuilding that config resolves these targets against this allowlist. Only a process that
# imports this module registers it, so such a checkpoint must be
# converted through a ModelOpt entrypoint, not stock ``scripts/conversion/convert.sh``. The prefix
# covers all of ``modelopt`` rather than one module, which assumes a ``run_config.yaml`` is trusted
# input -- it comes from a checkpoint the caller is already choosing to load.
register_allowed_target_prefix("modelopt.")

__all__ = [
    "bridge_module_name",
    "forget_megatron_checkpoint_layout",
    "get_language_model",
    "is_vlm_config",
    "load_mbridge_model_from_hf",
    "load_modelopt_megatron_checkpoint",
    "read_megatron_checkpoint_layout",
    "resolve_megatron_moe_layout",
    "resolve_modelopt_megatron_checkpoint",
    "set_moe_expert_layout",
    "use_moe_grouped_gemm",
]


def bridge_module_name(name: str) -> str:
    """Return a conversion/HF utility module in the installed Bridge namespace."""
    return f"{_BRIDGE_NAMESPACE}.{name}"


def get_language_model(model: MegatronModule) -> tuple[MegatronModule, bool]:
    """Return ``(language_model, is_vlm)``; VLM wrappers nest it under ``.language_model``.

    Must agree with :func:`is_vlm_config`, which answers the same question before the Megatron
    model exists, and with ``GPTModelExporter``, which repeats this because ``modelopt.torch.export``
    cannot import this module.
    """
    if isinstance(model, GPTModel | HybridModel):
        return model, False
    language_model = getattr(model, "language_model", None)
    return (model, False) if language_model is None else (language_model, True)


@cache
def _hf_config(hf_model_name_or_path: str, trust_remote_code: bool = False):
    """Cached ``AutoConfig`` for the helpers below; a script asks the same questions repeatedly.

    Shared, so treat the result as read-only.
    """
    return AutoConfig.from_pretrained(hf_model_name_or_path, trust_remote_code=trust_remote_code)


def is_vlm_config(hf_model_name_or_path: str, trust_remote_code: bool = False) -> bool:
    """Whether a HuggingFace checkpoint describes a VLM, from its config alone."""
    return hasattr(_hf_config(hf_model_name_or_path, trust_remote_code), "vision_config")


def use_moe_grouped_gemm(
    hf_model_name_or_path: str,
    trust_remote_code: bool = False,
    force_sequential: bool = False,
    *,
    checkpoint_layout: bool | None = None,
    quantized: bool = True,
    lora_target_modules: list[str] | None = None,
) -> bool | None:
    """Use the saved expert layout when known, otherwise choose one for HF export.

    Architectures without a ModelOpt export mapping rely on Megatron-Bridge for export.
    Return ``None`` to keep the provider's native layout and layer spec. Full-precision
    students can override the layout when Megatron saves interchangeable expert weights.
    """
    if not quantized:
        return not force_sequential and checkpoint_layout is not False
    if checkpoint_layout is not None:
        if force_sequential and checkpoint_layout:
            raise ValueError(
                "The checkpoint uses grouped MoE experts. Remove --no_moe_grouped_gemm."
            )
        return checkpoint_layout
    if force_sequential:
        return False
    config = _hf_config(hf_model_name_or_path, trust_remote_code)
    text_config = getattr(config, "text_config", config)
    is_moe = any(
        getattr(text_config, name, None)
        for name in ("num_experts", "num_local_experts", "n_routed_experts")
    )
    if not is_moe:
        return True  # ignored for dense models
    from modelopt.torch.export.plugins.mcore_common import all_mcore_hf_export_mapping

    architectures = getattr(config, "architectures", None) or [""]
    mapping = all_mcore_hf_export_mapping.get(architectures[0])
    if mapping is None:
        # Grouped experts have no single weight for LoRA. Before the model exists,
        # a wildcard in the final component could match a routed projection.
        for target in lora_target_modules or ():
            leaf = target.rsplit(".", 1)[-1]
            if leaf in ("linear_fc1", "linear_fc2") or any(c in leaf for c in "*?[]"):
                return False
        return None
    exportable = "experts.linear_fc1" in mapping
    if not exportable:
        warn_rank_0(
            f"{architectures[0]} has no export rule for fused (grouped GEMM) MoE experts; "
            "building them as SequentialMLP so the checkpoint stays exportable."
        )
    return exportable


def set_moe_expert_layout(provider, moe_grouped_gemm: bool | None) -> None:
    """Apply the MoE expert layout to a provider, hybrid stack spec included.

    Set ``moe_grouped_gemm`` on the provider (the bridge's native, possibly custom/hybrid spec
    reads it at build time) rather than replacing the whole layer spec -- overwriting it would
    drop custom layers (e.g. Qwen3.5's GatedDeltaNet or Gemma3's custom spec). A hybrid provider
    additionally needs its stack spec updated, since the native one pins ``TEGroupedMLP``.
    Generic stacks use named factories for each layout. Custom factories, accepting either no
    arguments or the provider, are wrapped to validate grouped experts or replace only the
    experts with SequentialMLP. A custom factory fixed to SequentialMLP cannot select grouped GEMM.

    Assign a *factory function*, never a built ``ModuleSpec``: the provider is serialized into
    every checkpoint's ``run_config.yaml``, and Megatron-LM's YAML writer drops the fields of a
    dataclass nested inside a ``functools.partial`` keyword, which is how a stack spec holds
    ``MLPSubmodules`` / ``MoESubmodules``. Such a checkpoint cannot be reloaded or exported. The
    provider calls the factory at build time, so behavior is unchanged.
    """
    if moe_grouped_gemm is None:
        return
    is_hybrid = (
        hasattr(provider, "hybrid_stack_spec")
        if _BUILDER_BRIDGE
        else isinstance(provider, HybridModelProvider)
    )
    if is_hybrid:
        factory = provider.hybrid_stack_spec
        if _BUILDER_BRIDGE and factory is None:
            factory = get_default_hybrid_stack_spec
        if isinstance(factory, partial) and factory.func in (
            hybrid_stack_spec_grouped_mlp,
            hybrid_stack_spec_sequential_mlp,
        ):
            factory = factory.args[0] if factory.args else factory.keywords["stack_spec_factory"]
        if not _BUILDER_BRIDGE and factory is hybrid_stack_spec:
            factory = None
        if factory is not None and (
            _BUILDER_BRIDGE
            or factory
            not in (
                transformer_engine_hybrid_stack_spec,
                te_hybrid_stack_spec_sequential_mlp,
            )
        ):
            if isinstance(factory, ModuleSpec) or not callable(factory):
                raise ValueError("A custom hybrid stack must be a serializable factory function")
            provider.hybrid_stack_spec = partial(
                hybrid_stack_spec_grouped_mlp
                if moe_grouped_gemm
                else hybrid_stack_spec_sequential_mlp,
                factory,
            )
            provider.moe_grouped_gemm = moe_grouped_gemm
            return
        # The grouped-GEMM factory is Megatron-Bridge's, and returns Megatron-Core's
        # ``hybrid_stack_spec`` unchanged -- the layer composition is identical either way. It is
        # named from the bridge so stock tooling resolves the target without importing ModelOpt.
        provider.hybrid_stack_spec = (
            transformer_engine_hybrid_stack_spec
            if moe_grouped_gemm
            else te_hybrid_stack_spec_sequential_mlp
        )
        provider.moe_grouped_gemm = moe_grouped_gemm
    elif (provider.num_moe_experts or 0) > 0:
        provider.moe_grouped_gemm = moe_grouped_gemm


def load_mbridge_model_from_hf(
    *,
    hf_model_name_or_path: str,
    trust_remote_code: bool = False,
    provider_overrides: dict[str, Any] | None = None,
    init_model_parallel: bool = True,
    moe_grouped_gemm: bool | None = True,
    load_weights: bool = True,
) -> tuple[
    AutoBridge,
    GPTModelProvider | HybridModelProvider,
    list[MegatronModule],
    MegatronModule,
    AutoTokenizer,
]:
    """Load a Megatron-Bridge model from HF.

    Args:
        hf_model_name_or_path: The name or path of the HF model.
        trust_remote_code: Whether to trust remote code.
        provider_overrides: Overrides for the provider.
        init_model_parallel: Whether to initialize model parallel.
        moe_grouped_gemm: Whether to use grouped GEMM for MoE. ``None`` keeps the provider default.
        load_weights: Whether to load the HF weights into the model. Set to ``False`` when the
            weights will be loaded from a Megatron checkpoint instead (e.g. for export), in which
            case only the model structure (with the correct layer spec) is built.

    Returns:
        A tuple of (bridge, provider, model, unwrapped_model, tokenizer).
    """
    print_rank_0(f"Loading Megatron-Bridge model from HF: {hf_model_name_or_path}")
    trust_remote_code = is_safe_repo(
        trust_remote_code=trust_remote_code,
        hf_path=hf_model_name_or_path,
    )
    bridge = AutoBridge.from_hf_pretrained(
        hf_model_name_or_path, trust_remote_code=trust_remote_code
    )

    provider = (
        bridge.get_model_config()
        if _BUILDER_BRIDGE
        else bridge.to_megatron_provider(load_weights=load_weights)
    )
    if provider_overrides:
        for key, value in provider_overrides.items():
            if not hasattr(provider, key):
                raise ValueError(f"{type(provider).__name__} has no model override {key!r}.")
            setattr(provider, key, value)

    set_moe_expert_layout(provider, moe_grouped_gemm)
    if _BUILDER_BRIDGE:
        if getattr(provider, "virtual_pipeline_model_parallel_size", None) not in (None, 1):
            raise ValueError("ModelOpt does not support virtual pipeline chunks.")
        if not init_model_parallel and not parallel_state.is_initialized():
            raise ValueError(
                "Model-parallel groups must already exist when initialization is disabled."
            )
        provider.transformer.perform_initialization = False
        model = bridge.get_model(provider, load_weights=load_weights, wrap_with_ddp=False)
    else:
        provider.finalize()
        if init_model_parallel:
            provider.initialize_model_parallel(seed=0)
        model = provider.provide_distributed_model(wrap_with_ddp=False)
    assert len(model) == 1
    unwrapped_model = unwrap_model(model[0])
    # The optimization target is the inner GPTModel/HybridModel, but callers get the full
    # wrapper back so they can save the whole VLM.
    language_model, _ = get_language_model(unwrapped_model)
    assert isinstance(language_model, GPTModel | HybridModel) or (
        _BUILDER_BRIDGE and callable(getattr(language_model, "sharded_state_dict", None))
    ), (
        f"Expected a GPTModel/HybridModel (optionally wrapped as `.language_model`), "
        f"got {type(unwrapped_model)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        hf_model_name_or_path, trust_remote_code=trust_remote_code
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # better for calibration

    return bridge, provider, model, unwrapped_model, tokenizer


def _checkpoint_keys(checkpoint_path: str) -> list[str]:
    """Tensor names in a Megatron distributed checkpoint."""
    return list(FileSystemReader(checkpoint_path).read_metadata().state_dict_metadata)


_GROUPED_EXPERTS = re.compile(r"experts\.linear_fc[12]\.weight\d")


def _checkpoint_holds(model, megatron_path: str) -> tuple[str, tuple[bool, bool, bool, bool]]:
    """The checkpoint at ``megatron_path`` (its latest ``iter_*``, unless one), and what it holds.

    That is, whether it holds ``model``'s language model only, grouped experts, sequential experts
    and quantizer tensors. Agreed on: a rank that resolves another checkpoint, reads other keys there
    (e.g. another node's local copy), or fails, makes every rank raise, so none takes another branch
    or waits in a later collective.
    """

    def alike(found: list) -> Any:
        if len(set(found)) > 1:
            raise ValueError(f"Ranks see {megatron_path} as different checkpoints {set(found)}.")
        return found[0]

    # E.g. one rank resolving a newer iteration as it's published.
    checkpoint_path = dist.all_reduce(
        f"Which checkpoint {megatron_path} is",
        lambda: (
            str(resolve_checkpoint_path(megatron_path).resolve())
            if _BUILDER_BRIDGE
            else _get_modelopt_checkpoint_path(megatron_path)
        ),
        combine=alike,
    )

    def holds() -> tuple[bool, bool, bool, bool]:
        keys = _checkpoint_keys(checkpoint_path)
        grouped = any(_GROUPED_EXPERTS.search(key) for key in keys)
        sequential = any(".local_experts." in key for key in keys)
        # Megatron can save both layouts under the same experts.experts.<id> keys.
        # Use the provider setting only as a pre-build hint, and only for MoE checkpoints.
        if model is None and not (grouped or sequential) and any(".experts." in k for k in keys):
            config_path = Path(checkpoint_path) / "run_config.yaml"
            if config_path.is_file():
                config = yaml.safe_load(config_path.read_text()).get("model") or {}
                layout = (config.get("transformer") or config).get("moe_grouped_gemm")
                grouped, sequential = layout is True, layout is False
        return (
            model is not None and _language_model_only(model, keys),
            grouped,
            sequential,
            any("_quantizer." in key for key in keys),
        )

    return checkpoint_path, dist.all_reduce(f"What {checkpoint_path} holds", holds, combine=alike)


def resolve_megatron_moe_layout(megatron_path: str) -> tuple[str, bool | None]:
    """Pin the iteration to load and identify its expert layout before building the model."""
    path, (_, grouped, sequential, _) = _checkpoint_holds(None, megatron_path)
    if grouped and sequential:
        raise ValueError(f"{path} contains both grouped and sequential MoE experts.")
    return path, grouped if grouped or sequential else None


def resolve_modelopt_megatron_checkpoint(
    model: list[MegatronModule], megatron_path: str
) -> tuple[str, bool]:
    """The iteration a load of ``megatron_path`` takes, and whether it holds a language model only.

    That is, only the VLM ``model``'s language model, e.g. a QAD checkpoint from ``distill.py``.
    Agreed on every rank; reads checkpoint metadata only. Pass the returned iteration directory to
    :func:`load_modelopt_megatron_checkpoint`, so a newer iteration published in between can't be
    loaded instead of the one inspected here.
    """
    checkpoint_path, (language_model_only, *_) = _checkpoint_holds(model, megatron_path)
    return checkpoint_path, language_model_only


def _language_model_only(model: list[MegatronModule], checkpoint_keys: list[str]) -> bool:
    """Whether a VLM ``model``'s checkpoint (of ``checkpoint_keys``) holds its language model only."""
    # ``distill.py`` distills a VLM's language model only, so its checkpoint holds the language
    # model at the root and must be loaded into ``.language_model``, not the full VLM wrapper.
    # Keyed off the same ``language_model.`` prefix ``get_language_model`` navigates, so a renamed
    # vision tower cannot make a full-VLM checkpoint look language-model-only.
    return any(get_language_model(m)[1] for m in unwrap_model(model)) and not any(
        key.startswith("language_model.") for key in checkpoint_keys
    )


def read_megatron_checkpoint_layout(
    model: list[MegatronModule], megatron_path: str, ckpt_step: int | None = None
) -> None:
    """Have quantized ``model`` plan its next load in the layout of the checkpoint at ``megatron_path``.

    Megatron-Bridge's and Megatron-LM's own loaders skip ModelOpt's restore for a quantized model, so
    they plan its keys in the model's own layout. Call this immediately before such a load, with the
    exact checkpoint the load takes: its ``iter_*`` directory, or its root with the ``ckpt_step`` the
    load also gets. Each module reads the checkpoint's layout from its extra state, restoring
    nothing. The layout stays until the next read or ``forget_megatron_checkpoint_layout``: no plan
    or load clears it, as either can stop on one rank only. Call ``forget_megatron_checkpoint_layout``
    on every rank after the load; otherwise later saves keep the checkpoint's layout.
    """
    _refuse_partly_restored(unwrap_model(model), equal_chunk_count=True)
    path = megatron_path
    if ckpt_step is not None:
        path = (
            str(Path(megatron_path) / f"iter_{ckpt_step:07d}")
            if _BUILDER_BRIDGE
            else get_checkpoint_name(megatron_path, ckpt_step)
        )

    def is_checkpoint() -> list[bool]:
        return [
            dist_checkpointing.check_is_distributed_checkpoint(path)
            if _BUILDER_BRIDGE
            else is_checkpoint_iteration_directory(path)
        ]

    def alike(found: list[list[bool]]) -> list[bool]:
        if len({f[0] for f in found}) > 1:
            raise ValueError(f"Some ranks see a checkpoint at {path}, others don't.")
        return found[0]

    if not dist.all_reduce(f"Whether {path} is a checkpoint", is_checkpoint, combine=alike)[0]:
        raise ValueError(
            f"{path} is no checkpoint directory: pass the exact checkpoint the load takes (e.g. its "
            "iter_* directory), or its root with ckpt_step."
        )
    if _checkpoint_holds(model, path)[1][0]:
        model = [get_language_model(m)[0] for m in unwrap_model(model)]
    metadata = None
    if _BUILDER_BRIDGE:
        with dist.fail_together("Read native checkpoint content metadata"):
            common = dist_checkpointing.load_common_state_dict(path)
            metadata = dist_checkpointing.load_content_metadata(preloaded_state_dict=common)
    _read_checkpoint_layout(unwrap_model(model), path, prefix="", metadata=metadata)


def _restorable_modelopt_state(checkpoint_path: str) -> bool:
    if not _BUILDER_BRIDGE:
        return has_modelopt_state(checkpoint_path)
    path = Path(checkpoint_path) / "modelopt_state"
    if not path.is_dir():
        return False
    legacy = path / COMMON_STATE_FNAME
    state = (
        safe_load(legacy)
        if legacy.is_file()
        else dist_checkpointing.load_common_state_dict(str(path))
    )
    return any(mode != "kd_loss" for mode, _ in state.get("modelopt_state_dict", []))


def load_modelopt_megatron_checkpoint(
    model: list[MegatronModule],
    megatron_path: str,
    restore_modelopt_state: bool = True,
    *,
    preserve_checkpoint_dtype: bool = False,
) -> list[MegatronModule]:
    """Load Megatron checkpoint weights (with modelopt_state).

    Args:
        model: The (pre-built) Megatron model to load the checkpoint into.
        megatron_path: Path to the quantized Megatron checkpoint (produced by ``quantize.py``)
        restore_modelopt_state: Whether to restore the ModelOpt state (e.g. quantizers) before loading
            weights. Set ``False`` to load weights only -- e.g. to reload a full-precision distilled
            student without reconstructing the ``kd_loss`` mode (which would require a teacher model).
        preserve_checkpoint_dtype: Match floating-point destination storage to the checkpoint
            before loading weights and retain saved FP32 tensors through mixed-precision wrapping.

    Returns:
        The modules loaded into: ``.language_model`` for a language-model-only VLM checkpoint,
        otherwise the modules passed in. Callers that then move the ModelOpt state need this to
        know where it landed.
    """
    _refuse_partly_restored(unwrap_model(model), equal_chunk_count=True)
    # _load_model_weights_from_checkpoint does not resolve the latest iter_* directory, so resolve it explicitly
    checkpoint_path, (language_model_only, ckpt_grouped, ckpt_sequential, ckpt_quantized) = (
        _checkpoint_holds(model, megatron_path)
    )
    if language_model_only:
        print_rank_0("Language-model-only checkpoint: loading into the VLM's `.language_model`.")
        model = [get_language_model(m)[0] for m in unwrap_model(model)]

    # The expert layout is baked into the checkpoint and the two layouts use different key names,
    # so a model built with the other one would load its experts as random init: the load is
    # non-strict. Fires only when the layout is positively identified, so unknown naming is silent.
    param_names = [name for m in unwrap_model(model) for name, _ in m.named_parameters()]
    model_has_experts = any(".experts." in name for name in param_names)
    model_grouped = any(_GROUPED_EXPERTS.search(name) for name in param_names)

    def combine_load_options(values: list[tuple[bool, bool, bool]]) -> tuple[bool, bool, bool]:
        has_experts, grouped, preserve_dtype = zip(*values)
        if len(set(preserve_dtype)) != 1:
            raise ValueError("preserve_checkpoint_dtype must agree across all ranks.")
        return any(has_experts), any(grouped), preserve_dtype[0]

    model_has_experts, model_grouped, preserve_checkpoint_dtype = dist.all_reduce(
        "Checkpoint load options and built expert layout",
        lambda: (model_has_experts, model_grouped, preserve_checkpoint_dtype),
        combine=combine_load_options,
    )
    if model_has_experts and (
        (ckpt_grouped and not model_grouped) or (ckpt_sequential and model_grouped)
    ):
        raise ValueError(
            f"{megatron_path} stores MoE experts as "
            f"{'grouped GEMM (TEGroupedMLP)' if ckpt_grouped else 'SequentialMLP'} but the model "
            f"was built as {'grouped GEMM' if model_grouped else 'SequentialMLP'}; the expert "
            "weights would load as random init. Rebuild with the matching layout "
            "(--no_moe_grouped_gemm toggles it)."
        )

    # Restore the ModelOpt state before loading weights.
    # From the iter_* directory resolved above, whose weights load.
    chunks = unwrap_model(model)
    converted = _converted_alike(chunks[0])
    metadata = None
    if _BUILDER_BRIDGE:
        with dist.fail_together("Read native checkpoint content metadata"):
            common = dist_checkpointing.load_common_state_dict(checkpoint_path)
            metadata = dist_checkpointing.load_content_metadata(preloaded_state_dict=common)
    if restore_modelopt_state:

        def alike(found: list[bool]) -> bool:
            if len(set(found)) > 1:
                raise ValueError(
                    f"Some ranks see ModelOpt state in {checkpoint_path}, others don't."
                )
            return found[0]

        # Agreed on, in the iteration whose weights load, so no rank restores while another raises.
        if dist.all_reduce(
            f"Whether {checkpoint_path} has ModelOpt state",
            lambda: _restorable_modelopt_state(checkpoint_path),
            combine=alike,
        ):
            if _BUILDER_BRIDGE:
                restore_sharded_modelopt_state(chunks, checkpoint_path, metadata=metadata)
            else:
                load_modelopt_state(model, checkpoint_path)
        elif ckpt_quantized:
            # The quantizers cannot be rebuilt without the state, and the loader ignores the
            # leftover amax tensors, so the model would silently load unquantized.
            raise RuntimeError(
                f"{megatron_path} holds quantizer tensors but no restorable ModelOpt state. "
                "The state was dropped when the checkpoint was written -- re-run the step that "
                "produced it."
            )
    elif _BUILDER_BRIDGE and ckpt_quantized and not converted:
        raise RuntimeError("Restore ModelOpt state before loading quantizer tensors.")
    if converted:
        # Megatron-Bridge's restore skips an already converted model: its modules only read how this
        # checkpoint laid out their state (e.g. a gated linear_fc1's per-row state at another TP),
        # once the checks above passed, so a rejected load leaves the layout read before.
        _read_checkpoint_layout(chunks, checkpoint_path, prefix="", metadata=metadata)
    # Every rank then forgets the layout it read, whatever failed: a save writes the model's own.
    try:
        if preserve_checkpoint_dtype:
            with dist.fail_together("Restore checkpoint tensor dtypes"):
                load_metadata = (
                    metadata
                    if _BUILDER_BRIDGE
                    else dist_checkpointing.load_content_metadata(checkpoint_path)
                )
                restore_metadata = dict(load_metadata or {})
                restore_metadata["dp_cp_group"] = parallel_state.get_data_parallel_group(
                    with_context_parallel=True
                )
                _restore_checkpoint_dtypes(chunks, checkpoint_path, restore_metadata)
        if _BUILDER_BRIDGE:
            # The standard model/modelN envelope, using the same checkpoint metadata.
            with dist.fail_together("Plan native model tensors"):
                metadata = dict(metadata or {})
                metadata["dp_cp_group"] = parallel_state.get_data_parallel_group(
                    with_context_parallel=True
                )
                template = {}
                saved = None
                for index, chunk in enumerate(chunks):
                    state = chunk.sharded_state_dict(metadata=metadata)
                    for name, module in chunk.named_modules(remove_duplicate=False):
                        optional = getattr(module, "modelopt_extra_state_is_optional", None)
                        key = f"{name}._extra_state" if name else "_extra_state"
                        shard = state.get(key)
                        if isinstance(shard, ShardedObject) and callable(optional) and optional():
                            if saved is None:
                                saved = set(_checkpoint_keys(checkpoint_path))
                            if shard.unique_key not in saved:
                                # The module's load pre-hook supplies its legacy default.
                                state.pop(key)
                    template["model" if len(chunks) == 1 else f"model{index}"] = state
            loaded = dist_checkpointing.load(
                template, checkpoint_path, strict=StrictHandling.RAISE_UNEXPECTED
            )
            with dist.fail_together("Apply native model tensors"):
                for index, chunk in enumerate(chunks):
                    chunk.load_state_dict(
                        loaded["model" if len(chunks) == 1 else f"model{index}"], strict=True
                    )
        else:
            _load_model_weights_from_checkpoint(checkpoint_path, model)
    finally:
        for chunk in chunks:
            _forget_checkpoint_layout(chunk)
    return model


def _floating_storage_key(tensor: torch.Tensor | None) -> tuple[torch.device, int] | None:
    if tensor is None or tensor.is_meta or not tensor.is_floating_point() or not tensor.numel():
        return None
    return tensor.device, tensor.untyped_storage().data_ptr()


def _restore_checkpoint_dtypes(
    chunks: list[MegatronModule], checkpoint_path: str, metadata: dict[str, Any]
) -> None:
    saved = dist_checkpointing.load_tensors_metadata(checkpoint_path)
    targets = {}
    for chunk in chunks:
        for tensor in chain(chunk.parameters(), chunk.buffers()):
            if (storage := _floating_storage_key(tensor)) is not None:
                targets.setdefault(storage, {})[id(tensor)] = tensor

    dtypes = {}
    for chunk in chunks:
        for shard in nested_values(chunk.sharded_state_dict(metadata=metadata)):
            if not isinstance(shard, (ShardedTensor, ShardedTensorFactory)):
                continue
            storage = _floating_storage_key(shard.data)
            if storage not in targets:
                continue
            if shard.key in saved:
                keys = (shard.key,)
            elif isinstance(shard, ShardedTensorFactory):
                # Factories can save their pieces under different keys from the factory.
                keys = (
                    part.key
                    for part in nested_values([shard.build()])
                    if isinstance(part, ShardedTensor)
                )
            else:
                continue
            for key in keys:
                if key not in saved or not saved[key].dtype.is_floating_point:
                    continue
                dtype = saved[key].dtype
                if dtypes.setdefault(storage, dtype) != dtype:
                    raise ValueError(
                        f"Checkpoint saves shared tensor storage in different dtypes: {key}"
                    )

    for storage in dtypes:
        if len({tensor.dtype for tensor in targets[storage].values()}) != 1:
            raise ValueError(
                "Cannot restore a common checkpoint dtype for mixed-dtype storage views."
            )

    converted_count = 0
    for storage, dtype in dtypes.items():
        tensors = list(targets[storage].values())
        first = tensors[0]
        if first.dtype != dtype:
            converted_count += 1
            if len(tensors) == 1:
                first.data = first.data.to(dtype=dtype)
            else:
                # Convert shared storage once so tied parameters and local views stay aliased.
                size = first.untyped_storage().nbytes() // first.element_size()
                converted = first.data.as_strided((size,), (1,), 0).to(dtype=dtype)
                for tensor in tensors:
                    tensor.data = converted.as_strided(
                        tensor.shape, tensor.stride(), tensor.storage_offset()
                    )
        for tensor in tensors:
            tensor.keep_in_fp32 = dtype == torch.float32
    print_rank_0(
        f"Checkpoint dtype restore on rank 0 matched {len(dtypes)} local storages "
        f"({converted_count} converted, {sum(dtype == torch.float32 for dtype in dtypes.values())} "
        "marked to keep FP32)."
    )
