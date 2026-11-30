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

import contextlib
import hashlib
import os
import re
from functools import cache, partial
from typing import Any

import torch
from megatron.bridge import AutoBridge
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.models.hf_pretrained.utils import is_safe_repo
from megatron.bridge.models.hybrid.hybrid_provider import (
    HybridModelProvider,
    transformer_engine_hybrid_stack_spec,
)
from megatron.bridge.training.checkpointing import _load_model_weights_from_checkpoint
from megatron.bridge.training.state import TrainState
from megatron.bridge.training.utils.checkpoint_utils import (
    TRACKER_PREFIX,
    checkpoint_exists,
    file_exists,
    get_checkpoint_name,
    get_checkpoint_tracker_filename,
    get_checkpoint_train_state_filename,
    is_checkpoint_iteration_directory,
)
from megatron.bridge.utils.instantiate_utils import register_allowed_target_prefix
from megatron.core import dist_checkpointing
from megatron.core.models.gpt import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.msc_utils import MultiStorageClientFeature
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.utils import unwrap_model
from torch.distributed.checkpoint import FileSystemReader
from transformers import AutoConfig, AutoTokenizer

import modelopt.torch.utils.distributed as dist
from modelopt.torch.export.plugins.mcore_common import all_mcore_hf_export_mapping
from modelopt.torch.opt.plugins.mcore_dist_checkpointing import (
    _converted_alike,
    _forget_checkpoint_layout,
    _pinned_module_keys,
    _read_checkpoint_layout,
    forget_megatron_checkpoint_layout,
    restore_sharded_modelopt_state,
)
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.utils import print_rank_0, warn_rank_0
from modelopt.torch.utils.plugins.megatron_layer_specs import (
    hybrid_stack_spec_grouped_mlp,
    hybrid_stack_spec_sequential_mlp,
    te_hybrid_stack_spec_sequential_mlp,
)

# ``set_moe_expert_layout`` records ModelOpt factories in hybrid checkpoints' ``run_config.yaml``,
# and rebuilding that config resolves these targets against this allowlist. Only a process that
# imports this module registers it, so such a checkpoint must be
# converted through a ModelOpt entrypoint, not stock ``scripts/conversion/convert.sh``. The prefix
# covers all of ``modelopt`` rather than one module, which assumes a ``run_config.yaml`` is trusted
# input -- it comes from a checkpoint the caller is already choosing to load.
register_allowed_target_prefix("modelopt.")

__all__ = [
    "forget_megatron_checkpoint_layout",
    "get_language_model",
    "is_vlm_config",
    "load_mbridge_model_from_hf",
    "load_modelopt_megatron_checkpoint",
    "megatron_checkpoint_has_ggml_pins",
    "megatron_checkpoint_has_modelopt_state",
    "megatron_checkpoint_modes",
    "megatron_resume_checkpoint",
    "read_megatron_checkpoint_layout",
    "resolve_megatron_checkpoint",
    "set_moe_expert_layout",
    "use_moe_grouped_gemm",
]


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
) -> bool:
    """Pick the MoE expert layout: grouped GEMM unless that would not be HF-exportable.

    Grouped GEMM calibrates faster, but only architectures with an ``experts.linear_fc1`` export
    rule can be converted to HuggingFace from it. Every script that builds the model must agree,
    since the layout is baked into the Megatron checkpoint -- hence a pure function of the config.
    """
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
    architectures = getattr(config, "architectures", None) or [""]
    exportable = "experts.linear_fc1" in all_mcore_hf_export_mapping.get(architectures[0], {})
    if not exportable:
        warn_rank_0(
            f"{architectures[0]} has no export rule for fused (grouped GEMM) MoE experts; "
            "building them as SequentialMLP so the checkpoint stays exportable."
        )
    return exportable


def set_moe_expert_layout(provider, moe_grouped_gemm: bool) -> None:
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
    if isinstance(provider, HybridModelProvider):
        factory = provider.hybrid_stack_spec
        if isinstance(factory, partial) and factory.func in (
            hybrid_stack_spec_grouped_mlp,
            hybrid_stack_spec_sequential_mlp,
        ):
            factory = factory.args[0] if factory.args else factory.keywords["stack_spec_factory"]
        if factory is hybrid_stack_spec:
            factory = None
        if factory is not None and factory not in (
            transformer_engine_hybrid_stack_spec,
            te_hybrid_stack_spec_sequential_mlp,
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
    moe_grouped_gemm: bool = True,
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
        moe_grouped_gemm: Whether to use grouped GEMM for MoE.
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

    provider = bridge.to_megatron_provider(load_weights=load_weights)
    if provider_overrides:
        for key, value in provider_overrides.items():
            assert hasattr(provider, key), f"{type(provider)} does not have attribute {key}"
            setattr(provider, key, value)

    set_moe_expert_layout(provider, moe_grouped_gemm)
    provider.finalize()
    if init_model_parallel:
        provider.initialize_model_parallel(seed=0)

    model = provider.provide_distributed_model(wrap_with_ddp=False)
    assert len(model) == 1
    unwrapped_model = unwrap_model(model[0])
    # The optimization target is the inner GPTModel/HybridModel, but callers get the full
    # wrapper back so they can save the whole VLM.
    language_model, _ = get_language_model(unwrapped_model)
    assert isinstance(language_model, GPTModel | HybridModel), (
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


def _local_checkpoint_keys(checkpoint_path: str) -> list[str]:
    """Tensor names in a Megatron distributed checkpoint, as this rank reads them."""
    return sorted(FileSystemReader(checkpoint_path).read_metadata().state_dict_metadata)


def _checkpoint_keys(checkpoint_path: str) -> list[str]:
    """Tensor names in a Megatron distributed checkpoint, the same on every rank.

    Collective: a rank that can't read them, or reads others (by a digest of them), raises on every
    rank, so every rank branches on the same names.
    """
    keys: list[list[str]] = []

    def digest() -> str:
        keys.append(_local_checkpoint_keys(checkpoint_path))
        return hashlib.sha256("\n".join(keys[0]).encode()).hexdigest()

    _alike(f"Reading {checkpoint_path}'s tensor names", digest)
    return keys[0]


def _language_model_only(model: list[MegatronModule], checkpoint_keys: list[str]) -> bool:
    """Whether a VLM ``model``'s checkpoint (of ``checkpoint_keys``) holds its language model only."""
    # ``distill.py`` distills a VLM's language model only. Keyed off the same ``language_model.``
    # prefix ``get_language_model`` navigates, so a renamed vision tower cannot make a full-VLM
    # checkpoint look language-model-only.
    return any(get_language_model(m)[1] for m in unwrap_model(model)) and not any(
        key.startswith("language_model.") for key in checkpoint_keys
    )


def _alike(label: str, fn):
    """``fn()``, which must be the same on every rank: one that differs raises on all.

    Each rank resolves checkpoints from its own file system view (e.g. a tracker file one rank
    can't see yet), so a rank that differs would branch alone into, or out of, the collectives that
    follow.
    """

    def alike(values):
        if any(value != values[0] for value in values):
            raise ValueError(f"{label}: the ranks disagree.")
        return values[0]

    return dist.all_reduce(label, fn, combine=alike)


# Megatron-Bridge's _get_modelopt_checkpoint_path all-reduces the tracker it reads, so it can't run
# inside an agreement; ModelOpt selects rank-locally (TODO: OMNIML-6311, upstream it to Bridge).
def _tracker(megatron_path: str) -> tuple[int, bool]:
    """``(iteration, release)`` of the tracker at ``megatron_path``, read by this rank alone.

    As Megatron-Bridge parses it (``-1`` without one), but without its collectives: it reads
    ``latest_train_state.pt`` on rank 0 and broadcasts it, and all-reduces a legacy iteration.
    """
    load: Any = torch.load
    open_file: Any = open
    if MultiStorageClientFeature.is_enabled():
        msc = MultiStorageClientFeature.import_package()
        load, open_file = msc.torch.load, msc.open
    train_state = get_checkpoint_train_state_filename(megatron_path, prefix=TRACKER_PREFIX)
    if file_exists(train_state):
        state = TrainState()
        state.load_state_dict(load(train_state, map_location="cpu", weights_only=True))
        return state.step, False
    legacy = get_checkpoint_tracker_filename(megatron_path)
    if not file_exists(legacy):
        return -1, False
    with open_file(legacy) as f:
        text = f.read().strip()
    if text == "release":
        return 0, True
    if not text.isdigit() or int(text) <= 0:
        raise ValueError(f"{legacy} holds no checkpoint iteration: {text!r}.")
    return int(text), False


def _local_checkpoint_path(megatron_path: str, ckpt_step: int | None = None) -> str:
    """Megatron-Bridge's ``_get_modelopt_checkpoint_path``, from this rank's own reads only."""
    if (
        not megatron_path
        or not os.path.isdir(megatron_path)
        or is_checkpoint_iteration_directory(megatron_path)
    ):
        return megatron_path
    if ckpt_step is not None:
        path = get_checkpoint_name(megatron_path, ckpt_step, release=False)
        if not file_exists(path):
            raise FileNotFoundError(f"ckpt_step={ckpt_step}: {path} does not exist.")
        return path
    iteration, release = _tracker(megatron_path)
    if iteration >= 0 or release:
        return get_checkpoint_name(megatron_path, iteration, release)
    # No tracker: the iter_* directory with the latest iteration, else the root.
    latest, folder = -1, None
    with contextlib.suppress(OSError):
        # Sorted: ranks break a tie alike (Megatron-Bridge takes the first one it lists).
        for name in sorted(os.listdir(megatron_path)):
            if name.startswith("iter_") and os.path.isdir(os.path.join(megatron_path, name)):
                with contextlib.suppress(Exception):
                    state = dist_checkpointing.load_common_state_dict(
                        os.path.join(megatron_path, name)
                    )
                    if state is not None and state.get("iteration", 0) > latest:
                        latest, folder = state.get("iteration", 0), name
    return os.path.join(megatron_path, folder) if folder else megatron_path


def _resolved_alike(label: str, megatron_path: str, ckpt_step: int | None = None) -> str:
    """The checkpoint Megatron-Bridge resumes at ``megatron_path``, resolved once, alike on every rank.

    Each rank resolves it from its own reads of the tracker (no collective), and the ranks agree on
    the result: one that can't read or parse the tracker, or resolves another checkpoint, raises on
    every rank. Every later step takes this path, rather than resolving the (mutable) tracker again.
    """
    return _alike(label, lambda: _local_checkpoint_path(megatron_path, ckpt_step))


def _modelopt_modes_at(checkpoint_path: str) -> list[str]:
    """The ModelOpt modes saved with resolved ``checkpoint_path`` (none without ModelOpt state)."""
    modelopt_state = os.path.join(checkpoint_path, "modelopt_state")
    if not os.path.isdir(modelopt_state):
        return []
    modes = dist_checkpointing.load_common_state_dict(modelopt_state)["modelopt_state_dict"]
    return [mode[0] for mode in modes]


def _has_modelopt_state_at(checkpoint_path: str) -> bool:
    """Megatron-Bridge's ``has_modelopt_state`` for an already resolved ``checkpoint_path``."""
    return any(mode != "kd_loss" for mode in _modelopt_modes_at(checkpoint_path))


def resolve_megatron_checkpoint(megatron_path: str, ckpt_step: int | None = None) -> str:
    """The checkpoint (e.g. ``iter_*``) Megatron-Bridge selects at ``megatron_path``, alike on every rank.

    Resolved once: pass it, rather than ``megatron_path``, to every later step, so none reads the
    tracker again. Collective, but runs none of Megatron-Bridge's tracker collectives.
    """
    return _resolved_alike(f"Which checkpoint at {megatron_path} to load", megatron_path, ckpt_step)


def megatron_checkpoint_has_modelopt_state(checkpoint_path: str) -> bool:
    """Whether resolved ``checkpoint_path`` has ModelOpt state to restore, alike on every rank."""
    return _alike(
        f"Whether {checkpoint_path} has ModelOpt state",
        lambda: _has_modelopt_state_at(checkpoint_path),
    )


def megatron_checkpoint_modes(checkpoint_path: str) -> list[str]:
    """The ModelOpt modes saved with resolved ``checkpoint_path``, alike on every rank (e.g. quantize)."""
    return _alike(
        f"{checkpoint_path}'s ModelOpt modes", lambda: _modelopt_modes_at(checkpoint_path)
    )


def megatron_checkpoint_has_ggml_pins(checkpoint_path: str) -> bool:
    """Whether resolved ``checkpoint_path`` saves GGML pins, alike on every rank.

    From the checkpoint-wide inventory of tensors only a module's layout reader loads (the registered
    owners), independent of any model.
    """
    return bool(_pinned_module_keys([], checkpoint_path, prefix=""))


def megatron_resume_checkpoint(megatron_path: str) -> str | None:
    """The checkpoint (``iter_*`` or ``release``) Megatron-Bridge resumes at ``megatron_path``.

    Agreed on every rank; None if there is none to resume. Read its layout with
    :func:`read_megatron_checkpoint_layout`. Give an ``iter_*`` one to Megatron-Bridge as the run's
    ``checkpoint.load``, which loads it as is: the resume and the layout read then take the same
    checkpoint even if the root's tracker moves on, or goes, in between. A ``release`` one can't be
    resumed that way (Megatron-Bridge loads a release as one, without optimizer, RNG or iteration,
    only when the root's tracker selects it, after the layout read), so the resume of a model with
    GGML pins from one isn't supported with this Megatron-Bridge version (OMNIML-6311).
    """
    if not _alike(
        f"Whether {megatron_path} has a checkpoint to resume",
        lambda: checkpoint_exists(megatron_path),
    ):
        return None
    path = _resolved_alike(f"Which checkpoint at {megatron_path} to resume", megatron_path)
    if not _alike(
        f"Whether {path} is a checkpoint to resume as is",
        lambda: is_checkpoint_iteration_directory(path),
    ):
        raise ValueError(f"{path} is no checkpoint of {megatron_path} that a resume can load.")
    return path


def read_megatron_checkpoint_layout(
    model: list[MegatronModule], megatron_path: str, ckpt_step: int | None = None
) -> None:
    """Have quantized ``model`` plan its next load in the layout of the checkpoint at ``megatron_path``.

    Megatron-Bridge's and Megatron-LM's own loaders skip ModelOpt's restore for a quantized model, so
    they plan its keys in the model's own layout. Call this immediately before such a load, e.g.
    Megatron-Bridge's resume from ``megatron_path`` (at ``ckpt_step``, as given to it): each module
    reads the checkpoint's layout from its extra state, restoring nothing. The layout stays until the
    next read or ``forget_megatron_checkpoint_layout`` (ModelOpt's loader forgets it after its load):
    no plan or load clears it, as either can stop on one rank only. Call
    ``forget_megatron_checkpoint_layout`` on every rank after the load; otherwise later saves keep the
    checkpoint's layout, alike on every rank (a 0.49.0rc0 checkpoint's thus loads at the TP size it
    was saved at). Does nothing if Megatron-Bridge wouldn't resume from ``megatron_path``.
    """
    # A pinned step names its iteration, which must exist: the (mutable) tracker isn't read again.
    if ckpt_step is None and not _alike(
        f"Whether {megatron_path} has a checkpoint to resume",
        lambda: checkpoint_exists(megatron_path),
    ):
        return
    checkpoint_path = _resolved_alike(
        f"Which checkpoint at {megatron_path} to read the layout of", megatron_path, ckpt_step
    )
    # Read on every rank, also where no VLM wrapper asks: the read is collective.
    if _language_model_only(model, _checkpoint_keys(checkpoint_path)):
        model = [get_language_model(m)[0] for m in unwrap_model(model)]
    _read_checkpoint_layout(unwrap_model(model), checkpoint_path, prefix="")


def load_modelopt_megatron_checkpoint(
    model: list[MegatronModule],
    megatron_path: str,
    restore_modelopt_state: bool = True,
    *,
    resolved: bool = False,
) -> list[MegatronModule]:
    """Load Megatron checkpoint weights (with modelopt_state).

    Args:
        model: The (pre-built) Megatron model to load the checkpoint into.
        megatron_path: Path to the quantized Megatron checkpoint (produced by ``quantize.py``)
        restore_modelopt_state: Whether to restore the ModelOpt state (e.g. quantizers) before loading
            weights. Set ``False`` to load weights only -- e.g. to reload a full-precision distilled
            student without reconstructing the ``kd_loss`` mode (which would require a teacher model).
        resolved: ``megatron_path`` is the exact checkpoint :func:`resolve_megatron_checkpoint`
            selected (e.g. the one a caller probed): it is loaded as is, not resolved again.

    Returns:
        The modules loaded into: ``.language_model`` for a language-model-only VLM checkpoint,
        otherwise the modules passed in. Callers that then move the ModelOpt state need this to
        know where it landed.
    """
    # _load_model_weights_from_checkpoint does not resolve the latest iter_* directory, so resolve it explicitly
    checkpoint_path = megatron_path if resolved else resolve_megatron_checkpoint(megatron_path)

    # ``distill.py`` distills a VLM's language model only: load such a checkpoint into it.
    checkpoint_keys = _checkpoint_keys(checkpoint_path)
    if _language_model_only(model, checkpoint_keys):
        print_rank_0("Language-model-only checkpoint: loading into the VLM's `.language_model`.")
        model = [get_language_model(m)[0] for m in unwrap_model(model)]

    # The expert layout is baked into the checkpoint and the two layouts use different key names,
    # so a model built with the other one would load its experts as random init: the load is
    # non-strict. Fires only when the layout is positively identified, so unknown naming is silent.
    grouped_re = re.compile(r"experts\.linear_fc[12]\.weight\d")
    ckpt_grouped = any(grouped_re.search(key) for key in checkpoint_keys)
    ckpt_sequential = any(".local_experts." in key for key in checkpoint_keys)
    param_names = [name for m in unwrap_model(model) for name, _ in m.named_parameters()]
    model_has_experts = any(".experts." in name for name in param_names)
    model_grouped = any(grouped_re.search(name) for name in param_names)
    if torch.distributed.is_initialized():
        # checkpoint_keys is global but named_parameters() is this PP stage only, so a stage
        # holding no MoE layer would otherwise raise on its own and hang the ranks that do not.
        flags = torch.tensor(
            [int(model_has_experts), int(model_grouped)],
            dtype=torch.int,
            device=torch.cuda.current_device(),
        )
        torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
        model_has_experts, model_grouped = bool(flags[0].item()), bool(flags[1].item())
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
    chunks = unwrap_model(model)
    # Megatron-Bridge's restore skips a converted model (e.g. sparsified, or loaded into before), so
    # every rank must take the same branch below: a mix raises on all.
    converted = _converted_alike(chunks[0])
    modules = [module for chunk in chunks for module in chunk.modules()]
    # Already quantized: its layout is read instead.
    quantized = converted and any(hasattr(m, "modelopt_read_checkpoint_layout") for m in modules)
    has_quantizers = any(isinstance(m, TensorQuantizer) for m in modules)
    if torch.distributed.is_initialized():
        # Per stage, as above: a stage without a quantized linear still joins its peers' read.
        flags = torch.tensor(
            [quantized, has_quantizers], dtype=torch.int, device=torch.cuda.current_device()
        )
        torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
        quantized, has_quantizers = map(bool, flags.tolist())
    if converted and not quantized and _pinned_module_keys(chunks, checkpoint_path, prefix=""):
        # No rank has a module that reads them (other quantizers aside), and no ModelOpt state
        # restores one into an already converted model: the (non-strict) weight load would drop them.
        raise RuntimeError(
            f"{megatron_path} holds GGML pins, but this model is already converted (e.g. sparsified) "
            "without quantized linears to load them into. Load the checkpoint into a model that "
            "isn't converted."
        )
    if quantized:
        _read_checkpoint_layout(chunks, checkpoint_path, prefix="")
    elif restore_modelopt_state:
        quantizer_tensors = any("_quantizer." in key for key in checkpoint_keys)
        if megatron_checkpoint_has_modelopt_state(checkpoint_path):
            if quantizer_tensors and converted and not has_quantizers:
                # Megatron-Bridge's restore skips it, so the loader would ignore the quantizer
                # tensors, as below.
                raise RuntimeError(
                    f"{megatron_path} holds quantizer tensors, but this model is already "
                    "converted (e.g. sparsified) without quantizers, so its ModelOpt state "
                    "can't be restored. Load the checkpoint into a model that isn't converted."
                )
            # ModelOpt's own restore: a rank that fails anywhere in it raises on every rank.
            restore_sharded_modelopt_state(chunks, checkpoint_path)
        elif quantizer_tensors:
            # The quantizers cannot be rebuilt without the state, and the loader ignores the
            # leftover amax tensors, so the model would silently load unquantized.
            raise RuntimeError(
                f"{megatron_path} holds quantizer tensors but no restorable ModelOpt state. "
                "The state was dropped when the checkpoint was written -- re-run the step that "
                "produced it."
            )
    # A rejected read keeps any layout read before it; once this call has selected one, the weight
    # load uses it, and every rank then forgets it, whatever failed: a save writes the model's own.
    try:
        _load_model_weights_from_checkpoint(checkpoint_path, model)
    finally:
        for chunk in chunks:
            _forget_checkpoint_layout(chunk)
    return model
