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

import re
from collections.abc import Callable
from functools import cache, partial
from typing import Any

import torch
import transformers
from megatron.bridge import AutoBridge
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.models.hf_pretrained.utils import is_safe_repo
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
from megatron.bridge.utils.instantiate_utils import register_allowed_target_prefix
from megatron.core import parallel_state
from megatron.core.models.gpt import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.utils import unwrap_model
from torch.distributed.checkpoint import FileSystemReader
from transformers import AutoConfig, AutoTokenizer, PretrainedConfig
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

import modelopt.torch.utils.distributed as dist
from modelopt.torch.export.plugins.mcore_common import all_mcore_hf_export_mapping
from modelopt.torch.models.hf import prefers_bundled_code
from modelopt.torch.opt.plugins.mcore_dist_checkpointing import (
    _converted_alike,
    _forget_checkpoint_layout,
    _read_checkpoint_layout,
    _refuse_partly_restored,
    forget_megatron_checkpoint_layout,
)
from modelopt.torch.quantization.hf_to_megatron import WeightCounterpart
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
    "read_megatron_checkpoint_layout",
    "resolve_modelopt_megatron_checkpoint",
    "set_moe_expert_layout",
    "use_moe_grouped_gemm",
    "weight_counterparts_from_bridge",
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


_WEIGHT_PARAM = re.compile(r"weight\d*")
_EXPERT_WEIGHT = re.compile(
    r"^(?P<moe>.+?)\.experts\.(?:local_experts\.(?P<local>\d+)\.|.*\.weight(?P<grouped>\d+)$)"
)


def weight_counterparts_from_bridge(
    bridge: AutoBridge, model: torch.nn.Module
) -> list[WeightCounterpart]:
    """Each weight of ``model`` that ``bridge`` converts from transformers parameters, with those.

    ``model`` is this rank's model as it is quantized. Each weight is looked up in the
    architecture's mapping registry under the name the bridge's export gives it, with
    pipeline-parallel layers and expert-parallel experts numbered globally, so every module the
    bridge converts is paired, in whatever layer container it sits (decoder, MTP, vision tower).
    The registry names checkpoint keys, each renamed to the parameter transformers loads it into.
    The result feeds :func:`~modelopt.torch.quantization.hf_to_megatron.quantizer_counterparts`.
    """
    # AutoBridge has no public accessor for the architecture's mapping registry.
    registry = bridge._model_bridge.mapping_registry()
    hf_pretrained = bridge.hf_pretrained
    rename = _transformers_names(
        hf_pretrained if isinstance(hf_pretrained, PretrainedConfig) else hf_pretrained.config
    )
    pipelined = (
        parallel_state.model_parallel_is_initialized()
        and parallel_state.get_pipeline_model_parallel_world_size() > 1
    )
    counterparts = []
    for module_name, module in model.named_modules():
        params = [
            name
            for name, _ in module.named_parameters(recurse=False)
            if _WEIGHT_PARAM.fullmatch(name)
        ]
        if not params and getattr(module, "weight", False) is None:
            params = ["weight"]  # an output layer tied to the embedding still stands for lm_head
        for param in params:
            name = f"{module_name}.{param}"
            global_name, expert = _global_weight_name(model, name, pipelined)
            mapping = registry.megatron_to_hf_lookup(global_name)
            if mapping is None:
                continue
            hf = mapping.hf_param
            hf = tuple(hf.values()) if isinstance(hf, dict) else (hf,)
            # A weight with no transformers source (Megatron-Bridge's InitOnlyMapping, e.g. an MTP
            # hyper-connection) names a synthetic key; its module stands for no transformers one.
            if not any(key.endswith(".__init_only__") for key in hf):
                hf = tuple(dict.fromkeys(map(rename, hf)))
                counterparts.append(WeightCounterpart(name, hf, expert, global_name))
    return counterparts


def _transformers_names(config: PretrainedConfig) -> Callable[[str], str]:
    """Rename a checkpoint key to the parameter transformers loads it into, the name recipes see.

    Transformers can load a checkpoint into differently named parameters: it fuses the experts of
    most MoE models into one (``experts.gate_up_proj``) and renames NemotronH's ``backbone`` to
    ``model``. This applies the renaming ``from_pretrained`` does, read off the transformers class
    built on the meta device. As in the transformers PTQ example, a checkpoint loads through its
    own code (remote code), keeping its names, when transformers has no class for its architecture
    or, with trust_remote_code, when the model's plugin prefers that code.
    """
    model_class = getattr(transformers, (config.architectures or [""])[0], None)
    if model_class is not None and type(config).__module__.startswith("transformers_modules"):
        # trust_remote_code gave the checkpoint's own config, which can name what transformers'
        # class reads differently (Nemotron-3-Super's block types); build it from transformers' own.
        if prefers_bundled_code(config.model_type, config, config.name_or_path, {}):
            model_class = None
        else:
            config = AutoConfig.from_pretrained(config.name_or_path)
    if model_class is None:
        return lambda key: key
    with torch.device("meta"):
        model = model_class._from_config(config)
    conversions = get_model_conversion_mapping(model)
    renamings = [c for c in conversions if isinstance(c, WeightRenaming)]
    converters = [c for c in conversions if isinstance(c, WeightConverter)]
    return cache(lambda key: rename_source_key(key, renamings, converters)[0])


def _global_weight_name(
    model: torch.nn.Module, name: str, pipelined: bool
) -> tuple[str, int | None]:
    """``name`` numbered like the bridge's export numbers it, and the global index of its expert."""
    global_name, index = name, None
    expert = _EXPERT_WEIGHT.match(name)
    if expert:
        local = int(expert["local"] if expert["local"] is not None else expert["grouped"])
        indices = getattr(model.get_submodule(expert["moe"]), "local_expert_indices", None)
        index = indices[local] if indices is not None else local
        if expert["local"] is not None:
            global_name = name.replace(f".local_experts.{local}.", f".local_experts.{index}.", 1)
        else:
            global_name = f"{name.removesuffix(expert['grouped'])}{index}"
    # The export renumbers the first layer container from its layers' ``layer_number``.
    layer = re.match(r"^(.+?\.layers\.)(\d+)\.", name) if pipelined else None
    if layer is not None:
        number = getattr(model.get_submodule(layer[0][:-1]), "layer_number", None)
        if number is not None:
            global_name = f"{layer[1]}{number - 1}{global_name[layer.end(2) :]}"
    return global_name, index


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
        lambda: _get_modelopt_checkpoint_path(megatron_path),
        combine=alike,
    )

    def holds() -> tuple[bool, bool, bool, bool]:
        keys = _checkpoint_keys(checkpoint_path)
        return (
            _language_model_only(model, keys),
            any(_GROUPED_EXPERTS.search(key) for key in keys),
            any(".local_experts." in key for key in keys),
            any("_quantizer." in key for key in keys),
        )

    return checkpoint_path, dist.all_reduce(f"What {checkpoint_path} holds", holds, combine=alike)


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
    path = megatron_path if ckpt_step is None else get_checkpoint_name(megatron_path, ckpt_step)

    def is_checkpoint() -> list[bool]:
        return [is_checkpoint_iteration_directory(path)]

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
    _read_checkpoint_layout(unwrap_model(model), path, prefix="")


def load_modelopt_megatron_checkpoint(
    model: list[MegatronModule], megatron_path: str, restore_modelopt_state: bool = True
) -> list[MegatronModule]:
    """Load Megatron checkpoint weights (with modelopt_state).

    Args:
        model: The (pre-built) Megatron model to load the checkpoint into.
        megatron_path: Path to the quantized Megatron checkpoint (produced by ``quantize.py``)
        restore_modelopt_state: Whether to restore the ModelOpt state (e.g. quantizers) before loading
            weights. Set ``False`` to load weights only -- e.g. to reload a full-precision distilled
            student without reconstructing the ``kd_loss`` mode (which would require a teacher model).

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
    # From the iter_* directory resolved above, whose weights load.
    chunks = unwrap_model(model)
    converted = _converted_alike(chunks[0])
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
            lambda: has_modelopt_state(checkpoint_path),
            combine=alike,
        ):
            load_modelopt_state(model, checkpoint_path)
        elif ckpt_quantized:
            # The quantizers cannot be rebuilt without the state, and the loader ignores the
            # leftover amax tensors, so the model would silently load unquantized.
            raise RuntimeError(
                f"{megatron_path} holds quantizer tensors but no restorable ModelOpt state. "
                "The state was dropped when the checkpoint was written -- re-run the step that "
                "produced it."
            )
    if converted:
        # Megatron-Bridge's restore skips an already converted model: its modules only read how this
        # checkpoint laid out their state (e.g. a gated linear_fc1's per-row state at another TP),
        # once the checks above passed, so a rejected load leaves the layout read before.
        _read_checkpoint_layout(chunks, checkpoint_path, prefix="")
    # Every rank then forgets the layout it read, whatever failed: a save writes the model's own.
    try:
        _load_model_weights_from_checkpoint(checkpoint_path, model)
    finally:
        for chunk in chunks:
            _forget_checkpoint_layout(chunk)
    return model
