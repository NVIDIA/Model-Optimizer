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

"""Code that export quantized Hugging Face models for deployment."""

import contextlib
import copy
import importlib
import json
import re
import tempfile
import traceback
import warnings
from builtins import ValueError
from collections import defaultdict
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.fsdp import FSDPModule

from modelopt import env
from modelopt.torch.models import hf_model_type, is_moe
from modelopt.torch.utils.plugins.hf_checkpoint_utils import (
    copy_non_model_files,
    copy_off_index_safetensors,
    locate_source_keys,
    off_index_safetensors_files,
    resolve_checkpoint_file,
    sanitize_hf_config_for_deployment,
)

from .diffusers_utils import build_layerwise_quant_metadata, pad_nvfp4_weights, swizzle_nvfp4_scales

try:
    import diffusers

    from .diffusers_utils import (
        generate_diffusion_dummy_forward_fn,
        get_diffusion_components,
        get_diffusion_model_type,
        get_qkv_group_key,
        hide_quantizers_from_state_dict,
        infer_dtype_from_model,
        is_diffusers_object,
        is_qkv_projection,
        merge_diffusion_checkpoint,
    )

    HAS_DIFFUSERS = True
except ImportError:
    HAS_DIFFUSERS = False

try:
    from transformers import PretrainedConfig, PreTrainedModel

    _TRANSFORMERS_MODEL_TYPES: tuple[type, ...] = (PreTrainedModel,)
    _TRANSFORMERS_CONFIG_TYPES: tuple[type, ...] = (PretrainedConfig,)
except ImportError:
    _TRANSFORMERS_MODEL_TYPES = ()
    _TRANSFORMERS_CONFIG_TYPES = ()

try:
    from transformers.configuration_utils import remap_legacy_layer_types
except ImportError:  # transformers without the layer type renames has nothing to restore
    remap_legacy_layer_types = None


from modelopt.torch.opt.conversion import ModeloptStateManager, modelopt_state
from modelopt.torch.opt.plugins.huggingface import _MODELOPT_STATE_SAVE_NAME
from modelopt.torch.quantization import prq, set_quantizer_by_cfg_context
from modelopt.torch.quantization.algorithms import (
    _linear_attn_ba_group_key,
    _linear_attn_qkvz_group_key,
)
from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY
from modelopt.torch.quantization.nn import ResidueQuantLinear, SequentialQuantizer, TensorQuantizer
from modelopt.torch.quantization.nn.modules.tensor_quantizer import _QUANT_BACKEND_EXPORT_CONVERTERS
from modelopt.torch.quantization.qtensor import MXFP8QTensor, NVFP4QTensor
from modelopt.torch.quantization.qtensor.base_qtensor import QTensorWrapper
from modelopt.torch.quantization.qtensor.nvfp4_tensor import (
    _cast_per_block_scale_to_fp8,
    cutlass_fp4_scale_to_modelopt_fp4_scale,
)
from modelopt.torch.quantization.utils import (
    fsdp2_aware_weight_update,
    module_name_maps,
    quantizer_attr_names,
    weight_attr_names,
)
from modelopt.torch.quantization.utils.core_utils import (
    _fsdp2_sharded_alone,
    _parameter_owner,
    _weight_quantizer_container,
    fsdp2_weight_access_and_writeback_context,
    has_accelerate_offload,
)
from modelopt.torch.utils import print_rank_0
from modelopt.torch.utils.dataset_utils import _disable_use_cache
from modelopt.torch.utils.distributed import (
    all_reduce,
    broadcast_from,
    distribution_plan,
    fail_together,
    is_fsdp2_model,
    recorded_distribution_plan,
)
from modelopt.torch.utils.distributed import rank as dist_rank
from modelopt.torch.utils.fsdp2_utils import fsdp2_root_unsharded
from modelopt.torch.utils.perf import maybe_clear_cuda_cache

try:
    from modelopt.torch.sparsity.attention_sparsity.conversion import export_sparse_attention_config
except ImportError:
    export_sparse_attention_config = None

# Importing the built-in handlers installs their entries in the two registries.
from . import hf_export_handlers as _hf_export_handlers
from .convert_hf_config import convert_hf_quant_config_format
from .layer_utils import get_experts_list, is_layernorm, is_quantlinear, sync_moe_gate_up_amax
from .model_utils import TiedWeightMap, get_language_model_from_vl, is_multimodal_model
from .plugins import SpeculativeDecodingExporter, has_spec_opt
from .quant_aware_conversion import (
    build_reverse_name_mapper,
    revert_quant_config_names,
    revert_weight_conversion_quant_aware,
)
from .quant_format import (
    FUSION_FREE_FORMATS,
    GGML_FORMATS,
    PRQ_FORMATS,
    QUANTIZATION_FP8,
    QUANTIZATION_FP8_PB_REAL,
    QUANTIZATION_FP8_PC_PT,
    QUANTIZATION_MXFP8,
    QUANTIZATION_NONE,
    QUANTIZATION_NVFP4,
    QUANTIZATION_NVFP4_AWQ,
    QUANTIZATION_NVFP4_SVDQUANT,
    QUANTIZATION_W4A16_NVFP4,
)
from .quant_utils import (
    PRQ_EXPORT_UNSUPPORTED,
    _fused_experts_formats,
    _get_kv_cache_postprocess_config,
    _get_uncalibrated_static_input_module_names,
    _unify_weight_amax,
    assert_prq_exportable,
    fuse_prequant_layernorm,
    fuse_prequant_to_linear,
    get_activation_scaling_factor,
    get_quant_config,
    get_quantization_format,
    get_weight_block_size,
    get_weight_scaling_factor,
    get_weight_scaling_factor_2,
    has_quantized_modules,
    maybe_transpose_expert_weight_dimensions,
    postprocess_state_dict,
    preprocess_linear_fusion,
    sync_tied_input_amax,
    to_quantized_weight,
    uses_prq_quantization,
    uses_residue_quantization,
)
from .registry import ExportContext, ExportModuleRegistry, PrepareMoEInputsRegistry
from .residue_export import collect_residue_export_metadata

__all__ = ["export_hf_checkpoint", "export_speculative_decoding"]


def _is_enabled_quantizer(quantizer):
    if hasattr(quantizer, "is_enabled") and quantizer.is_enabled:
        return True

    if isinstance(quantizer, SequentialQuantizer):
        return any(q.is_enabled for q in quantizer)

    return False


def _save_component_state_dict_safetensors(
    component: nn.Module,
    component_export_dir: Path,
) -> None:
    """Save component state dict as a plain safetensors file.

    Args:
        component: The nn.Module to save.
        component_export_dir: Directory to save model.safetensors and config.json.
    """
    cpu_state_dict = {k: v.detach().contiguous().cpu() for k, v in component.state_dict().items()}
    metadata = {
        "_export_format": "safetensors_state_dict",
        "_class_name": type(component).__name__,
    }

    save_file(
        cpu_state_dict,
        str(component_export_dir / "model.safetensors"),
        metadata=metadata,
    )

    with open(component_export_dir / "config.json", "w") as f:
        json.dump(metadata, f, indent=4)


def _postprocess_safetensors(
    export_dir: Path,
    pipe: Any | None = None,
    hf_quant_config: dict | None = None,
    **kwargs,
) -> None:
    """Post-process saved safetensors files for deployment compatibility.

    Loads each ``.safetensors`` file in *export_dir* and applies all requested
    transformations in order, then re-saves in-place with updated metadata:

    1. **Merge** with base checkpoint — combines quantized transformer weights with
       non-transformer components (VAE, vocoder, text encoders) from a base
       ``.safetensors`` file to produce a single-file checkpoint (e.g., for ComfyUI).
    2. **Pad** NVFP4 weight/scale tensors — ensures dimensions are multiples of 16
       for hardware alignment requirements.
    3. **Swizzle** NVFP4 block scales — rearranges from flat layout to cuBLAS 2-D
       block-scaling-factors tiled layout for optimized inference.
    4. **Inject metadata** — embeds ``quantization_config`` and per-layer
       ``_quantization_metadata`` so inference runtimes can detect and handle
       quantized layers.

    All of these target single-file deployment runtimes (e.g. ComfyUI) and are
    opt-in; ModelOpt itself reads the quant config from ``config.json`` on reload. If
    the caller passes none of ``merged_base_safetensor_path``, ``padding_strategy``,
    ``enable_swizzle_layout``, or ``enable_layerwise_quant_metadata``, this function
    does nothing and leaves the standard exported checkpoint untouched.

    Args:
        export_dir: Directory containing the saved ``.safetensors`` file(s).
        pipe: The diffusion pipeline / model.  Used to infer the model type
            (via :func:`get_diffusion_model_type`) when
            ``merged_base_safetensor_path`` is set.
        hf_quant_config: Quantization config dict to embed in metadata.
        **kwargs: Runtime-specific keyword arguments:
            merged_base_safetensor_path (str, optional): When provided, merges
                the exported transformer weights with non-transformer components
                (VAE, vocoder, text encoders, etc.) from this base safetensors
                file to produce a single-file checkpoint compatible with ComfyUI.
                Value should be the path to a full base model ``.safetensors``
                file (e.g. ``"path/to/ltx-2-19b-dev.safetensors"``).
            enable_layerwise_quant_metadata (bool, optional): When True, embeds
                ``quantization_config`` and per-layer ``_quantization_metadata`` in the
                safetensors header so single-file runtimes (e.g., ComfyUI) can identify
                which layers are quantized and in what format. Defaults to False (no
                header metadata; this alone leaves the export untouched).
            enable_swizzle_layout (bool, optional): When True, rearranges NVFP4
                block scales from ModelOpt's flat layout to cuBLAS 2-D tiled
                layout. Required for runtimes that consume cuBLAS block-scaled
                GEMM (e.g., comfy_kitchen). Defaults to False.
            padding_strategy (str | None, optional): Padding strategy for NVFP4
                weight and scale tensors. ``"row"`` pads rows to multiples of
                16 (columns assumed already aligned). ``"row_col"`` pads both
                dimensions. ``None`` (default) disables padding. Independent of
                ``enable_swizzle_layout``.

    """
    merged_base_safetensor_path: str | None = kwargs.get("merged_base_safetensor_path")
    enable_layerwise_quant_metadata: bool = kwargs.get("enable_layerwise_quant_metadata", False)
    enable_swizzle_layout: bool = kwargs.get("enable_swizzle_layout", False)
    padding_strategy: str | None = kwargs.get("padding_strategy")

    # This post-processing only produces single-file deployment checkpoints (e.g.
    # ComfyUI): merging with a base checkpoint, NVFP4 padding/swizzling, and embedding
    # quant metadata in the safetensors header. None of it is read back by ModelOpt
    # (the diffusers reload uses ``config.json``), so if the user has not opted into any
    # of these options there is nothing to do — leave the exported checkpoint untouched.
    if not (
        merged_base_safetensor_path is not None
        or padding_strategy is not None
        or enable_swizzle_layout
        or enable_layerwise_quant_metadata
    ):
        return

    safetensor_files = sorted(export_dir.glob("*.safetensors"))
    if not safetensor_files:
        return

    if list(export_dir.glob("*.safetensors.index.json")) and (
        merged_base_safetensor_path is not None or enable_layerwise_quant_metadata
    ):
        raise NotImplementedError(
            "Post-processing sharded safetensors is not supported. "
            "Export with a larger max_shard_size or disable merge/metadata options."
        )

    model_type: str | None = None
    if merged_base_safetensor_path is not None:
        if pipe is None:
            raise ValueError("`pipe` must be provided when `merged_base_safetensor_path` is set.")
        model_type = get_diffusion_model_type(pipe)

    for sf_path in safetensor_files:
        with safe_open(str(sf_path), framework="pt") as f:
            metadata = dict(f.metadata() or {})
            sd = {k: f.get_tensor(k).clone() for k in f.keys()}  # noqa: SIM118

        if merged_base_safetensor_path is not None and model_type is not None:
            sd, base_metadata = merge_diffusion_checkpoint(
                sd, merged_base_safetensor_path, model_type, hf_quant_config=None
            )
            base_metadata.update(metadata)
            metadata = base_metadata

        if padding_strategy is not None:
            sd = pad_nvfp4_weights(sd, padding_strategy)

        if enable_swizzle_layout:
            sd = swizzle_nvfp4_scales(sd)

        if hf_quant_config is not None:
            metadata["quantization_config"] = json.dumps(hf_quant_config)
            if enable_layerwise_quant_metadata:
                metadata["_quantization_metadata"] = build_layerwise_quant_metadata(
                    sd, hf_quant_config
                )

        save_file(sd, str(sf_path), metadata=metadata)


def collect_shared_input_modules(
    model: nn.Module,
    dummy_forward_fn: Callable[[], None],
    collect_layernorms: bool = False,
) -> tuple[dict, dict | None]:
    """Collect modules that share the same input using forward hooks.

    This is a common helper for both LLM and diffusion model fusion.

    Args:
        model: The model to analyze.
        dummy_forward_fn: A callable that runs a dummy forward pass on the model.
            Should be a function that takes no arguments.
        collect_layernorms: If True, also collect layernorm output mappings (for AWQ).

    Returns:
        A tuple of (input_to_linear, output_to_layernorm).
        input_to_linear: Dict mapping input tensor to list of modules sharing that input.
        output_to_layernorm: Dict mapping layernorm output to the layernorm module (or None).
    """
    input_to_linear: dict = defaultdict(list)
    output_to_layernorm: dict | None = defaultdict(lambda: None) if collect_layernorms else None

    def _input_hook(module, input, output):
        """Update dictionary with list of all modules that share the same input."""
        if len(input) > 0 and isinstance(input[0], torch.Tensor):
            input_to_linear[input[0]].append(module)

    def _output_hook(module, input, output):
        """Update dictionary with mapping of layernorms and their outputs."""
        if output_to_layernorm is not None and isinstance(output, torch.Tensor):
            output_to_layernorm[output] = module

    handles = []

    # Register hooks on all quantized linear modules (and optionally layernorms)
    for name, module in model.named_modules():
        if collect_layernorms and is_layernorm(module):
            module.name = name
            handle = module.register_forward_hook(_output_hook)
            handles.append(handle)
        elif is_quantlinear(module) and (
            _is_enabled_quantizer(module.input_quantizer)
            or _is_enabled_quantizer(module.weight_quantizer)
        ):
            module.name = name
            handle = module.register_forward_hook(_input_hook)
            handles.append(handle)

    if not handles:
        return input_to_linear, output_to_layernorm

    # Run dummy forward pass to collect modules sharing same input.
    # `_disable_use_cache` keeps the probe forward working on configs that don't
    # set `use_cache` (e.g., stepfun-ai/Step-3.5-Flash's Step3p5Config).
    try:
        with (
            torch.no_grad(),
            set_quantizer_by_cfg_context(model, [{"quantizer_name": "*", "enable": False}]),
            _disable_use_cache(model),
        ):
            dummy_forward_fn()
    finally:
        # Always remove hooks
        for handle in handles:
            handle.remove()

    return input_to_linear, output_to_layernorm


def _shared_input_fusion_groups(model, input_to_linear):
    """Keep Qwen's QKVZ and BA runtime groups separate despite their shared input."""
    for tensor, modules in input_to_linear.items():
        groups = defaultdict(list)
        for module in modules:
            name = getattr(module, "name", "")
            key = _linear_attn_qkvz_group_key(model, name) or _linear_attn_ba_group_key(model, name)
            groups[key].append(module)
        for key, group in groups.items():
            if key is not None:
                assert len({get_quantization_format(module) for module in group}) == 1, (
                    "Modules have different quantization formats"
                )
        for group in groups.values():
            yield tensor, group, len(groups) == 1


def _fuse_shared_input_modules(
    model: nn.Module,
    input_to_linear: dict,
    output_to_layernorm: dict | None = None,
    qkv_only: bool = False,
    fuse_layernorms: bool = False,
    quantization_format: str | None = None,
    names=None,
) -> dict[str, list[str]]:
    """Fuse modules that share the same input.

    This is a common helper for both LLM and diffusion model fusion.

    Args:
        model: The model being processed (for FSDP-aware updates).
        input_to_linear: Dict mapping input tensor to list of modules sharing that input.
        output_to_layernorm: Dict mapping layernorm output to the layernorm module (optional).
        qkv_only: If True, only fuse QKV projection layers (for diffusion models).
        fuse_layernorms: If True, also fuse layernorms with pre_quant_scale (for AWQ).
        quantization_format: The quantization format of the model.

    Returns:
        Dict mapping first module name to list of all fused module names.
    """
    if names is None:
        names = module_name_maps(model)
    fused_linears = {}
    fused_count = 0

    for tensor, modules, can_fuse_layernorm in _shared_input_fusion_groups(model, input_to_linear):
        # Get quantization format for this group of modules
        # (must be re-evaluated per group as different modules may have different formats)
        group_quant_format = get_quantization_format(modules[0]) if modules else quantization_format

        if len(modules) > 1 and group_quant_format not in FUSION_FREE_FORMATS:
            if qkv_only:
                # Filter to only include QKV projection layers (diffusion models)
                qkv_modules = [m for m in modules if is_qkv_projection(getattr(m, "name", ""))]

                if len(qkv_modules) > 1:
                    # Group QKV modules by their parent attention block
                    qkv_groups: dict[str, list[nn.Module]] = defaultdict(list)
                    for m in qkv_modules:
                        group_key = get_qkv_group_key(getattr(m, "name", ""))
                        qkv_groups[group_key].append(m)

                    # Fuse each group separately
                    for group_key, group_modules in qkv_groups.items():
                        if len(group_modules) >= 2:
                            preprocess_linear_fusion(group_modules, resmooth_only=False)
                            fused_count += 1
                            module_names = [getattr(m, "name", "unknown") for m in group_modules]
                            print(f"  Fused QKV group: {module_names}")
            else:
                # Fuse all modules that have the same input (LLM models)
                with _fusion_update_context(model, modules, names):
                    preprocess_linear_fusion(modules)
                fused_linears[modules[0].name] = [module.name for module in modules]
                fused_count += 1

            # Fuse layernorms (for AWQ)
            if (
                fuse_layernorms
                and can_fuse_layernorm
                and output_to_layernorm is not None
                and group_quant_format is not None
                and group_quant_format != QUANTIZATION_NONE
                and "awq" in group_quant_format
                and tensor in output_to_layernorm
            ):
                with fsdp2_aware_weight_update(model, output_to_layernorm[tensor], names=names):
                    fuse_prequant_layernorm(output_to_layernorm[tensor], modules)

    if qkv_only:
        if fused_count > 0:
            print(f"Fused {fused_count} QKV group(s) for unified amax values.")
        else:
            print("No QKV groups found to fuse.")

    return fused_linears


def _fusion_update_context(model: nn.Module, modules: list[nn.Module], names=None):
    """Gather the modules only when the fusion will actually write a weight.

    ``preprocess_linear_fusion`` writes weights only in its ``pre_quant_scale`` resmooth branch;
    otherwise it unifies amax / global_amax, which are buffers and so are never FSDP-sharded.
    Gathering for those costs a full-unit all-gather + FSDPParam rebuild + reshard for nothing.
    """
    quantizer = getattr(modules[0], "input_quantizer", None)
    if getattr(quantizer, "pre_quant_scale", None) is None:
        return nullcontext()
    return fsdp2_aware_weight_update(model, modules, names=names)


def _llm_dummy_forward(model: torch.nn.Module) -> None:
    """Run a dummy forward that reaches every fusable linear of an LLM or VLM language model."""
    model_hf_type = hf_model_type(model)
    fake_input = torch.ones([1, 2], dtype=torch.long).to(model.device)
    decoder_fake_input = fake_input

    # Check if this is a VL model that needs special input handling
    is_vl_model = is_multimodal_model(model)

    if model_hf_type == "whisper":
        # For Whisper models, we need to pass a fake input with the specific sequence length
        from transformers import AutoFeatureExtractor

        feature_extractor = AutoFeatureExtractor.from_pretrained(model.name_or_path)
        fake_input = torch.ones(
            [1, model.config.num_mel_bins, feature_extractor.nb_max_frames], dtype=model.dtype
        ).to(model.device)

    # Nemotron VL checkpoints are remote-code models: match on config.architectures, the
    # field the loader dispatches on, as is_multimodal_model does, and on the class name for a
    # model built from a config without architectures.
    architectures = getattr(getattr(model, "config", None), "architectures", None) or []
    is_nemotron = any("nemotron" in name.lower() for name in [*architectures, type(model).__name__])
    if is_vl_model and is_nemotron:
        # For Nemotron VL models, run optimization on just the language model/decoder.
        # This avoids needing pixel_values for the vision encoder.
        language_model_lineage = get_language_model_from_vl(model)

        if language_model_lineage is not None:
            language_model = language_model_lineage[-1]
            print(
                f"Running optimization on language model with fake_input shape: {fake_input.shape}"
            )
            # Calling the submodule skips the FSDP2 root's pre-forward; gather the root's params.
            with fsdp2_root_unsharded(model):
                # Pass use_cache=False to avoid KV cache issues in encoder-decoder models
                language_model(fake_input, use_cache=False)
        else:
            raise ValueError(
                f"Cannot extract language_model from Nemotron VL model ({type(model).__name__}). "
                "This is required for requantization/resmoothing optimization. "
                "Please ensure the model architecture is supported or file an issue."
            )
    elif getattr(model.config, "is_encoder_decoder", False):
        # For other encoder-decoder models (non-VL), pass both encoder and decoder input ids
        model(fake_input, decoder_input_ids=decoder_fake_input)
    elif hasattr(model, "get_dummy_inputs"):
        # For speculative decoding models (EAGLE, etc.), use model-provided dummy inputs
        model(**model.get_dummy_inputs())
    else:
        model(fake_input)


def _mtp_qkv(parent: nn.Module) -> list[nn.Module] | None:
    """Return a compatible QKV triplet, excluding indexers with only Q and K."""
    group = []
    layout = None
    for name in ("q_proj", "k_proj", "v_proj"):
        proj = parent._modules.get(name)
        if proj is None or not is_quantlinear(proj):
            return None
        fmt = get_quantization_format(proj)
        if fmt in FUSION_FREE_FORMATS:
            return None
        quantizer = proj.weight_quantizer
        if isinstance(quantizer, SequentialQuantizer):
            # The first stage defines the block layout. The last supplies the global range.
            quantizer = quantizer[0]
        if not isinstance(quantizer, TensorQuantizer) or not quantizer.block_sizes:
            return None
        current = (fmt, type(quantizer), quantizer.block_sizes)
        if layout is not None and current != layout:
            return None
        layout = current
        group.append(proj)
    return group


def requantize_resmooth_fused_llm_layers(model: torch.nn.Module):
    """Group modules that take the same input and register shared parameters in module."""
    quantization_format = get_quantization_format(model)
    model_hf_type = hf_model_type(model)
    # Built once: every fusion below resolves module names through it.
    names = module_name_maps(model)
    module_names = names.name_to_module

    # NVFP4 SVDQuant does not need pre-quant scale fusion (either into previous linear or layernorm) because
    # 1) its kernel handles pre-quant scale.
    # 2) fusing into previous linear will need to change the lora_up in up_proj which may cause issue in
    #    the later gate up fusion.
    # Fuse pre_quant_scale to the linear weights if possible
    if quantization_format is not None and "nvfp4_awq" in quantization_format.lower():
        fuse_prequant_to_linear(model, model_type=model_hf_type)

    mtp_groups = []
    for name, module in module_names.items():
        if "q_proj" in module._modules and "mtp" in name.split("."):
            if (group := _mtp_qkv(module)) is not None:
                mtp_groups.append(group)

        # For MoE models update pre_quant_scale to average pre_quant_scale amongst experts
        if is_moe(module, model_hf_type) and (
            quantization_format is not QUANTIZATION_NONE
            and ("awq" in quantization_format or quantization_format == QUANTIZATION_NVFP4_SVDQUANT)
        ):
            # update_experts_avg_prequant_scale(module)
            grouped_experts = get_experts_list(module, model_hf_type)
            for modules in grouped_experts:
                with _fusion_update_context(model, modules, names):
                    preprocess_linear_fusion(modules, resmooth_only=True)

    input_to_linear, output_to_layernorm = collect_shared_input_modules(
        model, lambda: _llm_dummy_forward(model), collect_layernorms=True
    )

    fused_linears = _fuse_shared_input_modules(
        model,
        input_to_linear,
        output_to_layernorm,
        qkv_only=False,
        fuse_layernorms=True,
        quantization_format=quantization_format,
        names=names,
    )

    # Calibration can run an optional MTP head that the export forward skips. Prefer the
    # actual input groups whenever the forward visited any projection in a triplet.
    if mtp_groups:
        observed = {m for modules in input_to_linear.values() for m in modules}
        for group in mtp_groups:
            if observed.isdisjoint(group):
                # A skipped head can have distinct, recipe-pinned activation ranges.
                _unify_weight_amax(group)

    # The dummy forward may not be able to activate all the experts.
    # Process experts by naming rules like experts.0, experts.1, etc.
    for name, modules_fused in fused_linears.items():
        if re.search(r"experts?\.\d+", name):
            expert_id = 0
            while True:
                new_expert_name = re.sub(r"(experts?\.)\d+", rf"\g<1>{expert_id}", name, count=1)
                if new_expert_name in fused_linears:
                    expert_id += 1
                    continue
                if new_expert_name not in module_names:
                    break

                new_expert_modules = []
                for name_fused in modules_fused:
                    new_expert_name = re.sub(r"(experts?\.)\d+", rf"\g<1>{expert_id}", name_fused)
                    assert new_expert_name in module_names
                    new_expert_modules.append(model.get_submodule(new_expert_name))

                with _fusion_update_context(model, new_expert_modules, names):
                    preprocess_linear_fusion(new_expert_modules)

                expert_id += 1


def _compressed_per_block_scale(
    weight_quantizer: TensorQuantizer, weight: QTensorWrapper
) -> torch.Tensor | None:
    """Per-block scale captured at compression time, in the modelopt E4M3 layout.

    ``NVFP4QTensor.quantize(..., try_tensorrt=True)`` returns a cutlass-swizzled 1-D uint8 scale
    when TensorRT-LLM is available on an FP4-capable device, so normalize it the way
    ``NVFP4QTensor.dequantize`` does before it is used as an exported ``weight_scale``.
    """
    scale = getattr(weight_quantizer, "_scale", None)
    if scale is None or not (scale.dtype == torch.uint8 and scale.ndim == 1):
        return scale
    return cutlass_fp4_scale_to_modelopt_fp4_scale(scale, weight.metadata["shape"][-2:])


def _export_quantized_weight(
    sub_module: nn.Module,
    dtype: torch.dtype,
    weight_name: str = "weight",
):
    """For the given weight attr of the sub_module, export the quantization info of it.

    The export includes converting weight tensor to correct quantized values and quantized dtype,
    and registering scaling factors.

    An export handler packs through ``hf_export_handlers._export_weight`` rather than calling this
    directly: on the keep-fused export an FSDP2-owned weight must be packed inside its unit's
    weight-update window, which that helper (or the fused-experts handler, around its fold) opens.
    Packed outside it, the unit's next reshard puts FSDP2's unquantized shard back, and the
    checkpoint is written unquantized.

    Tied-weight dedup is not handled here: both sides of a tie are packed independently
    (identically, once ``sync_tied_input_amax`` has equalized their scales), and the
    duplicate is dropped by name in :func:`postprocess_state_dict`. Deduping per-module at
    pack time only ever made the packed tensors share an address for the address-based
    drop; the name-based drop needs no such aliasing.
    """
    if isinstance(sub_module, ResidueQuantLinear):
        raise NotImplementedError(
            "Residue weights require layout metadata. Use export_hf_checkpoint() "
            "to export weights and residue metadata together."
        )

    quantization_format = get_quantization_format(sub_module)
    if quantization_format == QUANTIZATION_NONE:
        return

    block_size = get_weight_block_size(sub_module, weight_name)
    quantizer_attrs = quantizer_attr_names(weight_name)
    weight: nn.Parameter = getattr(sub_module, weight_name)

    if weight.is_meta:
        raise RuntimeError(
            f"Weight '{weight_name}' of {type(sub_module).__name__} is a meta tensor during "
            "export. If the model was loaded with disk/CPU offload, use export_hf_checkpoint() "
            "which dispatches to the streaming writer that materialises weights layer-by-layer."
        )

    if quantization_format in GGML_FORMATS:
        if weight_name != "weight":
            raise NotImplementedError(
                "GGML unified export currently supports modules with a standard 'weight' "
                f"attribute, got {weight_name!r} on {type(sub_module).__name__}"
            )
        # Encode the module's own weight: rounding it to ``dtype`` first could change its codes.
        packed_weight = GGML_FORMAT_REGISTRY[quantization_format].pack(
            weight, getattr(sub_module, quantizer_attrs.weight_quantizer, None)
        )
        setattr(sub_module, weight_name, nn.Parameter(packed_weight, requires_grad=False))
        maybe_clear_cuda_cache()
        return

    if quantization_format in PRQ_FORMATS:
        # Encode the module's own weight on its fusion group's amax.
        packed = prq.pack_weight(
            weight,
            getattr(sub_module, quantizer_attrs.weight_quantizer),
            getattr(sub_module, quantizer_attrs.input_quantizer, None),
        )
        setattr(sub_module, weight_name, nn.Parameter(packed["weight"], requires_grad=False))
        sub_module.register_buffer(quantizer_attrs.weight_scale, packed["weight_scale"])
        sub_module.register_buffer(quantizer_attrs.weight_scale_2, packed["weight_scale_2"])
        maybe_clear_cuda_cache()
        return

    weight_quantizer: TensorQuantizer | SequentialQuantizer = getattr(
        sub_module, quantizer_attrs.weight_quantizer
    )
    input_quantizer: TensorQuantizer | SequentialQuantizer | None = getattr(
        sub_module, quantizer_attrs.input_quantizer, None
    )
    output_quantizer: TensorQuantizer | SequentialQuantizer | None = getattr(
        sub_module, quantizer_attrs.output_quantizer, None
    )

    # Already real-quantized weights (``mtq.compress`` / ``hf_ptq --low_memory_mode``) hold packed
    # nibbles -- half the logical last dim -- so per-block scales cannot be recomputed from them.
    # Use the scale the quantizer captured at compression time instead.
    uses_compressed_nvfp4_scale = isinstance(weight, QTensorWrapper) and quantization_format in [
        QUANTIZATION_NVFP4,
        QUANTIZATION_NVFP4_AWQ,
        QUANTIZATION_NVFP4_SVDQUANT,
        QUANTIZATION_W4A16_NVFP4,
    ]
    compressed_weight_scale = (
        _compressed_per_block_scale(weight_quantizer, weight)
        if uses_compressed_nvfp4_scale
        else None
    )
    compressed_weight_scale_2 = (
        getattr(weight_quantizer, "_double_scale", None) if uses_compressed_nvfp4_scale else None
    )
    use_compressed_scale = (
        compressed_weight_scale is not None and compressed_weight_scale_2 is not None
    )

    if quantization_format == QUANTIZATION_FP8:
        # Convert amax to float32
        weight_quantizer._amax = weight_quantizer._amax.to(torch.float32)

        if weight_quantizer._amax.dim() == 1:
            # Per-tensor amax
            weight_scaling_factor = torch.tensor(
                weight_quantizer.amax.item() / weight_quantizer.maxbound
            )
        else:
            # Per-channel amax
            weight_scaling_factor = torch.tensor(weight_quantizer.amax / weight_quantizer.maxbound)

        sub_module.register_buffer(
            quantizer_attrs.weight_scale,
            weight_scaling_factor,
        )

        if hasattr(input_quantizer, "_amax"):
            assert input_quantizer is not None
            input_quantizer._amax = input_quantizer._amax.to(torch.float32)

            sub_module.register_buffer(
                quantizer_attrs.input_scale,
                get_activation_scaling_factor(
                    sub_module, input_quantizer_name=quantizer_attrs.input_quantizer
                ).squeeze(),
            )

        if hasattr(output_quantizer, "_amax"):
            assert output_quantizer is not None
            output_quantizer._amax = output_quantizer._amax.to(torch.float32)
    else:
        # Register weight_scale and input_scale
        if quantization_format == QUANTIZATION_FP8_PB_REAL:
            sub_module.register_buffer(
                quantizer_attrs.weight_scale,
                weight_quantizer._scale.to(torch.float32),
            )
            del weight_quantizer._scale
        elif quantization_format == QUANTIZATION_MXFP8:
            # MXFP8 uses dynamic block quantization with E8M0 scales (uint8)
            weight = getattr(sub_module, weight_name)
            e8m0_scale = MXFP8QTensor.get_weights_scaling_factor_from_quantizer(
                weight, weight_quantizer
            )
            sub_module.register_buffer(quantizer_attrs.weight_scale, e8m0_scale)
            if hasattr(weight_quantizer, "_scale") and weight_quantizer._scale is not None:
                del weight_quantizer._scale
        elif not use_compressed_scale:
            sub_module.register_buffer(
                quantizer_attrs.weight_scale, get_weight_scaling_factor(sub_module, weight_name)
            )

        if (
            input_quantizer is not None
            and "disabled" not in repr(input_quantizer)
            and input_quantizer.amax is not None
        ):
            sub_module.register_buffer(
                quantizer_attrs.input_scale,
                get_activation_scaling_factor(
                    sub_module, input_quantizer_name=quantizer_attrs.input_quantizer
                ).squeeze(),
            )

    weight_scale_2 = get_weight_scaling_factor_2(sub_module, weight_name) if block_size else None
    if weight_scale_2 is not None:
        weight_scale_2 = weight_scale_2.squeeze()
        sub_module.register_buffer(quantizer_attrs.weight_scale_2, weight_scale_2)
    elif isinstance(weight_quantizer, SequentialQuantizer):
        raise ValueError(
            f"Missing secondary weight scale for {weight_name}. Calibrate both stages."
        )

    weight_scale: torch.Tensor | None = getattr(sub_module, quantizer_attrs.weight_scale, None)

    # Transpose weight for bmm-style expert quantization (llama4, gpt-oss)
    # Check if this is a BMM-style expert weight that needs transposition
    is_bmm_expert_weight = weight.dim() == 3 and any(
        expert_type in type(sub_module).__name__
        for expert_type in ["Llama4TextExperts", "GptOssExperts"]
    )
    # NVFP4StaticQuantizer + BMM-style experts: route through the static-aware
    # ``_from_quantizer`` helper so the pinned per-block ``_amax`` (e.g. set by
    # the MXFP4->NVFP4 cast to ``6 * 2^k_j``) is used to derive the FP8
    # per-block scale. The plain ``get_weights_scaling_factor`` would ignore
    # ``_amax`` and recompute per-block max from the BF16 weight, which
    # rebuckets nibbles and loses bit-exactness when ``max_nibble < 6``.

    if quantization_format in [
        QUANTIZATION_NVFP4,
        QUANTIZATION_NVFP4_AWQ,
        QUANTIZATION_NVFP4_SVDQUANT,
        QUANTIZATION_W4A16_NVFP4,
    ]:
        # Transpose weight from (num_experts, input_dim, output_dim) to (num_experts, output_dim, input_dim)
        # for NVFP4 quantization functions that expect input_dim as the last dimension for block quantization
        weight, _ = maybe_transpose_expert_weight_dimensions(
            weight, is_bmm_expert_weight=is_bmm_expert_weight
        )

        if use_compressed_scale and weight_scale_2 is not None:
            # Dequant is ``nibble * weight_scale * weight_scale_2``; the stored per-block scale is
            # normalized against the compression-time global scale, so rescale to keep that product.
            # The nibbles cannot be re-quantized here (the high-precision weight is gone), so once
            # ``preprocess_linear_fusion`` unifies ``weight_scale_2`` over a fused group the ratio
            # below is 1 only for the member owning the group max; the others take one extra E4M3
            # rounding (<= half-ULP, 6.25%). Avoiding that needs a shared scale at compress time.
            assert compressed_weight_scale is not None and compressed_weight_scale_2 is not None
            device = compressed_weight_scale.device
            weight_scale = _cast_per_block_scale_to_fp8(
                compressed_weight_scale.float()
                * compressed_weight_scale_2.float().to(device)
                / weight_scale_2.float().to(device)
            )
        elif NVFP4QTensor._is_static_quantizer(weight_quantizer):
            weight_scale = NVFP4QTensor.get_weights_scaling_factor_from_quantizer(
                weight_quantizer,
                weight,
                weight_scale_2,
            )[0]
        else:
            weight_scale = NVFP4QTensor.get_weights_scaling_factor(
                weight,
                block_size=block_size,
                weights_scaling_factor_2=weight_scale_2,
            )[0]

        quantized_weight = to_quantized_weight(
            weight.to(dtype),
            weight_scale,
            quantization_format,
            weight_scale_2,
            block_size,
        )

        quantized_weight, weight_scale = maybe_transpose_expert_weight_dimensions(
            quantized_weight, weight_scale, is_bmm_expert_weight=is_bmm_expert_weight
        )
    elif quantization_format == QUANTIZATION_FP8_PC_PT and is_bmm_expert_weight:
        # For FP8_PC_PT with BMM-style experts, transpose only the weight (not weight_scale)
        weight, _ = maybe_transpose_expert_weight_dimensions(
            weight, is_bmm_expert_weight=is_bmm_expert_weight
        )

        quantized_weight = to_quantized_weight(
            weight.to(dtype),
            weight_scale,
            quantization_format,
            weight_scale_2,
            block_size,
        )

        # Transpose back to original BMM format
        quantized_weight, _ = maybe_transpose_expert_weight_dimensions(
            quantized_weight, is_bmm_expert_weight=is_bmm_expert_weight
        )
    else:
        quantized_weight = to_quantized_weight(
            weight.to(dtype),
            weight_scale,
            quantization_format,
            weight_scale_2,
            block_size,
        )

    setattr(sub_module, weight_name, nn.Parameter(quantized_weight, requires_grad=False))

    # Register the corrected weight_scale as a buffer
    if weight_scale is not None:
        sub_module.register_buffer(quantizer_attrs.weight_scale, weight_scale)

    maybe_clear_cuda_cache()


def _dispatch_export_handler(name: str, sub_module: nn.Module, ctx: ExportContext) -> None:
    """QLoRA skip, unpack-weight preprocessing, and handler dispatch for one module."""
    if ctx.is_modelopt_qlora and hasattr(sub_module, "base_layer"):
        return
    # Restore unpacked weight so the export path can read the live quantizer state.
    if hasattr(sub_module, "weight_packed"):
        sub_module.unpack_weight()
    elif "QuantFP8Linear" in type(sub_module).__name__ and sub_module.weight.element_size() <= 1:
        # A layer the recipe leaves unquantized is written as-is, so it dequantizes straight into
        # the export dtype, like the rest of the model; a quantized one into the model's dtype, the
        # one its calibration ran in.
        unquantized = get_quantization_format(sub_module) == QUANTIZATION_NONE
        sub_module.unpack_weight(ctx.dtype if unquantized else None)
    handler = ExportModuleRegistry.match(sub_module)
    if handler is not None:
        handler(name, sub_module, ctx)


def _resolve_export_dtype(model: nn.Module, dtype: torch.dtype | None) -> torch.dtype:
    """Return the export dtype, defaulting to the model's own and warning on a mismatch."""
    configured_dtype = getattr(model.config, "dtype", None)
    # transformers' save_pretrained rewrites config.dtype in place as a string, e.g. "bfloat16".
    if isinstance(configured_dtype, str):
        configured_dtype = getattr(torch, configured_dtype.removeprefix("torch."), None)
        if not isinstance(configured_dtype, torch.dtype):
            configured_dtype = None
    if dtype is None:
        if configured_dtype is not None:
            return configured_dtype
        first_parameter = next(model.parameters(), None)
        return first_parameter.dtype if first_parameter is not None else torch.float16
    if configured_dtype is not None and dtype != configured_dtype:
        warnings.warn(
            f"Model's original dtype ({configured_dtype}) differs from target dtype "
            f"({dtype}), which may lead to numerical errors."
        )
    return dtype


def _prepare_moe_inputs(
    model: nn.Module,
    dtype: torch.dtype,
    is_modelopt_qlora: bool,
    model_type: str | None = None,
) -> None:
    """Handle input quantizers of experts that are not calibrated.

    Each MoE block is dispatched by its experts container to the matching preparation
    handler.

    ``model_type`` is the root model's HF model type. Callers that pass a sub-tree
    rather than the root model (layerwise export passes one decoder layer) must supply
    it, since a decoder layer carries no reliable ``config.model_type`` of its own and
    the expert-naming lookup would otherwise fail to resolve.
    """
    prepare_ctx = ExportContext(
        model=model,
        dtype=dtype,
        is_modelopt_qlora=is_modelopt_qlora,
        model_type=model_type if model_type is not None else hf_model_type(model),
    )
    for name, sub_module in model.named_modules():
        if is_moe(sub_module, prepare_ctx.model_type) and hasattr(sub_module, "experts"):
            handler = PrepareMoEInputsRegistry.match(sub_module.experts)
            if handler is None:
                # Unsupported MoE model structure
                raise NotImplementedError(
                    f"MoE model with experts type '{type(sub_module.experts).__name__}' is not supported in export."
                    f"Please file an issue or add support for this model architecture."
                )
            handler(name, sub_module, prepare_ctx)


def _warn_on_unsynced_moe_gate_up(model: nn.Module) -> None:
    """Safety net for gate/up weight quantizer amaxes that resmoothing did not reach.

    ``requantize_resmooth_fused_llm_layers`` can miss experts that the dummy forward
    never activated, or that use non-standard expert naming.
    """
    synced = sync_moe_gate_up_amax(model)
    if synced:
        warnings.warn(
            f"Found {synced} MoE expert gate/up projection pair(s) with mismatched "
            f"weight_scale_2 after requantize_resmooth_fused_llm_layers. "
            f"This typically means the dummy forward did not activate these experts. "
            f"Taking element-wise max of amaxes for serving-engine fusion."
        )


def _process_quantized_modules(
    model: nn.Module,
    dtype: torch.dtype,
    is_modelopt_qlora: bool = False,
    keep_fused_experts: bool = False,
    *,
    allow_residue: bool = False,
) -> None:
    """Process all quantized modules in model, export weights in-place.

    This function iterates through all modules in the model and invokes the first matching
    handler in :data:`ExportModuleRegistry`. Modules matching no handler are left untouched.

    Args:
        model: The model containing quantized modules.
        dtype: The data type for weight conversion.
        is_modelopt_qlora: Whether the model is a modelopt-trained QLoRA model.
            If True, modules with base_layer attribute are skipped.
        allow_residue: Whether the caller validated residue layers and will write layout metadata.
    """
    if not allow_residue:
        _reject_residue_export(model)
    # No per-module dedup cache: tied duplicates are dropped by name in postprocess_state_dict.
    # The handlers pack whatever weight they are handed, and nothing here materializes a shard --
    # FSDP2 models go through collect_export_tensors instead, which packs inside a gather window.
    # The no-gather writer is the deliberate exception: it packs each rank's LOCAL shard and never
    # materializes a full tensor, and the experts stay fused for that, so keep_fused_experts, which
    # only the no-gather writer passes, is what allows a sharded model here.
    if is_fsdp2_model(model) and not keep_fused_experts:
        raise RuntimeError(
            "_process_quantized_modules cannot pack an FSDP2-sharded model: pack it in "
            "collect_export_tensors' gather windows, or export it with the no-gather writer."
        )
    ctx = ExportContext(
        model=model,
        dtype=dtype,
        is_modelopt_qlora=is_modelopt_qlora,
        model_type=hf_model_type(model),
        keep_fused_experts=keep_fused_experts,
    )

    # The no-gather export sets keep_fused_experts on this context, which lets a sharded model past
    # the check above: each FSDP2 unit's modules are then packed in one weight window, held across
    # them.
    with _hf_export_handlers.held_fsdp2_weight_windows(ctx):
        for name, sub_module in model.named_modules():
            _dispatch_export_handler(name, sub_module, ctx)


def _backends_to_convert(model: nn.Module) -> set[str]:
    """The backends with an export converter that an enabled quantizer of ``model`` uses."""
    return {
        module.backend
        for module in model.modules()
        if isinstance(module, TensorQuantizer)
        and module.is_enabled
        and getattr(module, "backend", None) in _QUANT_BACKEND_EXPORT_CONVERTERS
    }


def _convert_custom_backends(model: nn.Module) -> None:
    """Run the export converter of each custom backend that the quantizers of ``model`` use.

    See ``export_converter`` of :func:`~modelopt.torch.quantization.nn.register_quant_backend`.
    Under FSDP2 the converters run first on each module with a weight that FSDP2 shards, inside
    the window that gathers its weights (:func:`_convert_fsdp2_shards`), then on the model.

    On a model that FSDP2 or expert parallelism holds over several ranks, the converters run on
    every rank, under expert parallelism each on its own experts, and every rank raises if any
    rank's converters fail: the export's next step, a forward, is a collective that a failed rank
    would not join. On an expert-parallel model the ranks then check again that each fused-experts
    projection is quantized for all its experts or none, since a converter may disable quantizers.
    An offloaded model is refused before any converter runs.
    """
    if not _QUANT_BACKEND_EXPORT_CONVERTERS:
        return
    # The recorded plan, not distribution_plan, which raises on a model held in several ranks
    # without one; an expert-parallel load always records its plan. An FSDP2 model is told by its
    # modules, so a direct caller's FSDP2 model, which has no plan, converts together too.
    plan = recorded_distribution_plan(model)
    expert_parallel = plan is not None and plan.is_expert_parallel
    if not (expert_parallel or is_fsdp2_model(model)):
        _run_export_converters(model)
        return
    # Outside the FSDP2 windows each rank converts on its own: the quantizers of the modules that
    # own no sharded weight themselves, such as most attention modules, and under expert
    # parallelism the experts that no window holds. A converter can fail there on one rank alone.
    with fail_together("export converters"):
        _run_export_converters(model)
    if expert_parallel:
        # A converter may disable quantizers, so the ranks agree again before any of them folds.
        _agree_on_fused_expert_quantization(model)


def _run_export_converters(model: nn.Module) -> None:
    """:func:`_convert_custom_backends` on this rank."""
    if not (backends := _backends_to_convert(model)):
        return
    if has_accelerate_offload(model):
        raise NotImplementedError(
            f"The quantizers of the backends {sorted(backends)} need their export converters, "
            "which the export does not run on an offloaded model. Export the model without "
            "offload."
        )
    # The FSDP2 windows (none without FSDP2) first: each is a collective, which a rank whose
    # converters failed on its own experts would not join. A window can convert the rank's experts
    # too, below a module that owns a sharded weight; a converter failing in one fails every rank.
    _convert_fsdp2_shards(model)
    _run_converters(model)
    if left := _backends_to_convert(model):
        raise RuntimeError(
            f"Enabled quantizers of the backends {sorted(left)} are left after their export "
            "converters ran. A converter must convert or disable every enabled quantizer of its "
            "backend."
        )


def _convert_fsdp2_shards(model: nn.Module) -> None:
    """Run the converters on each module of ``model`` that owns a weight FSDP2 shards.

    Each in the module's window (:func:`fsdp2_weight_access_and_writeback_context`), which gathers
    its weights whole and writes their in-place changes back to the shards. Every rank holds the
    same such modules, so all open the same windows, each a collective, in the same order; a
    converter that fails in one, or rebinds a weight it gathered or changes its layout instead of
    changing it in place, fails every rank, as
    :func:`~modelopt.torch.utils.distributed.fail_together` does. The windows leave the
    expert-parallel experts as they are, since FSDP2 does not shard them: each rank holds its own,
    which the converters meet in a window when a module above them owns a sharded weight, and
    otherwise when the export calls them with the model.
    """
    shards = _fsdp2_sharded_alone(model)
    names = None
    for module in list(model.modules()):
        if shards.isdisjoint(map(id, module.parameters(recurse=False))):
            continue
        if not _backends_to_convert(module):
            continue
        if names is None:
            # The window refuses a unit left unsharded, as a forward leaves the root. Local.
            for unit in model.modules():
                if isinstance(unit, FSDPModule):
                    unit.reshard()
            names = module_name_maps(model)
        name = names.module_to_name[id(module)]
        try:
            # A module that an earlier window's converters replaced, such as a quantizer, holds its
            # sharded parameters again, which the window gave back, but is no longer the model's.
            if model.get_submodule(name) is not module:
                continue
        except AttributeError:  # removed, with a module above it
            continue
        # Under every name a weight goes by: the window gives it back to each of them.
        gathered = {
            name
            for name, param in module.named_parameters(remove_duplicate=False)
            if id(param) in shards
        }
        # fail_together inside the window, so that the other ranks raise an error naming the rank
        # that failed and its error, not only the window's failure, and a SystemExit exits them all.
        with (
            fsdp2_weight_access_and_writeback_context(module, model, names=names, rollback=True),
            fail_together(f"export converters in {name}"),
        ):
            if rebound := _run_converters_in_place(module, gathered):
                raise RuntimeError(
                    f"The export converters rebound {rebound} of {name}, or changed their shape, "
                    "strides or dtype, instead of changing them in place, so FSDP2 would not "
                    "write the change back to the shards."
                )


def _run_converters_in_place(module: nn.Module, gathered: set[str]) -> list[str]:
    """Run the converters on ``module`` in its FSDP2 window; return the gathered weights they rebound.

    The window writes back the tensors it gathered and gives each original parameter back to the
    module that held it, so each gathered weight must stay the same parameter of that module, under
    every name it is registered by, viewing them as gathered: a transposed view shares their
    storage. Not one whose module the converters replaced, as they may replace a quantizer that
    holds a learned scale, or that they removed, unless a buffer, module or plain attribute now
    takes its name: the parameter given back would hide a buffer or module, and a plain attribute
    would hide it. Returned, not raised, so that no gathered tensor outlives the window, which frees
    them.
    """
    views = {
        n: (*_parameter_owner(module, n), p, _view(p))
        for n, p in module.named_parameters(remove_duplicate=False)
        if n in gathered
    }
    _run_converters(module)
    rebound = []
    for n, (owner, attr, p, view) in views.items():
        try:
            if _parameter_owner(module, n)[0] is not owner:
                continue
        except AttributeError:  # removed with its module
            continue
        if attr in owner._parameters:
            if owner._parameters[attr] is not p or _view(p) != view:
                rebound.append(n)
        elif attr in owner._buffers or attr in owner._modules or attr in owner.__dict__:
            rebound.append(n)
    return rebound


def _view(tensor: torch.Tensor) -> tuple:
    """The storage, offset, shape, strides and dtype through which ``tensor`` views its data."""
    return (
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tensor.shape,
        tensor.stride(),
        tensor.dtype,
    )


def _run_converters(module: nn.Module) -> None:
    """Run the converter of each backend that an enabled quantizer of ``module`` uses.

    Each once, and only while an enabled quantizer still uses its backend, so a converter that also
    converts another backend's quantizers leaves nothing for that backend's converter.
    """
    converted: set[str] = set()
    while pending := sorted(_backends_to_convert(module) - converted):
        converted.add(pending[0])
        _QUANT_BACKEND_EXPORT_CONVERTERS[pending[0]](module)


def _check_export_offload(model, *, whole_state=False):
    """Agree before dispatching an FSDP2 export, and keep whole-state export off offloaded models."""
    plan = recorded_distribution_plan(model) if isinstance(model, nn.Module) else None
    if bool(plan is not None and plan.is_fsdp_dense) or (
        isinstance(model, nn.Module) and is_fsdp2_model(model)
    ):
        if all_reduce(
            "accelerate offload",
            lambda: has_accelerate_offload(model, include_suspended=True),
            any,
        ):
            raise NotImplementedError(
                "Reload the FSDP2 model without Accelerate CPU/disk offload before export. "
                "Closing a weight-access window leaves the offload hooks installed."
            )
    elif whole_state and has_accelerate_offload(model):
        raise NotImplementedError(
            "_export_transformers_checkpoint does not support disk/CPU-offloaded models. "
            "Use export_hf_checkpoint() which dispatches to _export_transformers_checkpoint_streaming."
        )


def _reject_residue_export(model, components=None):
    modules = (
        get_diffusion_components(model, components).values()
        if HAS_DIFFUSERS and is_diffusers_object(model)
        else (model,)
    )
    if any(
        isinstance(module, nn.Module) and uses_residue_quantization(module) for module in modules
    ):
        raise NotImplementedError(
            "Residue weights require layout metadata. Use export_hf_checkpoint() "
            "to export weights and residue metadata together."
        )


def _drop_stale_residue_metadata(export_dir) -> None:
    """Remove a sidecar left by an earlier residue export into the same directory."""
    (Path(export_dir) / "residue_kernel_metadata.json").unlink(missing_ok=True)


def _check_residue_export(model, components=None):
    """Validate residue deployment before export changes weights or writes files."""
    if HAS_DIFFUSERS and is_diffusers_object(model):
        modules = get_diffusion_components(model, components).values()
    elif isinstance(model, nn.Module):
        return collect_residue_export_metadata(model)
    else:
        return {}
    for module in modules:
        if isinstance(module, nn.Module) and any(
            isinstance(child, ResidueQuantLinear) for child in module.modules()
        ):
            raise NotImplementedError(
                "Residue deployment export currently requires a Hugging Face Transformers model."
            )
    return {}


def _reject_residue_state_overrides(metadata, extra_state_dict):
    if not extra_state_dict:
        return
    for name in metadata["layers"]:
        prefix = f"{name}." if name else ""
        for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
            key = prefix + suffix
            if key in extra_state_dict:
                raise ValueError(f"extra_state_dict cannot override residue tensor {key!r}.")


def _prepare_model_for_export(
    model, dtype, is_modelopt_qlora, keep_fused_experts=False, *, allow_residue=False
):
    """Run the shared export setup. Packing the weights is a separate step.

    Both export paths call this so they cannot drift. Returns the dtype, the tied-weight map and
    the quant config.
    """
    if not allow_residue:
        _reject_residue_export(model)
    _check_export_offload(model, whole_state=True)
    assert_prq_exportable(model, keep_fused_experts)

    _convert_custom_backends(model)
    dtype = _resolve_export_dtype(model, dtype)
    # One tied-weight map for the whole export (amax sync + final dedup in postprocess_state_dict).
    # Sourced from HF's name-based all_tied_weights_keys, so it is correct even under FSDP/offload.
    tied_map = TiedWeightMap(model)
    _prepare_moe_inputs(model, dtype, is_modelopt_qlora)

    # Resmooth and requantize fused layers
    # TODO: Handle mixed precision
    requantize_resmooth_fused_llm_layers(model)

    # Remove all hooks from the model
    try:
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(model, recurse=True)
    except ImportError:
        pass  # no accelerate installed → no offload hooks exist to remove

    quant_config = get_quant_config(model, is_modelopt_qlora=is_modelopt_qlora)

    _warn_on_unsynced_moe_gate_up(model)

    # Merge per-side input_quantizer amaxes BEFORE export, so the retained tied weight's single
    # input_scale covers every side's activation range (else the dropped side clips at inference).
    synced_input = sync_tied_input_amax(model, tied_map)
    if synced_input:
        print(
            f"sync_tied_input_amax: max-merged input_quantizer amaxes across "
            f"{synced_input} tied module group(s)"
        )

    return dtype, tied_map, quant_config


def pack_quantized_weights(
    model,
    dtype,
    is_modelopt_qlora: bool = False,
    keep_fused_experts: bool = False,
    *,
    allow_residue: bool = False,
) -> None:
    """Quantize every module's weight in place, then rebuild the fused MoE linears.

    ``keep_fused_experts`` is for the no-gather distributed FSDP2 export: it leaves MoE experts
    fused and sharded through the fold, so each rank materializes only its LOCAL experts instead
    of all N on every rank. The per-expert split happens later, in the writer.
    """
    # Deferred: modelopt.torch.quantization imports modelopt.torch.export, so importing the
    # per-model PTQ module at module scope here would risk an import cycle.
    from modelopt.torch.models.step3p5.modeling_ptq import _reconstruct_fused_moe_linear

    _process_quantized_modules(
        model,
        dtype,
        is_modelopt_qlora,
        keep_fused_experts=keep_fused_experts,
        allow_residue=allow_residue,
    )
    _reconstruct_fused_moe_linear(model)


def _hf_shard_flags(model: nn.Module) -> tuple[bool, bool]:
    """Return ``(fsdp2_sharded, ep_sharded)`` for an HF model about to be exported, from its plan.

    Expert parallelism shards the experts too, just not by FSDP2: transformers pre-slices the expert
    params across the EP group. The two are reported separately because a model can be both at once,
    FSDP2-dense with expert-parallel experts. A diffusers pipeline is not a module, and nothing here
    distributes one.
    """
    if not isinstance(model, nn.Module):
        return False, False
    plan = distribution_plan(model)
    return plan.is_fsdp_dense, plan.is_expert_parallel


def _process_hf_model_for_export(
    model: nn.Module, dtype: torch.dtype | None = None, is_modelopt_qlora: bool = False
) -> dict[str, Any]:
    """Fold a quantized HF model's quantizers into its weights in place; return its quant config.

    The processing half of an export, for a caller that serializes the model itself: the no-gather
    writer, which writes each rank's shard. Afterwards the model's own state dict holds the
    deployment weights. Nothing is gathered, so it runs on a live FSDP2 or expert-parallel model;
    there the fused MoE experts stay fused, since each rank folds only its local shard, and the
    writer then splits each rank's experts into per-expert tensors.
    """
    dtype, _, quant_config = _prepare_model_for_export(
        model, dtype, is_modelopt_qlora, keep_fused_experts=True
    )
    # Only the no-gather writer calls this, and only for a sharded model, so the experts stay fused
    # without reading the plan a second time.
    pack_quantized_weights(model, dtype, is_modelopt_qlora, keep_fused_experts=True)
    return quant_config


def _diffusion_quantization_target_types(model: nn.Module) -> list[str]:
    """Return stable type targets for homogeneous NVFP4 diffusion modules."""
    target_types = set()
    for sub_module in model.modules():
        if get_quantization_format(sub_module) != QUANTIZATION_NVFP4:
            continue
        if any(cls.__name__ == "WanCausalConv3d" for cls in type(sub_module).__mro__):
            target_types.add("Conv3d")
        elif is_quantlinear(sub_module):
            target_types.add("Linear")
    return sorted(target_types)


def _export_transformers_checkpoint(
    model: nn.Module,
    dtype: torch.dtype | None = None,
    is_modelopt_qlora: bool = False,
    *,
    allow_residue: bool = False,
    **kwargs,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exports the torch model to the packed checkpoint with original HF naming.

    The packed checkpoint will be consumed by the TensorRT-LLM unified converter.

    Builds the whole quantized state dict in memory, so it requires every weight to be
    resident. Models with accelerate CPU/disk offload are rejected here and handled by
    :func:`_export_transformers_checkpoint_streaming`, which materializes one layer at a
    time; :func:`export_hf_checkpoint` picks between the two.

    Under FSDP2 the shards are gathered to rank 0: **every rank must call this**, since the
    gather is a collective, but only rank 0 comes back with the weights -- the others get an
    empty dict. Callers that write the result must therefore write from rank 0 only, and rank 0
    must have room for the whole model. :func:`export_hf_checkpoint` never takes this path for
    FSDP2; it streams each rank's own share to disk instead.

    Args:
        model: the full torch model to export. The actual quantized model may be a submodule.
        dtype: the weights data type to export the unquantized layers or the default model data type if None.

    Returns:
        post_state_dict: Dict containing quantized weights. Under FSDP2 this is populated on
            rank 0 only; every other rank gets an empty dict.
        quant_config: config information to export hf_quant_cfg.json

    Raises:
        NotImplementedError: if the model has accelerate offload hooks.
        RuntimeError: if an enabled quantizer of a backend with an export converter is left after
            the converters run, or a converter rebinds a weight that FSDP2 gathered for it or
            changes the weight's shape, strides or dtype.
    """
    dtype, tied_map, quant_config = _prepare_model_for_export(
        model, dtype, is_modelopt_qlora, allow_residue=allow_residue
    )

    if is_fsdp2_model(model):
        # Imported here rather than at module scope: the streaming exporter imports the
        # shared prep helpers from this module, so a top-level import would be circular.
        from .unified_export_hf_streaming import collect_export_tensors

        # Packs each unit once it has been gathered, and keeps every unit on rank 0 -- which
        # therefore holds the whole model, so this needs the checkpoint to fit in host RAM.
        quantized_state_dict = dict(
            collect_export_tensors(model, dtype, is_modelopt_qlora, owner="rank0")
        )
    else:
        pack_quantized_weights(model, dtype, is_modelopt_qlora, allow_residue=allow_residue)
        quantized_state_dict = model.state_dict()

    # We define kv cache scale as amax / 448 for both FP8 and NVFP4 KV cache quantization.
    kv_cache_max_bound = 448
    kv_cache_postprocess_config = _get_kv_cache_postprocess_config(quant_config["quantization"])

    quantized_state_dict = postprocess_state_dict(
        quantized_state_dict,
        kv_cache_max_bound,
        kv_cache_postprocess_config,
        is_modelopt_qlora,
        tied_map=tied_map,
    )

    return quantized_state_dict, quant_config


def _fuse_qkv_linears_diffusion(
    model: nn.Module,
    dummy_forward_fn: Callable[[], None] | None = None,
    strict: bool = False,
) -> None:
    """Fuse QKV linear layers that share the same input for diffusion models.

    This function uses forward hooks to dynamically identify linear modules that
    share the same input tensor (e.g., q_proj, k_proj, v_proj in attention).
    For these modules, it unifies their input and weight amax values.

    Note: This is a simplified version for diffusion models that:
    - Handles QKV fusion (shared input detection)
    - Filters to only fuse actual QKV projection layers (not AdaLN, FFN, etc.)
    - Skips pre_quant_scale *fusion* (the export path promotes pre_quant_scale to
      module-level keys separately; see _promote_quantizer_tensors_to_module)
    - Skips FFN fusion with layernorm (TODO for future)

    Args:
        model: The diffusion model component (e.g., transformer, unet).
        dummy_forward_fn: Optional callable to run a dummy forward pass. Use this
            for diffusion-like models whose forward signature is not compatible
            with `generate_diffusion_dummy_inputs`.
    """
    quantization_format = get_quantization_format(model)

    if quantization_format == QUANTIZATION_NONE:
        return

    if dummy_forward_fn is None:
        dummy_forward_fn = generate_diffusion_dummy_forward_fn(model)

    # Collect modules sharing the same input
    try:
        input_to_linear, _ = collect_shared_input_modules(
            model, dummy_forward_fn, collect_layernorms=False
        )
    except Exception as e:
        if strict:
            raise RuntimeError(
                f"QKV fusion dummy forward failed for {type(model).__name__}; a working "
                f"dummy forward is required to export this model correctly. Original error: {e}"
            ) from e
        print(f"Warning: Failed to run dummy forward for QKV fusion: {e}")
        print("Skipping QKV fusion. Quantization may still work but amax values won't be unified.")
        return

    if not input_to_linear:
        print("No quantized linear modules found for QKV fusion.")
        return

    # Fuse the collected modules (QKV only for diffusion)
    _fuse_shared_input_modules(
        model,
        input_to_linear,
        output_to_layernorm=None,
        qkv_only=True,
        fuse_layernorms=False,
        quantization_format=quantization_format,
    )


def _detect_svdquant_rank(component: nn.Module) -> int | None:
    """Return the single SVDQuant low-rank dimension shared by the SVDQuant linears.

    ``svdquant_lora_a`` has shape ``(rank, in_features)``, so its first dimension is
    the low-rank size. A single global ``lora_rank`` is written to the checkpoint
    config, so all SVDQuant linears are expected to share one rank; an inconsistency
    is raised rather than silently recording one module's rank for all. Returns
    ``None`` when no SVDQuant LoRA factors are present.
    """
    ranks: set[int] = set()
    for _, sub_module in component.named_modules():
        weight_quantizer = getattr(sub_module, "weight_quantizer", None)
        lora_a = getattr(weight_quantizer, "svdquant_lora_a", None)
        if lora_a is not None:
            ranks.add(int(lora_a.shape[0]))
    if not ranks:
        return None
    if len(ranks) > 1:
        raise ValueError(f"Inconsistent SVDQuant ranks across modules: {sorted(ranks)}")
    return next(iter(ranks))


def _promote_quantizer_tensors_to_module(component: nn.Module) -> None:
    """Promote quantizer-owned export tensors onto their parent linear module.

    The diffusers export path saves via ``save_pretrained`` inside
    :func:`hide_quantizers_from_state_dict` (which deletes the ``weight_quantizer``
    / ``input_quantizer`` submodules) and -- unlike the transformers path -- does
    NOT run :func:`postprocess_state_dict`. Without this step the AWQ smoothing
    scale and the SVDQuant low-rank factors would be dropped from the exported
    checkpoint. We register them as module buffers under clean, AWQ-aligned keys
    so they are embedded in the component's main safetensors:

    - ``input_quantizer._pre_quant_scale`` -> ``<module>.pre_quant_scale``
      (the same key the transformers/AWQ path produces via postprocess_state_dict)
    - ``weight_quantizer.svdquant_lora_a`` -> ``<module>.svdquant_lora_a``
    - ``weight_quantizer.svdquant_lora_b`` -> ``<module>.svdquant_lora_b``

    This runs after :func:`_process_quantized_modules` (which leaves these
    quantizer buffers in place) and before ``save_pretrained``.
    """
    for _, sub_module in component.named_modules():
        if not is_quantlinear(sub_module):
            continue

        # register_buffer overwrites an existing buffer of the same name, so a
        # repeated export refreshes (rather than keeps stale) promoted tensors.
        input_quantizer = getattr(sub_module, "input_quantizer", None)
        pre_quant_scale = getattr(input_quantizer, "_pre_quant_scale", None)
        if pre_quant_scale is not None:
            sub_module.register_buffer("pre_quant_scale", pre_quant_scale.detach().clone())

        weight_quantizer = getattr(sub_module, "weight_quantizer", None)
        lora_a = getattr(weight_quantizer, "svdquant_lora_a", None)
        lora_b = getattr(weight_quantizer, "svdquant_lora_b", None)
        if lora_a is not None and lora_b is not None:
            sub_module.register_buffer("svdquant_lora_a", lora_a.detach().clone())
            sub_module.register_buffer("svdquant_lora_b", lora_b.detach().clone())


def _remove_promoted_quantizer_tensors(component: nn.Module) -> None:
    """Undo :func:`_promote_quantizer_tensors_to_module`.

    Removes the temporary module-level export buffers (``svdquant_lora_a/b`` and
    ``pre_quant_scale``) so the live module is unchanged after export, keeping
    repeated export / post-export module reuse correct. The quantizer-owned tensors
    (``weight_quantizer.svdquant_lora_a/b``, ``input_quantizer._pre_quant_scale``)
    are left untouched.
    """
    for _, sub_module in component.named_modules():
        for buffer_name in ("svdquant_lora_a", "svdquant_lora_b", "pre_quant_scale"):
            if buffer_name in getattr(sub_module, "_buffers", {}):
                del sub_module._buffers[buffer_name]


def _export_diffusers_checkpoint(
    pipe: Any,
    dtype: torch.dtype | None,
    export_dir: Path,
    components: list[str] | None,
    max_shard_size: int | str = "10GB",
    export_attention_quantizers: bool | None = None,
    save_modelopt_state: bool = False,
    **kwargs,
) -> None:
    """Internal: Export diffusion(-like) model/pipeline checkpoint.

    This function handles the export of:
    - diffusers models: DiffusionPipeline and individual ModelMixin components.
    - LTX-2 pipelines (duck-typed): exports stage-1 transformer only.

    Args:
        pipe: The model or pipeline to export.
        dtype: The data type for weight conversion. If None, will be inferred from model.
        export_dir: The directory to save the exported checkpoint.
        components: Optional list of component names to export. Only used for pipelines.
            If None, all components are exported.
        max_shard_size: Maximum size of each shard file. If the model exceeds this size,
            it will be sharded into multiple files and a .safetensors.index.json will be
            created. Use smaller values like "5GB" or "2GB" to force sharding.
        export_attention_quantizers: Preserve enabled Q/K/V BMM quantizer state for
            runtimes that consume legacy attention ``_amax`` keys, such as static FP8 FLUX.
            None preserves these keys for FLUX.1 and omits them for other diffusion
            components. Transformers components always retain them for KV-cache scales.
        save_modelopt_state: Whether to save ModelOpt state with HF checkpointing enabled.
        **kwargs: Runtime-specific post-processing options forwarded to
            :func:`_postprocess_safetensors`. See its docstring for details.
    """
    export_dir = Path(export_dir)

    # Get all pipeline components (nn.Module, tokenizers, schedulers, etc.)
    all_components = get_diffusion_components(pipe, components)

    if not all_components:
        warnings.warn("No exportable components found in the model.")
        return

    # Separate nn.Module components for quantization-aware export
    module_components = {
        name: comp for name, comp in all_components.items() if isinstance(comp, nn.Module)
    }

    # Refuse before any component is fused, packed or written.
    if any(uses_prq_quantization(comp) for comp in module_components.values()):
        raise NotImplementedError(PRQ_EXPORT_UNSUPPORTED)
    uncalibrated = {
        name: module_names
        for name, comp in module_components.items()
        if (module_names := _get_uncalibrated_static_input_module_names(comp))
    }
    if uncalibrated:
        details = "; ".join(
            f"{name}: {len(module_names)} layer(s), e.g. {module_names[0]}"
            for name, module_names in uncalibrated.items()
        )
        raise ValueError(
            f"Static input quantizers were never calibrated ({details}): the checkpoint would "
            "declare their input scales without containing them. Calibrate with data that runs "
            "these layers, or leave the layers unquantized by disabling both their weight and "
            "input quantizers."
        )

    # Best-effort diffusers pipeline check (kept for folder layout + model_index.json behavior)
    is_diffusers_pipe = False
    if HAS_DIFFUSERS:
        try:
            from diffusers import DiffusionPipeline as _DiffusionPipeline

            is_diffusers_pipe = isinstance(pipe, _DiffusionPipeline)
        except Exception:
            is_diffusers_pipe = False

    # Export each nn.Module component with quantization handling
    for component_name, component in module_components.items():
        is_quantized = has_quantized_modules(component)
        status = "quantized" if is_quantized else "non-quantized"
        print(f"Exporting component: {component_name} ({status})")

        # Determine component export directory
        # For pipelines, each component goes in a subfolder
        if is_diffusers_pipe:
            component_export_dir = export_dir / component_name
        else:
            component_export_dir = export_dir

        component_export_dir.mkdir(parents=True, exist_ok=True)

        # Infer dtype if not provided
        component_dtype = dtype if dtype is not None else infer_dtype_from_model(component)
        is_transformers_component = isinstance(component, _TRANSFORMERS_MODEL_TYPES)
        # TRT-LLM's static FP8 FLUX.1 path consumes the legacy Q/K/V amax keys.
        # Transformers components need these keys for their declared KV-cache scheme.
        keep_attention_quantizers = is_transformers_component or (
            isinstance(component, diffusers.FluxTransformer2DModel)
            if export_attention_quantizers is None
            else export_attention_quantizers
        )

        if is_quantized:
            # Fuse QKV linears that share the same input (unify amax values)
            # This is similar to requantize_resmooth_fused_llm_layers but simplified for diffusion
            # TODO: Add FFN fusion for AWQ-style quantization (pre_quant_scale is
            # promoted to module keys at export by _promote_quantizer_tensors_to_module below)
            print(f"  Running QKV fusion for {component_name}...")
            # Qwen-Image's packed-latent forward signature is non-standard; if the
            # dummy forward fails for it, fail loudly rather than silently skipping
            # fusion (which would export un-unified amax values).
            is_qwen_component = "qwen" in type(component).__name__.lower()
            # Image-conditioned Wan also requires a successful dummy forward for fusion.
            is_wan_i2v_component = (
                HAS_DIFFUSERS
                and isinstance(component, diffusers.WanTransformer3DModel)
                and getattr(getattr(component, "config", None), "image_dim", None) is not None
            )
            _fuse_qkv_linears_diffusion(component, strict=is_qwen_component or is_wan_i2v_component)

            target_types = _diffusion_quantization_target_types(component)
            if "Conv3d" in target_types and (
                kwargs.get("padding_strategy") is not None
                or kwargs.get("enable_swizzle_layout", False)
            ):
                raise NotImplementedError(
                    "NVFP4 GEMM padding/swizzling is not defined for Conv3d exports. "
                    "Export without padding_strategy/enable_swizzle_layout."
                )

            # Process quantized modules (convert weights, register scales)
            _process_quantized_modules(component, component_dtype, is_modelopt_qlora=False)

            # Promote quantizer-owned tensors (AWQ pre_quant_scale and SVDQuant
            # LoRA factors) onto the module so they survive
            # hide_quantizers_from_state_dict and are embedded in the component's
            # main safetensors under clean, AWQ-aligned keys.
            _promote_quantizer_tensors_to_module(component)

            # Build the quantization config + save inside try/finally so the temporary
            # promoted buffers are always removed, even if save / post-process / config
            # update raises (keeps the live module reusable for a repeated export).
            try:
                quant_config = get_quant_config(
                    component,
                    is_modelopt_qlora=False,
                    # Native diffusion components (including LTX-2) have no KV cache.
                    include_kv_cache=is_transformers_component,
                )
                if quant_config:
                    quantization_details = quant_config.get("quantization", {})
                    # Record the SVDQuant low-rank size so consumers know the LoRA shape.
                    if quantization_details.get("quant_algo") == "NVFP4_SVD":
                        svdquant_rank = _detect_svdquant_rank(component)
                        if svdquant_rank is not None:
                            quantization_details["lora_rank"] = svdquant_rank
                hf_quant_config = (
                    convert_hf_quant_config_format(quant_config, target_types=target_types)
                    if quant_config
                    else None
                )

                # Save the component
                # - diffusers ModelMixin.save_pretrained does NOT accept state_dict parameter
                # - for non-diffusers modules (e.g., LTX-2 transformer), fall back to torch.save
                if hasattr(component, "save_pretrained"):
                    with hide_quantizers_from_state_dict(component, keep_attention_quantizers):
                        component.save_pretrained(
                            component_export_dir,
                            max_shard_size=max_shard_size,
                            save_modelopt_state=save_modelopt_state,
                        )
                else:
                    with hide_quantizers_from_state_dict(component, keep_attention_quantizers):
                        _save_component_state_dict_safetensors(component, component_export_dir)

                # Post-process — merge, metadata, padding, swizzle
                _postprocess_safetensors(
                    component_export_dir,
                    pipe,
                    hf_quant_config=hf_quant_config,
                    **kwargs,
                )

                # Update config.json with quantization info
                if hf_quant_config is not None:
                    config_path = component_export_dir / "config.json"
                    if config_path.exists():
                        with open(config_path) as file:
                            config_data = json.load(file)
                        config_data["quantization_config"] = hf_quant_config
                        with open(config_path, "w") as file:
                            json.dump(config_data, file, indent=4)
            finally:
                # Drop the temporary promoted export buffers so the live module is
                # unchanged after export (supports repeated export / module reuse).
                _remove_promoted_quantizer_tensors(component)
        # Non-quantized component: just save as-is
        elif hasattr(component, "save_pretrained"):
            component.save_pretrained(
                component_export_dir,
                max_shard_size=max_shard_size,
                save_modelopt_state=save_modelopt_state,
            )
        else:
            _save_component_state_dict_safetensors(component, component_export_dir)

        # Update config.json with sparse attention info (both quantized and non-quantized)
        if export_sparse_attention_config is not None:
            sparse_attn_config = export_sparse_attention_config(component, for_diffusion=True)
            if sparse_attn_config is not None:
                config_path = component_export_dir / "config.json"
                if config_path.exists():
                    with open(config_path) as file:
                        config_data = json.load(file)
                    config_data["sparse_attention_config"] = sparse_attn_config
                    with open(config_path, "w") as file:
                        json.dump(config_data, file, indent=4)
                    print(f"  Added sparse_attention_config to {config_path.name}")

        print(f"  Saved to: {component_export_dir}")

    # Export non-nn.Module components (tokenizers, schedulers, feature extractors, etc.)
    if is_diffusers_pipe:
        for component_name, component in all_components.items():
            # Skip nn.Module components (already handled above)
            if isinstance(component, nn.Module):
                continue

            component_export_dir = export_dir / component_name
            component_export_dir.mkdir(parents=True, exist_ok=True)

            print(f"Exporting component: {component_name} ({type(component).__name__})")

            # Handle different component types
            if hasattr(component, "save_pretrained"):
                # Tokenizers, feature extractors, image processors
                component.save_pretrained(component_export_dir)
            elif hasattr(component, "save_config"):
                # Schedulers
                component.save_config(component_export_dir)
            else:
                warnings.warn(
                    f"Component '{component_name}' of type {type(component).__name__} "
                    "does not have save_pretrained or save_config method. Skipping."
                )
                continue

            print(f"  Saved to: {component_export_dir}")

    # For pipelines, also save model_index.json
    if is_diffusers_pipe:
        model_index_path = export_dir / "model_index.json"
        is_partial_export = components is not None

        # For full export, preserve original model_index.json when possible.
        # For partial export, skip this to avoid listing non-exported components.
        if not is_partial_export:
            source_path = getattr(pipe, "name_or_path", None) or getattr(
                getattr(pipe, "config", None), "_name_or_path", None
            )
            if source_path:
                candidate_model_index = Path(source_path) / "model_index.json"
                if candidate_model_index.exists():
                    with open(candidate_model_index) as file:
                        model_index = json.load(file)
                    with open(model_index_path, "w") as file:
                        json.dump(model_index, file, indent=4)

        # Full-export fallback to Diffusers-native config serialization.
        # Partial export skips this for the same reason as above.
        if not is_partial_export and not model_index_path.exists() and hasattr(pipe, "save_config"):
            pipe.save_config(export_dir)

        # Preserve pipeline settings while listing only the exported components.
        if not model_index_path.exists() and hasattr(pipe, "config") and pipe.config is not None:
            pipeline_components = pipe.components
            model_index = {
                key: value
                for key, value in json.loads(pipe.to_json_string()).items()
                if key not in pipeline_components and not key.startswith("_")
            }
            model_index.update(
                {
                    "_class_name": type(pipe).__name__,
                    "_diffusers_version": diffusers.__version__,
                }
            )
            for name, comp in all_components.items():
                module = type(comp).__module__
                library = module.split(".")[0]
                model_index[name] = [library, type(comp).__name__]

            with open(model_index_path, "w") as file:
                json.dump(model_index, file, indent=4)

    _drop_stale_residue_metadata(export_dir)
    print(f"Export complete. Saved to: {export_dir}")


# TODO: Remove this workaround once HuggingFace fixes revert_weight_conversion to handle
# scalar (0-d) tensors. transformers' Chunk.convert() calls torch.chunk() on quantization
# scale buffers that are 0-d scalars, raising RuntimeError ("chunk expects at least a
# 1-dimensional tensor"). Confirmed in transformers 5.12.0.
# See: transformers/core_model_loading.py, Chunk.convert()
def _revert_weight_conversion_noop(model: Any, state_dict: dict) -> dict:
    """No-op replacement for transformers' revert_weight_conversion."""
    return state_dict


def _try_patch_module(mod_path: str) -> tuple[Any, Any] | None:
    """Try to patch revert_weight_conversion in a single module."""
    try:
        mod = importlib.import_module(mod_path)
        if hasattr(mod, "revert_weight_conversion"):
            original = getattr(mod, "revert_weight_conversion")
            setattr(mod, "revert_weight_conversion", _revert_weight_conversion_noop)
            return (mod, original)
    except (ImportError, AttributeError):
        pass
    return None


def _patch_revert_weight_conversion() -> list[tuple[Any, Any]]:
    """Patch revert_weight_conversion in transformers to avoid RuntimeError on scalar tensors."""
    patches: list[tuple[Any, Any]] = []
    for mod_path in [
        "transformers.core_model_loading",
        "transformers.modeling_utils",
    ]:
        result = _try_patch_module(mod_path)
        if result is not None:
            patches.append(result)
    return patches


def _unpatch_revert_weight_conversion(patches: list[tuple[Any, Any]]) -> None:
    """Restore the original revert_weight_conversion functions."""
    for mod, original in patches:
        mod.revert_weight_conversion = original


def _sanitize_generation_config_for_save(model: torch.nn.Module) -> None:
    """Force ``do_sample=True`` when generation_config has ``top_k``/``top_p`` set.

    Newer transformers reject ``do_sample=False`` mixed with sampling attrs in
    ``save_pretrained``'s strict validate.
    """
    gc = getattr(model, "generation_config", None)
    if gc is None:
        return
    if getattr(gc, "top_k", None) is not None or getattr(gc, "top_p", None) is not None:
        gc.do_sample = True


def _copy_non_model_files_from_source(model: nn.Module, export_dir: "str | Path") -> None:
    """Copy the source checkpoint's non-model files into the export, from local disk only.

    See ``copy_non_model_files``. Exporters never fetch from the Hub: a model loaded by Hub ID
    gets a warning instead, since its cache holds only the files loading needed.
    """
    source = _source_checkpoint(model)
    if source is None:
        return
    if not Path(source).is_dir():
        warnings.warn(
            f"The source checkpoint {source!r} is not a local directory, so its non-model files "
            "(tokenizer, processor, remote code, chat templates, ...) were not copied into the "
            "export. Get a local copy first with modelopt.torch.export.ensure_local_checkpoint "
            "and load the model from that directory."
        )
        return
    copy_non_model_files(source, export_dir)


def save_non_weight_artifacts(model: nn.Module, export_dir: Path) -> None:
    """Write config.json and generation_config.json, then copy the source's non-model files.

    For exporters that stream weights out themselves and never hand a state dict to
    ``save_pretrained``, which is not an option here: MoE models (e.g. DSR1) share expert
    storage across layers, so safetensors' shared-tensor check fires even on an empty dict.
    The non-model files include the ``*.py`` modules ``trust_remote_code`` checkpoints (e.g.
    NemotronH) need.
    """
    _sanitize_generation_config_for_save(model)
    # transformers' own revert_weight_conversion cannot handle quantized state dicts.
    patches = _patch_revert_weight_conversion()
    try:
        model.config.save_pretrained(str(export_dir))
    finally:
        _unpatch_revert_weight_conversion(patches)

    if getattr(model, "generation_config", None) is not None:
        with contextlib.suppress(Exception):
            model.generation_config.save_pretrained(str(export_dir))

    _copy_non_model_files_from_source(model, export_dir)


def export_speculative_decoding(
    model: torch.nn.Module,
    dtype: torch.dtype | None = None,
    export_dir: Path | str = tempfile.gettempdir(),
) -> None:
    """Export speculative decoding HuggingFace model checkpoint."""
    assert has_spec_opt(model), "Model is not optimized for speculative decoding."
    _reject_residue_export(model)

    exporter: SpeculativeDecodingExporter = model.get_exporter()
    exporter.export(export_dir, dtype)


def _write_hf_export_config(
    model: nn.Module,
    hf_quant_config: dict | None,
    export_dir: Path,
) -> None:
    """Write hf_quant_config.json (if quantized) and embed quantization_config into config.json."""
    quantization_details = (hf_quant_config or {}).get("quantization", {})
    is_quantized_export = (
        quantization_details.get("quant_algo") is not None
        or quantization_details.get("kv_cache_quant_algo") is not None
    )
    quantization_config = None
    if hf_quant_config is not None and is_quantized_export:
        with open(f"{export_dir}/hf_quant_config.json", "w") as file:
            json.dump(hf_quant_config, file, indent=4)
        quantization_config = convert_hf_quant_config_format(hf_quant_config)

    original_config = f"{export_dir}/config.json"
    with open(original_config) as file:
        config_data = json.load(file)
    # Read only when a restore can use it: transformers' layer-type remap, or a remote
    # ``AutoConfig`` that may read the source's field names.
    auto_map = config_data.get("auto_map")
    has_auto_config = isinstance(auto_map, dict) and "AutoConfig" in auto_map
    needs_source = has_auto_config or remap_legacy_layer_types is not None
    source_config = _source_config_json(model) if needs_source else None
    if remap_legacy_layer_types is not None:
        # Before the sanitize step: it trims trailing MTP entries from layer_types, and the
        # restore only matches a list that is still exactly the remap of the source's.
        _restore_source_layer_types(config_data, source_config, getattr(model, "config", None))
    sanitize_hf_config_for_deployment(config_data, model, source_config)
    if quantization_config is not None:
        config_data["quantization_config"] = quantization_config
    if export_sparse_attention_config is not None:
        sparse_attn_config = export_sparse_attention_config(model)
        if sparse_attn_config is not None:
            config_data["sparse_attention_config"] = sparse_attn_config
    with open(original_config, "w") as file:
        json.dump(config_data, file, indent=4)


def _revert_hf_quant_config_names(
    hf_quant_config: dict,
    name_mapper: Callable[[str], str],
    *,
    module_names: Iterable[str] = (),
) -> dict:
    """Return a name-reverted copy, leaving the input untouched if mapping fails."""
    mapped_quant_config = copy.deepcopy(hf_quant_config)
    revert_quant_config_names(
        mapped_quant_config.get("quantization", {}), name_mapper, module_names=module_names
    )
    return mapped_quant_config


def _revert_quant_config_names_best_effort(
    model: nn.Module, hf_quant_config: dict | None
) -> dict | None:
    """Rename the quant config's modules back to their original checkpoint names.

    On failure it warns and keeps the current names, so the config still matches the weights.
    """
    try:
        name_mapper = build_reverse_name_mapper(model)
        if name_mapper is not None and hf_quant_config:
            # Parameter owners only, as the resident export passes: a container or quantizer whose
            # name a rename moves into a wildcard would expand that wildcard into every module.
            return _revert_hf_quant_config_names(
                hf_quant_config,
                name_mapper,
                module_names={name.rpartition(".")[0] for name, _ in model.named_parameters()},
            )
    except Exception as exc:
        warnings.warn(
            f"Quant-aware reverse weight conversion skipped ({exc}); exported tensor "
            "names may not match the original HF hub checkpoint."
        )
    return hf_quant_config


def _source_checkpoint(model: nn.Module) -> str | None:
    """Where the model's original checkpoint lives, or ``None`` if nothing is known.

    Prefers ``_modelopt_source_checkpoint`` (recorded at load time by
    ``record_unplaced_source_keys``). A model that reached export without going through that path
    still knows its own provenance via ``config._name_or_path``, and the several places this is
    asked must agree on the answer -- otherwise, for instance, a weight is carried but its off-index
    tensors never reach ``exclude_modules`` because the two halves disagreed about where the
    checkpoint was.
    """
    # ``or None``: a model built with ``from_config`` has ``_name_or_path == ""``, which would
    # otherwise name the current directory.
    return (
        getattr(model, "_modelopt_source_checkpoint", None)
        or getattr(getattr(model, "config", None), "_name_or_path", None)
        or None
    )


def _source_config_json(model: nn.Module) -> Any:
    """The source checkpoint's ``config.json`` as parsed, or ``{}`` if it cannot be read.

    Read through ``resolve_checkpoint_file``, which keeps the file inside the checkpoint directory
    and bounds its size.
    """
    ckpt = _source_checkpoint(model)
    # RuntimeError: a symlink loop on Python < 3.13, and the RecursionError of a deeply nested file.
    with contextlib.suppress(OSError, ValueError, RuntimeError):
        if ckpt:
            return json.loads(
                resolve_checkpoint_file(Path(ckpt), "config.json").read_text(encoding="utf-8")
            )
    return {}


def _remapped_layer_types(layer_types: list) -> list | None:
    """Transformers' remap of ``layer_types``, or ``None`` when it cannot be applied.

    The remap is a transformers internal, and this runs on the last write of an export, so a
    changed contract warns and leaves the config as transformers wrote it.
    """
    if remap_legacy_layer_types is None or not all(isinstance(t, str) for t in layer_types):
        return None
    try:
        return remap_legacy_layer_types(layer_types)
    except Exception as exc:
        warnings.warn(f"Could not restore the source layer_types spelling ({exc}).")
        return None


def _restore_source_layer_types(config_data: dict, source: Any, config: Any) -> None:
    """Spell ``layer_types`` as the source ``config.json`` does, in the config and its sub-configs.

    transformers renames some layer types on load (``deepseek_sparse_attention`` becomes
    ``indexed_attention`` in 5.18), and runtimes validate against the names the checkpoint ships.
    The source's list is restored only where it is exactly what transformers' remap turns it into,
    so a list the export edited or trimmed keeps its handling. Only the live config nodes are
    followed, not any dict that happens to sit in the file.
    """
    if not isinstance(source, dict):
        return
    for key in ("layer_types", "mtp_layer_types"):  # the lists transformers' remap rewrites
        source_types = source.get(key)
        remapped = _remapped_layer_types(source_types) if isinstance(source_types, list) else None
        if remapped is not None and remapped == config_data.get(key):
            config_data[key] = source_types
    for key, sub_config in getattr(config, "__dict__", {}).items():
        if isinstance(sub_config, _TRANSFORMERS_CONFIG_TYPES) and isinstance(
            config_data.get(key), dict
        ):
            _restore_source_layer_types(config_data[key], source.get(key), sub_config)


def carryable_unplaced_keys(model: nn.Module) -> list[str]:
    """Unplaced checkpoint keys a shard actually provides.

    ``_modelopt_unplaced_source_keys`` answers "does the model have a parameter for this key",
    which is a wider question than "is there a tensor to carry". Checkpoints routinely list keys
    no shard backs -- a stale ``rotary_emb.inv_freq`` buffer, leftovers after a
    ``conversion_mapping`` rename -- and those carry nothing. Callers that want to know whether
    real weights would be dropped must ask this, not the raw recorded list.

    Best-effort by design: it is used to decide how loudly to complain, so an unreadable index
    answers "nothing to carry" rather than raising from inside a diagnostic.
    """
    ckpt = _source_checkpoint(model)
    if not ckpt or not Path(ckpt).is_dir():
        return []
    keys = unplaced_keys_for(model, ckpt)
    if not keys:
        return []
    try:
        located = locate_source_keys(ckpt, keys)
    except Exception:
        return []
    return sorted(located)


def off_index_tensor_names(model: nn.Module) -> list[str]:
    """Tensor names in the checkpoint's off-index weight files.

    Those files (GLM-4.7's ``mtp.safetensors``) are copied into the export verbatim by
    :func:`~modelopt.torch.utils.plugins.hf_checkpoint_utils.copy_off_index_safetensors` rather
    than loaded, so they are never among the unplaced source keys and
    :func:`carryable_unplaced_keys` cannot see them -- yet their tensors land in the export in
    original precision exactly like a carried weight, and must reach ``exclude_modules`` the same
    way. Before this mechanism existed
    ``_add_mtp_exclusions`` covered them by globbing for ``mtp*``.

    Reads safetensors headers only, never tensor data, and stays silent when those files or the
    library cannot be read: an absent exclusion is a deployment problem, but so is an export that
    dies while computing one.
    """
    ckpt = _source_checkpoint(model)
    if not ckpt or not Path(ckpt).is_dir():
        return []
    try:
        names: list[str] = []
        for file_name in off_index_safetensors_files(ckpt):
            with safe_open(str(Path(ckpt) / file_name), framework="pt") as f:
                names.extend(f.keys())
        return sorted(set(names))
    except Exception:
        return []


def unplaced_keys_for(model: nn.Module, ckpt: "str | Path") -> list[str]:
    """The source keys the model has no parameter for, as recorded when it was loaded.

    The loaders that build a model for export --
    :func:`~modelopt.torch.utils.plugins.model_load_utils.load_pretrained` and
    ``parallel_load_and_prepare_fsdp2`` -- work this out once, at load time
    (``record_unplaced_source_keys``), and the export only reads it back. A model loaded some other
    way, by a caller's own ``from_pretrained`` say, has no record: the same derivation then runs
    once, here, and is recorded so nothing derives it again.

    That derivation needs ``model_load_utils``, which imports transformers and accelerate at module
    scope. Where those are absent an unrecorded model carries nothing, with a warning; a recorded
    one needs neither.
    """
    # Local import breaks the cycle: layerwise_export imports this module.
    from .layerwise_export import LAYERWISE_EXPORTER_ATTR

    exporter = getattr(model, LAYERWISE_EXPORTER_ATTR, None)
    snapshot = getattr(exporter, "_source_key_snapshot", None)
    if snapshot is not None and snapshot[0] == str(ckpt):
        return list(snapshot[1])

    if hasattr(model, "_modelopt_unplaced_source_keys"):
        return list(model._modelopt_unplaced_source_keys)
    try:
        from modelopt.torch.utils.plugins.model_load_utils import record_unplaced_source_keys

        return record_unplaced_source_keys(model, str(ckpt))
    except Exception as exc:
        warnings.warn(
            f"Could not derive unplaced source keys ({exc}), so the export carries none. Loading "
            "with modelopt.torch.utils.plugins.model_load_utils.load_pretrained records them."
        )
        return []


# Placeholder for keys_only resolution: the name is real, the tensor is never read.
_NO_TENSOR: Any = None


def read_unplaced_weights(model: nn.Module, *, keys_only: bool = False) -> dict[str, torch.Tensor]:
    """Read back checkpoint weights the model never loaded, so the export stays complete.

    A checkpoint can hold parameters the built model has no home for -- an MTP head, an auxiliary
    tower -- which means quantization never sees them and they would be missing from the exported
    checkpoint unless they are copied across verbatim. The loader records which keys those were
    (:attr:`_modelopt_unplaced_source_keys`) and where they came from (see :func:`unplaced_keys_for`);
    this reads them on demand rather than holding them in memory from load to export.

    Deliberately architecture-agnostic: the question asked at load time was "does the model have a
    parameter for this checkpoint key", not "is this an MTP head", so anything the model did not
    load is carried through. Returns an empty dict when there is no source checkpoint to read.

    Best-effort: a checkpoint that cannot be re-read warns rather than failing the export, since
    the rest of the weights are already correct.

    With ``keys_only`` the shard lookup still runs -- so the answer matches what a real read would
    carry -- but no tensor is loaded and the values are ``None``. Ranks that do not write the extra
    state use this: the FSDP2 writer only emits ``extra_state_dict`` from rank 0, so having every
    rank materialize an MTP head (10 GB+ in bf16 on a large MoE) is host memory read and dropped.
    """
    # These are pure filesystem checks and deliberately sit ABOVE the try below: deciding that
    # there is nothing to carry must not depend on an optional import succeeding.
    ckpt = _source_checkpoint(model)
    if not ckpt or not Path(ckpt).is_dir():
        # A hub id rather than a local path, or no provenance at all -- nothing to read. Quiet
        # when nothing was recorded, because there is no reason to think anything is missing. But
        # if the loader DID record unplaced keys, they are about to be dropped, and dropping them
        # silently is the failure this whole path exists to prevent.
        recorded = getattr(model, "_modelopt_unplaced_source_keys", None) or []
        if recorded:
            warnings.warn(
                f"Could not copy {len(recorded)} unplaced source weight(s) into the export: "
                f"the source checkpoint is not a readable directory ({ckpt}); "
                "the checkpoint will be missing them."
            )
        return {}
    # A checkpoint with no safetensors at all (pytorch_model.bin) has nothing this path can read.
    # Returning quietly is right: there is nothing to carry, so warning about weights "missing"
    # from the export would be alarming and wrong.
    if (
        not (Path(ckpt) / "model.safetensors.index.json").exists()
        and not (Path(ckpt) / "model.safetensors").exists()
    ):
        return {}

    keys: list[str] | None = None
    try:
        keys = unplaced_keys_for(model, ckpt)
        if not keys:
            return {}

        by_file: dict[str, list[str]] = {}
        for k, shard in locate_source_keys(ckpt, list(keys)).items():
            by_file.setdefault(shard, []).append(k)

        if keys_only:
            # The caller wants the names, not the bytes: every rank needs an identical key list
            # to build an identical quant config, but only the writing rank should pay the memory.
            return dict.fromkeys(
                (k for shard_keys in by_file.values() for k in shard_keys), _NO_TENSOR
            )

        out: dict[str, torch.Tensor] = {}
        for shard, shard_keys in by_file.items():
            with safe_open(str(Path(ckpt) / shard), framework="pt") as f:
                for k in shard_keys:
                    out[k] = f.get_tensor(k)
    except Exception as exc:
        # ``keys`` can still be None here -- the failure may land before it is resolved (a failed
        # import, or unplaced_source_keys itself raising). Counting it unconditionally would throw
        # from inside the handler whose whole job is to leave the export standing.
        count = f"{len(keys)} " if keys is not None else ""
        warnings.warn(
            f"Could not copy {count}unplaced source weight(s) into the export ({exc}); "
            "the checkpoint will be missing them."
        )
        return {}
    if out and not keys_only:
        print_rank_0(
            f"Carrying {len(out)} source weight(s) the model never loaded into the export "
            f"(e.g. {min(out)})"
        )
    return out


# Config attributes a distributed load sets to describe THIS RUN rather than the checkpoint: the
# DistributedConfig transformers stamps on the config when it shards the model (the EP degree and tp
# plan the export happened to use; not JSON-serializable either), and the base_model_ep_plan the EP
# loader swapped to the torch_a2a styles, which exist only while ModelOpt is imported.
_DISTRIBUTED_RUN_CONFIG_ATTRS = ("distributed_config", "base_model_ep_plan")


@contextlib.contextmanager
def _source_distributed_config_attrs(model: nn.Module):
    """Within the block, every config holds the run attributes its source ``config.json`` declared.

    transformers drops ``base_model_tp_plan`` and ``base_model_pp_plan`` when it serializes a config,
    but not ``base_model_ep_plan``, so without this the export ships a plan whose styles nothing but
    ModelOpt can load. Each config -- the root and every nested one, e.g. a VLM's ``text_config``,
    where the plan lives -- gets the value its source ``config.json`` holds at the same place, or
    loses the attribute when the source has none: the config a single-GPU export writes. A source
    that cannot be read counts as having none. The run's values come back on exit, since the
    sharded model still reads them (transformers' ``tp_plan`` checks ``distributed_config``).
    """
    source = _source_config_json(model)

    _missing = object()
    saved: list[tuple[Any, str, Any]] = []

    def use_source(config: Any, source: Any) -> None:
        source = source if isinstance(source, dict) else {}
        for attr in _DISTRIBUTED_RUN_CONFIG_ATTRS:
            if attr in vars(config) or attr in source:
                saved.append((config, attr, vars(config).get(attr, _missing)))
                if attr in source:
                    setattr(config, attr, source[attr])
                elif attr in vars(config):
                    delattr(config, attr)
        for key, sub_config in list(vars(config).items()):
            if isinstance(sub_config, _TRANSFORMERS_CONFIG_TYPES):
                use_source(sub_config, source.get(key))

    try:
        use_source(model.config, source)
        yield
    finally:
        for config, attr, value in reversed(saved):
            if value is _missing:
                if attr in vars(config):
                    delattr(config, attr)
            else:
                setattr(config, attr, value)


def _write_base_config(model: nn.Module, export_dir: Path) -> None:
    """Write the no-gather export's non-weight files, once every rank has written its shards.

    ``save_non_weight_artifacts`` writes them, as it does for the FSDP2 streaming writer; this
    keeps the config attributes an expert-parallel run sets out of config.json.
    """
    with _source_distributed_config_attrs(model):
        save_non_weight_artifacts(model, export_dir)


def _no_gather_export_asked() -> bool:
    """Whether ``MODELOPT_FSDP2_EXPORT`` picks the no-gather writer for an FSDP2-sharded export."""
    return env.fsdp2_export() == "nogather"


def export_hf_checkpoint(
    model: Any,
    dtype: torch.dtype | None = None,
    export_dir: Path | str = tempfile.gettempdir(),
    save_modelopt_state: bool = False,
    components: list[str] | None = None,
    extra_state_dict: dict[str, torch.Tensor] | None = None,
    max_shard_size: int | str = "10GB",
    **kwargs,
):
    """Export quantized HuggingFace model checkpoint (transformers or diffusers).

    This function automatically detects whether the model is from transformers
    or diffusers and applies the appropriate export logic.

    Residue Linear layers additionally write ``residue_kernel_metadata.json`` for
    a residue-aware runtime, using extended weights or a single weight for full-channel residue.
    Export replaces weights in place and removes residue indices from the state dict.
    Save a ModelOpt checkpoint and finish QDQ evaluation before calling this function;
    the exported directory, including its metadata JSON, is for deployment runtimes.

    Under ``torch.distributed`` (e.g. FSDP2), all ranks participate in the
    collective state-dict gather inside ``_export_transformers_checkpoint``;
    only rank 0 writes files. A final barrier syncs the other ranks. A model
    every rank holds whole (neither sharded nor offloaded) is written by rank 0
    alone, as ``save_pretrained`` does, and the other ranks return without
    waiting for it.

    Args:
        model: The full torch model to export. The actual quantized model may be a submodule.
            Supports both transformers models (e.g., LlamaForCausalLM) and diffusers
            models/pipelines (e.g., StableDiffusionPipeline, UNet2DConditionModel).
        dtype: The weights data type to export the unquantized layers or the default
            model data type if None.
        export_dir: The target export path.
        save_modelopt_state: Whether to save the modelopt state_dict.
        components: Only used for diffusers pipelines. Optional list of component names
            to export. If None, all components are exported.
        extra_state_dict: Extra state dictionary to add to the exported model.
        max_shard_size: Maximum size of each safetensors shard file. Defaults to "10GB".
        **kwargs: Runtime-specific post-processing options forwarded to
            :func:`_postprocess_safetensors` for diffusion model exports.
            See its docstring for supported keys. Diffusion exports also accept
            ``export_attention_quantizers=True`` to retain enabled Q/K/V BMM quantizer
            state for runtimes using legacy ``*_bmm_quantizer._amax`` keys, or False
            to omit it. When unspecified, FLUX.1 retains enabled Q/K/V quantizers for
            runtime compatibility; other diffusion components omit them.
            Transformers components always retain them for KV-cache scales.
    """
    from .layerwise_export import LAYERWISE_EXPORTER_ATTR

    residue_metadata = _check_residue_export(model, components)
    exporter = getattr(model, LAYERWISE_EXPORTER_ATTR, None)
    if residue_metadata:
        if exporter is not None:
            raise NotImplementedError("Residue export does not support layerwise checkpoints.")

        if save_modelopt_state:
            raise ValueError(
                "Save a residue ModelOpt checkpoint separately before deployment export."
            )
        _reject_residue_state_overrides(residue_metadata, extra_state_dict)
    # Weights the model never loaded (MTP head, auxiliary tower, ...) are copied straight from the
    # source so the exported checkpoint is the complete model. Merged here, ahead of the path
    # dispatch, so the gather and no-gather writers behave identically. An explicit extra_state_dict
    # wins on conflict: the caller asked for that tensor by name.
    # Only the rank that writes extra_state_dict should read it. _export_fsdp2_checkpoint_streaming
    # emits it from rank 0 alone, so on the other ranks a full read is host memory spent and thrown
    # away -- and the carried set is the large stuff. The KEY list is still resolved everywhere,
    # because get_quant_config runs per rank and the configs have to agree.
    # Expert parallelism shards the experts too, just not by FSDP2 -- transformers pre-slices the
    # expert params across the EP group. Computed here rather than with the other predicates below
    # because the carry-over gate needs it and runs ahead of them (the layerwise and diffusers paths
    # return before those are reached).
    _fsdp2_sharded, _ep_sharded = _hf_shard_flags(model)
    # Under expert parallelism each rank holds only its own experts' ModelOpt state, so the
    # rank-0 save would write an incomplete one. Refused before any collective, alike on every rank.
    if _ep_sharded and save_modelopt_state:
        raise NotImplementedError(
            "save_modelopt_state=True is not supported for an expert-parallel export: each rank "
            "holds only its own experts' ModelOpt state."
        )
    if _fsdp2_sharded and _ep_sharded:
        plan = distribution_plan(model)
        # With fewer expert-parallel ranks than the world, FSDP2 shards the dense part within each
        # expert-parallel group and replicates it across them, and the no-gather writer every
        # expert-parallel export takes assembles a dense tensor only from a dim-0 shard over the
        # whole world. Refused here, before anything is folded, not after the export has begun.
        if plan.edp > 1:
            raise NotImplementedError(
                f"The export cannot write this plan's dense part: with ep_size={plan.ep_size} of "
                f"world_size={plan.world_size} and dense='fsdp', it is sharded within each of the "
                f"{plan.edp} expert-parallel groups and replicated across them. Set "
                f"MODELOPT_EP_DEGREE={plan.world_size} if that divides the expert count, or "
                "MODELOPT_FSDP_SIZE=1 to replicate the dense part."
            )
    if _ep_sharded:
        # An offloaded model would take the streaming path below, which is not expert-parallel-aware:
        # every rank would write its own experts over the others', with no error. Offload is set up
        # per rank, so the ranks decide together and refuse alike, before anything is folded.
        if all_reduce("accelerate offload", lambda: has_accelerate_offload(model), any):
            raise NotImplementedError(
                "An expert-parallel export cannot take the offloaded streaming path: it is not "
                "expert-parallel-aware, and every rank would write its own experts over the "
                "others'. Load the expert-parallel model without accelerate offload."
            )
        # Each rank holds only its own experts' quantizers, so they are agreed on before any folds.
        _agree_on_fused_expert_quantization(model)
    _check_export_offload(model)
    # Either form of sharding, including the hybrid where both hold: a model can be FSDP2-dense AND
    # expert-parallel, so these are tracked separately rather than as an either/or.
    _sharded_export = _ep_sharded or _fsdp2_sharded
    # A sharded export reads and hands over the carried weights on rank 0 alone, since both sharded
    # writers take extra_state_dict from that one sender: on any other rank, reading them (889
    # tensors on GLM-5.3-Flash, its MTP layer) would be host memory spent for nothing. This gates
    # the tensors only. Every rank still resolves their names, which _modelopt_carried_over_names
    # below records alike on every rank for the quant config.
    _writes_extra = not _sharded_export or torch.distributed.get_rank() == 0
    _carried: dict = {}

    def carried_over_names() -> list[str]:
        # Everything the export writes in original precision straight from the source, by either
        # mechanism: tensors carried here, and the off-index weight files copied verbatim alongside.
        # get_quant_config reads this to seed exclude_modules; recorded here because it runs before
        # that, and because only this point knows what was actually written rather than what was
        # merely unplaced.
        _carried.update(read_unplaced_weights(model, keys_only=not _writes_extra))
        return sorted({*_carried, *off_index_tensor_names(model)})

    if _sharded_export:
        # Rank 0 reads the source here and sends every rank its names, so a failure of that read
        # fails every rank rather than leave the others waiting in the export's first collective.
        model._modelopt_carried_over_names = broadcast_from("carried weights", carried_over_names)
    else:
        carried_names = carried_over_names()
        if residue_metadata:
            _reject_residue_state_overrides(residue_metadata, _carried)
        model._modelopt_carried_over_names = carried_names
    if _writes_extra and _carried:
        extra_state_dict = {**_carried, **(extra_state_dict or {})}

    if exporter is not None:
        if save_modelopt_state:
            warnings.warn(
                "save_modelopt_state=True is not supported in the layerwise export "
                "path and will be ignored."
            )
        # Per-layer export wrote the shards during calibration; this writes the rest.
        exporter.finalize(extra_state_dict=extra_state_dict)
        # Into the exporter's directory, which is where finalize() wrote: export_dir may differ
        # when the recipe's layerwise.export_dir chose it.
        if _writes_extra:
            copy_off_index_safetensors(_source_checkpoint(model), exporter.export_dir)
        _drop_stale_residue_metadata(exporter.export_dir)
        return

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    is_diffusers_obj = False
    if HAS_DIFFUSERS:
        is_diffusers_obj = is_diffusers_object(model)
    if is_diffusers_obj:
        _export_diffusers_checkpoint(
            model,
            dtype,
            export_dir,
            components,
            max_shard_size,
            save_modelopt_state=save_modelopt_state,
            **kwargs,
        )
        return

    is_fsdp2_sharded = _fsdp2_sharded

    # An expert-parallel model is sharded too, just not by FSDP2: transformers pre-slices the expert
    # params across the EP group, so save_pretrained sees a tensor-parallel model and refuses it
    # outright. There is no gather fallback for that shape, so EP always takes the no-gather writer,
    # FSDP2-sharded dense included (the hybrid is both at once). A model sharded by FSDP2 alone keeps
    # the existing path unless MODELOPT_FSDP2_EXPORT=nogather opts it in, as rank 0 reads it: the
    # two writers issue different collectives, so ranks that read their environments differently
    # would wait in collectives the others never join. Derived from _ep_sharded above so the
    # carry-over gate and this cannot disagree about what EP is.
    is_ep_sharded = _ep_sharded
    use_no_gather_writer = is_ep_sharded or (
        is_fsdp2_sharded and broadcast_from("MODELOPT_FSDP2_EXPORT", _no_gather_export_asked)
    )

    # The rank used to gate the single-writer steps below. It must be the real rank whenever the
    # checkpoint is written cooperatively -- under expert parallelism every process would otherwise
    # read 0 here, all of them would rewrite config.json at once, and one would truncate the file
    # another was reading. The save_pretrained path below sets it to the real rank as well; the
    # offloaded streaming path writes the whole checkpoint from every process.
    rank = torch.distributed.get_rank() if (is_fsdp2_sharded or is_ep_sharded) else 0
    # Offloaded models take the streaming path: it materializes one layer at a time and
    # writes each straight to a shard file, so peak memory is one layer plus one shard
    # buffer instead of the whole quantized state dict.
    _offloaded = has_accelerate_offload(model)

    error: BaseException | None = None
    try:
        if _offloaded:
            # Imported here rather than at module scope: the streaming exporter imports the
            # shared prep helpers from this module, so a top-level import would be circular.
            from .unified_export_hf_streaming import _export_transformers_checkpoint_streaming

            if save_modelopt_state:
                warnings.warn(
                    "save_modelopt_state=True is not supported in the streaming offload export "
                    "path and will be ignored."
                )
            _, hf_quant_config = _export_transformers_checkpoint_streaming(
                model,
                dtype,
                export_dir=export_dir,
                max_shard_size=max_shard_size,
                extra_state_dict=extra_state_dict,
                **kwargs,
            )
            if getattr(model, "hf_quantizer", None) is not None:
                model.hf_quantizer = None
            hf_quant_config = _revert_quant_config_names_best_effort(model, hf_quant_config)
        elif use_no_gather_writer:
            # Opt-in alternative to the streaming path below: never replicate a unit across ranks.
            # Each tensor is sent to exactly one owner over batched point-to-point sends, instead of
            # every rank entering a gather window and all but one discarding the result. Same
            # outputs; the win grows with world size, where the replicated gather costs ~world x the
            # bytes. Left opt-in so the default path is unchanged.
            # Imported here: the writer imports unified_export_hf_streaming, which imports this module.
            from .distributed_writer import check_export_destination, distributed_save_hf_checkpoint

            _qlora = kwargs.get("is_modelopt_qlora", False)
            # Before the fold below changes the model in place: refused only by the writer, after
            # it, the model could not be exported again, even to an empty directory.
            check_export_destination(export_dir)
            # Folds in place; the model is sharded here, so the MoE experts stay fused and each rank
            # folds only its local experts. The writer then splits each rank's experts into
            # per-expert tensors.
            hf_quant_config = _process_together(model, dtype, _qlora)
            if getattr(model, "hf_quantizer", None) is not None:
                model.hf_quantizer = None
            reverted = distributed_save_hf_checkpoint(
                model,
                export_dir,
                maxbound=448,  # the KV cache scale is amax / 448 for FP8 and NVFP4, as above
                kv_cache_format=_get_kv_cache_postprocess_config(
                    (hf_quant_config or {}).get("quantization", {})
                ),
                max_shard_size=max_shard_size,
                is_modelopt_qlora=_qlora,
                extra_state_dict=extra_state_dict,
            )
            if rank == 0:
                _write_base_config(model, export_dir)
                # As the streaming path below: every FSDP2 rank holds the same ModelOpt state.
                if save_modelopt_state and ModeloptStateManager.is_converted(model):
                    torch.save(modelopt_state(model), export_dir / _MODELOPT_STATE_SAVE_NAME)
                # The weights keep their in-memory names when any rank could not revert them, and
                # the quant config has to name the modules as the weights do.
                if reverted:
                    hf_quant_config = _revert_quant_config_names_best_effort(model, hf_quant_config)
        elif is_fsdp2_sharded:
            # FSDP2 multi-rank: stream each rank's owned units straight to its own shard files, so
            # a rank buffers its own share of the model rather than the whole checkpoint, and the
            # writes run concurrently. Every rank must call this -- it unshards collectively.
            from .unified_export_hf_streaming import _export_fsdp2_checkpoint_streaming

            _, hf_quant_config = _export_fsdp2_checkpoint_streaming(
                model,
                dtype,
                export_dir=export_dir,
                max_shard_size=max_shard_size,
                extra_state_dict=extra_state_dict,
                **kwargs,
            )
            if getattr(model, "hf_quantizer", None) is not None:
                model.hf_quantizer = None
            if rank == 0:
                if save_modelopt_state and ModeloptStateManager.is_converted(model):
                    torch.save(modelopt_state(model), export_dir / _MODELOPT_STATE_SAVE_NAME)
                hf_quant_config = _revert_quant_config_names_best_effort(model, hf_quant_config)
        else:
            post_state_dict, hf_quant_config = _export_transformers_checkpoint(
                model, dtype, allow_residue=bool(residue_metadata), **kwargs
            )

            # Remove hf_quantizer from model so post_state_dict can be exported.
            if getattr(model, "hf_quantizer", None) is not None:
                model.hf_quantizer = None

            # extra_state_dict holds tensors the model never had (e.g. MTP weights).
            export_state_dict = dict(post_state_dict)
            if extra_state_dict:
                export_state_dict.update(extra_state_dict)

            # transformers may have applied a load-time conversion_mapping (fused gate_up_proj,
            # renamed MoE leaves, reordered model/language_model prefix), so the in-memory names
            # differ from the original hub checkpoint. Reverse it quantization-aware so exported
            # tensor names stay aligned with the hub checkpoint (the unified-checkpoint contract).
            # transformers' own revert_weight_conversion errors on 0-d scalar scale tensors, so we
            # do it here. The same rename is applied to the quant-config module references
            # (exclude_modules / quantized_layers keys) so a deployment loader matches them against
            # the reverted hub-named modules (otherwise an excluded BF16 layer is loaded as quantized
            # and fails). Best-effort and atomic: any failure (an op we cannot reverse yet,
            # transformers API drift, unexpected shapes) falls back to the in-memory names for
            # both weights and config so they stay mutually consistent.
            try:
                name_mapper = build_reverse_name_mapper(model)
                mapped_state_dict = revert_weight_conversion_quant_aware(model, export_state_dict)
                mapped_quant_config = hf_quant_config
                if name_mapper is not None and hf_quant_config:
                    mapped_quant_config = _revert_hf_quant_config_names(
                        hf_quant_config,
                        name_mapper,
                        module_names=(
                            key.removesuffix(".weight")
                            for key in export_state_dict
                            if key.endswith(".weight")
                        ),
                    )
                mapped_residue_metadata = residue_metadata
                if residue_metadata and name_mapper is not None:
                    mapped_residue_metadata = {
                        section: {name_mapper(name): value for name, value in entries.items()}
                        for section, entries in residue_metadata.items()
                    }
                if residue_metadata:
                    mapped_layers = mapped_residue_metadata["layers"]
                    if len(mapped_layers) != len(residue_metadata["layers"]) or any(
                        f"{name}.weight" not in mapped_state_dict for name in mapped_layers
                    ):
                        raise ValueError("Residue metadata cannot follow this weight conversion.")
                export_state_dict = mapped_state_dict
                hf_quant_config = mapped_quant_config
                residue_metadata = mapped_residue_metadata
            except Exception as exc:
                warnings.warn(
                    f"Quant-aware reverse weight conversion skipped ({exc}); all exported "
                    "tensors and quantization config retain their in-memory names, including "
                    "unrelated submodels. Deployment loaders expecting the original HF hub "
                    "layout may fail to load or skip these weights."
                )

            _sanitize_generation_config_for_save(model)

            # Keep transformers' own revert_weight_conversion disabled (the quant-aware reverse
            # above replaces it): it can't handle quantized state dicts (RuntimeError on 0-d scalar
            # scale tensors). Patch both the source and importing module since modeling_utils does
            # `from core_model_loading import revert_weight_conversion`.
            # Every rank holds the whole model, so rank 0 alone writes it, as save_pretrained does
            # under torch.distributed (ModelOpt's save_pretrained hook would also write
            # modelopt_state.pth on every rank).
            rank = dist_rank()
            if rank == 0:
                _patches = _patch_revert_weight_conversion()
                try:
                    model.save_pretrained(
                        export_dir,
                        state_dict=export_state_dict,
                        save_modelopt_state=save_modelopt_state,
                        max_shard_size=max_shard_size,
                    )
                finally:
                    _unpatch_revert_weight_conversion(_patches)

        if rank == 0:
            _write_hf_export_config(model, hf_quant_config, export_dir)
            # A reused directory may still hold an earlier model's sidecar, which would
            # describe a residue layout for weights that no longer have one.
            metadata_path = export_dir / "residue_kernel_metadata.json"
            if residue_metadata:
                metadata_path.write_text(
                    json.dumps(residue_metadata, indent=2) + "\n", encoding="utf-8"
                )
            else:
                _drop_stale_residue_metadata(export_dir)
            copy_off_index_safetensors(_source_checkpoint(model), export_dir)
            if not (_offloaded or is_fsdp2_sharded or use_no_gather_writer):
                # The streaming paths and the no-gather writer already did, from
                # save_non_weight_artifacts.
                _copy_non_model_files_from_source(model, export_dir)

    except Exception as e:
        error = e
        # Print (not just warnings.warn, which the default filter can dedupe/suppress) BEFORE the
        # barrier below: under FSDP2/EP every other rank is still waiting there, so a failing rank
        # that raises straight into `finally` blocks on that barrier forever without this rank's
        # traceback ever reaching the log -- the job just hangs with no visible error. A single
        # process has no barrier, and the interpreter prints the traceback.
        if is_fsdp2_sharded or is_ep_sharded:
            print(
                f"[export_hf_checkpoint] rank {torch.distributed.get_rank()} failed:\n"
                f"{traceback.format_exc()}",
                flush=True,
            )
        warnings.warn(
            "Cannot export model to the model_config. The modelopt-optimized model state_dict"
            " can be saved with torch.save for further inspection."
        )
        raise e
    except BaseException as e:
        # An exit or an interrupt on one rank must fail the others too, or they return as if the
        # checkpoint were whole.
        error = e
        raise
    finally:
        # Every rank waits for the writer to finish. Without this the ranks that wrote nothing exit
        # first and the job hangs on the ones still writing.
        if is_fsdp2_sharded or is_ep_sharded:
            _finish_export_together(error)


def _agree_on_fused_expert_quantization(model: nn.Module) -> None:
    """Refuse, on every rank, a fused-experts projection whose experts aren't quantized alike.

    The no-gather export writes each projection's experts as one fused tensor, so they must share
    one format (the fold cannot stack experts packed differently), or all be unquantized. Under
    expert parallelism a rank holds only its own experts' quantizers and sees only its share: ranks
    that disagree would fold differently, or fail to fold alone, and only the quantized ones would
    join the writer's input-scale all-reduce. So every rank's view is gathered, and every rank
    raises, before any of them folds. Collective.
    """

    def states() -> dict[str, str]:
        found: dict[str, str] = {}
        for name, module in model.named_modules():
            if not _hf_export_handlers._has_fused_experts_quantizers(module):
                continue
            if _backends_to_convert(module):
                # A custom backend has no export format before its converter, after which
                # _convert_custom_backends agrees again. A converter may disable a quantizer and
                # leave its backend set, so only enabled quantizers count.
                formats = {
                    proj: ["quantized" if q.is_enabled else None for q in quantizers]
                    for proj in weight_attr_names(module)
                    if isinstance(
                        quantizers := _weight_quantizer_container(module, proj), nn.ModuleList
                    )
                }
            else:
                formats = {
                    proj: [fmt and "quantized as {} (block {})".format(*fmt) for fmt in fmts]
                    for proj, fmts in _fused_experts_formats(module).items()
                }
            for proj, states in formats.items():
                found[f"{name}.{proj}"] = (
                    "mixed" if len(set(states)) > 1 else states[0] or "unquantized"
                )
        return found

    def disagree(per_rank: list[dict[str, str]]) -> dict[str, str]:
        # The projections that are mixed on a rank or differ between ranks, with each rank's state.
        refused: dict[str, str] = {}
        for key in sorted(set().union(*per_rank)):
            seen = [found.get(key, "absent") for found in per_rank]
            # A rank whose converter is pending has no format yet: its fully quantized projection
            # agrees with any other rank's, and the check after converting compares the formats.
            pending = "quantized" in seen
            if len({state.split(" as ")[0] if pending else state for state in seen}) > 1:
                refused[key] = ", ".join(f"rank {r}: {state}" for r, state in enumerate(seen))
            elif seen[0] == "mixed":
                refused[key] = seen[0]
        return refused

    refused = all_reduce("fused expert quantization", states, disagree)
    if refused:
        raise NotImplementedError(
            "The expert-parallel export writes each fused-experts projection as one tensor, so its "
            "experts must be quantized alike, or all unquantized, on every rank: "
            + "; ".join(f"{key} ({state})" for key, state in refused.items())
        )


def _process_together(
    model: nn.Module, dtype: torch.dtype | None, is_modelopt_qlora: bool
) -> dict[str, Any]:
    """:func:`_process_hf_model_for_export` on every rank, raising on all of them if any failed.

    Each rank folds only its own shard, so processing can fail on one rank alone -- one rank's
    experts mixing quantized and unquantized ones, say. That rank would leave for the closing
    consensus while its peers start the writer's collectives, and the two would not match.
    """
    quant_config: list[dict[str, Any]] = []

    def processed() -> bool:
        quant_config.append(_process_hf_model_for_export(model, dtype, is_modelopt_qlora))
        return True

    all_reduce("export processed", processed, all)
    return quant_config[0]


def _finish_export_together(error: BaseException | None) -> None:
    """Wait for every rank to finish writing, and raise on all of them if any failed.

    A barrier alone lets the ranks whose writes succeeded return, and the run carries on as if the
    checkpoint were whole while another rank's export raised. Every rank's outcome is gathered
    instead (:func:`~modelopt.torch.utils.distributed.all_reduce`), so every rank raises with the
    failing rank's error. That holds for a rank that fails outside the writer's raw collectives,
    whose peers meet it here or in one of the writer's labeled steps. A rank failing while its peers
    wait in a raw collective, the point-to-point transfers that move the dense tensors to their
    owners (a receive buffer that does not fit, say), still leaves them waiting there.
    """

    def exported() -> bool:
        if error is not None:
            raise error
        return True

    all_reduce("export_ok", exported, all)
