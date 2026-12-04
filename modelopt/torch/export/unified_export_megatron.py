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

# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.


"""Code that export quantized Megatron Core models for deployment."""

import json
import os
import re
import tempfile
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.distributed
from huggingface_hub import get_safetensors_metadata, hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError
from safetensors import safe_open
from safetensors.torch import save_file

from modelopt import __version__
from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY
from modelopt.torch.quantization.nn.modules.tensor_quantizer import (
    GroupedQuantizer,
    TensorQuantizer,
)
from modelopt.torch.quantization.utils import representative_weight_quantizer, weight_attr_names
from modelopt.torch.utils import import_plugin, warn_rank_0
from modelopt.torch.utils.distributed import allgather, gather_state_dicts
from modelopt.torch.utils.plugins.hf_checkpoint_utils import (
    copy_non_model_files,
    load_multimodal_components,
)

from .convert_hf_config import convert_hf_quant_config_format
from .plugins.mcore_common import (
    all_mcore_hf_export_mapping,
    all_mcore_hf_vision_passthrough_mapping,
)
from .plugins.mcore_custom import (
    LLAVA_VISION_PREFIXES,
    CustomModuleMapping,
    get_safetensor,
    save_safetensors_by_layer_index,
)
from .plugins.megatron_importer import GPTModelImporter, _get_mamba_conv1d
from .quant_format import (
    GGML_FORMATS,
    KV_CACHE_FP8,
    KV_CACHE_NVFP4,
    QUANTIZATION_FP8,
    QUANTIZATION_FP8_PB_REAL,
    QUANTIZATION_FP8_PB_WO,
    QUANTIZATION_FP8_PC_PT,
    QUANTIZATION_INT4_AWQ,
    QUANTIZATION_INT8_SQ,
    QUANTIZATION_INT8_WO,
    QUANTIZATION_NONE,
    QUANTIZATION_NVFP4,
    QUANTIZATION_NVFP4_AWQ,
    QUANTIZATION_NVFP4_SVDQUANT,
    QUANTIZATION_W4A8_AWQ,
    QUANTIZATION_W4A16_MXFP4,
    QUANTIZATION_W4A16_NVFP4,
)
from .quant_utils import (
    get_activation_scaling_factor,
    get_kv_cache_dtype,
    get_kv_cache_scaling_factor,
    get_quantization_format,
    get_weight_block_size,
    get_weight_scaling_factor,
    get_weight_scaling_factor_2,
    process_layer_quant_config,
    to_quantized_weight,
    uses_iq_quantization,
)

with import_plugin("transformers", verbose=False):
    import transformers


has_mcore = False
with import_plugin("megatron"):
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.models.multimodal.llava_model import LLaVAModel
    from megatron.core.parallel_state import (
        get_data_parallel_rank,
        get_expert_data_parallel_rank,
        get_expert_model_parallel_group,
        get_expert_model_parallel_rank,
        get_expert_model_parallel_world_size,
        get_expert_tensor_parallel_rank,
        get_expert_tensor_parallel_world_size,
        get_pipeline_model_parallel_rank,
        get_pipeline_model_parallel_world_size,
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from megatron.core.ssm.mamba_layer import MambaLayer
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.torch_norm import L2Norm
    from megatron.core.transformer.transformer_layer import TransformerLayer

    try:
        from megatron.core.models.hybrid.layers.hybrid_hyper_connection import (
            HyperConnectionHybridLayer,
        )
    except ImportError:  # older Megatron-Core without mHC
        HyperConnectionHybridLayer = None

    has_mcore = True

__all__ = [
    "export_mcore_gpt_to_hf",
    "import_mcore_gpt_from_hf",
]

# TODO: OMNIML-5980 - decide whether to export pre_quant_scale from Megatron; until then refuse it.
_PRE_QUANT_SCALE_UNSUPPORTED = (
    "AWQ / SmoothQuant (pre_quant_scale) export from Megatron is not supported. Quantize and "
    "export the Hugging Face model instead (examples/hf_ptq/hf_ptq.py or "
    "modelopt.torch.export.export_hf_checkpoint)."
)


def has_hybrid_export_rules(arch: str) -> bool:
    """Whether this exporter's rules for ``arch`` cover a Megatron-Core hybrid model.

    Only rule tables written for the hybrid stack (e.g. Nemotron-H) map its ``decoder.final_norm``.
    Without them, export fails or drops layers, e.g. for Megatron-Bridge 0.8's hybrid Qwen3.5.
    """
    return "final_norm" in all_mcore_hf_export_mapping.get(arch, {})


def _hf_quant_algo(quantization_format: str | None) -> str | None:
    """Top-level ``quant_algo`` this exporter writes for a format, or None if it maps none."""
    if quantization_format is None:
        return None
    if quantization_format == QUANTIZATION_FP8_PB_WO:
        return quantization_format
    if quantization_format in GGML_FORMATS:
        return quantization_format.upper()
    return {
        QUANTIZATION_FP8: "FP8",
        QUANTIZATION_NVFP4: "NVFP4",
        QUANTIZATION_W4A16_NVFP4: "W4A16_NVFP4",
        QUANTIZATION_W4A16_MXFP4: "W4A16_MXFP4",
    }.get(quantization_format)


class GPTModelExporter:
    """Megatron Core GPTModel Exporter.

    The Exporter is created by `export_mcore_gpt_to_hf` to host attributes
    and methods that export a quantized Megatron Core GPTModel to the Hugging
    Face unified checkpoint.

    Args:
        model: The Megatron Core GPTModel instance.
        pretrained_model_name_or_path: Can be either: the *model id* of a
            pretrained model hosted inside a model repo on huggingface.co; or
            a *directory* containing model weights saved using
            [`~PreTrainedModel.save_pretrained`], e.g., `./my_model_directory/`.
            The source's non-model files (tokenizer, processor, generation config, remote code)
            are copied into the export from a local directory only; for a model ID they are
            skipped with a warning. Get a local copy first with
            `modelopt.torch.export.ensure_local_checkpoint` to include them.
        export_extra_modules: If True, export extra modules like an EAGLE-3 eagle_module.
            Otherwise, only export the base model.
        dtype: The weights data type to export the unquantized layers.
        trust_remote_code: Whether to trust remote code in the HuggingFace pretrained model.
        moe_router_dtype: Storage dtype override for the exported MoE router weight, "fp32",
            "fp64" or None to store it at ``dtype`` like every other unquantized weight.
            This is not Megatron's ``moe_router_dtype``, which is a routing *compute* dtype;
            HF checkpoints conventionally store the router at the model dtype.
        clamp_kv_cache_scales: Whether to clamp FP8 KV cache scaling factors to at least 1.0.
        export_mtp: Include the MTP predictor. False is supported only for DeepSeek-V4,
            which currently requires it.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        pretrained_model_name_or_path: str | os.PathLike | None = None,
        export_extra_modules: bool = False,
        dtype=torch.bfloat16,
        trust_remote_code: bool = False,
        moe_router_dtype: str | None = None,
        clamp_kv_cache_scales: bool = True,
        export_mtp: bool = True,
    ):
        """Create a GPTModel exporter instance."""
        # VLM wrappers keep the decoder under ``.language_model``; only that is exported, the
        # vision tower being copied from the HF checkpoint as-is.
        language_model = (
            model
            if isinstance(model, (GPTModel, HybridModel))
            else getattr(model, "language_model", None)
        )
        if not isinstance(language_model, (GPTModel, HybridModel)):
            raise ValueError("Input to GPTModelExport must be a megatron.core.models.GPTModel!")

        self._state_dict = OrderedDict()
        self._layer_state_dicts = OrderedDict()
        # Keys of the SequentialMLP experts held by this rank (all ranks' differ at EP>1).
        self._local_expert_keys: set[str] = set()
        self._hf_pretrained_model_name = pretrained_model_name_or_path
        self._hf_config = transformers.AutoConfig.from_pretrained(
            pretrained_model_name_or_path, trust_remote_code=trust_remote_code
        )
        self.moe_router_dtype = None
        if moe_router_dtype == "fp32":
            self.moe_router_dtype = torch.float32
        elif moe_router_dtype == "fp64":
            self.moe_router_dtype = torch.float64
        print(f"Exporting model with moe_router_dtype: {self.moe_router_dtype}")

        # If multimodal, extra the text_config
        self._hf_text_config = getattr(self._hf_config, "text_config", self._hf_config)
        self.arch = self._hf_config.architectures[0]
        native_dsv4 = all_mcore_hf_export_mapping.get(self.arch, {}).get(
            "deepseek_v4_native_layout", False
        )
        if not export_mtp and not native_dsv4:
            raise NotImplementedError(
                "export_mtp=False is currently supported only for DeepSeek-V4."
            )

        # Update hf_config
        self._src_num_hidden_layers = self._hf_text_config.num_hidden_layers
        self._hf_text_config.num_hidden_layers = language_model.config.num_layers
        self._hf_text_config.hidden_size = language_model.config.hidden_size
        # MLA's kv_channels is the V head dim, not HF's head_dim (e.g. glm5_next derives it from RoPE).
        if not native_dsv4 and not getattr(language_model.config, "multi_latent_attention", False):
            self._hf_text_config.head_dim = language_model.config.kv_channels
        if not native_dsv4:
            self._hf_text_config.num_attention_heads = language_model.config.num_attention_heads
            self._hf_text_config.num_key_value_heads = language_model.config.num_query_groups
        self.is_multimodal = isinstance(model, LLaVAModel)
        if not self.is_multimodal and not native_dsv4:
            self._hf_text_config.intermediate_size = language_model.config.ffn_hidden_size
        self._hf_quant_config: dict = {}
        self._hf_extra_config = None
        self.export_extra_modules = export_extra_modules
        self._export_mtp = export_mtp
        self._source_checkpoint_keys: set[str] = set()
        self.model = language_model
        self.dtype = dtype
        self.trust_remote_code = trust_remote_code
        self.clamp_kv_cache_scales = clamp_kv_cache_scales
        self.arch = self._hf_config.architectures[0]
        if isinstance(language_model, HybridModel) and not has_hybrid_export_rules(self.arch):
            raise NotImplementedError(
                f"export_mcore_gpt_to_hf has no rules for {self.arch} as a Megatron-Core hybrid "
                "model (e.g. Megatron-Bridge 0.8's hybrid Qwen3.5). Export it with Megatron-Bridge's "
                "AutoBridge.save_hf_pretrained_modelopt where that supports the checkpoint (not "
                "for GGML / IQ formats or EAGLE modules)."
            )
        # ``None`` when there is no vision tower to copy through.
        self.vision_passthrough_prefixes = all_mcore_hf_vision_passthrough_mapping.get(
            self.arch, LLAVA_VISION_PREFIXES if self.is_multimodal else None
        )
        # TODO: May modify this later according to what quantization exported ckpt is, currently only support BF16.
        if self.arch == "GptOssForCausalLM":
            if hasattr(self._hf_config, "quantization_config"):
                del self._hf_config.quantization_config
        self.all_rules = self._populate_rule_book()
        self.rules = self.all_rules[self.arch]
        self.all_mcore_mappings = all_mcore_hf_export_mapping[self.arch]
        if self.rules.get("fold_attn_mlp_layer_pairs", False):
            # Each HF decoder layer is an attention and an MLP physical layer in Megatron.
            self._hf_text_config.num_hidden_layers = language_model.config.num_layers // 2
        if native_dsv4:
            self._prepare_deepseek_v4_config()
            if os.path.isdir(str(pretrained_model_name_or_path)):
                self._source_checkpoint_keys = _read_checkpoint_keys(pretrained_model_name_or_path)
            else:
                self._source_checkpoint_keys = set(
                    get_safetensors_metadata(pretrained_model_name_or_path).weight_map
                )
            if not self._source_checkpoint_keys:
                raise ValueError("DeepSeek-V4 export requires the source checkpoint tensor index.")
        # The vision tower is copied through unquantized, so deployments must not treat it as such.
        self.exclude_modules = [
            prefix.removesuffix(".") + "*" for prefix in self.vision_passthrough_prefixes or ()
        ]
        self.layer_config_dict = {}

        if not hasattr(model, "_modelopt_state"):
            return

        for mode, mode_cfg in model._modelopt_state:
            if mode == "medusa" and export_extra_modules:
                medusa_config = {
                    "num_medusa_heads": mode_cfg["config"]["medusa_num_heads"],
                    "num_medusa_layers": mode_cfg["config"]["medusa_num_layers"],
                }
                self._hf_config.medusa = medusa_config
                self.rules = self.all_rules["MedusaLlamaForCausalLM"]

            if mode == "eagle" and export_extra_modules:
                if not mode_cfg["config"]["eagle_architecture_config"]["use_aux_hidden_state"]:
                    # The EAGLE-1 draft has no ``fc`` here, which the draft export writes.
                    raise NotImplementedError(
                        "Exporting an EAGLE-1 draft (use_aux_hidden_state=False) is not "
                        "supported; train and export an EAGLE-3 draft (use_aux_hidden_state=True)."
                    )
                if mode_cfg["config"]["eagle_architecture_config"]["num_hidden_layers"] > 1:
                    architectures = "LlamaForCausalLMEagle3Deep"
                else:
                    architectures = "LlamaForCausalLMEagle3"

                self.rules = self.all_rules[architectures]

                if torch.distributed.get_rank() == torch.distributed.get_world_size() - 1:
                    # By default, we use Llama-3.1
                    self._hf_extra_config = transformers.AutoConfig.from_pretrained(
                        "nvidia/Llama-3.1-8B-Instruct-FP8", trust_remote_code=self.trust_remote_code
                    )

                    eagle_config = {
                        "use_input_layernorm_in_first_layer": model.eagle_config.use_input_layernorm_in_first_layer,
                        "use_last_layernorm": model.eagle_config.use_last_layernorm,
                        "use_mtp_layernorm": model.eagle_config.use_mtp_layernorm,
                        "use_aux_hidden_state": model.eagle_config.use_aux_hidden_state,
                        "eagle_aux_hidden_state_layer_ids": model.eagle_config.eagle_aux_hidden_state_layer_ids,
                        "next_layer_regular": True,
                        "parallel_draft_step": model.eagle_config.parallel_draft_step,
                        "parallel_draft_heads_num_layers": model.eagle_config.parallel_draft_heads_num_layers,
                    }

                    eagle_config_update = {
                        "architectures": [architectures],
                        "head_dim": model.eagle_module.config.kv_channels,
                        "hidden_act": self._hf_text_config.hidden_act,
                        "hidden_size": self._hf_text_config.hidden_size,
                        "intermediate_size": model.eagle_module.config.ffn_hidden_size,
                        "max_position_embeddings": self._hf_text_config.max_position_embeddings,
                        "num_attention_heads": model.eagle_module.config.num_attention_heads,
                        "num_key_value_heads": model.eagle_module.config.num_query_groups,
                        "num_hidden_layers": model.eagle_config.num_layers,
                        "vocab_size": self._hf_text_config.vocab_size,
                        # Unset any special token ids given that the tokenizer can change here.
                        "bos_token_id": None,
                        "eos_token_id": None,
                        "pad_token_id": None,
                        "sep_token_id": None,
                        # The following attributes are EAGLE specific
                        "eagle_config": eagle_config,
                        "draft_vocab_size": model.eagle_config.draft_vocab_size,
                    }

                    self._hf_extra_config.update(eagle_config_update)

    def save_pretrained_extra_modules(
        self,
        save_directory: str | os.PathLike,
    ):
        """Save a EAGLE or Medusa checkpoints which can be deployed by vLLM and TensorRT-LLM."""
        if self._any_rank(self._has_pre_quant_scale(self._export_roots(draft=True))):
            raise NotImplementedError(_PRE_QUANT_SCALE_UNSUPPORTED)
        # We use the last PP rank to write the config because
        # medusa_heads and eagle_module only exist in the last stage.
        pp_rank = get_pipeline_model_parallel_rank()
        pp_size = get_pipeline_model_parallel_world_size()
        is_last_stage_main_rank = pp_rank == pp_size - 1

        state_dict = self.extra_state_dict

        if is_last_stage_main_rank and self._hf_extra_config is not None:
            self._hf_extra_config.save_pretrained(save_directory)
            save_file(state_dict, save_directory + "/model.safetensors", metadata={"format": "pt"})

        torch.distributed.barrier()

    @staticmethod
    def _is_sidecar_writer_rank(is_last_stage_main_rank: bool) -> bool:
        """True only for the DP0/EP0 last-stage-main rank (single writer for save_directory)."""
        return (
            is_last_stage_main_rank
            and get_data_parallel_rank() == 0
            and get_expert_model_parallel_rank() == 0
        )

    def save_pretrained(
        self,
        save_directory: str | os.PathLike,
        pretrained_model_name_or_path: str | os.PathLike,
    ):
        """Save a unified checkpoint which can be deployed by vLLM and TensorRT-LLM.

        Args:
            save_directory: Directory to which to save. Will be created if it doesn't exist.
        """
        pp_rank = get_pipeline_model_parallel_rank()
        pp_size = get_pipeline_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()

        # We use the 1st PP rank to handle VLM because vision_models
        # and vision_proj only exist in the first stage.
        is_first_stage_main_rank = pp_rank == 0 and tp_rank == 0
        # We use the last PP rank to write the config because
        # medusa_heads and eagle_module only exist in the last stage.
        is_last_stage_main_rank = pp_rank == pp_size - 1 and tp_rank == 0
        is_writer_rank = self._is_sidecar_writer_rank(is_last_stage_main_rank)

        if self.rules.get("deepseek_v4_native_layout", False):
            if self._any_rank(
                pp_size != 1
                or get_tensor_model_parallel_world_size() != 1
                or get_expert_tensor_parallel_world_size() != 1
            ):
                raise NotImplementedError("DeepSeek-V4 export requires TP1, PP1 and expert TP1.")
            # Do not mix a partial export with old EP shards or quantization sidecars.
            directory = Path(save_directory)
            occupied = directory.is_symlink() or (
                directory.exists() and (not directory.is_dir() or any(directory.iterdir()))
            )
            if self._any_rank(occupied):
                raise FileExistsError(
                    "DeepSeek-V4 export requires a new or empty output directory."
                )
            self._validate_deepseek_v4_quantizers()

        if self._any_rank_uses_iq_quantization():
            # Both sizes below are identical on every rank, and the GGML flag is agreed across
            # ranks, so these raise everywhere or nowhere. Raising on only a subset would strand
            # the rest in the collectives further down.
            if get_tensor_model_parallel_world_size() != 1:
                raise NotImplementedError(
                    "Megatron GGML unified export currently requires tensor model parallel size 1"
                )
            # Requiring PP=1 is also what makes the per-expert fused-MoE rejection safe: with
            # every rank holding the same layers, that check runs on all of them rather than
            # only the stages that happen to own an MoE block.
            if pp_size != 1:
                raise NotImplementedError(
                    "Megatron GGML unified export currently requires pipeline model parallel size 1"
                )
        # Packed local-expert rules hand over all of a rank's experts as one, so EP>1 would collide.
        # Agreed across ranks so that stages without such experts don't block in the collectives below.
        if (
            torch.distributed.is_initialized()
            and get_expert_model_parallel_world_size() > 1
            and self.rules.get("use_packed_local_experts", False)
            and self._any_rank(any(hasattr(m, "local_experts") for m in self.model.modules()))
        ):
            raise NotImplementedError(
                "Export at expert parallel size > 1 does not support packed local experts; "
                "export at EP=1."
            )
        # Only the last stage's main ranks export the MTP, so agree before any of them could raise.
        if self._any_rank(self._has_quantized_split_mtp_projection()):
            raise NotImplementedError(
                "Exporting quantized MTP e_proj / h_proj is not supported; "
                "disable quantization of the MTP layer (e.g. '*mtp*')."
            )
        # One layer-shard writer per pipeline stage: other TP / DP / EP ranks hold the same layers
        # (EP>1 ranks hold no gathered experts at all), and writing them too would race on the same
        # files. Unlike is_writer_rank (one global writer of save_directory metadata), this has no
        # PP term on purpose: each stage owns a disjoint slice of the layer shards.
        ep_rank = get_expert_model_parallel_rank()
        is_stage_layer_writer = tp_rank == 0 and get_data_parallel_rank() == 0 and ep_rank == 0

        quantization_format, exported_formats, unpackable, writer_unquantized = (
            self._gather_quantization_formats(is_writer_rank)
        )
        alternatives = (
            "Quantize and export the Hugging Face model instead (examples/hf_ptq/hf_ptq.py or "
            "modelopt.torch.export.export_hf_checkpoint), or export with Megatron-Bridge's "
            "AutoBridge.save_hf_pretrained_modelopt if it supports the format."
        )
        # Agreed across ranks, so every rank raises here, before anything is written.
        if writer_unquantized:
            raise NotImplementedError(
                "The rank that writes the quantization config (the last pipeline stage's first "
                "rank) holds no quantized layer while other ranks do, so Megatron export can't "
                f"describe their quantized weights. {alternatives}"
            )
        quantization = _hf_quant_algo(quantization_format)
        # Their per-layer configs promise a pre_quant_scale this exporter never writes or, for real
        # blockwise FP8, carry no weights schema at all.
        invalid_layer_config_formats = (
            QUANTIZATION_INT4_AWQ,
            QUANTIZATION_W4A8_AWQ,
            QUANTIZATION_NVFP4_AWQ,
            QUANTIZATION_NVFP4_SVDQUANT,
            QUANTIZATION_FP8_PB_REAL,
        )
        unsupported = unpackable + [
            f"{f!r} weights" for f in exported_formats if f in invalid_layer_config_formats
        ]
        if quantization is None and quantization_format != QUANTIZATION_NONE:
            # Another stage's mapped format makes it a mix, which the per-layer config describes.
            if any(_hf_quant_algo(f) for f in exported_formats):
                quantization = "MIXED_PRECISION"
            else:
                unsupported.insert(0, f"{quantization_format!r} weights")
        if unsupported:
            raise NotImplementedError(
                f"Megatron export can't write {unsupported[0]} with a valid quantization config. "
                f"{alternatives}"
            )

        # Main export process
        layer_state_dicts = self.layer_state_dicts

        if is_last_stage_main_rank:
            if is_writer_rank:
                self._hf_config.save_pretrained(save_directory)
                # Everything else the source ships -- tokenizer, processor, generation config,
                # remote code -- is carried over verbatim rather than regenerated, from local disk
                # only: a Hub ID's cache holds just what loading needed.
                if self._hf_pretrained_model_name is not None:
                    if os.path.isdir(self._hf_pretrained_model_name):
                        copy_non_model_files(self._hf_pretrained_model_name, save_directory)
                    else:
                        warn_rank_0(
                            f"{self._hf_pretrained_model_name!r} is not a local directory, so its "
                            "non-model files (tokenizer, processor, remote code, ...) were not "
                            "copied into the export. Get a local copy first with "
                            "modelopt.torch.export.ensure_local_checkpoint and pass that directory."
                        )
                if self.rules.get("deepseek_v4_native_layout", False):
                    # A floating-point export must not inherit a packed source's sidecar.
                    (Path(save_directory) / "hf_quant_config.json").unlink(missing_ok=True)

            # The live MTP export runs EP collectives, so every last-stage main rank joins it; the
            # collective-free copy from the source checkpoint only runs on the writer.
            mtp_state_dict = self._get_mtp_state_dict(copy_from_pretrained=is_stage_layer_writer)
            if len(mtp_state_dict) > 0:
                layer_state_dicts[self.model.config.num_layers].update(mtp_state_dict)
                print(f"Successfully loaded {len(mtp_state_dict)} MTP tensors")

        combined_exclude_modules = self._gather_exclude_modules()
        combined_layer_config_dict = self._gather_layer_config_dict()
        # kv_cache_dtype is only set on attention-owning ranks; writer rank may not be one.
        gathered_kv_cache_dtype = self._gather_kv_cache_dtype()

        if is_writer_rank and quantization is not None:
            if combined_layer_config_dict:
                quantization_config = process_layer_quant_config(
                    combined_layer_config_dict,
                    force_mixed_precision=self.rules.get("deepseek_v4_native_layout", False),
                )
                quantization_config["exclude_modules"] = combined_exclude_modules
            else:
                quantization_config = {
                    "quant_algo": quantization,
                    "exclude_modules": combined_exclude_modules,
                }
                if quantization in ("NVFP4", "W4A16_NVFP4"):  # update block size
                    quantization_config["group_size"] = 16

            if gathered_kv_cache_dtype is not None:
                quantization_config["kv_cache_quant_algo"] = gathered_kv_cache_dtype

            self._hf_quant_config = {
                "producer": {
                    "name": "modelopt",
                    "version": __version__,
                },
                "quantization": quantization_config,
            }
            with open(save_directory + "/hf_quant_config.json", "w") as f:
                json.dump(self._hf_quant_config, f, indent=4)

        # Add multimodal components to state_dict. Since only support decoder model quantization,
        # no changes will be made to the multimodal components. We copy the multimodal components
        # from the pretrained model directly to the state_dict to avoid implementing the export logic.
        if is_first_stage_main_rank and is_stage_layer_writer:
            # layer_state_dicts is keyed by layer_number (1-indexed), so the first
            # decoder layer on this (first) PP stage is the smallest key, not 0.
            # Merge the multimodal components into that shard so they land in a file
            # the index builder picks up (it scans shards 1..num_layers).
            first_layer_key = next(iter(layer_state_dicts))
            if self.vision_passthrough_prefixes is not None:
                layer_state_dicts[first_layer_key].update(
                    load_multimodal_components(
                        pretrained_model_name_or_path,
                        prefixes=self.vision_passthrough_prefixes,
                    )
                )

        # Bracket the writer's config.json read-modify-write with barriers so peers
        # never observe a truncated file (also ensures export_dir exists).
        torch.distributed.barrier()
        if is_writer_rank:
            # Expert shards left by an earlier export at a larger EP would enter the index.
            for stale in Path(save_directory).glob("model-*-of-*-ep*.*"):
                stale.unlink()
        config_json_file = save_directory + "/config.json"
        if is_writer_rank and self._hf_quant_config and os.path.exists(config_json_file):
            with open(config_json_file) as f:
                config_dict = json.load(f)
            config_dict["quantization_config"] = convert_hf_quant_config_format(
                self._hf_quant_config
            )
            with open(config_json_file, "w") as f:
                json.dump(config_dict, f, indent=4)
        torch.distributed.barrier()

        # SequentialMLP experts are not gathered: each other EP rank writes its own to extra shards.
        # Expert ownership follows the expert grid (EP x ETP x expert-DP), not the dense TP rank.
        writes_own_experts = (
            get_expert_tensor_parallel_rank() == 0
            and get_expert_data_parallel_rank() == 0
            and ep_rank > 0
            and bool(self._local_expert_keys)
        )
        name_template = "model-{:05d}-of-{:05d}"
        if writes_own_experts:
            # Layers without local experts (e.g. dense ones) would write empty shards.
            layer_state_dicts = {
                i: experts
                for i, sd in layer_state_dicts.items()
                if (experts := {k: v for k, v in sd.items() if k in self._local_expert_keys})
            }
            name_template += f"-ep{ep_rank:03d}"
        save_safetensors_by_layer_index(
            layer_state_dicts=layer_state_dicts
            if is_stage_layer_writer or writes_own_experts
            else {},
            total_layers=self.model.config.num_layers,
            save_directory=save_directory,
            name_template=name_template,
        )

        # Every rank has written its shards; one rank now checks nothing was dropped. The result is
        # shared so every rank raises together -- this is public API, and a lone raise would leave
        # peers hanging in the next collective instead of surfacing the error.
        torch.distributed.barrier()
        failure = ""
        if is_writer_rank:
            try:
                self._verify_exported_keys(save_directory, pretrained_model_name_or_path)
            except Exception as e:
                # Any escape would strand peers in the all_gather below, which is what this
                # block exists to prevent.
                failure = f"{type(e).__name__}: {e}"
        if torch.distributed.is_initialized():
            # all_gather rather than broadcast: the writer is not necessarily rank 0, and ``src``
            # must be identical on every rank.
            gathered: list = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, failure)
            failure = next((f for f in gathered if f), "")
        if failure:
            raise RuntimeError(failure)

    def _verify_exported_keys(self, save_directory, pretrained_model_name_or_path) -> None:
        """Raise if the export dropped tensors the source has: a missing rule emits nothing."""
        if pretrained_model_name_or_path is None:
            return
        source_dir = str(pretrained_model_name_or_path)
        if os.path.isdir(source_dir):
            source = _read_checkpoint_keys(source_dir)
        else:
            # A repo id is the documented invocation. Read the safetensors headers rather than
            # downloading weights: the export deliberately never fetches them.
            try:
                source = set(get_safetensors_metadata(source_dir).weight_map)
            except Exception:
                if self.rules.get("deepseek_v4_native_layout", False):
                    raise RuntimeError(
                        "Cannot verify the DeepSeek-V4 source tensor index."
                    ) from None
                warn_rank_0(
                    f"Export self-check skipped: cannot read {pretrained_model_name_or_path}."
                )
                return
        index_file = Path(save_directory) / "model.safetensors.index.json"
        if not index_file.exists():
            single = Path(save_directory) / "model.safetensors"
            if not single.exists():
                if self.rules.get("deepseek_v4_native_layout", False):
                    raise RuntimeError("DeepSeek-V4 export has no safetensors checkpoint.")
                warn_rank_0("Export self-check skipped: no safetensors written.")
                return
            with safe_open(str(single), framework="pt", device="cpu") as f:
                exported = set(f.keys())
        else:
            with open(index_file) as f:
                exported = set(json.load(f)["weight_map"])
        if not source:
            if self.rules.get("deepseek_v4_native_layout", False):
                raise RuntimeError("DeepSeek-V4 export requires a nonempty source tensor index.")
            warn_rank_0(f"Export self-check skipped: no tensor index found in {source_dir}.")
            return

        if self.rules.get("deepseek_v4_native_layout", False):
            required = set()
            for key in source:
                if key.startswith("mtp.") and not self._export_mtp:
                    continue
                layer = re.match(r"layers\.(\d+)\.", key)
                if layer and int(layer.group(1)) >= self._hf_text_config.num_hidden_layers:
                    continue
                # Native FP8/MXFP4 source scales have no floating/IQ2 counterpart. Never
                # discard mHC's *_scale tensors or a scale whose weight is missing.
                if key.endswith(".scale") and key.removesuffix("scale") + "weight" in exported:
                    continue
                required.add(key)
            missing, extra = required - exported, exported - required
            if missing or extra:
                raise RuntimeError(
                    "DeepSeek-V4 export tensor inventory mismatch: "
                    f"missing={sorted(missing)[:8]}, unexpected={sorted(extra)[:8]}."
                )
            return

        # Narrow on purpose: compare module prefixes, not tensor names, since a quantized source
        # carries extras with no export counterpart, and only inside decoder layers, whose naming
        # is stable. A dropped decoder module is the case that loads fine and produces garbage.
        # HF decoder depth of this export: Megatron may build several physical layers per HF layer.
        hf_depth = self._hf_text_config.num_hidden_layers
        num_mtp = 0
        if self.rules.get("mtp_in_decoder_layers", False):
            num_mtp = getattr(self._hf_text_config, "num_nextn_predict_layers", 0) or 0
        # Ancestors too: an export may expand one source module into several (Qwen3.5 packs
        # routed experts; the quantized export writes them per expert). Expansion is not a drop.
        exported_modules = set()
        for key in exported:
            parts = key.rsplit(".", 1)[0].split(".")
            for i in range(len(parts), 0, -1):
                prefix = ".".join(parts[:i])
                if prefix in exported_modules:
                    break
                exported_modules.add(prefix)
        missing = set()
        for key in source:
            layer = re.search(r"\.layers\.(\d+)\.", key)
            if layer is None:
                continue  # see the note above: decoder layers only
            if int(layer.group(1)) >= hf_depth:
                mtp_id = int(layer.group(1)) - self._src_num_hidden_layers
                if not 0 <= mtp_id < num_mtp:
                    continue  # depth-pruned model: the source has layers this export does not
                # An MTP stored as extra decoder layers follows the exported decoder layers.
                key = f"{key[: layer.start(1)]}{hf_depth + mtp_id}{key[layer.end(1) :]}"
            if key in exported:
                continue
            if key.rsplit(".", 1)[0] in exported_modules:
                continue  # module is exported; this name is a source-side quantization artifact
            if "rotary_emb" in key:
                continue  # non-persistent buffer some conversions still ship
            missing.add(key)
        if missing:
            raise RuntimeError(
                f"Export dropped {len(missing)} tensor(s) present in "
                f"{pretrained_model_name_or_path}, e.g. {sorted(missing)[:8]}. The checkpoint "
                f"written to {save_directory} is incomplete -- the architecture has no export "
                "rule for one of its decoder modules."
            )

    @property
    def state_dict(self):
        """Return the real quantized state_dict of the base model."""
        self._check_export_mode(draft=False)
        if len(self._state_dict) == 0:
            self._get_state_dict()
        return self._state_dict

    @property
    def layer_state_dicts(self):
        self._check_export_mode(draft=False)
        if len(self._layer_state_dicts) == 0:
            self._get_state_dict()
        return self._layer_state_dicts

    @property
    def extra_state_dict(self):
        self._check_export_mode(draft=True)
        if len(self._state_dict) == 0:
            # Before caching anything. Drafts sit on the last stage and gather nothing.
            if self._has_pre_quant_scale(self._export_roots(draft=True)):
                raise NotImplementedError(_PRE_QUANT_SCALE_UNSUPPORTED)
            self._get_medusa_heads_state_dict()
            self._get_eagle_module_state_dict()
        return self._state_dict

    def _check_export_mode(self, draft: bool):
        """Refuse reading the other export than the one this exporter was built for.

        ``export_extra_modules`` picks the rule book in ``__init__``, and both builds share the
        caches, so the other build would use the wrong names and return the cached one.
        """
        if self.export_extra_modules != draft:
            raise ValueError(
                f"This exporter was built with export_extra_modules={self.export_extra_modules}; "
                f"create one with export_extra_modules={draft} to read that export."
            )

    def _get_state_dict(self):
        model = self.model

        # Before caching anything, over what this build writes (the live MTP is exported by
        # save_pretrained separately). Only grouped experts are gathered (over the EP group) here,
        # so agree there; every other layout builds rank-locally. EP peers hold the same layers,
        # so they take the same branch.
        roots = self._export_roots(draft=False, mtp=False)
        found = self._has_pre_quant_scale(roots)
        if (
            torch.distributed.is_initialized()
            and get_expert_model_parallel_world_size() > 1
            and any(hasattr(m, "num_gemms") for root in roots for m in root.modules())
        ):
            flag = torch.tensor([int(found)], device=torch.cuda.current_device())
            torch.distributed.all_reduce(
                flag, op=torch.distributed.ReduceOp.MAX, group=get_expert_model_parallel_group()
            )
            found = bool(flag.item())
        if found:
            raise NotImplementedError(_PRE_QUANT_SCALE_UNSUPPORTED)

        # Embedding. MCore also builds `embedding` on the MTP stage, so gating on hasattr
        # alone would emit a second, orphaned copy of the vocab embedding when PP > 1.
        if model.pre_process and hasattr(model, "embedding"):
            self.rules["word_embeddings"](model.embedding.word_embeddings)

        # Decoder layers
        for layer in model.decoder.layers:
            layer_id = layer.layer_number - 1
            if self.rules.get("fold_attn_mlp_layer_pairs", False):
                layer_id //= 2
            self._get_decoder_layer_state_dict(layer, layer_id)

            self._layer_state_dicts[layer.layer_number] = self._state_dict
            if layer.layer_number != self.model.config.num_layers:
                self._state_dict = OrderedDict()

        # Final layernorm
        if hasattr(model.decoder, "final_layernorm") and model.decoder.final_layernorm:
            self.rules["final_layernorm"](model.decoder.final_layernorm)

        if hasattr(model.decoder, "final_norm") and model.decoder.final_norm:
            self.rules["final_norm"](model.decoder.final_norm)

        # Output layer
        if hasattr(model, "output_layer") and not model.share_embeddings_and_output_weights:
            self.rules["output_layer"](model.output_layer)
        if self.rules.get("deepseek_v4_native_layout", False):
            for name in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
                self.rules[name](getattr(model.decoder, name).detach().cpu())

    def _get_fused_norm_weight(self, module, primary_key: str = "fused_norm"):
        """Return ``(rule_key, layer_norm_weight)`` when TE fuses the norm into a linear layer.

        Mirrors the importer-side fallback chain: prefer the per-context key
        (``fused_input_layernorm`` for attention, ``fused_pre_mlp_layernorm`` for MLP) and
        fall back to the legacy ``fused_norm`` rule (Nemotron-H style, one norm shared
        across attention/mlp/mamba slots). Returns ``(None, None)`` when no rule is
        defined or the module has no ``layer_norm_weight``.
        """
        fused_key = primary_key if primary_key in self.rules else "fused_norm"
        if fused_key not in self.rules:
            return None, None
        weight = getattr(module, "layer_norm_weight", None)
        if weight is None:
            return None, None
        return fused_key, weight

    def _get_decoder_layer_state_dict(
        self, layer, layer_id, is_mtp=False, export_hyper_connection=True
    ):
        """Export one decoder layer, unwrapping an mHC ``HyperConnectionHybridLayer`` first."""
        if self.rules.get("deepseek_v4_native_layout", False):
            self._get_deepseek_v4_layer_state_dict(layer, layer_id)
            return
        if HyperConnectionHybridLayer is not None and isinstance(layer, HyperConnectionHybridLayer):
            if export_hyper_connection:
                self._get_hyper_connection_state_dict(layer, layer_id)
            layer = layer.inner_layer
        if isinstance(layer, MambaLayer):
            self._get_mamba_layer_state_dict(layer, layer_id, is_mtp=is_mtp)
        elif isinstance(layer, TransformerLayer):
            self._get_transformer_layer_state_dict(layer, layer_id, is_mtp=is_mtp)
        else:
            raise ValueError("Only TransformerLayer or MambaLayer are supported.")

    def _prepare_deepseek_v4_config(self):
        """Describe the native QAD main model without resurrecting source quantization or MTP."""
        if self._export_mtp:
            raise NotImplementedError(
                "DeepSeek-V4 export currently supports the main model only; "
                "set export_mtp=False (CLI: --exclude_mtp)."
            )
        if getattr(self, "export_extra_modules", False):
            raise NotImplementedError("DeepSeek-V4 export supports the main model only.")
        physical_layers = self.model.config.num_layers
        if physical_layers % 2:
            raise ValueError("DeepSeek-V4 requires paired attention and MoE physical layers.")
        config = self._hf_text_config
        config.num_hidden_layers = physical_layers // 2
        config.num_nextn_predict_layers = 0
        config.expert_dtype = "bf16"
        config.dtype = torch.bfloat16
        config.torch_dtype = torch.bfloat16
        if hasattr(config, "quantization_config"):
            del config.quantization_config
        for name in ("compress_ratios", "layer_types", "mlp_layer_types"):
            values = getattr(config, name, None)
            if isinstance(values, (list, tuple)):
                setattr(config, name, list(values[: config.num_hidden_layers]))

    def _validate_deepseek_v4_quantizers(self):
        """Limit the native DSV4 path to routed-expert IQ2 weights or their folded export."""
        failure = ""
        for name, module in self.model.named_modules():
            if not self._export_mtp and (name == "mtp" or name.startswith("mtp.")):
                continue
            if not isinstance(module, TensorQuantizer):
                continue
            if (
                module.rotate_is_enabled
                or module.rotate_back_is_enabled
                or module.pre_quant_scale is not None
            ):
                failure = "DeepSeek-V4 export cannot discard quantizer transforms."
                break
            if module.is_enabled and module._if_quant:
                routed_weight = re.search(
                    r"\.mlp\.experts\.local_experts\.\d+\.linear_fc[12]\.weight_quantizer$",
                    "." + name,
                )
                if not routed_weight or module.num_bits != "iq2_xxs":
                    failure = "DeepSeek-V4 export supports only routed-expert IQ2_XXS quantizers."
                    break
        if self._any_rank(bool(failure)):
            raise NotImplementedError(
                failure or "Unsupported DeepSeek-V4 quantizer on another rank."
            )

    def _get_deepseek_v4_layer_state_dict(self, layer, layer_id):
        """Write one physical DSV4 layer in the native HF namespace."""
        inner = layer.inner_layer
        attention = inner.self_attention
        kind = "attn" if hasattr(attention, "linear_kv_proj") else "ffn"
        hc = layer.hyper_connection
        self.rules["hc_fn"](hc.mapping_proj.weight.detach().cpu(), layer_id, kind)
        self.rules["hc_base"](hc.bias.detach().cpu(), layer_id, kind)
        scales = torch.cat([hc.alpha_pre, hc.alpha_post, hc.alpha_res]).detach().cpu()
        self.rules["hc_scale"](scales, layer_id, kind)

        def compressor_state(compressor, prefix):
            if compressor is None:
                return
            for name in ("linear_wkv", "linear_wgate", "ape", "norm"):
                value = getattr(compressor, name)
                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu()
                self.rules[f"{prefix}.{name}"](value, layer_id)

        if kind == "attn":
            self.rules["input_layernorm"](inner.input_layernorm, layer_id)
            for name, attr in (
                ("linear_q_down_proj", "linear_q_down_proj"),
                ("linear_q_layernorm", "q_layernorm"),
                ("linear_q_up_proj", "linear_q_up_proj"),
                ("linear_kv_proj", "linear_kv_proj"),
                ("linear_kv_layernorm", "kv_layernorm"),
                ("linear_proj", "linear_proj"),
            ):
                self.rules[name](getattr(attention, attr), layer_id)
            grouped = attention.linear_o_group_proj
            if isinstance(grouped, torch.Tensor):
                self.rules["linear_o_group_weight"](grouped.detach().cpu(), layer_id)
            else:
                self.rules["linear_o_group_proj"](grouped, layer_id)
            core = attention.core_attention
            self.rules["attn_sink"](core.attn_sink.detach().cpu(), layer_id)
            compressor_state(getattr(core, "compressor", None), "compressor")
            indexer = getattr(core, "indexer", None)
            if indexer is not None:
                self.rules["indexer.linear_wq_b"](indexer.linear_wq_b, layer_id)
                scorer = f"layers.{layer_id}.attn.indexer.scorer.weights_proj."
                if scorer + "weight" in self._source_checkpoint_keys:
                    self._name_remapping(indexer.linear_weights_proj, scorer)
                else:
                    self.rules["indexer.linear_weights_proj"](indexer.linear_weights_proj, layer_id)
                compressor_state(getattr(indexer, "compressor", None), "indexer.compressor")
            return

        mlp = inner.mlp
        experts = getattr(mlp.experts, "local_experts", None)
        if experts is None:
            raise NotImplementedError("DeepSeek-V4 IQ export requires --no_moe_grouped_gemm.")
        indices = [int(index) for index in mlp.local_expert_indices]
        expert_count = self.model.config.num_moe_experts
        if (
            len(indices) != len(experts)
            or len(set(indices)) != len(indices)
            or any(index < 0 or index >= expert_count for index in indices)
        ):
            raise ValueError("Invalid DeepSeek-V4 global expert ownership.")
        self.rules["pre_mlp_layernorm"](inner.pre_mlp_layernorm, layer_id)
        self.rules["router"](mlp.router, layer_id)
        bias_key = f"layers.{layer_id}.ffn.gate.bias"
        if self._source_checkpoint_keys and bias_key not in self._source_checkpoint_keys:
            bias = self._state_dict.pop(bias_key, None)
            if bias is not None and torch.count_nonzero(bias).item():
                raise ValueError("A nonzero synthetic router bias has no native DSV4 counterpart.")
        lookup = getattr(mlp.router, "tid2eid", None)
        if lookup is not None and lookup.numel():
            self.rules["router.tid2eid"](lookup.detach().cpu(), layer_id)
        shared = getattr(mlp, "shared_experts", None)
        if shared is not None:
            self.rules["shared_experts.linear_fc1"](shared.linear_fc1, layer_id)
            self.rules["shared_experts.linear_fc2"](shared.linear_fc2, layer_id)
        before = set(self._state_dict)
        for index, expert in zip(indices, experts):
            self.rules["local_experts.linear_fc1"](expert.linear_fc1, layer_id, index)
            self.rules["local_experts.linear_fc2"](expert.linear_fc2, layer_id, index)
        self._local_expert_keys |= set(self._state_dict) - before

    def _get_hyper_connection_state_dict(self, layer, layer_id):
        """Export an mHC wrapper as HF's ``hc_{attn,ffn}_{fn,base,scale}`` of its HF layer."""
        attention = getattr(layer.inner_layer, "self_attention", None)
        kind = "ffn" if attention is None or isinstance(attention, IdentityOp) else "attn"
        hc = layer.hyper_connection
        self.rules["hc_fn"](hc.mapping_proj.weight.detach().to(self.dtype), layer_id, kind)
        # The HF checkpoint keeps the mHC bias and alpha scales in FP32.
        self.rules["hc_base"](hc.bias.detach().float(), layer_id, kind)
        alphas = torch.cat([hc.alpha_pre, hc.alpha_post, hc.alpha_res]).detach().float()
        self.rules["hc_scale"](alphas, layer_id, kind)

    def _get_transformer_layer_state_dict(self, layer, layer_id, is_mtp=False):
        if not isinstance(layer.input_layernorm, IdentityOp):
            self.rules["input_layernorm"](layer.input_layernorm, layer_id, is_mtp=is_mtp)
        else:
            # GatedDeltaNet fuses the input layernorm into ``in_proj`` rather than ``linear_qkv``.
            qkv_module = getattr(layer.self_attention, "linear_qkv", None)
            if qkv_module is None:
                qkv_module = getattr(layer.self_attention, "in_proj", None)
            fused_key, norm_weight = self._get_fused_norm_weight(
                qkv_module,
                primary_key="fused_input_layernorm",
            )
            if norm_weight is not None:
                self.rules[fused_key](norm_weight, layer_id, is_mtp=is_mtp)

        if not isinstance(layer.self_attention, IdentityOp):
            if "MLASelfAttention" in str(type(layer.self_attention)):
                if hasattr(layer.self_attention, "linear_q_proj"):
                    self.rules["linear_q_proj"](
                        layer.self_attention.linear_q_proj, layer_id, is_mtp=is_mtp
                    )
                else:
                    self.rules["linear_q_down_proj"](
                        layer.self_attention.linear_q_down_proj, layer_id, is_mtp=is_mtp
                    )
                    self.rules["linear_q_layernorm"](
                        layer.self_attention.q_layernorm, layer_id, is_mtp=is_mtp
                    )
                    self.rules["linear_q_up_proj"](
                        layer.self_attention.linear_q_up_proj, layer_id, is_mtp=is_mtp
                    )

                self.rules["linear_kv_down_proj"](
                    layer.self_attention.linear_kv_down_proj, layer_id, is_mtp=is_mtp
                )
                self.rules["linear_kv_layernorm"](
                    layer.self_attention.kv_layernorm, layer_id, is_mtp=is_mtp
                )
                self.rules["linear_kv_up_proj"](
                    layer.self_attention.linear_kv_up_proj, layer_id, is_mtp=is_mtp
                )
                self.rules["linear_proj"](layer.self_attention.linear_proj, layer_id, is_mtp=is_mtp)
                core_attention = getattr(layer.self_attention, "core_attention", None)
                if core_attention is not None and "core_attention" in self.rules:
                    self.rules["core_attention"](core_attention, layer_id, is_mtp=is_mtp)
                indexer = getattr(core_attention, "indexer", None)
                if indexer is not None:
                    self._get_dsa_indexer_state_dict(indexer, layer_id, is_mtp)
            elif "kda" in self.rules and hasattr(layer.self_attention, "in_proj"):
                self._get_kda_state_dict(layer, layer_id, is_mtp=is_mtp)
            elif "linear_attn" in self.rules and hasattr(layer.self_attention, "in_proj"):
                # GatedDeltaNet (Qwen3.5 linear attention): no q/k layernorm, no core_attention.
                self._get_gated_delta_net_state_dict(layer, layer_id, is_mtp=is_mtp)
            else:
                if layer.self_attention.q_layernorm is not None and not isinstance(
                    layer.self_attention.q_layernorm, (IdentityOp, L2Norm)
                ):
                    self.rules["q_layernorm"](
                        layer.self_attention.q_layernorm, layer_id, is_mtp=is_mtp
                    )
                    self.rules["k_layernorm"](
                        layer.self_attention.k_layernorm, layer_id, is_mtp=is_mtp
                    )
                self.rules["linear_qkv"](layer.self_attention.linear_qkv, layer_id, is_mtp=is_mtp)
                if (
                    hasattr(layer.self_attention, "core_attention")
                    and "core_attention" in self.rules
                ):  # KV cache quant export
                    self.rules["core_attention"](
                        layer.self_attention.core_attention, layer_id, is_mtp=is_mtp
                    )
                self.rules["linear_proj"](layer.self_attention.linear_proj, layer_id, is_mtp=is_mtp)
                if getattr(layer.self_attention.core_attention, "softmax_offset", None) is not None:
                    self.rules["softmax_offset"](
                        layer.self_attention.core_attention.softmax_offset, layer_id, is_mtp=is_mtp
                    )

        if not isinstance(layer.pre_mlp_layernorm, IdentityOp):
            self.rules["pre_mlp_layernorm"](layer.pre_mlp_layernorm, layer_id, is_mtp=is_mtp)
        elif not isinstance(layer.mlp, IdentityOp) and "MoE" not in str(type(layer.mlp)):
            fused_key, norm_weight = self._get_fused_norm_weight(
                getattr(layer.mlp, "linear_fc1", None),
                primary_key="fused_pre_mlp_layernorm",
            )
            if norm_weight is not None:
                self.rules[fused_key](norm_weight, layer_id, is_mtp=is_mtp)

        if not isinstance(layer.mlp, IdentityOp):
            if "MoE" in str(type(layer.mlp)):
                self.rules["router"](
                    layer.mlp.router, layer_id, dtype=self.moe_router_dtype, is_mtp=is_mtp
                )
                if hasattr(layer.mlp, "fc1_latent_proj") and layer.mlp.fc1_latent_proj is not None:
                    self.rules["fc1_latent_proj"](
                        layer.mlp.fc1_latent_proj, layer_id, is_mtp=is_mtp
                    )
                if hasattr(layer.mlp, "fc2_latent_proj") and layer.mlp.fc2_latent_proj is not None:
                    self.rules["fc2_latent_proj"](
                        layer.mlp.fc2_latent_proj, layer_id, is_mtp=is_mtp
                    )
                if hasattr(layer.mlp, "shared_experts") and layer.mlp.shared_experts is not None:
                    self.rules["shared_experts.linear_fc1"](
                        layer.mlp.shared_experts.linear_fc1, layer_id, is_mtp=is_mtp
                    )
                    self.rules["shared_experts.linear_fc2"](
                        layer.mlp.shared_experts.linear_fc2, layer_id, is_mtp=is_mtp
                    )
                    if (
                        "shared_experts.gate_weight" in self.rules
                        and getattr(layer.mlp.shared_experts, "gate_weight", None) is not None
                    ):
                        self.rules["shared_experts.gate_weight"](
                            layer.mlp.shared_experts.gate_weight, layer_id, is_mtp=is_mtp
                        )
                if hasattr(layer.mlp.experts, "local_experts"):
                    if not self.rules.get("use_packed_local_experts", False):
                        keys_before = set(self._state_dict)
                        # Global ids: at EP>1 each rank holds a different slice of the experts.
                        for expert_id, expert in zip(
                            layer.mlp.local_expert_indices, layer.mlp.experts.local_experts
                        ):
                            self.rules["local_experts.linear_fc1"](
                                expert.linear_fc1, layer_id, expert_id, is_mtp=is_mtp
                            )
                            self.rules["local_experts.linear_fc2"](
                                expert.linear_fc2, layer_id, expert_id, is_mtp=is_mtp
                            )
                        self._local_expert_keys |= set(self._state_dict) - keys_before
                    else:
                        # For llama 4, in hf unified checkpoint, all local experts share one scale
                        self.rules["local_experts.linear_fc1"](
                            layer.mlp.experts.local_experts, layer_id, is_mtp=is_mtp
                        )
                        self.rules["local_experts.linear_fc2"](
                            layer.mlp.experts.local_experts, layer_id, is_mtp=is_mtp
                        )
                elif "experts.linear_fc1" in self.rules:
                    # TEGroupedMLP: experts use fused grouped GEMM with a single
                    # linear_fc1/linear_fc2 for all experts (no local_experts attribute).
                    # Uses "experts.linear_fc1" rule (GroupedMLPMerging) instead of
                    # "local_experts.linear_fc1" which expects per-expert iteration.
                    self.rules["experts.linear_fc1"](
                        layer.mlp.experts.linear_fc1, layer_id, is_mtp=is_mtp
                    )
                    self.rules["experts.linear_fc2"](
                        layer.mlp.experts.linear_fc2, layer_id, is_mtp=is_mtp
                    )
                else:
                    # Otherwise the routed experts are dropped and the checkpoint looks valid.
                    raise NotImplementedError(
                        f"No export rule for {type(layer.mlp.experts).__name__} experts of "
                        f"{self.arch}: fused (grouped GEMM) experts need an 'experts.linear_fc1' "
                        "rule. Re-run quantization and export with --no_moe_grouped_gemm to build "
                        "the experts as SequentialMLP instead."
                    )
            else:
                self.rules["linear_fc1"](layer.mlp.linear_fc1, layer_id, is_mtp=is_mtp)
                self.rules["linear_fc2"](layer.mlp.linear_fc2, layer_id, is_mtp=is_mtp)

    def _get_mtp_state_dict(self, copy_from_pretrained: bool = True) -> dict[str, torch.Tensor]:
        """Export the live MTP module, or copy it from the pretrained model if absent (and allowed)."""
        if not getattr(self, "_export_mtp", True):
            return {}
        model = getattr(self, "model", None)
        mtp = getattr(model, "mtp", None)
        if mtp is None or not hasattr(mtp, "layers") or len(mtp.layers) == 0:
            return self._copy_mtp_state_dict_from_pretrained() if copy_from_pretrained else {}

        # Inner layers reuse the base walker with is_mtp=True (retargets backbone -> mtp).
        saved_state_dict = self._state_dict
        self._state_dict = OrderedDict()
        try:
            for mtp_idx, mtp_layer in enumerate(mtp.layers):
                # Some architectures (Qwen3.5) put a single TransformerLayer here, not a container.
                inner = mtp_layer.mtp_model_layer
                inner_layers = getattr(inner, "layers", None) or [inner]
                if self.rules.get("mtp_in_decoder_layers", False):
                    # HF stores the MTP layer after the decoder layers, under the decoder's names.
                    first_id = last_id = self._hf_text_config.num_hidden_layers + mtp_idx
                    inner_ids = [first_id] * len(inner_layers)
                    inner_is_mtp = False
                else:
                    first_id = inner_layers[0].layer_number - 1
                    last_id = inner_layers[-1].layer_number - 1
                    inner_ids = [layer.layer_number - 1 for layer in inner_layers]
                    inner_is_mtp = True

                # Outer predictor projections attach to the first inner HF index.
                if "mtp.enorm" in self.rules:
                    self.rules["mtp.enorm"](mtp_layer.enorm, first_id)
                if "mtp.hnorm" in self.rules:
                    self.rules["mtp.hnorm"](mtp_layer.hnorm, first_id)
                if "mtp.eh_proj" in self.rules:
                    if getattr(mtp_layer, "eh_proj", None) is not None:
                        self.rules["mtp.eh_proj"](mtp_layer.eh_proj, first_id)
                    else:  # split projections (GLM-5.3-Flash): HF eh_proj is [e_proj | h_proj]
                        # save_pretrained already refused quantized e_proj / h_proj on all ranks.
                        eh_proj = torch.cat([mtp_layer.e_proj.weight, mtp_layer.h_proj.weight], 1)
                        self.rules["mtp.eh_proj"](eh_proj.detach().to(self.dtype), first_id)
                        # A plain tensor skips the module path, so name the BF16 eh_proj here.
                        eh_proj_name = self.all_mcore_mappings["mtp.eh_proj"].target_name_or_prefix
                        self._record_excluded_module(
                            eh_proj_name.format(first_id).removesuffix("weight")
                        )

                # Inner layers reuse the base decoder walker. The MTP mHC weights have no HF
                # counterpart (Megatron-Bridge initializes them on import), so they are dropped.
                for inner, hf_layer_id in zip(inner_layers, inner_ids):
                    self._get_decoder_layer_state_dict(
                        inner, hf_layer_id, is_mtp=inner_is_mtp, export_hyper_connection=False
                    )

                # The MTP block's own final layernorm attaches to the last inner HF index.
                final_layernorm = getattr(mtp_layer, "final_layernorm", None)
                if (
                    "mtp.final_layernorm" in self.rules
                    and final_layernorm is not None
                    and not isinstance(final_layernorm, IdentityOp)
                ):
                    self.rules["mtp.final_layernorm"](final_layernorm, last_id)

            mtp_state_dict = self._state_dict
        finally:
            self._state_dict = saved_state_dict

        if len(mtp_state_dict) > 0:
            print(f"Exported {len(mtp_state_dict)} MTP tensors from the live model")
        return mtp_state_dict

    def _copy_mtp_state_dict_from_pretrained(self) -> dict[str, torch.Tensor]:
        """Copy the BF16 MTP weights from the pretrained model (used when there is no live MTP)."""
        mtp_state_dict = {}
        if not self._hf_pretrained_model_name:
            return mtp_state_dict
        if self.rules.get("mtp_in_decoder_layers", False):
            return self._copy_decoder_mtp_layers_from_pretrained()

        # The MTP root follows the arch's own mapping when it has one: "mtp." for Nemotron-H,
        # "language_model.mtp." for a VLM that nests it.
        mtp_rule = self.all_mcore_mappings.get("mtp.eh_proj")
        mtp_prefix = mtp_rule.target_name_or_prefix.split("layers.")[0] if mtp_rule else "mtp."
        mtp_exists = False

        if os.path.isdir(self._hf_pretrained_model_name):
            safetensors_index_file = (
                Path(self._hf_pretrained_model_name) / "model.safetensors.index.json"
            )
            single_safetensors_file = Path(self._hf_pretrained_model_name) / "model.safetensors"
        else:
            try:
                safetensors_index_file = Path(
                    hf_hub_download(
                        repo_id=self._hf_pretrained_model_name,
                        filename="model.safetensors.index.json",
                    )
                )
                single_safetensors_file = None
            except EntryNotFoundError:
                # Model uses a single unsharded safetensors file -- check it for MTP weights.
                safetensors_index_file = None
                try:
                    single_safetensors_file = Path(
                        hf_hub_download(
                            repo_id=self._hf_pretrained_model_name,
                            filename="model.safetensors",
                        )
                    )
                except EntryNotFoundError:
                    return mtp_state_dict

        if safetensors_index_file is not None and safetensors_index_file.exists():
            with open(safetensors_index_file) as f:
                safetensors_index = json.load(f)
            model_dir = safetensors_index_file.parent
            for key in safetensors_index["weight_map"]:
                if key.startswith(mtp_prefix) and key not in self._state_dict:
                    mtp_state_dict[key] = get_safetensor(model_dir, key)
                    mtp_exists = True
            if mtp_exists:
                print(f"Exported MTP using {safetensors_index_file=}")
        elif single_safetensors_file is not None and single_safetensors_file.exists():
            with safe_open(str(single_safetensors_file), framework="pt", device="cpu") as f:
                for key in f.keys():  # noqa: SIM118
                    if key.startswith(mtp_prefix) and key not in self._state_dict:
                        mtp_state_dict[key] = f.get_tensor(key)
                        mtp_exists = True
            if mtp_exists:
                print(f"Exported MTP using {single_safetensors_file=}")

        if mtp_exists:
            self.exclude_modules.append(mtp_prefix.removesuffix(".") + "*")
        return mtp_state_dict

    def _copy_decoder_mtp_layers_from_pretrained(self) -> dict[str, torch.Tensor]:
        """Copy MTP layers stored as extra decoder layers (GLM-5.x) from the source, dequantized.

        Used when Megatron did not build the MTP (e.g. Megatron-Bridge's GLM-5 bridge); the copies
        stay BF16 and are excluded from quantization, like the released NVFP4 checkpoints.
        """
        num_mtp = getattr(self._hf_text_config, "num_nextn_predict_layers", 0) or 0
        source = self._hf_pretrained_model_name
        if num_mtp == 0 or source is None:
            return {}
        layers_prefix = self.all_mcore_mappings["input_layernorm"].target_name_or_prefix
        layers_prefix = layers_prefix.split("{}")[0]  # e.g. "model.layers."
        src_prefixes = [
            f"{layers_prefix}{self._src_num_hidden_layers + i}." for i in range(num_mtp)
        ]
        if not os.path.isdir(source):
            source = self._download_hub_shards(str(source), tuple(src_prefixes))
        keys = _read_checkpoint_keys(source)
        mtp_state_dict = {}
        for i in range(num_mtp):
            src = src_prefixes[i]
            dst = f"{layers_prefix}{self._hf_text_config.num_hidden_layers + i}."
            for key in sorted(
                k for k in keys if k.startswith(src) and not k.endswith("_scale_inv")
            ):
                mtp_state_dict[dst + key[len(src) :]] = get_safetensor(
                    str(source), key, dequantize=True
                )
            self.exclude_modules.append(dst + "*")
        if mtp_state_dict:
            print(f"Copied {len(mtp_state_dict)} MTP tensors from {source}")
        else:
            warn_rank_0(f"No MTP tensors under {src_prefixes} in {source}; exporting without MTP.")
        return mtp_state_dict

    @staticmethod
    def _download_hub_shards(repo_id: str, key_prefixes: tuple[str, ...]) -> str:
        """Download only the Hub shards holding tensors under ``key_prefixes``; return the local dir."""
        try:
            index_file = hf_hub_download(repo_id, "model.safetensors.index.json")
        except EntryNotFoundError:  # unsharded checkpoint
            return snapshot_download(repo_id, allow_patterns=["model.safetensors"])
        with open(index_file) as f:
            weight_map = json.load(f)["weight_map"]
        shards = sorted(
            {shard for key, shard in weight_map.items() if key.startswith(key_prefixes)}
        )
        return snapshot_download(repo_id, allow_patterns=["model.safetensors.index.json", *shards])

    def _get_gated_delta_net_state_dict(self, layer, layer_id, is_mtp=False):
        """Export a GatedDeltaNet (Qwen3.5 linear-attention) layer's ``self_attention``."""
        gdn = layer.self_attention
        self.rules["linear_attn"](gdn, layer_id, is_mtp=is_mtp)
        self.rules["linear_attn.conv1d"](gdn.conv1d, layer_id, is_mtp=is_mtp)
        self.rules["linear_attn.A_log"](gdn.A_log, layer_id, is_mtp=is_mtp)
        self.rules["linear_attn.dt_bias"](gdn.dt_bias, layer_id, is_mtp=is_mtp)
        self.rules["linear_attn.out_norm"](gdn.out_norm, layer_id, is_mtp=is_mtp)
        self.rules["linear_attn.out_proj"](gdn.out_proj, layer_id, is_mtp=is_mtp)

    def _get_kda_state_dict(self, layer, layer_id, is_mtp=False):
        """Export a KDA (Kimi Delta Attention) layer's ``self_attention``."""
        kda = layer.self_attention
        self.rules["kda"](kda, layer_id, is_mtp=is_mtp)
        for name in ("beta_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj"):
            self.rules[f"kda.{name}"](getattr(kda, name), layer_id, is_mtp=is_mtp)
        self.rules["kda.out_norm"](kda.out_norm, layer_id, is_mtp=is_mtp)
        self.rules["kda.out_proj"](kda.out_proj, layer_id, is_mtp=is_mtp)
        # The HF checkpoint keeps the kernel parameters in FP32.
        self.rules["kda.A_log"](kda.A_log.detach().float(), layer_id, is_mtp=is_mtp)
        self.rules["kda.dt_bias"](kda.dt_bias.detach().float(), layer_id, is_mtp=is_mtp)

    def _get_dsa_indexer_state_dict(self, indexer, layer_id, is_mtp=False):
        """Export the DSA kpool indexer of a sparse MLA layer."""
        if "indexer.linear_wq_b" not in self.rules:
            raise NotImplementedError(f"No export rule for the DSA indexer of {self.arch}.")
        for name in ("linear_wq_b", "linear_wk", "k_norm", "linear_weights_proj"):
            self.rules[f"indexer.{name}"](getattr(indexer, name), layer_id, is_mtp=is_mtp)
        # KPool (GLM-5.3-Flash) only; plain DSA indexers (GLM-5.2) have no compression params.
        for name in ("index_kpool_compress_ape", "index_kpool_compress_gate"):
            param = getattr(indexer, name, None)
            if param is not None:
                self.rules[f"indexer.{name}"](
                    param.detach().to(self.dtype), layer_id, is_mtp=is_mtp
                )

    def _get_mamba_layer_state_dict(self, layer, layer_id, is_mtp=False):
        if not isinstance(layer.norm, IdentityOp):
            self.rules["norm"](layer.norm, layer_id, is_mtp=is_mtp)
        else:
            # TE spec: norm is fused into in_proj (QuantTELayerNormColumnParallelLinear).
            # Mamba uses the legacy single-key `fused_norm` rule (Nemotron-H style).
            fused_key, norm_weight = self._get_fused_norm_weight(layer.mixer.in_proj)
            if norm_weight is not None:
                self.rules[fused_key](norm_weight, layer_id, is_mtp=is_mtp)

        self.rules["mixer_norm"](layer.mixer.norm, layer_id, is_mtp=is_mtp)
        self.rules["A_log"](layer.mixer.A_log, layer_id, is_mtp=is_mtp)
        self.rules["D"](layer.mixer.D, layer_id, is_mtp=is_mtp)
        self.rules["dt_bias"](layer.mixer.dt_bias, layer_id, is_mtp=is_mtp)

        self.rules["conv1d"](_get_mamba_conv1d(layer.mixer), layer_id, is_mtp=is_mtp)
        self.rules["in_proj"](layer.mixer.in_proj, layer_id, is_mtp=is_mtp)
        self.rules["out_proj"](layer.mixer.out_proj, layer_id, is_mtp=is_mtp)

    def _get_medusa_heads_state_dict(self):
        medusa_heads = getattr(self.model, "medusa_heads", None)
        if medusa_heads is None:
            return

        for head_id, head in enumerate(medusa_heads):
            self.rules["medusa_heads.lm_head"](head.lm_head, head_id)
            for layer_id, layer in enumerate(head.medusa_layers):
                self.rules["medusa_heads.medusa_layers.linear"](layer.linear, head_id, layer_id)

    def _get_eagle_module_state_dict(self):
        eagle_module = getattr(self.model, "eagle_module", None)

        if eagle_module is None:
            return

        # if hasattr(self.model, "embedding"):
        #    self.rules["word_embeddings"](self.model.embedding.word_embeddings)

        self.rules["fc"](eagle_module.fc)
        if self.model.eagle_config.use_aux_hidden_state:
            self.rules["enorm"](eagle_module.enorm)
        elif self.model.eagle_config.use_mtp_layernorm:
            self.rules["enorm"](eagle_module.enorm)
            self.rules["hnorm"](eagle_module.hnorm)

        if self.model.eagle_config.use_last_layernorm:
            self.rules["final_layernorm"](eagle_module.decoder.final_layernorm)

        if hasattr(self.model.eagle_module, "eagle_output_layer"):
            self.rules["output_layer"](eagle_module.eagle_output_layer)
        if hasattr(self.model.eagle_module, "d2t"):
            self.rules["d2t"](eagle_module.d2t)

        for layer in eagle_module.decoder.layers:
            layer_id = layer.layer_number - 1

            # The first layernorm needs special handling here. We have a dedicated mapping
            # for the first layernorm since in EAGLE3 it will be mapped to hidden_norm
            # instead of input_layernorm (due to the specialized transformer layer).
            # The remaining EAGLE3 layers (if more than 1) are normal transformer layers
            # where input_layernorm is mapped to input_layernorm.
            if layer_id == 0 and self.model.eagle_config.use_input_layernorm_in_first_layer:
                self.rules["first_input_layernorm"](layer.input_layernorm, layer_id)
            elif layer_id > 0:
                self.rules["input_layernorm"](layer.input_layernorm, layer_id)

            if "MLASelfAttention" in str(type(layer.self_attention)):
                if hasattr(layer.self_attention, "linear_q_proj"):
                    self.rules["eagle_module.linear_q_proj"](
                        layer.self_attention.linear_q_proj, layer_id
                    )
                else:
                    self.rules["eagle_module.linear_q_down_proj"](
                        layer.self_attention.linear_q_down_proj, layer_id
                    )
                    self.rules["eagle_module.linear_q_layernorm"](
                        layer.self_attention.q_layernorm, layer_id
                    )
                    self.rules["eagle_module.linear_q_up_proj"](
                        layer.self_attention.linear_q_up_proj, layer_id
                    )

                self.rules["eagle_module.linear_kv_down_proj"](
                    layer.self_attention.linear_kv_down_proj, layer_id
                )
                self.rules["eagle_module.linear_kv_layernorm"](
                    layer.self_attention.kv_layernorm, layer_id
                )
                self.rules["eagle_module.linear_kv_up_proj"](
                    layer.self_attention.linear_kv_up_proj, layer_id
                )
            else:
                self.rules["linear_qkv"](layer.self_attention.linear_qkv, layer_id)

            self.rules["linear_proj"](layer.self_attention.linear_proj, layer_id)
            self.rules["pre_mlp_layernorm"](layer.pre_mlp_layernorm, layer_id)

            if "MoE" in str(type(layer.mlp)):
                self.rules["eagle_module.router"](layer.mlp.router, layer_id)
                if hasattr(layer.mlp, "shared_experts") and layer.mlp.shared_experts is not None:
                    self.rules["eagle_module.shared_experts.linear_fc1"](
                        layer.mlp.shared_experts.linear_fc1, layer_id
                    )
                    self.rules["eagle_module.shared_experts.linear_fc2"](
                        layer.mlp.shared_experts.linear_fc2, layer_id
                    )
                for expert_id, expert in enumerate(layer.mlp.experts.local_experts):
                    self.rules["eagle_module.local_experts.linear_fc1"](
                        expert.linear_fc1, layer_id, expert_id
                    )
                    self.rules["eagle_module.local_experts.linear_fc2"](
                        expert.linear_fc2, layer_id, expert_id
                    )
            else:
                self.rules["linear_fc1"](layer.mlp.linear_fc1, layer_id)
                self.rules["linear_fc2"](layer.mlp.linear_fc2, layer_id)

        parallel_draft_heads = getattr(eagle_module, "parallel_draft_heads", None)
        if parallel_draft_heads is not None:
            for head_id, head in enumerate(parallel_draft_heads.medusa_heads):
                for layer_id, layer in enumerate(head):
                    self.rules["parallel_draft_heads.medusa_layers"](
                        layer.linear, head_id, layer_id
                    )
            self.rules["parallel_draft_heads.lm_head"](parallel_draft_heads.lm_head)

    def _populate_rule_book(self):
        all_rules = {}

        def _custom_mapping_to_lambda(mapping):
            method_map = {
                "name_remapping": self._name_remapping,
                "qkv_slicing": self._qkv_slicing,
                "self_attention_scaling": self._self_attention_scaling,
                "gated_mlp_slicing": self._gated_mlp_slicing,
                "gated_delta_net_slicing": self._gated_delta_net_slicing,
                "kda_slicing": self._kda_slicing,
                "grouped_mlp_slicing": self._grouped_mlp_slicing,
                "pack_name_remapping": self._pack_name_remapping,
                "pack_name_remapping_gpt_oss": self._pack_name_remapping_gpt_oss,
            }
            func = method_map[mapping.func_name]
            prefix = mapping.target_name_or_prefix
            func_kwargs = mapping.func_kwargs
            return lambda m, *args, **kwargs: func(
                m, prefix.format(*args), **{**func_kwargs, **kwargs}
            )

        for arch, mappings in all_mcore_hf_export_mapping.items():
            all_rules[arch] = {
                k: _custom_mapping_to_lambda(v) if isinstance(v, CustomModuleMapping) else v
                for (k, v) in mappings.items()
                if isinstance(v, (CustomModuleMapping, bool))
            }

        return all_rules

    def _get_weight_bias(
        self,
        module: torch.nn.Module,
        dtype: torch.dtype = torch.float16,
        name_to_value: dict[str, torch.Tensor] | None = None,
        keep_weight_device: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Get the weight and bias of the module.

        Args:
            module: The target module to get the weight and bias.
            dtype: The data type of the weight and bias.
            name_to_value: The dictionary to store the weight and bias. A new dict is created
                if not provided.
            keep_weight_device: Keep the weight on its current device instead of moving it to CPU.

        Returns:
            The dictionary containing the weight and bias.
        """
        if name_to_value is None:
            name_to_value = {}
        if getattr(self, "rules", {}).get("preserve_parameter_dtype", False):
            dtype = None
        # numel() > 0 intentionally excludes zero-element weight tensors (e.g. MoE routing
        # layers whose weight is a placeholder) so callers can use "weight" in name_to_value
        # as a reliable guard without re-inspecting module.weight.
        if hasattr(module, "weight") and module.weight is not None and module.weight.numel() > 0:
            weight = module.weight if dtype is None else module.weight.to(dtype)
            if not keep_weight_device:
                weight = weight.cpu()
            name_to_value["weight"] = weight

        if hasattr(module, "bias") and module.bias is not None and module.bias.numel() > 0:
            name_to_value["bias"] = (module.bias if dtype is None else module.bias.to(dtype)).cpu()

        if (
            hasattr(module, "expert_bias")
            and module.expert_bias is not None
            and module.expert_bias.numel() > 0
        ):
            # FP32 like Megatron's buffer and HF's e_score_correction_bias: it decides expert routing.
            name_to_value["expert_bias"] = module.expert_bias.float().cpu()

        return name_to_value

    def _get_quantized_state(
        self,
        module: torch.nn.Module,
        dtype: torch.dtype = torch.float16,
        prefix: str = "",
    ) -> tuple[dict[str, torch.Tensor], str, int]:
        """Return a state_dict, quantization format, and block_size of the module.

        Args:
            module: The target module to perform real quantization.
            dtype: The default data type.
            prefix: The prefix of the layer.

        Returns:
            Tuple: state_dict, quantization format, and block_size of the module.
        """
        name_to_value = {}
        qformat: str = self._get_quantization_format(module)
        if qformat is None and "norm" not in prefix:
            self._record_excluded_module(prefix)
        block_size = get_weight_block_size(module)

        is_iq = qformat in GGML_FORMATS
        name_to_value = self._get_weight_bias(
            module, dtype, name_to_value, keep_weight_device=is_iq
        )

        if "weight" not in name_to_value:
            return name_to_value, qformat, block_size

        if qformat == QUANTIZATION_NONE:
            return name_to_value, qformat, block_size
        # GGML formats derive all block metadata directly from the weight and do not use amax or
        # separately exported scaling tensors. Keep the weight on-device until it can be packed
        # along its contraction axis, so the CUDA packer can be used. A weight that keeps pinned
        # scales goes on as the decoding of its codes, whose row slices pack to the pinned rows.
        if is_iq:
            name_to_value["weight"] = GGML_FORMAT_REGISTRY[qformat].pin_current_codes(
                module.weight,
                getattr(module, "weight_quantizer", None),
                dtype=name_to_value["weight"].dtype,
            )
            return name_to_value, qformat, block_size
        # Getting the weight scales
        weight_scale = get_weight_scaling_factor(module)
        weight_scale_2 = get_weight_scaling_factor_2(module)
        if weight_scale is not None:
            name_to_value["weight_scale"] = weight_scale

        if weight_scale_2 is not None:
            name_to_value["weight_scale_2"] = weight_scale_2

        # Getting the input scale
        input_scale = get_activation_scaling_factor(module)
        if input_scale is not None:
            name_to_value["input_scale"] = input_scale

        return name_to_value, qformat, block_size

    def _drops_pre_quant_scale(self, module: torch.nn.Module) -> bool:
        """Whether ``module`` holds a pre_quant_scale, which the export would drop.

        AWQ / SmoothQuant fold its inverse into the weight, and a disabled input quantizer still
        applies it, so even weight-only AWQ (W4A16) would export wrong weights. A scale disabled
        by resmoothing only counts on FP4 layers, which format resolution reads as AWQ (a format
        this exporter writes no quantization config for), and GGML ones, which it refuses. Read
        from the weight quantizer directly: the format resolver raises on the GGML case, which
        would skip the cross-rank agreement.
        """

        def retained_fp4_or_ggml(m):
            weight_quantizer = representative_weight_quantizer(m)
            return (
                hasattr(getattr(m, "input_quantizer", None), "_pre_quant_scale")
                and isinstance(weight_quantizer, TensorQuantizer)
                and weight_quantizer.is_enabled
                and (
                    weight_quantizer.num_bits == (2, 1) or weight_quantizer.num_bits in GGML_FORMATS
                )
            )

        # Every quantizer in the subtree, not just ``input_quantizer``: grouped and fused modules
        # name theirs differently.
        return any(
            (isinstance(m, TensorQuantizer) and m.pre_quant_scale is not None)
            or retained_fp4_or_ggml(m)
            for m in module.modules()
        )

    def _export_roots(self, draft: bool, mtp: bool = True) -> list[torch.nn.Module]:
        """This rank's top-level modules that an export writes.

        ``draft`` selects the EAGLE / Medusa modules (``save_pretrained_extra_modules``) rather
        than the base model (``save_pretrained``); neither export writes the other. ``mtp=False``
        leaves out the live MTP, which only ``save_pretrained`` writes, not the lazy base build.
        """
        return [
            module
            for name, module in self.model.named_children()
            if (name in ("eagle_module", "medusa_heads")) == draft and (mtp or name != "mtp")
        ]

    def _has_pre_quant_scale(self, roots: list[torch.nn.Module]) -> bool:
        return any(self._drops_pre_quant_scale(module) for module in roots)

    def _any_rank_uses_iq_quantization(self) -> bool:
        """Whether any rank's local stage holds a GGML layer.

        Two reasons this is not ``self._get_quantization_format(self.model) in (...)``. That
        returns only the first non-NONE format in the tree, so a mixed-format model whose GGML
        layers follow, say, an FP8 one would slip past the caller's guard and pack TP-sharded
        weights as whole ones. And the scan is rank-local: under pipeline parallelism a stage
        holding no GGML layer would skip the raise and then block in the next collective while its
        peers exit. Agree across ranks first, mirroring ``_gather_exclude_modules``.
        """
        roots = (
            [self.model]
            if getattr(self, "_export_mtp", True)
            else self._export_roots(draft=False, mtp=False)
        )
        return self._any_rank(any(uses_iq_quantization(root) for root in roots))

    def _has_quantized_split_mtp_projection(self) -> bool:
        """Whether this rank's MTP has a quantized split e_proj / h_proj (GLM-5.3-Flash).

        Any enabled quantizer counts: an input-only one has no export format but would be dropped.
        """
        if not getattr(self, "_export_mtp", True):
            return False
        mtp_layers = getattr(getattr(self.model, "mtp", None), "layers", None) or []
        return any(
            isinstance(m, TensorQuantizer) and m.is_enabled
            for layer in mtp_layers
            if getattr(layer, "eh_proj", None) is None
            for proj in (getattr(layer, "e_proj", None), getattr(layer, "h_proj", None))
            if proj is not None
            for m in proj.modules()
        )

    @staticmethod
    def _any_rank(local: bool) -> bool:
        """Whether ``local`` holds on any rank, so callers can raise everywhere or nowhere."""
        if not torch.distributed.is_initialized():
            return local
        per_rank = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(per_rank, local)
        return any(per_rank)

    def _get_quantization_format(self, module: torch.nn.Module):
        return get_quantization_format(module)

    def _gather_quantization_formats(
        self, is_writer_rank: bool
    ) -> tuple[str | None, list[str], list[str], bool]:
        """Agree across ranks on the config's format, all exported formats and unpackable ones.

        The config's format is the writer's own first one. Also returns whether the writer's stage
        holds no quantized layer while another stage does. Refuses a pre_quant_scale on any rank.
        """
        # Never raises, unlike format resolution (e.g. on a GGML layer that kept its scale).
        has_pre_quant_scale = self._has_pre_quant_scale(
            self._export_roots(draft=False, mtp=getattr(self, "_export_mtp", True))
        )
        try:
            formats, unpackable = self._local_quantization_formats()
            error = ""
        except Exception as e:  # an unsupported quantizer; raised everywhere, after the above
            formats, unpackable, error = [], [], f"{type(e).__name__}: {e}"
        # A tensor gather loaded with weights_only, on the CPU for a Gloo group.
        per_rank = allgather(
            (
                formats[0] if formats else QUANTIZATION_NONE,
                is_writer_rank,
                sorted(set(formats)),
                sorted(set(unpackable)),
                error,
                has_pre_quant_scale,
            )
        )
        if any(r[5] for r in per_rank):
            raise NotImplementedError(_PRE_QUANT_SCALE_UNSUPPORTED)
        if errors := [r[4] for r in per_rank if r[4]]:
            raise RuntimeError(errors[0])
        fmt = next((r[0] for r in per_rank if r[1]), QUANTIZATION_NONE)
        exported = sorted({f for r in per_rank for f in r[2]})
        return (
            fmt,
            exported,
            sorted({f for r in per_rank for f in r[3]}),
            fmt == QUANTIZATION_NONE and bool(exported),
        )

    def _local_quantization_formats(self) -> tuple[list[str], list[str]]:
        """Return the formats of the weights this rank exports, in order, and what it can't pack."""
        # Only the children _get_state_dict and _get_mtp_state_dict write (not drafts or a
        # distillation teacher), less a tied output layer and the MTP stage's embedding. Inside them,
        # KDA's conv1d and mHC's mapping_proj are copied unquantized (or dropped), and an MTP eh_proj
        # is skipped unless the rules export it.
        exported = {"embedding", "decoder", "output_layer", "mtp"}
        if not getattr(self, "_export_mtp", True):
            exported.discard("mtp")
        if getattr(self.model, "share_embeddings_and_output_weights", False):
            exported.discard("output_layer")
        if not getattr(self.model, "pre_process", True):
            exported.discard("embedding")
        gated = getattr(getattr(self.model, "config", None), "gated_linear_unit", False)
        formats, unpackable = [], []
        for child_name, child in self.model.named_children():
            if child_name not in exported:
                continue
            for name, module in child.named_modules():
                if self.rules.get("use_packed_local_experts") and name.endswith("local_experts"):
                    # Packed rules write each projection of all experts as one tensor.
                    for proj in ("linear_fc1", "linear_fc2"):
                        stacked = [self._weight_layouts(getattr(e, proj))[0][:2] for e in module]
                        if len(set(stacked)) > 1:
                            unpackable.append(
                                f"local_experts.{proj} in mixed formats {[f for f, _ in stacked]}"
                            )
                if not any(weight_attr_names(module)) or (
                    ("kda" in self.rules and name.endswith("self_attention.conv1d"))
                    or name.endswith("hyper_connection.mapping_proj")
                    or (
                        child_name == "mtp"
                        and name.endswith("eh_proj")
                        and "mtp.eh_proj" not in self.rules
                    )
                ):
                    continue
                layouts = self._weight_layouts(module)
                module_formats = [f for f, _, _ in layouts if f != QUANTIZATION_NONE]
                if not module_formats:
                    continue
                formats += module_formats
                proj = name.rsplit(".", 1)[-1]
                # Packing splits these weights' rows: QKV, gate / up, GatedDeltaNet / KDA in_proj.
                row_sliced = (
                    proj == "linear_qkv"
                    or (gated and proj == "linear_fc1")
                    or name.endswith("self_attention.in_proj")
                )
                # Grouped-expert packing records one format and block size for all experts.
                if len({(f, b) for f, b, _ in layouts}) > 1:
                    unpackable.append(
                        f"{proj} experts in mixed formats {[f for f, _, _ in layouts]}"
                    )
                # Row slicing can't split blocks spanning several rows, nor _qkv_slicing per-channel
                # scales.
                for fmt, _, quantizer in layouts:
                    if fmt == QUANTIZATION_NONE:
                        continue
                    if row_sliced and any(
                        isinstance(dim, int) and dim not in (-1, 1) and (size or 0) > 1
                        for dim, size in (getattr(quantizer, "block_sizes", None) or {}).items()
                    ):
                        unpackable.append(f"{fmt!r} {proj} weights with 2-D block scales")
                    # Block-scaled INT8 (e.g. MXINT8) resolves to an INT8 label it isn't packed as.
                    elif fmt in (QUANTIZATION_INT8_WO, QUANTIZATION_INT8_SQ) and getattr(
                        quantizer, "block_sizes", None
                    ):
                        unpackable.append(f"{fmt!r} {proj} weights with block scales")
                    # Per-channel by the scales packing reads too: calibrated FP8 axis=(0,) resolves
                    # to plain "fp8", while axis=() or a constant amax leave one scalar scale.
                    elif proj == "linear_qkv" and (
                        fmt in (QUANTIZATION_INT8_WO, QUANTIZATION_INT8_SQ, QUANTIZATION_FP8_PC_PT)
                        or (
                            isinstance(quantizer, TensorQuantizer)
                            and not quantizer.block_sizes
                            and quantizer.amax is not None
                            and quantizer.amax.numel() > 1
                        )
                    ):
                        unpackable.append(f"{fmt!r} {proj} weights with per-channel scales")
        return formats, unpackable

    def _weight_layouts(self, module: torch.nn.Module) -> list[tuple[str | None, int, Any]]:
        """Return the (format, block size, quantizer) each of ``module``'s weights is packed with.

        Grouped experts are resolved as _grouped_mlp_slicing packs them: each expert's weight and
        quantizer bound in turn. An unquantized weight (as every one is under the vLLM fake-quant
        exporter) has block size 0.
        """

        def block_size(fmt):
            return 0 if fmt == QUANTIZATION_NONE else get_weight_block_size(module)

        grouped = getattr(module, "weight_quantizer", None)
        if not isinstance(grouped, GroupedQuantizer):
            fmt = self._get_quantization_format(module)
            return [(fmt, block_size(fmt), grouped)]
        has_weight, weight = hasattr(module, "weight"), getattr(module, "weight", None)
        layouts = []
        try:
            for i in range(getattr(module, "num_gemms", len(grouped))):
                module.weight = getattr(module, f"weight{i}")
                module.weight_quantizer = quantizer = grouped[min(i, len(grouped) - 1)]
                fmt = self._get_quantization_format(module)
                layouts.append((fmt, block_size(fmt), quantizer))
        finally:
            module.weight_quantizer = grouped
            if has_weight:
                module.weight = weight
            elif hasattr(module, "weight"):
                delattr(module, "weight")
        return layouts

    def _get_weight_scales(self, quantized_state: dict[str, Any], qformat: str):
        weight_scale = quantized_state.pop("weight_scale", None)
        weight_scale_2 = quantized_state.pop("weight_scale_2", None)

        if weight_scale is not None:
            weight_scale = weight_scale.clone().detach()
            if qformat == QUANTIZATION_FP8 and weight_scale.numel() == 1:
                weight_scale = weight_scale.squeeze()
        if weight_scale_2 is not None:
            weight_scale_2 = weight_scale_2.clone().detach()

        return weight_scale, weight_scale_2

    @staticmethod
    def _pack_iq_weight(weight: torch.Tensor, qformat: str, quantizer=None) -> torch.Tensor:
        """Pack one ``[out, in]`` weight and return its CPU payload.

        Packing through ``quantizer`` reuses a payload GPTQ pinned to it, also for the row slices
        the fused projections are split into, rather than encoding the GPTQ'd weight again.
        """
        return GGML_FORMAT_REGISTRY[qformat].pack(weight, quantizer).detach().cpu()

    @classmethod
    def _get_iq_weight_state(
        cls, weight_key: str, weight: torch.Tensor, qformat: str, quantizer=None
    ) -> dict[str, torch.Tensor]:
        """Pack one ``[out, in]`` weight into the GGML checkpoint representation."""
        return {weight_key: cls._pack_iq_weight(weight, qformat, quantizer)}

    @staticmethod
    def _reject_unsupported_fused_iq_export(qformat: str) -> None:
        """Reject fused-expert GGML payloads until a deployment loader owns their layout.

        Raised from inside the per-expert loops, so it only runs on ranks that own an expert.
        The guards in ``save_pretrained`` are what make that safe: GGML export requires PP=1 and
        TP=1, so every rank holds the same layers and reaches the same loops, and expert
        parallelism shards a set of experts quantized alike -- so every rank arrives here with
        the same ``qformat`` and they raise together rather than stranding each other in a
        collective.

        The one gap left is a rank holding no local expert at all, which needs expert-parallel
        size to exceed the expert count. Worth revisiting if that becomes a supported topology.
        """
        if qformat in GGML_FORMATS:
            raise NotImplementedError(
                "Fused-MoE GGML export requires a deployment loader that supports "
                "[num_experts, out_features, in_features // block_size, payload_bytes]"
            )

    def _record_layer_quant_config(self, prefix: str, qformat: str | None, block_size: int | None):
        """Record per-HF-layer quantization metadata for mixed precision exports."""
        if qformat in (None, QUANTIZATION_NONE):
            return

        layer_name = prefix.removesuffix(".")
        if "{" in layer_name or not layer_name:
            return

        self.layer_config_dict[layer_name + ".quantization"] = qformat
        self.layer_config_dict[layer_name + ".awq_block_size"] = block_size

    def _record_excluded_module(self, prefix: str):
        """Record an unquantized HF module prefix for hf_quant_config."""
        layer_name = prefix.removesuffix(".")
        if "{" in layer_name or not layer_name:
            return

        if layer_name not in self.exclude_modules:
            self.exclude_modules.append(layer_name)

    @staticmethod
    def _mtp_prefix(prefix: str) -> str:
        """Rewrite a base-model target prefix (backbone/model root) to its MTP counterpart."""
        if "backbone" in prefix:
            return prefix.replace("backbone", "mtp", 1)
        # Replace the root only: a VLM's "model.language_model." must not become "mtp.language_mtp.".
        if prefix.startswith("model.language_model."):
            return "mtp." + prefix[len("model.language_model.") :]
        return prefix.replace("model", "mtp", 1)

    def _name_remapping(
        self,
        module: torch.nn.Module | torch.Tensor,
        prefix: str,
        skip_output_scale: bool = True,
        mapping={},
        dtype: torch.dtype | None = None,
        is_mtp: bool = False,
        zero_centered_gamma: bool = False,
    ):
        if is_mtp:
            prefix = self._mtp_prefix(prefix)
        if dtype is None:
            dtype = self.dtype

        if isinstance(module, torch.Tensor):
            self._state_dict[prefix] = (module + 1.0) if zero_centered_gamma else module
            return

        name_to_value, qformat, block_size = self._get_quantized_state(module, dtype, prefix=prefix)
        self._record_layer_quant_config(prefix, qformat, block_size)

        weight = name_to_value.pop("weight")
        if zero_centered_gamma:
            # Megatron centres this gamma on 0, HF on 1. Assert, don't derive: the config flag
            # is model-wide while this one is per-norm.
            assert getattr(module, "zero_centered_gamma", False), (
                f"{prefix} is mapped as zero-centered gamma but the module reports otherwise; "
                "exporting would shift the weights by 1.0"
            )
            weight = weight + 1.0
        weight_scale, weight_scale_2 = self._get_weight_scales(name_to_value, qformat)

        if qformat in GGML_FORMATS:
            self._state_dict.update(
                self._get_iq_weight_state(
                    prefix + "weight", weight, qformat, getattr(module, "weight_quantizer", None)
                )
            )
        elif weight_scale is None:
            self._state_dict[prefix + "weight"] = weight
        else:
            self._state_dict[prefix + "weight"] = to_quantized_weight(
                weight,
                weight_scale,
                qformat,
                weight_scale_2,
                block_size,
            )
            self._state_dict[prefix + "weight_scale"] = weight_scale.detach().clone()

        if weight_scale_2 is not None:
            if len(weight_scale_2.shape) > 0:
                raise ValueError("weight_scale_2 must be a scalar!")
            self._state_dict[prefix + "weight_scale_2"] = weight_scale_2.detach().clone()

        for key, val in name_to_value.items():
            if key == "output_scale" and skip_output_scale:
                continue
            else:
                source_key = mapping.get(key, key)
                self._state_dict[prefix + source_key] = val

    def _gated_mlp_slicing(
        self, module, prefix, gate_proj_name="gate_proj", up_proj_name="up_proj", is_mtp=False
    ):
        if is_mtp:
            prefix = self._mtp_prefix(prefix)
        name_to_value, qformat, block_size = self._get_quantized_state(
            module, self.dtype, prefix=prefix
        )

        weight = name_to_value.pop("weight")
        weight_scale, weight_scale_2 = self._get_weight_scales(name_to_value, qformat)

        gate_proj_prefix = prefix + gate_proj_name + "."
        up_proj_prefix = prefix + up_proj_name + "."
        self._record_layer_quant_config(gate_proj_prefix, qformat, block_size)
        self._record_layer_quant_config(up_proj_prefix, qformat, block_size)

        ffn_hidden_size = module.config.ffn_hidden_size
        gate_proj_weight = weight[:ffn_hidden_size, :]
        up_proj_weight = weight[ffn_hidden_size:, :]

        if qformat in GGML_FORMATS:
            self._state_dict.update(
                self._get_iq_weight_state(
                    gate_proj_prefix + "weight",
                    gate_proj_weight,
                    qformat,
                    getattr(module, "weight_quantizer", None),
                )
            )
            self._state_dict.update(
                self._get_iq_weight_state(
                    up_proj_prefix + "weight",
                    up_proj_weight,
                    qformat,
                    getattr(module, "weight_quantizer", None),
                )
            )
        elif weight_scale is None:
            self._state_dict[gate_proj_prefix + "weight"] = gate_proj_weight
            self._state_dict[up_proj_prefix + "weight"] = up_proj_weight
        else:
            if len(weight_scale.shape) == 0:
                gate_proj_weight_scale = weight_scale.detach().clone()
                up_proj_weight_scale = weight_scale.detach().clone()
            else:
                gate_proj_weight_scale = weight_scale[:ffn_hidden_size]
                up_proj_weight_scale = weight_scale[ffn_hidden_size:]
            self._state_dict[gate_proj_prefix + "weight"] = to_quantized_weight(
                gate_proj_weight,
                gate_proj_weight_scale,
                qformat,
                weight_scale_2,
                block_size,
            )
            self._state_dict[up_proj_prefix + "weight"] = to_quantized_weight(
                up_proj_weight,
                up_proj_weight_scale,
                qformat,
                weight_scale_2,
                block_size,
            )
            self._state_dict[gate_proj_prefix + "weight_scale"] = gate_proj_weight_scale
            self._state_dict[up_proj_prefix + "weight_scale"] = up_proj_weight_scale

        if weight_scale_2 is not None:
            if len(weight_scale_2.shape) > 0:
                raise ValueError("weight_scale_2 must be a scalar!")
            self._state_dict[gate_proj_prefix + "weight_scale_2"] = weight_scale_2.detach().clone()
            self._state_dict[up_proj_prefix + "weight_scale_2"] = weight_scale_2.detach().clone()

        # weight and weight_scale have been pop out.
        for key, val in name_to_value.items():
            gate_proj_key = gate_proj_prefix + key
            up_proj_key = up_proj_prefix + key
            if key == "output_scale":
                continue
            else:
                self._state_dict[gate_proj_key] = val.detach().clone()
                self._state_dict[up_proj_key] = val.detach().clone()

    def _grouped_mlp_slicing(
        self,
        module,
        prefix,
        parallel_config=None,
        is_mtp=False,
        gate_proj_name=None,
        up_proj_name=None,
    ):
        """Export TEGroupedLinear weight0..weight{N-1} as one HF-style entry per expert.

        ``gate_proj_name`` / ``up_proj_name`` also split each expert's fused gate+up ``linear_fc1``.

        At EP>1, local ids are mapped to global via ``module.local_expert_indices``
        and per-expert state is ``all_gather_object``-ed across the EP group. All EP ranks
        MUST enter this method for the same layer in lockstep or the gather hangs.

        Reverse of _grouped_mlp_merging in the importer.
        """
        if is_mtp:
            prefix = self._mtp_prefix(prefix)
        num_experts = module.num_gemms
        state_dict = module.state_dict()

        has_weight = hasattr(module, "weight")
        grouped_wq = getattr(module, "weight_quantizer", None)
        # Quantized TE grouped experts must be per-expert (GroupedQuantizer); None = unquantized MLP.
        assert grouped_wq is None or isinstance(grouped_wq, GroupedQuantizer), (
            f"TEGroupedLinear.weight_quantizer must be GroupedQuantizer or None, got "
            f"{type(grouped_wq).__name__}; pre-0.47 single-quantizer checkpoints are not supported."
        )
        if grouped_wq is not None and num_experts > len(grouped_wq):
            warn_rank_0(
                f"TEGroupedLinear has {num_experts} local experts but only {len(grouped_wq)} "
                f"per-expert weight quantizers; experts >= {len(grouped_wq)} reuse expert "
                f"{len(grouped_wq) - 1}'s scales (TP/EP-mismatch fallback)."
            )

        ep_size = (
            get_expert_model_parallel_world_size() if torch.distributed.is_initialized() else 1
        )
        ep_rank = get_expert_model_parallel_rank() if torch.distributed.is_initialized() else 0

        # Prefer module.local_expert_indices; fall back to Megatron's contiguous layout.
        # Normalize to list[int] since Megatron may expose this as a torch.Tensor.
        indices = getattr(module, "local_expert_indices", None)
        if indices is None and getattr(module, "experts", None) is not None:
            indices = getattr(module.experts, "local_expert_indices", None)
        if indices is None:
            local_expert_indices = [ep_rank * num_experts + i for i in range(num_experts)]
        elif isinstance(indices, torch.Tensor):
            local_expert_indices = indices.detach().cpu().tolist()
        else:
            local_expert_indices = [int(i) for i in indices]
        if len(local_expert_indices) != num_experts:
            raise ValueError(
                f"local_expert_indices length {len(local_expert_indices)} doesn't match "
                f"module.num_gemms {num_experts}"
            )

        # Collective-safe missing-key check: all_reduce(MAX) over a local 0/1 flag
        # so any rank's missing key surfaces everywhere. Flag lives on the current
        # CUDA device -- NCCL has no CPU backend on the EP group.
        local_missing = [
            k for k in (f"weight{i}" for i in range(num_experts)) if k not in state_dict
        ]
        if ep_size > 1:
            missing_flag = torch.tensor(
                [1 if local_missing else 0],
                dtype=torch.int32,
                device=torch.cuda.current_device(),
            )
            torch.distributed.all_reduce(
                missing_flag,
                op=torch.distributed.ReduceOp.MAX,
                group=get_expert_model_parallel_group(),
            )
            if missing_flag.item() != 0:
                raise ValueError(
                    f"TEGroupedLinear missing expert weights on at least one EP rank "
                    f"(local missing on rank {ep_rank}: {local_missing})"
                )
        elif local_missing:
            raise ValueError(f"TEGroupedLinear missing expert weights: {local_missing}")

        if (gate_proj_name is None) != (up_proj_name is None):
            raise ValueError("gate_proj_name and up_proj_name must be set together")
        _gated_subnames = None if gate_proj_name is None else (gate_proj_name, up_proj_name)

        # Per expert, temporarily assign weight = weight{i} and, for the per-expert
        # quantizer layout (GroupedQuantizer), swap in that expert's own TensorQuantizer,
        # so _get_quantized_state extracts each expert's own qformat/scales instead of
        # applying weight0's scales to every expert.
        local_expert_state: dict[str, torch.Tensor] = {}
        seen_qformat = None
        seen_block_size = None
        # Dynamic quantizers we populate a temporary export-only amax on; reset in finally so
        # export leaves module state unchanged (else a dynamic-NVFP4 quantizer keeps a stale max|W|).
        temp_amax_wqs: list = []
        try:
            for local_id in range(num_experts):
                global_id = local_expert_indices[local_id]
                expert_prefix = prefix.format(global_id) + "."
                weight_key = f"weight{local_id}"

                module.weight = getattr(module, weight_key)
                if grouped_wq is not None:
                    module.weight_quantizer = grouped_wq[min(local_id, len(grouped_wq) - 1)]
                    # Dynamic-NVFP4 per-expert quantizers carry no stored amax, but
                    # weight_scale_2 derivation asserts one. Max-calibration weight amax
                    # is exactly max(|W|), so compute it from this expert's weight.
                    _wq = module.weight_quantizer
                    if getattr(_wq, "_amax", None) is None and getattr(_wq, "is_enabled", False):
                        _wq.amax = module.weight.detach().abs().max().float()
                        temp_amax_wqs.append(_wq)

                name_to_value, qformat, block_size = self._get_quantized_state(
                    module, self.dtype, prefix=prefix
                )
                weight_scale, weight_scale_2 = self._get_weight_scales(name_to_value, qformat)
                state_weight = name_to_value.pop("weight", None)
                seen_qformat, seen_block_size = qformat, block_size

                if qformat in GGML_FORMATS:
                    weight = state_weight
                else:
                    weight = state_dict[weight_key].to(self.dtype).cpu()
                weight_scale_cpu = (
                    weight_scale.detach().cpu().clone() if weight_scale is not None else None
                )
                weight_scale_2_cpu = (
                    weight_scale_2.detach().cpu().clone() if weight_scale_2 is not None else None
                )

                # Gated: split gate+up rows, each taking its slice of a per-block weight_scale.
                if _gated_subnames is None:
                    shards = [(expert_prefix, weight, weight_scale_cpu)]
                else:
                    if weight.shape[0] % 2 != 0:
                        raise ValueError(f"gated expert weight has odd first dim {weight.shape[0]}")
                    half = weight.shape[0] // 2
                    if weight_scale_cpu is None or weight_scale_cpu.dim() == 0:
                        scales = (weight_scale_cpu, weight_scale_cpu)
                    else:
                        if weight_scale_cpu.shape[0] != weight.shape[0]:
                            raise ValueError(
                                f"cannot split a {tuple(weight_scale_cpu.shape)} weight_scale "
                                f"along the output dim of a {tuple(weight.shape)} gated expert "
                                "weight"
                            )
                        scales = (weight_scale_cpu[:half], weight_scale_cpu[half:])
                    shards = [
                        (expert_prefix + _gated_subnames[0] + ".", weight[:half], scales[0]),
                        (expert_prefix + _gated_subnames[1] + ".", weight[half:], scales[1]),
                    ]

                for shard_prefix, shard_weight, shard_scale in shards:
                    if qformat in GGML_FORMATS:
                        local_expert_state.update(
                            self._get_iq_weight_state(
                                shard_prefix + "weight",
                                shard_weight,
                                qformat,
                                getattr(module, "weight_quantizer", None),
                            )
                        )
                    elif shard_scale is None:
                        local_expert_state[shard_prefix + "weight"] = shard_weight
                    else:
                        local_expert_state[shard_prefix + "weight"] = to_quantized_weight(
                            shard_weight, shard_scale, qformat, weight_scale_2_cpu, block_size
                        )
                        local_expert_state[shard_prefix + "weight_scale"] = shard_scale.clone()

                    if weight_scale_2_cpu is not None:
                        local_expert_state[shard_prefix + "weight_scale_2"] = (
                            weight_scale_2_cpu.clone()
                        )

                    for key, val in name_to_value.items():
                        if key == "output_scale":
                            continue
                        local_expert_state[shard_prefix + key] = val.detach().cpu().clone()
        finally:
            for _wq in temp_amax_wqs:
                _wq.reset_amax()
            if grouped_wq is not None:
                module.weight_quantizer = grouped_wq
            if not has_weight and hasattr(module, "weight"):
                delattr(module, "weight")

        # Only this rank's experts: ``_gather_layer_config_dict`` / ``_gather_exclude_modules``
        # merge every rank's records, so EP ranks together cover all global expert ids.
        for global_id in local_expert_indices:
            for sub in _gated_subnames or (None,):
                expert_prefix = prefix.format(global_id) + "."
                if sub is not None:
                    expert_prefix += sub + "."
                # exclude_modules is an explicit list, so unquantized experts must be named there
                # or a mixed-precision checkpoint gives the runtime no signal for them.
                if seen_qformat in (None, QUANTIZATION_NONE):
                    self._record_excluded_module(expert_prefix)
                else:
                    self._record_layer_quant_config(expert_prefix, seen_qformat, seen_block_size)

        if ep_size > 1:
            # Gather to EP rank 0 only, which writes the shards: holding every expert on every EP
            # rank multiplies host memory by EP (a full GLM-5.3-Flash export OOMs at EP4).
            # Quantized uint8 tensors trip all_gather_object pickles, so go through torch.save bytes.
            ep_group = get_expert_model_parallel_group()
            for s_loaded in gather_state_dicts(
                local_expert_state, torch.distributed.get_global_rank(ep_group, 0), ep_group
            ):
                self._state_dict.update(s_loaded)
        else:
            self._state_dict.update(local_expert_state)

    def _qkv_slicing(
        self,
        module,
        prefix,
        q_proj_name="q_proj",
        k_proj_name="k_proj",
        v_proj_name="v_proj",
        is_mtp=False,
    ):
        if is_mtp:
            prefix = self._mtp_prefix(prefix)
        name_to_value, qformat, block_size = self._get_quantized_state(
            module, self.dtype, prefix=prefix
        )

        q_proj_prefix = prefix + q_proj_name + "."
        k_proj_prefix = prefix + k_proj_name + "."
        v_proj_prefix = prefix + v_proj_name + "."
        self._record_layer_quant_config(q_proj_prefix, qformat, block_size)
        self._record_layer_quant_config(k_proj_prefix, qformat, block_size)
        self._record_layer_quant_config(v_proj_prefix, qformat, block_size)
        if qformat in (None, QUANTIZATION_NONE):
            # Split fused linear_qkv exclude into per-HF-name q/k/v_proj entries.
            fused_prefix = prefix.removesuffix(".")
            self.exclude_modules = [m for m in self.exclude_modules if m != fused_prefix]
            self._record_excluded_module(q_proj_prefix)
            self._record_excluded_module(k_proj_prefix)
            self._record_excluded_module(v_proj_prefix)

        config = module.config
        hidden_size = config.hidden_size
        num_query_groups = config.num_query_groups
        head_num = config.num_attention_heads
        head_size = config.kv_channels
        heads_per_group = head_num // num_query_groups
        # Gated attention (Qwen3.5) packs a gate beside every query head, so a group holds
        # [q, gate, k, v]; HF keeps the gate inside ``q_proj``.
        output_gate = getattr(config, "attention_output_gate", False)
        group_dim = (2 * heads_per_group if output_gate else heads_per_group) + 2
        qkv_total_dim = num_query_groups * group_dim

        weight = name_to_value.pop("weight")

        if weight.shape[-1] == 2 * hidden_size:
            print(
                "Parameter linear_qkv.weight has 2x the hidden_size."
                "Set hidden_size to 2x the hidden_size. EAGLE3 is the only known"
                "use case which has this behavior."
            )
            hidden_size = 2 * hidden_size

        # When TP > 1 the weight tensor is already sharded: shape[0] = per_rank_qkv_dim, not
        # qkv_total_dim.  Derive the per-rank dimensions from the actual tensor shape so that
        # all subsequent reshape/slice operations are correct regardless of TP degree.
        per_rank_qkv_dim = weight.shape[0] // head_size
        num_query_groups_local = num_query_groups * per_rank_qkv_dim // qkv_total_dim
        weight = weight.reshape([per_rank_qkv_dim, head_size, hidden_size])
        weight_scale, weight_scale_2 = self._get_weight_scales(name_to_value, qformat)

        q_slice = torch.cat(
            [
                torch.arange(group_dim * i, group_dim * i + heads_per_group)
                for i in range(num_query_groups_local)
            ]
        )
        gate_slice = (
            torch.cat(
                [
                    torch.arange(
                        group_dim * i + heads_per_group, group_dim * i + 2 * heads_per_group
                    )
                    for i in range(num_query_groups_local)
                ]
            )
            if output_gate
            else None
        )
        k_slice = torch.arange(group_dim - 2, per_rank_qkv_dim, group_dim)
        v_slice = torch.arange(group_dim - 1, per_rank_qkv_dim, group_dim)
        ## Example of slices
        ## 7b: num_query_groups = head_num = 32,
        ## q_slice = [0, 3, 6, 9 , ... 90, 93]
        ## k_slice = [1, 4, 7, 10, ... 91, 94]
        ## v_slice = [2, 5, 8, 11, ... 92, 95]
        ## 70b (with GQA): num_query_groups = 8, head_num = 64
        ## q_slice = [0, 1, .. 6, 7, 10, 11, .. 16, 17, 20, 21, .. 67, 70, ... 76, 77]
        ## k_slice = [8, 18, 28, ... 68, 78]
        ## v_slice = [9, 19, 29, ... 69, 79]
        slices = [q_slice, k_slice, v_slice]
        prefixes = [q_proj_prefix, k_proj_prefix, v_proj_prefix]

        def _take(tensor, index, last_dim, with_gate=False):
            """Gather ``index`` heads, appending the gate heads for q under gated attention."""
            taken = tensor[index]
            if with_gate:
                taken = torch.cat([taken, tensor[gate_slice]], dim=1)
            return taken.reshape(-1, last_dim)

        gated = [output_gate, False, False]  # q carries the gate; k and v do not

        proj_weights = [_take(weight, s, hidden_size, g) for s, g in zip(slices, gated)]
        proj_keys = [p + "weight" for p in prefixes]

        if qformat in GGML_FORMATS:
            for key, weight in zip(proj_keys, proj_weights):
                self._state_dict.update(
                    self._get_iq_weight_state(
                        key, weight, qformat, getattr(module, "weight_quantizer", None)
                    )
                )
        elif weight_scale is None:
            for key, weight in zip(proj_keys, proj_weights):
                self._state_dict[key] = weight
        else:
            if len(weight_scale.shape) > 0:
                # AWQ per-block or per-channel scaling
                weight_scale_dtype = weight_scale.dtype
                weight_scale_hidden_size = weight_scale.shape[-1]
                weight_scale = weight_scale.to(dtype=float).reshape(
                    [per_rank_qkv_dim, head_size, weight_scale_hidden_size]
                )
                proj_weight_scales = [
                    _take(weight_scale, s, weight_scale_hidden_size, g).to(dtype=weight_scale_dtype)
                    for s, g in zip(slices, gated)
                ]
            else:
                # per-tensor scaling
                proj_weight_scales = [
                    weight_scale.detach().clone(),
                    weight_scale.detach().clone(),
                    weight_scale.detach().clone(),
                ]

            for weight, scale, key in zip(proj_weights, proj_weight_scales, proj_keys):
                quantized_weight = to_quantized_weight(
                    weight,
                    scale,
                    qformat,
                    weight_scale_2,
                    block_size,
                )
                self._state_dict[key] = quantized_weight
                self._state_dict[key + "_scale"] = scale

        if weight_scale_2 is not None:
            if len(weight_scale_2.shape) > 0:
                raise ValueError("weight_scale_2 must be a scalar!")
            for weight, scale, key in zip(proj_weights, proj_weight_scales, proj_keys):
                self._state_dict[key + "_scale_2"] = weight_scale_2.detach().clone()

        # weight and weight_scale have been pop out.
        for key, val in name_to_value.items():
            q_proj_key = q_proj_prefix + key
            k_proj_key = k_proj_prefix + key
            v_proj_key = v_proj_prefix + key
            if key == "bias":
                # Slice bias similar to weight
                bias = val.detach().clone()
                bias = bias.reshape([per_rank_qkv_dim, head_size])
                proj_biases = [_take(bias, s, 1, g).reshape(-1) for s, g in zip(slices, gated)]
                proj_bias_keys = [q_proj_prefix + key, k_proj_prefix + key, v_proj_prefix + key]
                for bias_tensor, bias_key in zip(proj_biases, proj_bias_keys):
                    self._state_dict[bias_key] = bias_tensor
            else:
                self._state_dict[q_proj_key] = val.detach().clone()
                self._state_dict[k_proj_key] = val.detach().clone()
                self._state_dict[v_proj_key] = val.detach().clone()

    def _gated_delta_net_slicing(self, module, prefix, is_mtp=False):
        """Split GatedDeltaNet's fused ``in_proj`` into HF's qkv / z / b / a projections.

        Megatron packs ``[query, key, value, z, beta, alpha]``; sizes come from the module so TP
        sharding needs no re-derivation.
        """
        if is_mtp:
            prefix = self._mtp_prefix(prefix)
        assert tuple(module.in_proj_split_names) == (
            "query",
            "key",
            "value",
            "z",
            "beta",
            "alpha",
        ), (
            f"Unexpected GatedDeltaNet in_proj layout {tuple(module.in_proj_split_names)}; the "
            "split below assumes [query, key, value, z, beta, alpha]"
        )
        sections = dict(zip(module.in_proj_split_names, module.in_proj_split_sections))
        split_sizes = [
            sections["query"] + sections["key"] + sections["value"],
            sections["z"],
            sections["beta"],
            sections["alpha"],
        ]
        proj_names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        # The recipes keep the alpha / beta gates in BF16, but Megatron fuses all six sections
        # behind one quantizer, so they can only be dropped here rather than by a quantizer_name.
        self._split_fused_projection(
            module.in_proj,
            prefix,
            proj_names,
            split_sizes,
            keep_bf16_names=("in_proj_a", "in_proj_b"),
        )

    def _kda_slicing(self, module, prefix, is_mtp=False):
        """Split KDA's fused q|k|v ``in_proj`` and depthwise ``conv1d`` into HF's q/k/v tensors."""
        if is_mtp:
            prefix = self._mtp_prefix(prefix)
        assert tuple(module.in_proj_split_names) == ("query", "key", "value"), (
            f"Unexpected KDA in_proj layout {tuple(module.in_proj_split_names)}; only the "
            "two-stage-gate layout [query, key, value] is supported"
        )
        split_sizes = list(module.in_proj_split_sections)
        self._split_fused_projection(
            module.in_proj, prefix, ("q_proj", "k_proj", "v_proj"), split_sizes
        )
        conv_weights = torch.split(module.conv1d.weight.detach().to(self.dtype), split_sizes)
        for name, weight in zip(("q_conv1d", "k_conv1d", "v_conv1d"), conv_weights):
            self._state_dict[prefix + name + ".weight"] = weight

    def _split_fused_projection(self, fused, prefix, proj_names, split_sizes, keep_bf16_names=()):
        """Export a row-fused projection as the HF projections ``prefix + proj_names[i]``."""
        name_to_value, qformat, block_size = self._get_quantized_state(
            fused, self.dtype, prefix=prefix
        )
        proj_prefixes = [prefix + name + "." for name in proj_names]
        keep_bf16 = {p for p, n in zip(proj_prefixes, proj_names) if n in keep_bf16_names}

        for proj_prefix in proj_prefixes:
            if proj_prefix in keep_bf16:
                self._record_excluded_module(proj_prefix)
            else:
                self._record_layer_quant_config(proj_prefix, qformat, block_size)
        if qformat in (None, QUANTIZATION_NONE):
            # Split the fused in_proj exclude entry into the per-HF-name projections.
            self.exclude_modules = [
                m for m in self.exclude_modules if m != prefix.removesuffix(".")
            ]
            for proj_prefix in proj_prefixes:
                self._record_excluded_module(proj_prefix)

        weight = name_to_value.pop("weight")
        proj_weights = list(torch.split(weight, split_sizes, dim=0))
        proj_keys = [p + "weight" for p in proj_prefixes]
        weight_scale, weight_scale_2 = self._get_weight_scales(name_to_value, qformat)

        if qformat in GGML_FORMATS:
            for proj_prefix, proj_weight in zip(proj_prefixes, proj_weights):
                if proj_prefix in keep_bf16:
                    self._state_dict[proj_prefix + "weight"] = proj_weight.cpu()
                else:
                    self._state_dict.update(
                        self._get_iq_weight_state(
                            proj_prefix + "weight",
                            proj_weight,
                            qformat,
                            getattr(fused, "weight_quantizer", None),
                        )
                    )
        elif weight_scale is None:
            for key, proj_weight in zip(proj_keys, proj_weights):
                self._state_dict[key] = proj_weight
        else:
            if len(weight_scale.shape) > 0:
                # Per-channel / per-block scales are laid out along the same (output) dim.
                proj_scales = list(torch.split(weight_scale, split_sizes, dim=0))
            else:
                proj_scales = [weight_scale.detach().clone() for _ in proj_keys]
            for proj_prefix, proj_weight, scale, key in zip(
                proj_prefixes, proj_weights, proj_scales, proj_keys
            ):
                if proj_prefix in keep_bf16:
                    self._state_dict[key] = proj_weight
                    continue
                self._state_dict[key] = to_quantized_weight(
                    proj_weight, scale, qformat, weight_scale_2, block_size
                )
                self._state_dict[key + "_scale"] = scale

        if weight_scale_2 is not None:
            if len(weight_scale_2.shape) > 0:
                raise ValueError("weight_scale_2 must be a scalar!")
            for proj_prefix, key in zip(proj_prefixes, proj_keys):
                if proj_prefix not in keep_bf16:
                    self._state_dict[key + "_scale_2"] = weight_scale_2.detach().clone()

        # weight and weight_scale have been popped; the rest (bias, input_scale, ...) is
        # either split like the weight or replicated onto every projection.
        for key, val in name_to_value.items():
            if key == "bias":
                for proj_bias, proj_prefix in zip(
                    torch.split(val.detach().clone(), split_sizes, dim=0), proj_prefixes
                ):
                    self._state_dict[proj_prefix + key] = proj_bias
            else:
                for proj_prefix in proj_prefixes:
                    if proj_prefix in keep_bf16:
                        continue
                    self._state_dict[proj_prefix + key] = val.detach().clone()

    def _self_attention_scaling(
        self, module, prefix, k_scale_name="k_scale", v_scale_name="v_scale", is_mtp=False
    ):
        """KV cache scaling for CoreAttention module."""
        if is_mtp:
            prefix = self._mtp_prefix(prefix)
        k_scale_key = prefix + k_scale_name
        v_scale_key = prefix + v_scale_name
        if hasattr(module, "k_bmm_quantizer") and hasattr(module, "v_bmm_quantizer"):
            kv_scales = get_kv_cache_scaling_factor(
                module, clamp_fp8_scales=self.clamp_kv_cache_scales
            )
            if all(s is not None for s in kv_scales):
                self._state_dict[k_scale_key] = kv_scales[0]
                self._state_dict[v_scale_key] = kv_scales[1]

            kv_cache_dtype = get_kv_cache_dtype(module)
            if kv_cache_dtype in (KV_CACHE_FP8, KV_CACHE_NVFP4):
                # FP8 KV Cache is supported in VLLM; NVFP4 supported in TRTLLM
                self.kv_cache_dtype = kv_cache_dtype

    @staticmethod
    def _merge_nvfp4_expert_scales(scales: list, scales_2: list):
        """Merge per-expert NVFP4 scales onto one global scale, preserving each expert's FP4 range.

        Each expert's block scales were derived against its own ``scale_2``; rescaling them by
        ``scale_2_i / scale_2_max`` keeps the quieter experts from losing a mantissa bit.
        """
        merged_scale_2 = torch.max(torch.stack(scales_2, dim=0), dim=0)[0].clamp_min(
            torch.finfo(torch.float32).tiny
        )
        stacked_2 = torch.stack(scales_2, dim=0).reshape(-1, *([1] * scales[0].dim()))
        # Rescaling only ever shrinks a block scale, so clamp before the cast: a block already
        # near the E4M3 floor would otherwise flush to zero and take its weights with it.
        rescaled = torch.stack(scales, dim=0).to(torch.float32) * (stacked_2 / merged_scale_2)
        smallest = torch.finfo(scales[0].dtype).smallest_normal
        merged_scale = torch.where(rescaled > 0, rescaled.clamp_min(smallest), rescaled).to(
            scales[0].dtype
        )
        return merged_scale, merged_scale_2

    def _pack_name_remapping(self, module, prefix, layer_type=None, is_mtp=False, transpose=True):
        """Pack per-expert weights into one tensor; ``transpose`` for HF [E, in, out] layouts."""
        if is_mtp:
            prefix = self._mtp_prefix(prefix)
        weight_list = []
        weight_scale_list = []
        weight_scale_2_list = []
        input_scale_list = []

        for expert in module:
            assert layer_type is not None, "layer_type is required for pack_name_remapping"
            name_to_value, qformat, block_size = self._get_quantized_state(
                getattr(expert, layer_type), self.dtype, prefix=prefix
            )
            self._reject_unsupported_fused_iq_export(qformat)
            weight = name_to_value.pop("weight")
            weight_scale, weight_scale_2 = self._get_weight_scales(name_to_value, qformat)
            input_scale = (
                name_to_value.pop("input_scale") if "input_scale" in name_to_value else None
            )

            weight_list.append(weight)
            weight_scale_list.append(weight_scale)
            weight_scale_2_list.append(weight_scale_2)
            input_scale_list.append(input_scale)
            self._record_layer_quant_config(prefix, qformat, block_size)

        merged_weight = torch.stack(weight_list, dim=0)

        # Megatron is [num_experts, out, in]; most HF layouts want [num_experts, in, out].
        if transpose:
            merged_weight = merged_weight.transpose(-2, -1).contiguous()

        if weight_scale_2_list[0] is None:
            merged_weight_scale_2 = None
            if weight_scale_list[0] is not None:
                merged_weight_scale = torch.max(torch.stack(weight_scale_list, dim=0), dim=0)[0]
            else:
                merged_weight_scale = None
        else:
            # NVFP4
            merged_weight_scale, merged_weight_scale_2 = self._merge_nvfp4_expert_scales(
                weight_scale_list, weight_scale_2_list
            )
            if transpose:
                merged_weight_scale = merged_weight_scale.transpose(-2, -1).contiguous()

        if input_scale_list[0] is not None:
            merged_input_scale = torch.max(torch.stack(input_scale_list, dim=0), dim=0)[0]
        else:
            merged_input_scale = None

        # Save the merged weights
        if merged_weight_scale is None:
            self._state_dict[prefix] = merged_weight
        else:
            self._state_dict[prefix] = to_quantized_weight(
                merged_weight,
                merged_weight_scale,
                qformat,
                merged_weight_scale_2,
                block_size,
            )
            self._state_dict[prefix + "_weight_scale"] = merged_weight_scale
            if merged_weight_scale_2 is not None:
                self._state_dict[prefix + "_weight_scale_2"] = merged_weight_scale_2
        if merged_input_scale is not None:
            self._state_dict[prefix + "_input_scale"] = merged_input_scale

    def _pack_name_remapping_gpt_oss(self, module, prefix, layer_type=None, is_mtp=False):
        """Pack name remapping into one tensor."""
        if is_mtp:
            prefix = self._mtp_prefix(prefix)
        weight_list = []
        weight_scale_list = []
        weight_scale_2_list = []
        input_scale_list = []
        bias_list = []

        for expert in module:
            assert layer_type is not None, "layer_type is required for pack_name_remapping"
            name_to_value, qformat, block_size = self._get_quantized_state(
                getattr(expert, layer_type), self.dtype, prefix=prefix
            )
            self._reject_unsupported_fused_iq_export(qformat)
            weight = name_to_value.pop("weight")
            bias = name_to_value.pop("bias", None)
            weight_scale, weight_scale_2 = self._get_weight_scales(name_to_value, qformat)
            input_scale = (
                name_to_value.pop("input_scale") if "input_scale" in name_to_value else None
            )

            weight_list.append(weight)
            weight_scale_list.append(weight_scale)
            weight_scale_2_list.append(weight_scale_2)
            input_scale_list.append(input_scale)
            bias_list.append(bias)
            self._record_layer_quant_config(prefix, qformat, block_size)

        merged_weight = torch.stack(weight_list, dim=0)

        # Transpose the last two dimensions to match HuggingFace format (except for GptOssForCausalLM)
        # Megatron format: [num_experts, out_features, in_features]
        # HF format: [num_experts, in_features, out_features]

        # TODO: Need to decide if we want to transpose the weight or not.
        merged_weight = merged_weight.transpose(-2, -1).contiguous()

        # Apply interleaving for GptOssForCausalLM linear_fc1 to match HF format
        if layer_type == "linear_fc1":
            # Megatron has de-interleaved format, need to interleave for HF
            # Pattern: first half -> even indices, second half -> odd indices
            num_experts, in_features, out_features = merged_weight.shape
            half_out = out_features // 2

            # Create interleaved tensor
            interleaved_weight = torch.zeros_like(merged_weight)
            interleaved_weight[:, :, ::2] = merged_weight[
                :, :, :half_out
            ]  # First half -> even indices
            interleaved_weight[:, :, 1::2] = merged_weight[
                :, :, half_out:
            ]  # Second half -> odd indices
            merged_weight = interleaved_weight

        # Handle bias tensors
        merged_bias = None
        if bias_list[0] is not None:
            merged_bias = torch.stack(bias_list, dim=0)

            # Apply interleaving for GptOssForCausalLM linear_fc1 bias to match HF format
            if layer_type == "linear_fc1":
                num_experts, bias_len = merged_bias.shape
                half_bias_len = bias_len // 2

                # Create interleaved bias tensor
                interleaved_bias = torch.zeros_like(merged_bias)
                interleaved_bias[:, ::2] = merged_bias[
                    :, :half_bias_len
                ]  # First half -> even indices
                interleaved_bias[:, 1::2] = merged_bias[
                    :, half_bias_len:
                ]  # Second half -> odd indices
                merged_bias = interleaved_bias

        if weight_scale_2_list[0] is None:
            merged_weight_scale_2 = None
            if weight_scale_list[0] is not None:
                merged_weight_scale = torch.max(torch.stack(weight_scale_list, dim=0), dim=0)[0]
            else:
                merged_weight_scale = None
        else:
            # NVFP4
            merged_weight_scale_2 = torch.max(torch.stack(weight_scale_2_list, dim=0), dim=0)[0]
            merged_weight_scale = torch.stack(weight_scale_list, dim=0)
            # Transpose the scaling factors to match the transposed weights
            # TODO: Need to decide if we want to transpose the weight or not.
            merged_weight_scale = merged_weight_scale.transpose(-2, -1).contiguous()

        if input_scale_list[0] is not None:
            merged_input_scale = torch.max(torch.stack(input_scale_list, dim=0), dim=0)[0]
        else:
            merged_input_scale = None

        # Save the merged weights
        if merged_weight_scale is None:
            # TODO: May need to modify the key name later.
            self._state_dict[prefix] = merged_weight
        else:
            self._state_dict[prefix] = to_quantized_weight(
                merged_weight,
                merged_weight_scale,
                qformat,
                merged_weight_scale_2,
                block_size,
            )
            self._state_dict[prefix + "_weight_scale"] = merged_weight_scale
            if merged_weight_scale_2 is not None:
                self._state_dict[prefix + "_weight_scale_2"] = merged_weight_scale_2
        if merged_input_scale is not None:
            self._state_dict[prefix + "_input_scale"] = merged_input_scale

        # Save bias tensors if they exist
        if merged_bias is not None:
            # TODO: May need to modify the key name later.
            self._state_dict[prefix + "_bias"] = merged_bias

    def _gather_exclude_modules(self):
        """Get exclude_modules from all ranks to ensure hf_quant_config is complete."""
        if not torch.distributed.is_initialized():
            return sorted(self.exclude_modules)

        all_exclude_modules = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(all_exclude_modules, self.exclude_modules)
        combined_exclude_modules = set()
        for modules in all_exclude_modules:
            if modules:
                combined_exclude_modules.update(modules)
        return sorted(combined_exclude_modules)

    def _gather_layer_config_dict(self):
        """Get per-layer quantization metadata from all ranks for hf_quant_config."""
        if not torch.distributed.is_initialized():
            return dict(sorted(self.layer_config_dict.items()))

        all_layer_config_dicts = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(all_layer_config_dicts, self.layer_config_dict)
        combined_layer_config_dict = {}
        for layer_config_dict in all_layer_config_dicts:
            if layer_config_dict:
                combined_layer_config_dict.update(layer_config_dict)
        return dict(sorted(combined_layer_config_dict.items()))

    def _gather_kv_cache_dtype(self):
        """Return first non-None kv_cache_dtype across ranks (only attention ranks set it)."""
        local = getattr(self, "kv_cache_dtype", None)
        if not torch.distributed.is_initialized():
            return local
        all_dtypes = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(all_dtypes, local)
        for dt in all_dtypes:
            if dt is not None:
                return dt
        return None


def _read_checkpoint_keys(checkpoint_dir) -> set[str]:
    """Tensor names in a local HuggingFace checkpoint, from its index or single safetensors file."""
    directory = Path(checkpoint_dir)
    index_file = directory / "model.safetensors.index.json"
    if index_file.exists():
        with open(index_file) as f:
            return set(json.load(f)["weight_map"])
    single_file = directory / "model.safetensors"
    if single_file.exists():
        with safe_open(str(single_file), framework="pt", device="cpu") as f:
            return set(f.keys())
    return set()


def export_mcore_gpt_to_hf(
    model: torch.nn.Module,
    pretrained_model_name_or_path: str | os.PathLike,
    export_extra_modules: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    export_dir: Path | str = tempfile.gettempdir(),
    trust_remote_code: bool = False,
    moe_router_dtype: torch.dtype | None = None,
    clamp_kv_cache_scales: bool = True,
    export_mtp: bool = True,
):
    """Export Megatron Core GPTModel to unified checkpoint and save to export_dir.

    Args:
        model: The Megatron Core GPTModel instance.
        pretrained_model_name_or_path: Can be either: the *model id* of a
            pretrained model hosted inside a model repo on huggingface.co; or
            a *directory* containing model weights saved using
            [`~PreTrainedModel.save_pretrained`], e.g., `./my_model_directory/`.
            The source's non-model files (tokenizer, processor, generation config, remote code)
            are copied into the export from a local directory only; for a model ID they are
            skipped with a warning. Get a local copy first with
            `modelopt.torch.export.ensure_local_checkpoint` to include them.
        export_extra_modules: If True, export extra modules like an EAGLE-3 eagle_module.
            Otherwise, only export the base model.
        dtype: The weights data type to export the unquantized layers.
        export_dir: The target export path.
        clamp_kv_cache_scales: Whether to clamp FP8 KV cache scaling factors to at least 1.0.
        export_mtp: Include the MTP predictor. False is supported only for DeepSeek-V4,
            which currently requires it.

    .. deprecated:: 0.50.0
        Planned for removal in 0.51.0. Where it supports the checkpoint, export with
        Megatron-Bridge's ``AutoBridge.save_hf_pretrained_modelopt`` instead.
        ``examples/megatron_bridge/export_quantized_megatron_to_hf.py`` does this and copies the
        source's non-model files. It checks only what Megatron-Bridge can export: otherwise it
        falls back to this function, which exports the checkpoint only within its own limits (see
        below). ``save_hf_pretrained_modelopt`` needs a Megatron-Bridge newer than the one in
        ``nemo:26.10``; ModelOpt tests it at the commit ``examples/megatron_bridge/README.md``
        names. To call it directly, from the quantized model chunks and the local HF source
        checkpoint:

        .. code-block:: python

            bridge = AutoBridge.from_hf_pretrained(hf_path)
            bridge.save_hf_pretrained_modelopt(model_chunks, export_dir, source_path=hf_path)
            # Megatron-Bridge saves only the config, tokenizer and remote code; carry over the
            # source's other non-model files (chat templates, assets) as this function does.
            if torch.distributed.get_rank() == 0:
                copy_non_model_files(hf_path, export_dir)

        Megatron-Bridge writes the model as it is in memory, so ``model_chunks`` must hold the
        whole loaded model. For a VLM checkpoint that holds only the language model, load the HF
        weights first (``bridge.load_hf_weights(model_chunks, hf_path)``) and the checkpoint over
        them, as the example does; unlike this function, Megatron-Bridge doesn't copy the vision
        tower from ``source_path``.

        Megatron-Bridge doesn't export these yet:

        * GGML / IQ formats;
        * EAGLE modules (``export_extra_modules=True``);
        * models whose Megatron-Bridge bridge post-processes the exported weights (e.g.
          Nemotron 3.5 Super VL);
        * KV-cache quantizers, with a Megatron-Bridge older than NVIDIA-NeMo/Megatron-Bridge#7057
          (including the commit the README names).

        This function covers them only for the architectures in its rule tables
        (``modelopt/torch/export/plugins/mcore_*.py``) and at TP=1 (GGML / IQ formats also at
        PP=1). A quantized base model also needs a weight format it records in the quantization
        metadata; the separate EAGLE draft export doesn't. For example, it has no rules for
        Gemma3-VL or Megatron-Bridge 0.8's hybrid Qwen3.5 (which it refuses), and writes no
        quantization metadata when only KV-cache quantizers are enabled.

        Neither path exports these:

        * Medusa heads: Megatron-Bridge won't add them, and this function fails for a Medusa model
          with ``export_extra_modules=True``.
        * Uniform INT8 weight-only checkpoints: Megatron-Bridge can't pack INT8 weight-only
          layers, and this function writes no quantization metadata for such a checkpoint.
    """
    warnings.warn(
        "export_mcore_gpt_to_hf is deprecated as of 0.50.0 and planned for removal in 0.51.0. "
        "Where it supports the checkpoint, export with Megatron-Bridge's "
        "AutoBridge.save_hf_pretrained_modelopt instead; see this function's docstring for what "
        "it doesn't export (e.g. GGML / IQ formats, EAGLE and Medusa modules).",
        DeprecationWarning,
        stacklevel=2,
    )
    exporter = GPTModelExporter(
        model,
        pretrained_model_name_or_path,
        export_extra_modules=export_extra_modules,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        moe_router_dtype=moe_router_dtype,
        clamp_kv_cache_scales=clamp_kv_cache_scales,
        export_mtp=export_mtp,
    )
    if exporter.export_extra_modules:
        exporter.save_pretrained_extra_modules(export_dir)
    else:
        exporter.save_pretrained(export_dir, pretrained_model_name_or_path)


def import_mcore_gpt_from_hf(
    model: torch.nn.Module,
    pretrained_model_path: str,
    workspace_dir: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    trust_remote_code: bool = False,
    moe_router_dtype: torch.dtype | None = None,
):
    """Import GPTModel state_dict from supported HuggingFace pretrained model path.

    Args:
        model: The Megatron Core GPTModel instance.
        pretrained_model_path: A path to a *directory* containing model weights saved using
            [`~PreTrainedModel.save_pretrained`], e.g., `./my_model_directory/`.
        workspace_dir: The directory to save the workspace.
        dtype: The weights data type to import.
        trust_remote_code: If True, this allows importing from a wider range of sources.
        moe_router_dtype: The data type to import the moe router weights.

    .. deprecated:: 0.49.0
        Use Megatron-Bridge's ``AutoBridge`` to load Hugging Face checkpoints instead.
    """
    warnings.warn(
        "import_mcore_gpt_from_hf is deprecated as of 0.49.0 and will be removed in 0.50.0. Load "
        "Hugging Face checkpoints with Megatron-Bridge instead, e.g. "
        "AutoBridge.from_hf_pretrained(path).to_megatron_provider(load_weights=True).",
        DeprecationWarning,
        stacklevel=2,
    )
    importer = GPTModelImporter(
        model,
        pretrained_model_path,
        workspace_dir=workspace_dir,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        moe_router_dtype=moe_router_dtype,
    )
    importer._import_state_dict()
