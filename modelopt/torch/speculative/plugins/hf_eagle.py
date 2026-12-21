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

"""Support speculative decoding for huggingface models."""

import contextlib
import copy
import os
from typing import Any

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask
from transformers import Cache, DynamicCache, PreTrainedModel
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from transformers.utils import ModelOutput

from modelopt.torch.utils import print_rank_0, warn_rank_0

from ...export.plugins.hf_spec_export import EagleExporter, SpeculativeDecodingExporter
from ..eagle.conversion import EagleDMRegistry
from ..eagle.eagle_model import EagleModel
from ..eagle.utils import expand_mask, make_causal_mask
from ..losses import _masked_soft_target_cross_entropy, masked_lk_lambda_loss
from ..utils import (
    AcceptanceRateValidation,
    _setup_kimi_k2_decoder,
    enable_cp_ttt_patch,
    get_ttt_msk_func,
    temporary_set_config_value,
)
from .modeling_eagle import EagleBaseModelOutput, EagleModule
from .modeling_fakebase import (
    _BASE_MODEL_PATHS,
    _EMBED_TOKENS_PATHS,
    _LM_HEAD_PATHS,
    find_final_norm_path,
)
from .modeling_final_norm import _maybe_apply_base_final_norm

__all__ = ["HFARValidation", "HFEagleModel", "default_eagle_aux_layer_ids"]

ENABLE_CP_TTT_PATCH = False
# module variable to cache attention mask for cp ttt
CACHED_SHARD_TTT_MASKS = {}


def default_eagle_aux_layer_ids(num_layers: int) -> list[int]:
    """Default EAGLE-3 auxiliary hidden-state layer IDs (0-based).

    Three layers near the start, middle, and end of the stack.
    """
    return sorted({1, max(0, num_layers // 2 - 1), max(0, num_layers - 4)})


def _shift_right_and_pad(tensor: torch.Tensor) -> torch.Tensor:
    """Align predictions to the next token, zero-filling instead of wrapping future states."""
    return torch.cat((torch.zeros_like(tensor[:, :1]), tensor[:, :-1]), dim=1)


@EagleDMRegistry.register({PreTrainedModel: "hf.PreTrainedModel"})
class HFEagleModel(EagleModel):
    """Eagle Model Class for huggingface models."""

    _supported_loss_types = ("soft_target_ce", "lk_lambda")

    # EAGLE returns a microbatch-mean loss; Trainer must apply accumulation scaling.
    accepts_loss_kwargs = False

    # Context-parallel degree, set by the training script when it launches with cp_size > 1.
    eagle_cp_size: int = 1

    @property
    def _base_model(self):
        return self.get_submodule(self.base_model_path)

    @property
    def _base_model_embeddings(self):
        return self.get_submodule(self.base_model_embeddings_path)

    @property
    def _base_model_lm_head(self):
        return self.get_submodule(self.base_model_lm_head_path)

    @property
    def _base_model_norm(self):
        """Base model's final pre-lm_head norm, or None if none was located.

        Applied before lm_head in the offline/streaming distillation path only when the
        producer captured a pre-norm hidden (base_hidden_prenorm), to reconstruct true logits.
        """
        path = getattr(self, "base_model_norm_path", None)
        return self.get_submodule(path) if path else None

    @property
    def _base_llm_config(self):
        """Return the llm config for the base model, from LLM or VLM."""
        return (
            getattr(self.config, "text_config", None)
            or getattr(self.config, "llm_config", None)
            or self.config
        )

    @classmethod
    def check_config(cls, model, config):
        """Reject a draft width ``model`` can't take, before conversion modifies it in place."""
        base = (
            getattr(model.config, "text_config", None)
            or getattr(model.config, "llm_config", None)
            or model.config
        )
        arch_config = config.eagle_architecture_config
        hidden_size = arch_config.get("hidden_size")
        if hidden_size is None:
            return
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError(
                "eagle_architecture_config.hidden_size must be a positive integer, "
                f"got {hidden_size!r}."
            )
        if hidden_size == base.hidden_size:
            return
        # The base lm_head reads the base width, so the draft must train its own.
        draft_vocab_size = arch_config.get("draft_vocab_size") or base.vocab_size
        has_lm_head = arch_config.get("has_lm_head") or draft_vocab_size < base.vocab_size
        if not (
            config.eagle_decoder_type == "llama"
            and arch_config.get("use_aux_hidden_state")
            and has_lm_head
        ):
            raise ValueError(
                f"eagle_architecture_config.hidden_size={hidden_size} differs from the base "
                f"model's ({base.hidden_size}); that needs the llama decoder, EAGLE-3 "
                "(use_aux_hidden_state=True) and the draft's own lm_head "
                "(draft_vocab_size below the base vocab size, or has_lm_head=True)."
            )

    def _nvtx_range(self, name):
        """Optionally create an NVTX range for the given name when config.eagle_enable_nvtx is set."""
        if not self.eagle_enable_nvtx:
            return contextlib.nullcontext()
        try:
            import torch.cuda.nvtx as nvtx

            return nvtx.range(name)
        except Exception as e:
            print_rank_0(f"Failed to create NVTX range {name}: {e}")
            return contextlib.nullcontext()

    def _find_base_model_parts(self):
        """Find model parts from different models and set base_{part}_path attributes."""
        base_model_parts_mapping = {
            "base_model_path": _BASE_MODEL_PATHS,
            "base_model_embeddings_path": _EMBED_TOKENS_PATHS,
            "base_model_lm_head_path": _LM_HEAD_PATHS,
        }

        for name, paths in base_model_parts_mapping.items():
            found_submodule = False
            for path in paths:
                try:
                    submodule = self.get_submodule(path)
                    assert isinstance(submodule, torch.nn.Module)
                    print_rank_0(f"Found {name} at {path}")
                    found_submodule = True
                    setattr(self, name, path)
                    break
                except Exception:
                    continue
            if not found_submodule:
                raise ValueError(f"Part {name} not found in model")

        # Final pre-lm_head norm is OPTIONAL (set None if absent): used to re-normalize the
        # un-normed final hidden captured by vLLM in the offline/streaming path.
        self.base_model_norm_path = find_final_norm_path(self)

    def _activate_torch_compile(self):
        import torch._dynamo

        torch._dynamo.config.suppress_errors = True  # Allow fallback to eager mode

        compile_targets: list[tuple[str, dict[str, Any]]] = [
            ("_prepare_eagle_inputs", {}),
            # No CUDA graphs: "max-autotune" enables them, and recording them intermittently fails
            # in training (cudaStreamCaptureStatusInvalidated / "graph recording observed ...").
            ("_eagle_forward", {"mode": "max-autotune-no-cudagraphs"}),
            ("_eagle_loss", {"fullgraph": True}),
        ]
        for name, kwargs in compile_targets:
            try:
                setattr(self, name, torch.compile(getattr(self, name), dynamic=False, **kwargs))
            except Exception:
                print_rank_0(f"Disabling torch.compile for {name} due to compilation error.")

    def get_dummy_inputs(self) -> dict:
        """Construct dummy inputs for export forward pass."""
        device = self.device
        dummy_inputs = {
            "input_ids": torch.ones(1, 2, dtype=torch.long, device=device),
        }
        if self.eagle_offline:
            device = self.device
            dtype = next(self.parameters()).dtype
            hidden_size = self._base_llm_config.hidden_size
            base_model_outputs = {
                "base_model_hidden_states": torch.zeros(
                    1, 2, hidden_size, dtype=dtype, device=device
                ),
                "base_model_input_embeds": torch.zeros(
                    1, 2, hidden_size, dtype=dtype, device=device
                ),
            }
            if self.eagle_config.use_aux_hidden_state:
                num_aux = len(self.eagle_config.eagle_aux_hidden_state_layer_ids)
                base_model_outputs["aux_hidden_states"] = torch.zeros(
                    1, 2, hidden_size * num_aux, dtype=dtype, device=device
                )
            dummy_inputs["base_model_outputs"] = base_model_outputs
        return dummy_inputs

    def get_exporter(self) -> SpeculativeDecodingExporter:
        """Get the exporter for the draft model."""
        return EagleExporter(self)

    def _enable_cp_ttt(self):
        if self.training and not self.eagle_mix_hidden_states:
            return enable_cp_ttt_patch(self.eagle_cp_size)
        return contextlib.nullcontext()

    def _set_default_aux_hidden_state_layers(self):
        # Read a custom config attribute since we override num_hidden_layers for offline training
        num_layers = self._base_llm_config.num_hidden_layers
        if self.eagle_offline and (num_layers is None or num_layers <= 0):
            num_layers = getattr(self.config, "num_orig_hidden_layers", 0)
        self.eagle_config.eagle_aux_hidden_state_layer_ids = default_eagle_aux_layer_ids(num_layers)

    def _collect_aux_hidden_states_forward_hook(self, module, input, output) -> None:
        """Collect auxiliary hidden states from base model intermediate layers, save them in attribute."""
        raw = output if isinstance(output, torch.Tensor) else output[0]
        # With LoRA co-training (after warmup), keep grad so EAGLE loss
        # backpropagates through hidden states to LoRA.
        if self.training and getattr(self, "_lora_cotraining_active", False):
            self._aux_hidden_states.append(raw.clone())
        else:
            self._aux_hidden_states.append(raw.clone().detach())

    def pop_and_gather_aux_hiddens(self):
        """Pop auxiliary hidden states from base model and gather them on the draft model device."""
        if not self.eagle_config.use_aux_hidden_state:
            return None
        # In PTQ, forward method will be called with try and except to find max batch size.
        # This leads to uncleared aux hidden states in the front of the list.
        # To fix it, we only return the last num_aux_h items in the list.
        num_aux_h = len(self.eagle_config.eagle_aux_hidden_state_layer_ids)
        aux_h_list = self._aux_hidden_states[-num_aux_h:]
        self._aux_hidden_states.clear()

        # Gather aux hidden states on the draft model device
        aux_hiddens = torch.cat(
            [h.to(self.eagle_module.fc.weight.device) for h in aux_h_list], dim=-1
        )

        return aux_hiddens

    def _get_eagle_device(self):
        """Return the device where we should place eagle module."""
        if self.eagle_offline:
            # For offline training, the base model has no layers.
            # Read the device from the base model lm_head instead.
            return self._base_model_lm_head.weight.device
        else:
            # When there is a base model, put eagle on the last layer's device.
            base_model_last_layer = self._base_model.layers[-1]
            return next(base_model_last_layer.parameters()).device

    def _inject_base_lora(self):
        """Inject HF PEFT LoRA adapters into the base model in-place and unfreeze them."""
        import re

        from peft import LoraConfig
        from peft.mapping import inject_adapter_in_model

        target_modules = self.eagle_base_lora_target_modules or None

        # If start_layer is set, enumerate matching modules explicitly so only
        # the desired layers get LoRA adapters.
        if self.eagle_base_lora_start_layer is not None:
            if target_modules is None:
                raise ValueError(
                    "eagle_base_lora_start_layer requires eagle_base_lora_target_modules "
                    "to be set explicitly (the start-layer filter matches module-name "
                    "suffixes, so it cannot be combined with PEFT's default/regex targeting)."
                )
            explicit_targets = []
            for name, _ in self._base_model.named_modules():
                m = re.search(r"layers\.(\d+)\.", name)
                if m and int(m.group(1)) >= self.eagle_base_lora_start_layer:
                    if any(name.endswith(mod) for mod in target_modules):
                        explicit_targets.append(name)
            if not explicit_targets:
                raise ValueError(
                    f"No base model modules matched eagle_base_lora_target_modules="
                    f"{target_modules} at or beyond layer {self.eagle_base_lora_start_layer}. "
                    "Check the start layer index and target module names."
                )
            target_modules = explicit_targets

        lora_config = LoraConfig(
            r=self.eagle_base_lora_rank,
            lora_alpha=self.eagle_base_lora_alpha,
            target_modules=target_modules,
            bias="none",
        )
        inject_adapter_in_model(lora_config, self._base_model, adapter_name="default")

        # Always mark LoRA params as trainable so they are included in the
        # optimizer from the start.  During warmup, _lora_cotraining_active
        # stays False which prevents any gradient from flowing to LoRA via the
        # forward path (hidden states detached, logits detached, preservation
        # loss skipped).  This keeps the optimizer param-group count constant
        # across checkpoints, avoiding the mismatch on resume.
        for name, param in self._base_model.named_parameters():
            if "lora_" in name:
                param.requires_grad = True

    def _set_base_lora_enabled(self, enabled: bool) -> None:
        """Enable or disable LoRA adapters in the base model."""
        from peft.tuners.lora import LoraLayer

        for module in self._base_model.modules():
            if isinstance(module, LoraLayer):
                module.enable_adapters(enabled)

    def _preservation_loss(
        self, ref_logits: torch.Tensor, lora_logits: torch.Tensor
    ) -> torch.Tensor:
        """KL divergence encouraging LoRA output to stay close to the original base model.

        KL(softmax(ref) || log_softmax(lora)) weighted by eagle_base_lora_preservation_loss_weight.
        """
        loss = torch.nn.Softmax(dim=-1)(ref_logits.detach()) * torch.nn.LogSoftmax(dim=-1)(
            lora_logits
        )
        return -loss.sum(dim=-1).mean() * self.eagle_base_lora_preservation_loss_weight

    @staticmethod
    def load_draft_vocab_cache(model, d2t_path: str | None) -> None:
        """Load the draft-to-target token-id mapping; required iff the draft vocab is compressed."""
        if model.eagle_config.draft_vocab_size >= model.eagle_config.vocab_size:
            return
        if d2t_path is None or not os.path.isfile(d2t_path):
            raise FileNotFoundError(
                f"Draft vocab cache is required when draft_vocab_size "
                f"({model.eagle_config.draft_vocab_size}) < vocab_size "
                f"({model.eagle_config.vocab_size}); got d2t_path={d2t_path!r}. "
                f"Set data.draft_vocab_cache in the recipe YAML."
            )
        d2t = model.eagle_module.d2t
        loaded = torch.load(d2t_path, map_location=d2t.device, weights_only=True)
        if loaded.shape != d2t.shape or loaded.dtype != d2t.dtype:
            raise ValueError(
                f"Draft vocab cache mismatch at {d2t_path}: "
                f"got shape={tuple(loaded.shape)} dtype={loaded.dtype}, "
                f"expected shape={tuple(d2t.shape)} dtype={d2t.dtype}."
            )
        d2t.copy_(loaded)
        print_rank_0(f"Loaded draft vocab cache from {d2t_path}.")

    def modify(
        self,
        config,
        draft_module: torch.nn.Module | None = None,
    ):
        """Constructor.

        Args:
            config: The config for eagle decoder layers.
            draft_module: Optional loaded draft; its config, dtype and placement are preserved.
        """
        super().modify(config)

        if self.eagle_decoder_type == "llama":
            # Use default eagle config
            decoder_cls = LlamaDecoderLayer
        elif self.eagle_decoder_type == "kimik2":
            decoder_cls = _setup_kimi_k2_decoder()

        arch_config = config.eagle_architecture_config

        # Populate base-model-dependent fields before constructing PretrainedConfig,
        # since transformers validates rope_scaling during __init__.
        # A draft may set its own width (validated by check_config).
        arch_config["hidden_size"] = (
            arch_config.get("hidden_size") or self._base_llm_config.hidden_size
        )
        arch_config["vocab_size"] = self._base_llm_config.vocab_size
        arch_config["max_position_embeddings"] = self._base_llm_config.max_position_embeddings
        rope_scaling = arch_config.get("rope_scaling")
        if rope_scaling and "rope_theta" not in rope_scaling and "rope_theta" in arch_config:
            rope_scaling["rope_theta"] = arch_config["rope_theta"]

        # Use the base model's config class so fields like max_position_embeddings are declared
        # before transformers' rope standardization runs in __post_init__.
        base_config_cls = type(self._base_llm_config)
        self.eagle_config = base_config_cls.from_dict(arch_config)
        self.eagle_config.eagle_decoder_type = self.eagle_decoder_type
        self.eagle_config.target_hidden_size = self._base_llm_config.hidden_size
        self.eagle_config.draft_vocab_size = getattr(
            self.eagle_config, "draft_vocab_size", self.eagle_config.vocab_size
        )

        if self.eagle_config._attn_implementation is None:
            self.eagle_config._attn_implementation = "sdpa"

        # Set default aux_hidden_state layers
        if (
            self.eagle_config.use_aux_hidden_state
            and len(self.eagle_config.eagle_aux_hidden_state_layer_ids) == 0
        ):
            self._set_default_aux_hidden_state_layers()

        # Freeze all parameters
        if self.eagle_freeze_base_model:
            for _, param in self.named_parameters():
                param.requires_grad = False

        self.eagle_module = (
            EagleModule(self.eagle_config, decoder_cls) if draft_module is None else draft_module
        )

        # find base model, lm head, and embeddings paths
        self._find_base_model_parts()
        if draft_module is None:
            self.eagle_module.to(self._base_model.dtype).to(self._get_eagle_device())

        # EAGLE-3 auxiliary hidden_states
        if (not self.eagle_offline) and self.eagle_config.use_aux_hidden_state:
            self._aux_hidden_states = []
            for layer_idx, layer in enumerate(self._base_model.layers):
                if layer_idx in self.eagle_config.eagle_aux_hidden_state_layer_ids:
                    layer.register_forward_hook(self._collect_aux_hidden_states_forward_hook)

        # Inject HF PEFT LoRA adapters into the base model for co-training
        if self.eagle_base_lora:
            if self.eagle_offline:
                raise ValueError("eagle_base_lora is incompatible with eagle_offline=True")
            self._inject_base_lora()
            # Whether LoRA co-training is active this step. Controlled by the
            # trainer based on warmup schedule. When False, LoRA params are
            # frozen and logits are always detached (eagle-only training).
            self._lora_cotraining_active = self.eagle_base_lora_warmup_steps == 0

        # delete base model layers for offline training
        if self.eagle_offline:
            self._base_model._modules.pop("layers")

        # NOTE: this is a temporary hack to bypass hf trainer check:
        # https://github.com/huggingface/transformers/blob/v4.56-release/src/transformers/trainer.py#L566
        self.is_quantized = False

        if self.eagle_use_torch_compile:
            self._activate_torch_compile()

        self._cached_attn_blk_masks = {}
        self._cached_attn_blk_mask_context = None

    def _draft_block_mask_builder(self, device):
        builder = getattr(self.eagle_module, "build_block_mask", None)
        if (
            builder
            and device.type == "cuda"
            and self.eagle_module.config._attn_implementation == "flex_attention"
        ):
            return builder
        return None

    def _get_ttt_attention_mask(self, batch_size, seq_length, ttt_step, *, device, dtype):
        context = (
            seq_length,
            device,
            dtype,
            self.eagle_config._attn_implementation,
            bool(self._draft_block_mask_builder(device)),
        )
        if context != self._cached_attn_blk_mask_context:
            self._cached_attn_blk_masks.clear()
            self._cached_attn_blk_mask_context = context
        # compile and cached flex attention masks in first call
        if ttt_step not in self._cached_attn_blk_masks:
            self._cached_attn_blk_masks.update(
                {
                    ttt_step: self._compute_ttt_attention_mask(
                        batch_size, seq_length, ttt_step, device=device, dtype=dtype
                    )
                }
            )
        return self._cached_attn_blk_masks[ttt_step]

    def _prepare_decoder_attention_mask(
        self, attention_mask, input_shape, past_key_values_length, device, dtype
    ):
        """Combine causal and padding constraints in the draft's attention format."""
        if build_mask := self._draft_block_mask_builder(device):
            batch, length = input_shape
            kv_length = length + past_key_values_length

            def allowed(b, h, q, kv):
                causal = kv <= q + past_key_values_length
                if attention_mask is None:
                    return causal
                return causal & (attention_mask[b, kv.clamp(max=kv_length - 1)] == 1)

            return build_mask(allowed, batch, length, kv_length, device)
        # create causal mask
        # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
        combined_attention_mask = None
        # construct causal mask
        if input_shape[-1] > 1:
            combined_attention_mask = make_causal_mask(
                input_shape,
                dtype,
                device=device,
                past_key_values_length=past_key_values_length,
            )
        # merge causal mask with padding mask
        if attention_mask is not None:
            # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
            expanded_attn_mask = expand_mask(attention_mask, dtype, tgt_len=input_shape[-1]).to(
                device
            )
            combined_attention_mask = (
                expanded_attn_mask
                if combined_attention_mask is None
                else expanded_attn_mask + combined_attention_mask
            )

        return combined_attention_mask

    def _prepare_eagle_inputs(
        self,
        input_ids,
        attention_mask,
        position_ids,
        eagle_cache,
        base_outputs,
    ):
        """Helper function to prepare eagle inputs for the 0th eagle forward pass."""
        b, seq_length = input_ids.shape
        past_kv_len = eagle_cache.get_seq_length() if eagle_cache is not None else 0
        seq_len_with_past = seq_length + past_kv_len

        # Prepare eagle_input_embeds: Shift left 1 token
        with torch.no_grad():
            if base_outputs.input_embeds is None:
                eagle_input_embeds = self._base_model_embeddings(input_ids.roll(-1, 1))
            else:
                eagle_input_embeds = base_outputs.input_embeds.roll(-1, 1)

        # Prepare eagle_input_hiddens
        eagle_input_hiddens = self.eagle_module.prepare_initial_hidden_states(base_outputs)

        # Prepare attention_mask
        if attention_mask is None:
            eagle_attention_mask = torch.ones(  # default: all tokens are valid
                (b, seq_len_with_past), dtype=torch.bool, device=eagle_input_hiddens.device
            )
        else:
            eagle_attention_mask = attention_mask.roll(-1, 1)  # Shift left 1 token
        # Expand the 2-D attention mask to 4-D and apply causal mask.
        eagle_attention_mask = self._prepare_decoder_attention_mask(
            eagle_attention_mask,
            (b, seq_length),
            past_kv_len,
            eagle_input_hiddens.device,
            eagle_input_hiddens.dtype,
        )

        # Prepare position_ids
        if position_ids is None:
            eagle_position_ids = (
                torch.arange(
                    past_kv_len,
                    seq_len_with_past,
                    dtype=torch.long,
                    device=eagle_input_hiddens.device,
                )
                .unsqueeze(0)
                .view(-1, seq_length)
            )
        else:
            eagle_position_ids = position_ids.view(-1, seq_length).long()

        base_model_logits = base_outputs.logits
        if self.eagle_config.draft_vocab_size != self.eagle_config.vocab_size:
            base_model_logits = self._map_logits_to_draft_vocab(base_model_logits)
        base_output_predict_tok = base_model_logits.argmax(dim=-1).detach()
        base_output_targets = (
            base_outputs.logits
            if self.eagle_loss_type == "lk_lambda"
            else torch.softmax(base_model_logits, dim=2)
        )
        # After LoRA warmup, stochastically detach logits — acts as dropout
        # regularization on the eagle-loss-to-LoRA gradient path, preventing
        # LoRA from degenerating to maximize EAGLE acc at cost of base quality.
        # During warmup or when LoRA is off, always detach.
        lora_active = getattr(self, "_lora_cotraining_active", False) and self.training
        if lora_active and torch.rand(1).item() >= self.eagle_base_lora_logits_detach_prob:
            pass  # keep gradients flowing through logits to LoRA
        else:
            base_output_targets = base_output_targets.detach()

        return (
            eagle_input_embeds,
            eagle_input_hiddens,
            eagle_attention_mask,
            eagle_position_ids,
            base_output_predict_tok,
            base_output_targets,
        )

    def _compute_ttt_attention_mask(
        self, batch_size, seq_length, ttt_step, *, device, dtype
    ) -> BlockMask | torch.Tensor:
        """Return TTT attention_mask tensor of type BlockMask or Tensor depends on eagle attn impl."""
        msk_func = get_ttt_msk_func(seq_length, ttt_step)
        dtypemin = torch.finfo(dtype).min
        q_len = seq_length
        kv_len = seq_length * (1 + ttt_step)
        if build_mask := self._draft_block_mask_builder(device):
            # All examples share the same cached-round visibility.
            return build_mask(msk_func, 1, q_len, kv_len, device)
        if self.eagle_config._attn_implementation == "flex_attention":
            # Return block mask for flex attention
            block_mask = create_block_mask(
                msk_func, B=None, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=device
            )
            return block_mask
        else:
            # Return tensor mask for non-flex attention
            tensor_mask = msk_func(
                None,
                None,
                torch.arange(q_len).view(1, 1, q_len, 1),
                torch.arange(kv_len).view(1, 1, 1, kv_len),
            ).to(device)
            tensor_mask = torch.full_like(tensor_mask, 0, dtype=dtype, device=device).masked_fill(
                ~tensor_mask, dtypemin
            )

            return tensor_mask

    def _eagle_base_model_forward(
        self,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values,
        freeze_base_model,
        labels,
        **kwargs,
    ):
        def _run_forward(no_grad):
            with torch.no_grad() if no_grad else contextlib.nullcontext():
                return super(HFEagleModel, self).forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    output_hidden_states=True,
                    **kwargs,
                )

        # With LoRA co-training, run a reference forward (LoRA disabled, no grad)
        # to get the original base model logits for preservation loss, then run
        # the main forward with LoRA enabled and gradients flowing.
        # During warmup (_lora_cotraining_active=False), skip entirely.
        lora_active = getattr(self, "_lora_cotraining_active", False) and self.training
        ref_logits = None
        if lora_active:
            self._set_base_lora_enabled(False)
            try:
                ref_logits = _run_forward(no_grad=True).logits
            finally:
                if hasattr(self, "_aux_hidden_states"):
                    self._aux_hidden_states.clear()
                self._set_base_lora_enabled(True)

        outputs = _run_forward(no_grad=freeze_base_model and not lora_active)
        past_key_values = getattr(outputs, "past_key_values", None)
        base_model_logits = outputs.logits

        if ref_logits is not None:
            base_model_loss = self._preservation_loss(ref_logits, base_model_logits)
        elif not freeze_base_model and labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss()
            base_model_loss = loss_fct(
                base_model_logits.view(-1, base_model_logits.shape[-1]), labels.view(-1)
            )
        else:
            base_model_loss = None

        return EagleBaseModelOutput(
            input_embeds=outputs.hidden_states[0],
            aux_hiddens=self.pop_and_gather_aux_hiddens(),
            out_hiddens=outputs.hidden_states[-1],
            logits=base_model_logits,
            loss=base_model_loss,
        ), past_key_values

    def _map_logits_to_draft_vocab(self, full_logits):
        assert hasattr(self.eagle_module, "d2t"), "d2t buffer not initialized"
        reverse_mapping = (
            torch.arange(len(self.eagle_module.d2t)).to(self.eagle_module.d2t.device)
            + self.eagle_module.d2t
        )
        return full_logits[:, :, reverse_mapping]

    def _eagle_forward(
        self,
        eagle_input_hidden_states,
        inputs_embeds,
        attention_mask,
        position_ids,
        eagle_cache=None,
        input_ids=None,
    ):
        eagle_postnorm_h, eagle_prenorm_h, eagle_cache = self.eagle_module(
            eagle_input_hidden_states,
            inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
            past_key_values=eagle_cache,
            input_ids=input_ids,
        )
        eagle_lm_head = (
            self.eagle_module.lm_head
            if hasattr(self.eagle_module, "lm_head")
            else self._base_model_lm_head
        )
        eagle_logits = eagle_lm_head(eagle_postnorm_h)

        return eagle_postnorm_h, eagle_prenorm_h, eagle_logits, eagle_cache

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int = 0,
        loss_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> Any:
        """Forward pass of the EagleModel.

        Returns:
            loss: Loss of base model or eagle model.
            logits: Base model logits.
            past_key_values: Base model past key values with eagle cache attached.
            hidden_states: Base model hidden states.
            train_acc: Drafter training accuracies.
        """
        eagle_cache = getattr(past_key_values, "eagle_cache", None)

        if self.training:
            assert past_key_values is None, "past_key_values should be None in training"

        if loss_mask is None:
            # By default, mask out padding tokens in loss computation
            loss_mask = (
                attention_mask.clone().detach()
                if attention_mask is not None
                else torch.ones_like(input_ids, dtype=torch.bool)
            )

        # ====First, run base model forward====
        if self.eagle_offline:
            # Parse base model outputs forwarded from teacher
            assert "base_model_outputs" in kwargs
            base_outputs = EagleBaseModelOutput.from_offline_dict(kwargs["base_model_outputs"])
            if base_outputs.logits is None:
                # Re-apply the base final norm when the producer captured a pre-norm hidden
                # (vLLM streaming); fails loud if pre-norm is declared but no norm was located.
                out_hiddens = _maybe_apply_base_final_norm(
                    base_outputs.out_hiddens, kwargs["base_model_outputs"], self._base_model_norm
                )
                base_outputs.logits = self._base_model_lm_head(out_hiddens)
            past_key_values = None
        else:
            with self._nvtx_range("base_model_forward"):
                base_outputs, past_key_values = self._eagle_base_model_forward(
                    input_ids,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    self.eagle_freeze_base_model,
                    labels,
                    **kwargs,
                )

        if not isinstance(past_key_values, Cache):
            past_key_values = DynamicCache(config=self._base_llm_config)
        if not isinstance(eagle_cache, Cache):
            eagle_cache = self.eagle_module.make_cache()
        past_key_values.eagle_cache = eagle_cache

        # ====Prepare inputs for the first eagle forward pass====
        eagle_loss = None
        num_ttt = self.eagle_ttt_steps
        train_accs = torch.zeros(1, num_ttt, device=input_ids.device)
        b, seq_length, _ = base_outputs.out_hiddens.shape
        with self._nvtx_range("prepare_eagle_inputs"):
            (
                eagle_input_embeds,
                eagle_input_hiddens,
                eagle_attn_mask_0,
                eagle_position_ids,
                base_output_predict_tok,
                base_output_targets,
            ) = self._prepare_eagle_inputs(
                input_ids,
                attention_mask,
                position_ids,
                eagle_cache,
                base_outputs,
            )

        # Init rotary_emb outside _eagle_forward so inv_freq is not captured by CUDAGraph. Capture is
        # off for now (see _activate_torch_compile); this keeps re-enabling it safe.
        self.eagle_module._maybe_init_rope(device=eagle_input_hiddens.device)

        # ====Run eagle forward with extra training-time-test steps====
        num_ttt_steps = self.eagle_ttt_steps if self.training else 1
        eagle_input_ids = input_ids.roll(-1, 1)
        aligned_hidden_states_history = (
            [eagle_input_hiddens]
            if self.eagle_mix_hidden_states
            and self.eagle_mix_hidden_states_mode == "uniform_layer_sample"
            else None
        )
        for ttt_step in range(num_ttt_steps):
            eagle_attention_mask = (
                eagle_attn_mask_0
                if self.eagle_mix_hidden_states or ttt_step == 0
                else self._get_ttt_attention_mask(
                    b,
                    seq_length,
                    ttt_step,
                    device=eagle_input_hiddens.device,
                    dtype=eagle_input_hiddens.dtype,
                )
            )
            # Under CP the dense mask is unused and fatal (plain tensor vs DTensor scores);
            # causal masking comes from is_causal and TTT masking from the ring-attention patch.
            if self.eagle_cp_size > 1:
                warn_rank_0(
                    "Context-parallel EAGLE training does not mask padded positions: the dense "
                    "mask cannot be applied to the sharded (DTensor) sequence, so the draft model "
                    "attends to any pad tokens. Pack or truncate samples to a fixed length under "
                    "cp_size > 1."
                )
                eagle_attention_mask = None
            with self._enable_cp_ttt(), self._nvtx_range("eagle_forward"):
                _, eagle_output_hiddens, eagle_logits, eagle_cache = self._eagle_forward(
                    eagle_input_hiddens,
                    eagle_input_embeds,
                    eagle_attention_mask,
                    eagle_position_ids,
                    None if self.eagle_mix_hidden_states else eagle_cache,
                    input_ids=eagle_input_ids,
                )
            eagle_output_hiddens = _shift_right_and_pad(eagle_output_hiddens)

            if self.eagle_mix_hidden_states:
                if self.eagle_mix_hidden_states_mode == "uniform_layer_sample":
                    assert aligned_hidden_states_history is not None
                    aligned_hidden_states_history.append(eagle_output_hiddens)
                    eagle_input_hiddens = self._sample_uniform_hidden_state_history(
                        aligned_hidden_states_history
                    )
                elif self.eagle_mix_hidden_states_mode == "sparse_replace":
                    batch_size, seq_len_s, _ = eagle_input_hiddens.shape
                    num_to_replace = max(1, seq_len_s // (2**ttt_step + 1))

                    # Randomly select positions for each batch to replace
                    rand_indices = torch.rand(
                        batch_size, seq_len_s, device=eagle_input_hiddens.device
                    ).argsort(dim=1)[:, :num_to_replace]

                    # Clone to avoid inplace modification that breaks autograd
                    eagle_input_hiddens = eagle_input_hiddens.clone()
                    batch_indices = torch.arange(batch_size)[:, None]
                    eagle_input_hiddens[batch_indices, rand_indices] = eagle_output_hiddens[
                        batch_indices, rand_indices
                    ]
                else:
                    raise ValueError(
                        f"Unsupported eagle_mix_hidden_states_mode: {self.eagle_mix_hidden_states_mode}"
                    )
            else:
                eagle_input_hiddens = eagle_output_hiddens

            with self._nvtx_range("eagle_loss"):
                classification_loss, acc = self._eagle_loss(
                    # base model predict +1 tok, while eagle predict +2
                    # so we shift base model outputs compared to eagle outputs
                    # additionally, we mask the first n tok of eagle outputs at nth TTT step
                    base_output_targets[:, 1 + ttt_step :],
                    base_output_predict_tok[:, 1 + ttt_step :],
                    eagle_logits[:, ttt_step:-1],
                    loss_mask[:, 1 + ttt_step :],
                )
            # Apply loss decay factor to focus on early steps
            classification_loss *= self.eagle_loss_decay_factor**ttt_step
            eagle_loss = (
                classification_loss if eagle_loss is None else eagle_loss + classification_loss
            )
            train_accs[0, ttt_step] = acc

        train_accs = train_accs[:, :num_ttt_steps].tolist()

        # Merge eagle loss and preservation loss (if LoRA co-training)
        if base_outputs.loss is None and eagle_loss is None:
            loss = None
            assert not self.training, "At least one loss must be computed for training."
        else:
            # Test for None, not truthiness: a 0.0 loss tensor is falsy, and `or 0` would
            # replace it with an int and detach the graph.
            loss = None
            for term in (base_outputs.loss, eagle_loss):
                if term is not None:
                    loss = term if loss is None else loss + term

        return ModelOutput(
            loss=loss,
            logits=base_outputs.logits,
            past_key_values=past_key_values,
            hidden_states=base_outputs.out_hiddens,
            train_acc=train_accs,
            eagle_loss=eagle_loss,
            preservation_loss=base_outputs.loss if self.eagle_base_lora else None,
        )

    def _eagle_loss(
        self,
        base_output_targets,
        base_output_predict_tok,
        eagle_logits,
        loss_mask,
    ):
        """Function for EAGLE loss computing."""
        if self.eagle_loss_type == "lk_lambda":
            classification_loss = masked_lk_lambda_loss(
                base_output_targets,
                eagle_logits,
                loss_mask,
                eta=self.eagle_lk_eta,
            )
        else:
            classification_loss = _masked_soft_target_cross_entropy(
                base_output_targets, eagle_logits, loss_mask
            )
        # Compute accuracy (returned as tensor to avoid sync; .item() called after TTT loop)
        eagle_predict_tok = eagle_logits.detach().argmax(dim=-1)
        valid = loss_mask[:, : eagle_logits.shape[1]].bool()
        correct = (base_output_predict_tok == eagle_predict_tok) & valid
        denom = valid.sum().clamp_min(1).float()
        accuracy = correct.sum().float() / denom

        return classification_loss, accuracy

    @torch.no_grad()
    def pseudo_speculative_generate(
        self,
        input_ids: torch.Tensor,
        steps: int = 1,
    ):
        """Pseudo generate of the EAGLE GPTModel.

        Returns:
            base_token (torch.Tensor): token from base model
            draft_tokens (torch.Tensor): draft tokens from eagle module
        """
        base_model_outputs = super().forward(
            input_ids=input_ids,
            output_hidden_states=True,
        )

        base_model_hidden_states = base_model_outputs.hidden_states[-1]
        base_model_logits = base_model_outputs.logits
        base_token = base_model_logits[:, -1:, :].argmax(dim=-1).to(input_ids.device)

        # Early return
        if steps < 1:
            if hasattr(self, "_aux_hidden_states"):
                _ = self.pop_and_gather_aux_hiddens()
            return base_token, None

        eagle_ids = torch.cat((input_ids[:, 1:], base_token), dim=-1)

        if self.eagle_config.use_aux_hidden_state:
            # Only the first iteration input_hidden_states are from aux_hidden_state layers
            # Gather _aux_hidden_states from all devices before concatenation
            eagle_input_hidden_states = self.eagle_module.fc(self.pop_and_gather_aux_hiddens())
        else:
            eagle_input_hidden_states = base_model_hidden_states

        # Init rotary_emb outside _eagle_forward so inv_freq is not captured by CUDAGraph. Capture is
        # off for now (see _activate_torch_compile); this keeps re-enabling it safe.
        self.eagle_module._maybe_init_rope(device=eagle_input_hidden_states.device)

        draft_tokens = []
        for step in range(steps):
            b, seq_length = eagle_ids.shape
            eagle_attention_mask = self._prepare_decoder_attention_mask(
                None,
                (b, seq_length),
                0,
                eagle_input_hidden_states.device,
                eagle_input_hidden_states.dtype,
            )

            # Use SDPA attention during generation for both stability and performance
            with (
                temporary_set_config_value(self.eagle_config, "_attn_implementation", "sdpa"),
                self._nvtx_range("eagle_forward"),
            ):
                _, eagle_prenorm_h, eagle_logits, _ = self._eagle_forward(
                    eagle_input_hidden_states,
                    self._base_model_embeddings(eagle_ids),
                    eagle_attention_mask,
                    None,
                )

            draft_token = eagle_logits[:, -1:, :].argmax(dim=-1)
            if self.eagle_config.draft_vocab_size != self.eagle_config.vocab_size:
                draft_token += self.eagle_module.d2t[draft_token]
            draft_tokens.append(draft_token)

            eagle_ids = torch.cat((eagle_ids, draft_token.to(eagle_ids.device)), dim=-1)
            eagle_input_hidden_states = torch.cat(
                (eagle_input_hidden_states, eagle_prenorm_h[:, -1:, :]), dim=1
            )

        draft_tokens = torch.cat(draft_tokens, dim=-1).to(base_token.device)
        return base_token, draft_tokens


class HFARValidation(AcceptanceRateValidation):
    """This is the subclass for HF model AR validation."""

    def get_ground_truth(self, input_ids, osl):
        """This function returns ground truth output tokens from the base model."""
        input_ids = copy.deepcopy(input_ids).to(torch.cuda.current_device())
        for _ in range(osl):
            input_id, _ = self.model.pseudo_speculative_generate(input_ids, steps=0)
            input_ids = torch.cat((input_ids, input_id.to(input_ids.device)), dim=-1)
            if input_id[0, 0] == self.end_token:
                break
        return input_ids
