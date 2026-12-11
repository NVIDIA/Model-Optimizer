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

"""Export a Megatron-trained speculative-decoding draft in the Hugging Face format of ``hf_spec_export``."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from megatron.core import parallel_state
from safetensors.torch import save_file

from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.utils import distributed as dist

from ..quantized_weight_export import (
    _build_modelopt_quantization_config,
    build_hf_quantization_config,
    capture_kv_cache_export_state,
    capture_quantized_weight_export_state,
    export_quantized_weight_tensors,
    merge_quantized_weight_export_states,
    select_quantized_weight_export_state,
)
from .hf_spec_configs import llama_eagle_template_config

__all__ = ["export_megatron_speculative_draft"]


def export_megatron_speculative_draft(
    model: torch.nn.Module, export_dir: Path | str, dtype: torch.dtype = torch.bfloat16
) -> None:
    """Export the speculative-decoding draft of a Megatron model as a Hugging Face checkpoint.

    Writes ``model.safetensors`` and ``config.json`` (with ``hf_quant_config.json`` when the draft
    is quantized), replacing an earlier export there, in the format ``hf_spec_export`` writes for
    drafts trained in Hugging Face. Only EAGLE-3 drafts are supported. Export the base model
    separately, e.g. with Megatron-Bridge.
    ``max_position_embeddings`` is the one in the EAGLE architecture config, which the HF path sets
    to the base model's at conversion; without it, the Megatron model's ``max_sequence_length``.

    Collective: call it on every rank, at any tensor, pipeline, expert and data parallelism. The
    draft's tensor-parallel shards are gathered on the last pipeline stage, where one rank writes.

    Args:
        model: The Megatron ``GPTModel`` converted with ``mtsp.convert``, e.g. to ``"eagle"``.
        export_dir: Directory to write the draft checkpoint to.
        dtype: Data type of the unquantized weights.
    """
    draft, entries, states, attentions = None, [], [], []
    with dist.fail_together("Speculative draft export preflight"):
        draft_format = _draft_format(model)
        draft_format.check(model)
        draft = draft_format.module(model)  # only on the last pipeline stage
        if draft is not None:
            if any(
                isinstance(m, TensorQuantizer) and m.pre_quant_scale is not None
                for m in draft.modules()
            ):
                raise NotImplementedError(
                    "AWQ / SmoothQuant (pre_quant_scale) drafts are not supported."
                )
            entries = draft_format.entries(model)
            exported = {id(p) for _, m, w, _ in entries for p in (w, getattr(m, "bias", None))}
            if missed := [n for n, p in draft.named_parameters() if id(p) not in exported]:
                raise NotImplementedError(f"The draft's export format has no place for {missed}.")
            attentions = draft_format.attentions(model)
            # E.g. NVFP4_KV_ROTATE_CFG rotates Q / K, which the KV-cache config can't describe; a
            # disabled quantizer still rotates.
            if any(
                getattr(
                    getattr(attention, f"{name}_bmm_quantizer", None), "rotate_is_enabled", False
                )
                for _, attention in attentions
                for name in "qkv"
            ):
                raise NotImplementedError("Drafts with rotated Q / K / V are not supported.")
            states = [_capture(module, weight) for _, module, weight, _ in entries]
            # Activation quantization is exported only with its weight's (e.g. not FP8 activations
            # of a BF16 weight); dropping it would describe a different draft.
            if activation_only := [
                name
                for (outputs, module, weight, _), state in zip(entries, states)
                if state is None and weight.dim() == 2 and _quantizes_activations(module)
                for name in outputs
            ]:
                raise NotImplementedError(
                    f"Activation quantization without weight quantization is not supported: "
                    f"{activation_only}."
                )
            states += [capture_kv_cache_export_state(attention) for _, attention in attentions]

    tensors, named_states, kv_formats, error = {}, {}, [], None
    # One data-parallel replica of the last stage gathers the draft; its TP rank 0 writes it
    # (and is expert-parallel rank 0 too, by Megatron's rank order).
    gathers = (
        draft is not None and parallel_state.get_data_parallel_rank(with_context_parallel=True) == 0
    )
    writer = gathers and parallel_state.get_tensor_model_parallel_rank() == 0
    if gathers:
        group = parallel_state.get_tensor_model_parallel_group()
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        rank_states = [states] * tp_size
        if tp_size > 1:
            torch.distributed.all_gather_object(rank_states, states, group=group)
        for index, (outputs, module, weight, tp_dim) in enumerate(entries):
            weight = _gather(weight, tp_dim, group, tp_size)
            bias = _gather(
                getattr(module, "bias", None), 0 if tp_dim == 0 else None, group, tp_size
            )
            if writer and error is None:
                try:
                    shard_states = [s[index] for s in rank_states]
                    out, out_states = _export_weight(
                        outputs, weight, bias, shard_states, tp_dim, dtype
                    )
                    tensors.update(out)
                    if weight.dim() == 2:  # a linear's, quantized or not; not a norm's
                        named_states.update(out_states)
                except Exception as e:  # raised on every rank below, after the gathers
                    error = e
        if writer and error is None:
            try:
                kv_states = [s[len(entries) :] for s in rank_states]
                kv_formats = _export_kv_scales(tensors, [n for n, _ in attentions], kv_states)
                tensors.update(draft_format.extra_tensors(model))
            except Exception as e:
                error = e

    with dist.fail_together("Speculative draft export"):
        if error is not None:
            raise error
        if writer:
            config = draft_format.config(model, dtype)
            _write(Path(export_dir), config, tensors, named_states, kv_formats)


def _draft_format(model: torch.nn.Module):
    """The draft format of the model's speculative-decoding mode, as ``get_exporter`` picks for HF."""
    modes = [mode for mode, _ in getattr(model, "_modelopt_state", [])]
    for mode in modes:
        if mode in _DRAFT_FORMATS:
            return _DRAFT_FORMATS[mode]
    raise NotImplementedError(
        f"Megatron draft export supports {sorted(_DRAFT_FORMATS)} models, not one with modes {modes}."
    )


def _capture(module: torch.nn.Module, weight: torch.Tensor):
    # A tied LM head is the embedding's weight, not the output layer's.
    if getattr(module, "weight", None) is not weight:
        return None
    return capture_quantized_weight_export_state(module)


def _quantizes_activations(module: torch.nn.Module) -> bool:
    return any(
        isinstance(q, TensorQuantizer) and q.is_enabled
        for name in ("input_quantizer", "output_quantizer")
        if isinstance(quantizer := getattr(module, name, None), torch.nn.Module)
        for q in quantizer.modules()
    )


def _gather(tensor, tp_dim: int | None, group, tp_size: int):
    if tensor is None or tensor.numel() == 0:
        return None
    if tp_dim is None or tp_size == 1:
        return tensor.detach()
    shards = [torch.empty_like(tensor) for _ in range(tp_size)]
    torch.distributed.all_gather(shards, tensor.detach().contiguous(), group=group)
    return torch.cat(shards, tp_dim)


def _export_weight(outputs, weight, bias, shard_states, tp_dim, dtype):
    """HF tensors and quantization states of one gathered Megatron weight, split into ``outputs``."""
    if all(state is None for state in shard_states):
        state = None
    elif any(state is None for state in shard_states):
        raise ValueError("A draft weight is quantized on some tensor-parallel ranks only.")
    elif tp_dim is None or len(shard_states) == 1:
        state = shard_states[0]
    else:
        state = merge_quantized_weight_export_states(shard_states, tp_dim)
    tensors, states = {}, {}
    for name, rows in outputs.items():
        if rows is None:
            part, part_bias, part_state = weight, bias, state
        else:
            part = weight.index_select(0, rows.to(weight.device))
            part_bias = None if bias is None else bias.index_select(0, rows.to(bias.device))
            part_state = state and select_quantized_weight_export_state(state, 0, rows)
        if part_state is None:
            tensors[f"{name}.weight"] = part.to(dtype)
        else:
            packed = export_quantized_weight_tensors(part, part_state, dtype)
            tensors.update({f"{name}.{key}": value for key, value in packed.items()})
        if part_bias is not None:
            tensors[f"{name}.bias"] = part_bias.to(dtype)
        states[f"{name}.weight"] = part_state
    return {key: value.contiguous().cpu() for key, value in tensors.items()}, states


def _export_kv_scales(tensors: dict, names: list[str], rank_states: list) -> list:
    """Add each attention's KV-cache scales (the largest across ranks); return their formats."""
    formats = []
    for name, states in zip(names, zip(*rank_states)):
        if (state := states[0]) is not None:
            for proj, kind in (("k_proj", "k_scale"), ("v_proj", "v_scale")):
                scales = torch.stack([getattr(s, kind) for s in states])
                tensors[f"{name}.{proj}.{kind}"] = scales.amax(0)
        formats.append(None if state is None else state.quantization_format)
    return formats


def _write(export_dir: Path, config: dict, tensors: dict, named_states: dict, kv_formats) -> None:
    quantized = any(state is not None for state in named_states.values()) or any(kv_formats)
    if quantized:
        config["quantization_config"] = build_hf_quantization_config(named_states, kv_formats)
    export_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(export_dir / "model.safetensors"), metadata={"format": "pt"})
    (export_dir / "config.json").write_text(json.dumps(config, indent=4))
    if quantized:
        hf_quant_config = _build_modelopt_quantization_config(named_states, kv_formats)
        (export_dir / "hf_quant_config.json").write_text(json.dumps(hf_quant_config, indent=4))
    # As Megatron-Bridge does, drop what an earlier export there wrote that this one didn't
    # replace; only after writing, so a failed write doesn't also delete an earlier sharded one.
    stale = [
        *export_dir.glob("model-*-of-*.safetensors"),
        export_dir / "model.safetensors.index.json",
    ]
    if not quantized:
        stale.append(export_dir / "hf_quant_config.json")
    for path in stale:
        path.unlink(missing_ok=True)


class _Eagle3Draft:
    """EAGLE-3 specifics: the draft module, its HF names and config, and what it refuses."""

    @staticmethod
    def module(model):
        return getattr(model, "eagle_module", None)

    @staticmethod
    def check(model) -> None:
        eagle = model.eagle_config
        if not eagle.use_aux_hidden_state:
            raise NotImplementedError(
                "Exporting an EAGLE-1 draft (use_aux_hidden_state=False) is not supported; train "
                "and export an EAGLE-3 draft (use_aux_hidden_state=True)."
            )
        if not (eagle.use_input_layernorm_in_first_layer and eagle.use_last_layernorm):
            raise NotImplementedError(
                "The EAGLE-3 draft format needs use_input_layernorm_in_first_layer and "
                "use_last_layernorm."
            )
        draft = getattr(model, "eagle_module", None)
        config = None if draft is None else draft.config
        if config is not None and not (
            config.normalization == "RMSNorm"
            and not config.layernorm_zero_centered_gamma
            and config.gated_linear_unit
            and config.activation_func is F.silu
        ):
            raise NotImplementedError("Only a Llama-style draft (RMSNorm, SwiGLU) can be exported.")

    @staticmethod
    def entries(model) -> list:
        """``(outputs, module, weight, tp_dim)`` per weight; ``outputs`` maps HF names to rows."""
        draft = model.eagle_module
        entries: list = [
            ({"fc": None}, draft.fc, draft.fc.weight, None),
            ({"layers.0.input_layernorm": None}, draft.enorm, draft.enorm.weight, None),
        ]
        for i, layer in enumerate(draft.decoder.layers):
            prefix = f"layers.{i}."
            attn, mlp = layer.self_attention, layer.mlp
            # EAGLE-3's first layer normalizes the hidden states with input_layernorm and the
            # input embeddings with enorm; HF names these hidden_norm and input_layernorm.
            norm = "hidden_norm" if i == 0 else "input_layernorm"
            entries += [
                ({prefix + norm: None}, layer.input_layernorm, layer.input_layernorm.weight, None),
                (_qkv_rows(attn, prefix), attn.linear_qkv, attn.linear_qkv.weight, 0),
                ({prefix + "self_attn.o_proj": None}, attn.linear_proj, attn.linear_proj.weight, 1),
                (
                    {prefix + "post_attention_layernorm": None},
                    layer.pre_mlp_layernorm,
                    layer.pre_mlp_layernorm.weight,
                    None,
                ),
                (_gated_rows(mlp.linear_fc1, prefix), mlp.linear_fc1, mlp.linear_fc1.weight, 0),
                ({prefix + "mlp.down_proj": None}, mlp.linear_fc2, mlp.linear_fc2.weight, 1),
            ]
        final_norm = draft.decoder.final_layernorm
        entries.append(({"norm": None}, final_norm, final_norm.weight, None))
        # As EagleExporter does, a draft without its own LM head exports the base model's.
        if hasattr(draft, "eagle_output_layer"):
            head = draft.eagle_output_layer
            entries.append(({"lm_head": None}, head, head.weight, 0))
        else:
            head = model.output_layer
            # Tied to the embedding, the head may hold no weight of its own (on the first stage).
            weight = (
                model.shared_embedding_or_output_weight()
                if model.share_embeddings_and_output_weights
                else head.weight
            )
            entries.append(({"lm_head": None}, head, weight, 0))
        if hasattr(draft, "parallel_draft_heads"):
            heads = draft.parallel_draft_heads
            for i, head in enumerate(heads.medusa_heads):
                for j, layer in enumerate(head):
                    name = f"parallel_draft_heads.{i}.medusa_layers.{j}.linear"
                    entries.append(({name: None}, layer.linear, layer.linear.weight, None))
            entries.append(
                ({"parallel_draft_heads.lm_head": None}, heads.lm_head, heads.lm_head.weight, 0)
            )
        return entries

    @staticmethod
    def attentions(model) -> list:
        return [
            (f"layers.{i}.self_attn", layer.self_attention.core_attention)
            for i, layer in enumerate(model.eagle_module.decoder.layers)
        ]

    @staticmethod
    def extra_tensors(model) -> dict:
        draft = model.eagle_module
        return {"d2t": draft.d2t.detach().cpu()} if hasattr(draft, "d2t") else {}

    @staticmethod
    def config(model, dtype: torch.dtype) -> dict:
        """``llama_eagle_template_config`` filled from the Megatron draft, as EagleExporter does."""
        draft_config, eagle = model.eagle_module.config, model.eagle_config
        architecture = next(
            mode_config["config"]["eagle_architecture_config"]
            for mode, mode_config in model._modelopt_state
            if mode == "eagle"
        )
        rope_scaling = architecture.get("rope_scaling") or {}
        max_positions = architecture.get("max_position_embeddings") or model.max_sequence_length
        config: dict[str, Any] = deepcopy(llama_eagle_template_config)
        config.update(
            hidden_act="silu",
            hidden_size=draft_config.hidden_size,
            initializer_range=draft_config.init_method_std,
            intermediate_size=draft_config.ffn_hidden_size,
            max_position_embeddings=max_positions,
            num_attention_heads=draft_config.num_attention_heads,
            num_key_value_heads=draft_config.num_query_groups,
            num_hidden_layers=draft_config.num_layers,
            rms_norm_eps=draft_config.layernorm_epsilon,
            torch_dtype=str(dtype).removeprefix("torch."),
            vocab_size=eagle.vocab_size,
            draft_vocab_size=eagle.draft_vocab_size,
            rope_scaling=rope_scaling or None,
            attention_bias=draft_config.add_bias_linear or draft_config.add_qkv_bias,
            attention_dropout=draft_config.attention_dropout,
            head_dim=draft_config.kv_channels,
            mlp_bias=draft_config.add_bias_linear,
            pretraining_tp=1,
            rope_theta=architecture.get("rope_theta", rope_scaling.get("rope_theta")),
        )
        # The export-time rope override applies to drafts trained without rope scaling, as in HF.
        override = getattr(model, "eagle_export_rope_scaling", None)
        if override and (rope_scaling.get("rope_type") or rope_scaling.get("type")) == "default":
            config["rope_scaling"] = override
        config["eagle_config"].update(
            eagle_aux_hidden_state_layer_ids=sorted(eagle.eagle_aux_hidden_state_layer_ids),
            use_aux_hidden_state=eagle.use_aux_hidden_state,
            use_input_layernorm_in_first_layer=eagle.use_input_layernorm_in_first_layer,
            use_last_layernorm=eagle.use_last_layernorm,
            use_mtp_layernorm=eagle.use_mtp_layernorm,
            parallel_draft_step=eagle.parallel_draft_step,
            parallel_draft_heads_num_layers=eagle.parallel_draft_heads_num_layers,
        )
        return config


def _qkv_rows(attn: torch.nn.Module, prefix: str) -> dict[str, torch.Tensor]:
    """Rows of the gathered fused QKV weight, grouped by query group, for q / k / v."""
    config = attn.config
    heads_per_group = config.num_attention_heads // config.num_query_groups
    rows = torch.arange(config.num_query_groups * (heads_per_group + 2) * config.kv_channels).view(
        config.num_query_groups, heads_per_group + 2, config.kv_channels
    )
    return {
        prefix + "self_attn.q_proj": rows[:, :heads_per_group].reshape(-1),
        prefix + "self_attn.k_proj": rows[:, heads_per_group].reshape(-1),
        prefix + "self_attn.v_proj": rows[:, heads_per_group + 1].reshape(-1),
    }


def _gated_rows(fc1: torch.nn.Module, prefix: str) -> dict[str, torch.Tensor]:
    """Rows of the gathered gated FC1 weight, each rank's shard being [gate; up], for gate / up."""
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    rows = torch.arange(fc1.weight.shape[0] * tp_size).view(tp_size, 2, -1)
    return {
        prefix + "mlp.gate_proj": rows[:, 0].reshape(-1),
        prefix + "mlp.up_proj": rows[:, 1].reshape(-1),
    }


# Per speculative-decoding mode, the format its draft exports in.
_DRAFT_FORMATS = {"eagle": _Eagle3Draft}
