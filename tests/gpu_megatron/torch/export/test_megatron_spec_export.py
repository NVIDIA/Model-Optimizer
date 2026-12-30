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
"""export_megatron_speculative_draft writes a Megatron EAGLE-3 draft in the HF draft format."""

import json
import re
import warnings
from copy import deepcopy
from functools import partial
from unittest.mock import patch

import pytest
import torch
from _test_utils.torch.distributed.utils import bounded_collectives
from _test_utils.torch.export.unified_checkpoint import load_safetensors_dir
from _test_utils.torch.megatron.models import get_mcore_gpt_model
from _test_utils.torch.megatron.utils import (
    get_forward,
    load_distributed_checkpoint,
    save_distributed_checkpoint,
)
from _test_utils.torch.transformers_models import create_tiny_llama_dir
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

import modelopt.torch.quantization as mtq
import modelopt.torch.speculative as mtsp
from modelopt.torch.export import export_mcore_gpt_to_hf, export_megatron_speculative_draft
from modelopt.torch.export.plugins.megatron_spec_export import _Eagle3Draft
from modelopt.torch.speculative.config import eagle3_default_config
from modelopt.torch.speculative.plugins.modeling_eagle import EagleModule

VOCAB = 128
DRAFTS = {
    # A draft vocabulary mapped back to the target's by d2t, with the draft's own LM head.
    "eagle3": {"draft_vocab_size": VOCAB // 2},
    # No LM head of its own: the base model's is exported.
    "deep": {"num_hidden_layers": 2},
    "parallel_heads": {"num_hidden_layers": 2, "parallel_draft_step": 2},
}


def _gpt_model(tp=1, pp=1):
    return get_mcore_gpt_model(
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        initialize_megatron=True,
        num_layers=2,
        hidden_size=64,
        num_attention_heads=8,
        num_query_groups=2,
        ffn_hidden_size=128,
        max_sequence_length=32,
        vocab_size=VOCAB,
        normalization="RMSNorm",
        transformer_impl="modelopt",
    ).cuda()


def _eagle_model(draft, tp=1, pp=1, **overrides):
    model = _gpt_model(tp, pp)
    eagle_config = {
        **deepcopy(eagle3_default_config),
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        **DRAFTS[draft],
        **overrides,
    }
    model = mtsp.convert(model, [("eagle", {"eagle_architecture_config": eagle_config})])
    # d2t is built on the CPU, and the last stage's embedding copy at PP>1 in FP32.
    model.to("cuda", torch.bfloat16)
    if getattr(model, "eagle_module", None) is not None:
        # Same values on every data-parallel rank; fc is left uninitialized.
        torch.manual_seed(0)
        for param in model.eagle_module.parameters():
            param.data.normal_()
        if hasattr(model.eagle_module, "d2t"):
            model.eagle_module.d2t.copy_(torch.arange(model.eagle_module.d2t.numel()))
    return model


def _old_export_name(key):
    """The old exporter's ``midlayer.*`` name in the HF draft format."""
    key = re.sub(r"^midlayer\.(\d+\.)?", lambda m: f"layers.{m.group(1) or '0.'}", key)
    # It names a deep layer's input norm hidden_norm, which HF EAGLE gives the first layer only.
    return re.sub(r"^layers\.([1-9]\d*)\.hidden_norm", r"layers.\1.input_layernorm", key)


def _export_both(model_dir, tmp_path, draft, quant_cfg, rank, size):
    # Set from the base model's HF config at conversion, as the HF path does.
    model = _eagle_model(draft, max_position_embeddings=64)
    if quant_cfg:
        config = getattr(mtq, quant_cfg)
        if quant_cfg == "FP8_DEFAULT_CFG":
            # The old exporter writes no KV-cache scales for the draft; compared separately.
            kv_cfg = mtq.FP8_KV_CFG["quant_cfg"]
            config = mtq.utils.update_quant_cfg_with_kv_cache_quant(config, kv_cfg)
        mtq.quantize(model, config, get_forward(model))
    export_megatron_speculative_draft(model, tmp_path / "new")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        export_mcore_gpt_to_hf(
            model, model_dir, export_extra_modules=True, export_dir=str(tmp_path / "old")
        )


@pytest.mark.parametrize(
    ("draft", "quant_cfg"),
    [
        ("eagle3", None),
        ("eagle3", "FP8_DEFAULT_CFG"),
        ("eagle3", "NVFP4_DEFAULT_CFG"),
        ("deep", None),
        ("parallel_heads", None),
    ],
)
def test_matches_megatron_exporter(dist_workers_size_1, tmp_path, draft, quant_cfg):
    """The tensors and deployment config of the deprecated exporter's draft, in the HF names."""
    model_dir = create_tiny_llama_dir(
        tmp_path,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        vocab_size=VOCAB,
        # Unlike the Megatron model's max_sequence_length, which the export falls back to.
        max_position_embeddings=64,
    )
    dist_workers_size_1.run(partial(_export_both, model_dir, tmp_path, draft, quant_cfg))

    new = load_safetensors_dir(tmp_path / "new")
    old = {_old_export_name(k): v for k, v in load_safetensors_dir(tmp_path / "old").items()}
    if quant_cfg == "FP8_DEFAULT_CFG":
        kv_scales = {k: new.pop(k) for k in [k for k in new if k.endswith(("k_scale", "v_scale"))]}
        assert kv_scales.keys() == {
            "layers.0.self_attn.k_proj.k_scale",
            "layers.0.self_attn.v_proj.v_scale",
        }
    if "lm_head.weight" not in old:
        assert draft != "eagle3"
        assert new.pop("lm_head.weight").shape == (VOCAB, 64)
    assert new.keys() == old.keys(), new.keys() ^ old.keys()
    if quant_cfg:
        assert any(k.endswith("weight_scale") for k in new)
    for key, value in new.items():
        assert value.dtype == old[key].dtype, key
        assert torch.equal(value, old[key].view(value.shape)), key

    new_config = json.loads((tmp_path / "new" / "config.json").read_text())
    old_config = json.loads((tmp_path / "old" / "config.json").read_text())
    assert new_config["architectures"] == ["LlamaForCausalLMEagle3"]
    for field in (
        "hidden_act",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_hidden_layers",
        "head_dim",
        "max_position_embeddings",
        "vocab_size",
        "draft_vocab_size",
        "eagle_config",
    ):
        assert new_config[field] == old_config[field], field
    if quant_cfg:
        quant_algo = {"FP8_DEFAULT_CFG": "FP8", "NVFP4_DEFAULT_CFG": "NVFP4"}[quant_cfg]
        assert new_config["quantization_config"]["quant_algo"] == quant_algo
        hf_quant_config = json.loads((tmp_path / "new" / "hf_quant_config.json").read_text())
        assert hf_quant_config["quantization"]["quant_algo"] == quant_algo
        if quant_cfg == "FP8_DEFAULT_CFG":
            assert hf_quant_config["quantization"]["kv_cache_quant_algo"] == "FP8"
    else:
        assert "quantization_config" not in new_config
    if quant_cfg is None and draft != "parallel_heads":
        # It loads into ModelOpt's HF EAGLE-3 draft, as a draft trained in HF exports.
        hf_config = LlamaConfig(**{**new_config, **new_config["eagle_config"]}, has_lm_head=True)
        draft_module = EagleModule(hf_config, LlamaDecoderLayer)
        draft_module.load_state_dict(load_safetensors_dir(tmp_path / "new"), strict=True)


def _export_sharded(tmp_path, tp, pp, quant_cfg, rank, size):
    model = _eagle_model("parallel_heads", tp=tp, pp=pp)
    checkpoint = tmp_path / "checkpoint"
    if tp == pp == 1:
        checkpoint.mkdir(exist_ok=True)
        save_distributed_checkpoint(checkpoint, model)
    else:
        load_distributed_checkpoint(checkpoint, model)
    if quant_cfg:
        # Weight-only, so the scales don't depend on the parallelism of a calibration forward. A
        # Megatron checkpoint can't hold quantizers of the parallel heads' plain nn.Linear layers.
        quant_cfg = deepcopy(getattr(mtq, quant_cfg))
        quant_cfg["quant_cfg"].append({"quantizer_name": "*parallel_draft_heads*", "enable": False})
        mtq.quantize(model, quant_cfg)
    export_megatron_speculative_draft(model, tmp_path / f"tp{tp}_pp{pp}")


@pytest.mark.parametrize("quant_cfg", [None, "W4A16_NVFP4_CFG"])
def test_tensor_and_pipeline_parallel_export_matches(dist_workers_size_2, tmp_path, quant_cfg):
    """TP=2 and PP=2 exports equal the TP=1 one (two data-parallel ranks, one writing)."""
    for tp, pp in ((1, 1), (2, 1), (1, 2)):
        dist_workers_size_2.run(partial(_export_sharded, tmp_path, tp, pp, quant_cfg))
    reference = load_safetensors_dir(tmp_path / "tp1_pp1")
    reference_config = (tmp_path / "tp1_pp1" / "config.json").read_text()
    for name in ("tp2_pp1", "tp1_pp2"):
        exported = load_safetensors_dir(tmp_path / name)
        assert exported.keys() == reference.keys()
        for key, value in exported.items():
            assert torch.equal(value, reference[key]), (name, key)
        assert (tmp_path / name / "config.json").read_text() == reference_config


def _export_twice(tmp_path, rank, size):
    export_dir = tmp_path / "draft"
    model = _eagle_model("deep")
    # The draft only: the base model's LM head, which the draft exports, stays unconverted.
    mtq.quantize(model.eagle_module, mtq.W4A16_NVFP4_CFG)
    export_megatron_speculative_draft(model, export_dir)
    config = json.loads((export_dir / "config.json").read_text())
    assert "lm_head" in config["quantization_config"]["ignore"]  # described as written
    assert (export_dir / "hf_quant_config.json").exists()
    # As if a sharded checkpoint were there before.
    (export_dir / "model-00001-of-00002.safetensors").write_bytes(b"")
    (export_dir / "model.safetensors.index.json").write_text("{}")
    mtq.disable_quantizer(model, "*")
    export_megatron_speculative_draft(model, export_dir)


def test_export_replaces_an_earlier_one(dist_workers_size_1, tmp_path):
    """A draft-only quantized export describes the base LM head; a BF16 one replaces it."""
    dist_workers_size_1.run(partial(_export_twice, tmp_path))
    export_dir = tmp_path / "draft"
    assert sorted(p.name for p in export_dir.iterdir()) == ["config.json", "model.safetensors"]
    assert "quantization_config" not in json.loads((export_dir / "config.json").read_text())


def _refuse(tmp_path, case, rank, size):
    error = NotImplementedError
    if case == "medusa":
        medusa_config = {"medusa_num_heads": 1, "medusa_num_layers": 1}
        model = mtsp.convert(_gpt_model(pp=size), [("medusa", medusa_config)])
    elif case == "eagle1":
        model = _eagle_model("eagle3", pp=size, use_aux_hidden_state=False)
    elif case == "rotated_kv":
        model = _eagle_model("eagle3", pp=size)
        kv_cfg = mtq.NVFP4_KV_ROTATE_CFG["quant_cfg"]
        mtq.quantize(
            model, mtq.utils.update_quant_cfg_with_kv_cache_quant(mtq.W4A16_NVFP4_CFG, kv_cfg)
        )
        error = RuntimeError if model.eagle_module is None else NotImplementedError
    elif case == "activation_only":
        model = _eagle_model("eagle3", pp=size)
        mtq.quantize(model, mtq.FP8_DEFAULT_CFG)
        mtq.disable_quantizer(model, "*weight_quantizer")
        error = RuntimeError if model.eagle_module is None else NotImplementedError
    elif case == "write_error":
        model = _eagle_model("eagle3", pp=size)
        error = RuntimeError if model.eagle_module is None else ValueError
    else:
        model = _eagle_model("eagle3", pp=size)
        mtq.quantize(model, mtq.W4A16_NVFP4_CFG)
        # On the last stage only, which alone holds the draft.
        if getattr(model, "eagle_module", None) is not None:
            fc1 = model.eagle_module.decoder.layers[0].mlp.linear_fc1
            fc1.input_quantizer.pre_quant_scale = torch.ones(fc1.weight.shape[1], device="cuda")
        error = RuntimeError if model.eagle_module is None else NotImplementedError
    match = {
        "medusa": r"supports \['eagle'\]",
        "eagle1": "EAGLE-1",
        "write_error": "no d2t",
        "rotated_kv": "rotated",
        "activation_only": "without weight quantization",
    }.get(case, "pre_quant_scale")
    with (
        bounded_collectives(seconds=60),
        # The writing rank fails after the gathers, which the other stage doesn't join.
        patch.object(_Eagle3Draft, "extra_tensors", side_effect=ValueError("no d2t")),
        pytest.raises(error, match=match),
    ):
        export_megatron_speculative_draft(model, tmp_path / "draft")
    assert not (tmp_path / "draft").exists()


@pytest.mark.parametrize(
    "case", ["medusa", "eagle1", "pre_quant_scale", "rotated_kv", "activation_only", "write_error"]
)
def test_refuses_on_every_rank(dist_workers_size_2, tmp_path, case):
    """Every pipeline stage raises, also one holding no draft, and nothing is written."""
    dist_workers_size_2.run(partial(_refuse, tmp_path, case))
