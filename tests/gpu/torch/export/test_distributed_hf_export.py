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
"""End-to-end checks on the checkpoint written by the no-gather FSDP2 distributed export.

With ``MODELOPT_FSDP2_EXPORT=nogather``, ``export_hf_checkpoint`` routes an FSDP2-sharded model under
``torch.distributed`` to ``distributed_save_hf_checkpoint``: every rank writes its own final
safetensors shards in parallel and rank 0 unions the weight index, with no full-model host-RAM
gather on rank 0. That writer reconstructs the checkpoint from per-rank pieces, so the failure modes
it can introduce are structural rather than numerical -- a key silently dropped, a rank-local shard
written where the full tensor belongs, a sidecar or the weight index never emitted. Those all
produce a checkpoint that *looks* fine (no error, plausible file sizes) but is wrong or unloadable,
so they are asserted here explicitly:

1. every source parameter survives the round trip, and nothing extra is left behind;
2. each quantized weight carries the scales its format needs;
3. every tensor has its full, unsharded shape;
4. the non-weight files are all present -- the ones the exporter writes (config, generation config,
   quant config, weight index) and the source's own (tokenizer, vocab, chat template), which the
   exporter copies over.

The dense model ties its embeddings, so the expected keys also check that the writer drops the
alias. What needs no GPU -- tensors handed in through ``extra_state_dict``, a linear left
unquantized (the ``lm_head`` every case there exports), options the path refuses -- is checked on
CPU, in ``tests/unit/torch/export/test_distributed_writer.py``.

Run with >=2 GPUs so the expert axis and the FSDP2 shard axis are both actually split.
"""

import copy
import json
import os
from functools import partial
from pathlib import Path
from unittest import mock

import pytest
import torch
from _test_utils.torch.transformers_models import (
    create_tiny_qwen3_dir,
    create_tiny_qwen3_moe_dir,
    get_tiny_llama,
)

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.export.unified_export_hf import export_hf_checkpoint
from modelopt.torch.quantization.utils import patch_fsdp_mp_dtypes
from modelopt.torch.utils.distributed import (
    DistributionPlan,
    fsdp2_wrap,
    is_fsdp2_model,
    set_distribution_plan,
)

# Small enough to force the tiny model across several shards, so the multi-file layout -- and the
# weight index that makes it loadable -- are exercised rather than collapsing to one model.safetensors.
# Not smaller: each extra shard is one more file to write for a toy model.
MAX_SHARD_SIZE = "512KB"

# The default tiny Qwen3 is too degenerate to shard: head_dim = hidden_size / num_heads = 32/16 = 2,
# so q_norm/k_norm are 2-element tensors. Split over a 4-rank world most ranks get an empty chunk and
# the DCP planner rejects the coverage outright ("invalid fill tensor-volume"), taking the whole
# worker pool down with it. Size every FSDP2-sharded axis to stay comfortably divisible instead --
# still a toy model, but one that survives a multi-rank split. Last dims are multiples of 16 so NVFP4
# block quantization is also well defined.
TINY_KWARGS = {
    "hidden_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "intermediate_size": 128,
    "max_position_embeddings": 64,
    "num_hidden_layers": 2,
}
TINY_MOE_KWARGS = {"moe_intermediate_size": 128, "num_experts": 8, "num_experts_per_tok": 2}

# Suffixes the exporter ADDS to a checkpoint; every other exported key must correspond to a
# parameter of the source model.
_SCALE_SUFFIXES = (
    "weight_scale",
    "weight_scale_2",
    "weight_scale_inv",
    "input_scale",
    "pre_quant_scale",
    "k_scale",
    "v_scale",
)

# Exported dtypes that mean "this weight was quantized" (NVFP4 packs two fp4 per uint8).
_QUANTIZED_DTYPES = {"F8_E4M3", "U8", "I8"}
_PACKED_DTYPES = {"U8"}


def _safetensors_meta(directory: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """``{tensor_name: (dtype, shape)}`` across every ``*.safetensors`` in ``directory``.

    Reads the safetensors header directly (8-byte little-endian length, then JSON) so the check
    depends only on what is on disk -- no loader, no dequantization, no GPU.
    """
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    for path in sorted(directory.glob("*.safetensors")):
        with open(path, "rb") as fh:
            header = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        for name, spec in header.items():
            if name != "__metadata__":
                out[name] = (spec["dtype"], tuple(spec["shape"]))
    return out


def _is_scale(key: str) -> bool:
    return key.endswith(_SCALE_SUFFIXES)


def _expected_weights(src: dict[str, tuple[str, tuple[int, ...]]]) -> dict[str, tuple[int, ...]]:
    """Source ``{name: shape}`` rewritten into the keys the exporter is expected to emit.

    Everything maps 1:1 except a MoE's fused 3-D expert weights, which the exporter splits into
    per-expert 2-D weights: ``experts.gate_up_proj`` ``[E, 2I, H]`` becomes ``experts.<e>.gate_proj``
    and ``experts.<e>.up_proj`` (each ``[I, H]``), and ``experts.down_proj`` ``[E, H, I]`` becomes
    ``experts.<e>.down_proj`` ``[H, I]``.
    """
    expected: dict[str, tuple[int, ...]] = {}
    for name, (_dtype, shape) in src.items():
        if name.endswith("mlp.experts.gate_up_proj"):
            prefix, experts, two_i, hidden = name[: -len("gate_up_proj")], *shape
            assert two_i % 2 == 0, f"{name}: fused gate_up dim {two_i} is not even"
            for e in range(experts):
                expected[f"{prefix}{e}.gate_proj.weight"] = (two_i // 2, hidden)
                expected[f"{prefix}{e}.up_proj.weight"] = (two_i // 2, hidden)
        elif name.endswith("mlp.experts.down_proj"):
            prefix, experts, hidden, inter = name[: -len("down_proj")], *shape
            for e in range(experts):
                expected[f"{prefix}{e}.down_proj.weight"] = (hidden, inter)
        else:
            expected[name] = shape
    return expected


def _no_gather_export():
    """Opt the FSDP2-only model into the no-gather writer, scoped to this export.

    The workers are a persistent pool, so a bare ``os.environ`` write would leak into later tests.
    """
    return mock.patch.dict(os.environ, {"MODELOPT_FSDP2_EXPORT": "nogather"})


def _ptq_and_export(rank, size, *, src_dir, export_dir, quant_cfg):
    """Load the tiny model on every rank, FSDP2-shard it, PTQ it, and export."""
    from transformers import AutoModelForCausalLM

    with patch_fsdp_mp_dtypes():
        model = AutoModelForCausalLM.from_pretrained(src_dir, dtype=torch.bfloat16).to("cuda")
        model.eval()

        fsdp2_wrap(model)
        set_distribution_plan(
            model, DistributionPlan(size, dense="fsdp")
        )  # wrapped by hand, so its plan is recorded by hand
        # The no-gather writer is chosen by the plan recorded above plus the opt-in below. It writes
        # each rank's FSDP2 shards, so check that fsdp2_wrap sharded the model: unsharded, the test
        # would not exercise it.
        assert is_fsdp2_model(model), "fsdp2_wrap did not shard the model"
        assert torch.distributed.is_initialized()
        torch.distributed.barrier()

        input_ids = torch.randint(0, model.config.vocab_size, (2, 8), device="cuda")
        mtq.quantize(model, quant_cfg, lambda m: m(input_ids))
        torch.distributed.barrier()

        with _no_gather_export():
            export_hf_checkpoint(model, export_dir=export_dir, max_shard_size=MAX_SHARD_SIZE)
        torch.distributed.barrier()


# Four PTQ + distributed-export round trips; the tests/gpu default of 120s is not enough headroom.
@pytest.mark.timeout(600)
@pytest.mark.parametrize("moe", [False, True], ids=["dense-tied", "moe"])
@pytest.mark.parametrize(
    ("quant_cfg", "algo"),
    [(mtq.FP8_DEFAULT_CFG, "FP8"), (mtq.NVFP4_DEFAULT_CFG, "NVFP4")],
    ids=["fp8", "nvfp4"],
)
def test_fsdp2_distributed_export_is_complete(dist_workers, tmp_path, moe, quant_cfg, algo):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs >=2 GPUs to shard the expert and FSDP2 axes")

    make_dir = create_tiny_qwen3_moe_dir if moe else create_tiny_qwen3_dir
    # fully_shard splits a tied parameter into per-module shards, so only the names still match:
    # the source checkpoint holds no lm_head.weight, and the writer must not write one either.
    kwargs = {**TINY_KWARGS, **(TINY_MOE_KWARGS if moe else {"tie_word_embeddings": True})}
    src_dir = Path(make_dir(tmp_path, with_tokenizer=True, **kwargs))
    export_dir = tmp_path / "export"

    # The source's non-weight files (tokenizer, vocab, chat template, ...), which the exporter must
    # copy into the export itself: nothing else writes them there.
    sidecars = {
        p.name
        for p in src_dir.iterdir()
        if p.is_file()
        and not p.name.endswith(".safetensors")
        and p.name != "model.safetensors.index.json"
    }

    dist_workers.run(
        partial(_ptq_and_export, src_dir=src_dir, export_dir=export_dir, quant_cfg=quant_cfg)
    )

    src = _safetensors_meta(src_dir)
    exported = _safetensors_meta(export_dir)
    assert exported, f"no safetensors written to {export_dir}"
    expected = _expected_weights(src)

    # ---- 1. every source parameter survives, and nothing extra is left behind ----
    missing = sorted(set(expected) - set(exported))
    assert not missing, (
        f"{len(missing)} source parameter(s) missing from the export: {missing[:10]}"
    )

    unexpected = sorted(k for k in set(exported) - set(expected) if not _is_scale(k))
    # A fused expert weight left next to the per-expert weights it was split into would show up
    # here -- the same tensor exported twice, once unquantized.
    assert not unexpected, f"{len(unexpected)} unexpected non-scale key(s): {unexpected[:10]}"

    # ---- 2. + 3. scales present, and every tensor at its full unsharded shape ----
    quantized = 0
    for name, want_shape in expected.items():
        dtype, got_shape = exported[name]
        if dtype in _QUANTIZED_DTYPES and name.endswith(".weight"):
            quantized += 1
            prefix = name[: -len(".weight")]
            assert f"{prefix}.weight_scale" in exported, f"{name}: quantized but no weight_scale"
            assert f"{prefix}.input_scale" in exported, f"{name}: quantized but no input_scale"
            if algo == "NVFP4":
                assert f"{prefix}.weight_scale_2" in exported, f"{name}: NVFP4 needs weight_scale_2"
            if dtype in _PACKED_DTYPES:
                # Two 4-bit values per byte -> the packed last dim is half the logical one.
                want_shape = (*want_shape[:-1], want_shape[-1] // 2)
        assert got_shape == want_shape, f"{name}: shape {got_shape}, expected {want_shape}"
    assert quantized > 0, f"nothing was quantized -- {algo} config did not take effect"
    if moe:
        # Every expert, not just some weight: the experts are folded on their sharded weights, and a
        # fold FSDP2 does not track is undone by its next reshard, leaving bf16 experts beside their
        # scales.
        experts = [k for k in expected if ".experts." in k and k.endswith(".weight")]
        unquantized = [k for k in experts if exported[k][0] not in _QUANTIZED_DTYPES]
        assert experts and not unquantized, f"experts exported unquantized: {unquantized[:5]}"

    # ---- 4. the non-weight files came along ----
    exported_files = {p.name for p in export_dir.iterdir() if p.is_file()}
    for required in ("config.json", "generation_config.json", "hf_quant_config.json"):
        assert required in exported_files, f"{required} missing from the export"

    # Everything the source shipped alongside its weights (tokenizer, vocab/merges, chat template,
    # special-tokens map, ...) is in the export; only the weight files are rewritten.
    lost = sorted(sidecars - exported_files)
    assert not lost, f"sidecar file(s) missing from the export: {lost}"

    # A multi-file checkpoint is unloadable without the index, so require it whenever the writer
    # emitted sharded names, and require it to describe every tensor actually on disk.
    if any(p.name.startswith("model-") for p in export_dir.glob("*.safetensors")):
        index_path = export_dir / "model.safetensors.index.json"
        assert index_path.exists(), "sharded export without model.safetensors.index.json"
        weight_map = json.loads(index_path.read_text())["weight_map"]
        assert set(weight_map) == set(exported), (
            f"index/shard mismatch: {len(set(exported) - set(weight_map))} tensor(s) unindexed, "
            f"{len(set(weight_map) - set(exported))} indexed but absent"
        )
        for key, fname in weight_map.items():
            assert (export_dir / fname).exists(), f"index points at missing shard {fname} for {key}"

    assert (
        json.loads((export_dir / "hf_quant_config.json").read_text())["quantization"]["quant_algo"]
        == algo
    )


def _save_ptq_and_export(rank, size, *, root):
    """Every rank saves, quantizes and exports its own replica of a model, as a data-parallel job."""
    # As in the main test process: its save_pretrained hook writes modelopt_state.pth.
    mto.enable_huggingface_checkpointing()
    model = get_tiny_llama().cuda()
    # save_pretrained leaves config.dtype a string, "bfloat16".
    model.save_pretrained(root / "src")
    set_distribution_plan(model, DistributionPlan(size))
    quant_cfg = mtq.update_quant_cfg_with_kv_cache_quant(
        copy.deepcopy(mtq.FP8_DEFAULT_CFG), copy.deepcopy(mtq.FP8_KV_CFG["quant_cfg"])
    )
    input_ids = torch.randint(0, model.config.vocab_size, (2, 8), device="cuda")
    mtq.quantize(model, quant_cfg, lambda m: m(input_ids))
    # A directory per rank, so a rank that edits a config.json it never wrote fails every time.
    export_dir = root / f"export_rank{rank}"
    export_hf_checkpoint(model, export_dir=export_dir, save_modelopt_state=True)
    if rank > 0:
        assert not any(export_dir.iterdir()), sorted(p.name for p in export_dir.iterdir())


def test_replicated_export_after_save_pretrained(dist_workers, tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs >=2 GPUs")
    dist_workers.run(partial(_save_ptq_and_export, root=tmp_path))

    # save_pretrained writes on rank 0 only, and so does the export.
    export_dir = tmp_path / "export_rank0"
    quantization = json.loads((export_dir / "hf_quant_config.json").read_text())["quantization"]
    assert quantization["quant_algo"] == "FP8"
    assert quantization["kv_cache_quant_algo"] == "FP8"
    assert "quantization_config" in json.loads((export_dir / "config.json").read_text())
    exported = _safetensors_meta(export_dir)
    assert exported["model.layers.0.mlp.down_proj.weight"][0] == "F8_E4M3"
    assert (export_dir / "modelopt_state.pth").exists()
