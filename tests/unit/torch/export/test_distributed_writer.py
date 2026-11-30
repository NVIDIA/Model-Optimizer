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

"""The no-gather FSDP2 HF checkpoint writer (``modelopt.torch.export.distributed_writer``) on CPU.

The writer moves every tensor to exactly one owner rank and writes it from there, so what it can
get wrong is structural: a tensor missing, duplicated, mis-assembled from its shards, renamed, or
left out of the weight index. The helpers are tested directly; the writer itself runs end to end on
a gloo process group -- one rank in process, two spawned ranks where shards actually travel -- and
the written checkpoint is reloaded and compared with the source checkpoint or with what the
single-process export writes for the same model.
"""

import contextlib
import copy
import json
import math
import os
import re
import types
from datetime import timedelta
from functools import partial
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from _test_utils.torch.distributed.utils import bounded_collectives
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard
from torch.multiprocessing.reductions import StorageWeakRef

pytest.importorskip("safetensors")
pytest.importorskip("transformers")
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, LlamaConfig, MixtralConfig, Qwen2MoeConfig
from transformers.core_model_loading import Chunk, WeightConverter
from transformers.models.mixtral.modeling_mixtral import MixtralRMSNorm

import modelopt.torch.quantization as mtq
from modelopt.torch.export import distributed_writer
from modelopt.torch.export.distributed_writer import (
    _even_bins,
    _is_full_world_shard0,
    _materialize_owned,
    _merge_groups,
    _nbytes,
    _revert_whole_sd,
    _write_even_shards,
    distributed_save_hf_checkpoint,
)
from modelopt.torch.export.quant_aware_conversion import revert_weight_conversion_quant_aware
from modelopt.torch.export.unified_export_hf import (
    _export_transformers_checkpoint,
    _process_quantized_modules,
    export_hf_checkpoint,
)
from modelopt.torch.utils.distributed import DistributionPlan, ParallelState, set_distribution_plan
from modelopt.torch.utils.plugins.model_load_utils import _record_ep_replicas

_WRITER = "modelopt.torch.export.distributed_writer"


def _write(model, export_dir, **kwargs):
    distributed_save_hf_checkpoint(
        model, export_dir, maxbound=448, kv_cache_format=None, max_shard_size="8KB", **kwargs
    )


def _nogather_export(model, export_dir, knob="nogather", **kwargs):
    with mock.patch.dict(os.environ, {"MODELOPT_FSDP2_EXPORT": knob}):
        export_hf_checkpoint(
            model, dtype=torch.bfloat16, export_dir=export_dir, max_shard_size="16KB", **kwargs
        )


def _raw_bytes(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def _assert_byte_identical(got, want):
    assert set(got) == set(want), (sorted(set(want) - set(got)), sorted(set(got) - set(want)))
    for key, ref in want.items():
        assert got[key].dtype == ref.dtype, key
        assert got[key].shape == ref.shape, key
        assert torch.equal(_raw_bytes(got[key]), _raw_bytes(ref.cpu())), key


def _load_checkpoint(export_dir):
    """Every tensor the index names, read from the shard the index names for it."""
    index = json.loads((export_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    shards = sorted(p.name for p in export_dir.glob("model*.safetensors"))
    assert set(weight_map.values()) == set(shards), "index and shard files disagree"
    tensors = {}
    for shard in shards:
        loaded = load_file(str(export_dir / shard))
        assert {k for k, f in weight_map.items() if f == shard} == set(loaded), shard
        tensors.update(loaded)
    assert index["metadata"]["total_size"] == sum(_nbytes(t) for t in tensors.values())
    return tensors


def _save(config, path):
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).save_pretrained(path)
    return path


def _load(path):
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()


def _mixtral_config(**overrides):
    """A tiny Mixtral: fused experts in memory, per-expert ``block_sparse_moe`` names on the hub."""
    kwargs = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 32,
        **overrides,
    }
    return MixtralConfig(**kwargs)


def _llama_config():
    # 63 vocab rows: the embedding and lm_head shard unevenly over two ranks.
    return LlamaConfig(
        vocab_size=63,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )


def _qwen2_moe_config():
    """A tiny Qwen2-MoE: four fused experts and a shared expert in one decoder layer."""
    return Qwen2MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=32,
    )


def _fsdp2_shard(model, mesh, wrap_root=True):
    """Shard each decoder layer, and the root too unless ``wrap_root`` is off (as expert parallelism
    leaves it, sharding only the dense layers), and record that the model is FSDP2-sharded."""
    for layer in model.model.layers:
        fully_shard(layer, mesh=mesh)
    if wrap_root:
        fully_shard(model, mesh=mesh)
    set_distribution_plan(model, DistributionPlan(mesh.size(), dense="fsdp"))
    return model


def test_an_expert_parallel_plan_needs_its_experts_expert_parallel_group(
    gloo_world_of_one, tmp_path
):
    """Without the group the writer could not offset each EP rank's experts, and every rank would
    write experts 0..n-1 over the others'."""
    model = _load(_save(_llama_config(), tmp_path / "src"))
    set_distribution_plan(model, DistributionPlan(2, ep_size=2))

    with pytest.raises(RuntimeError, match="no routed expert carries its expert-parallel group"):
        _write(model, tmp_path / "export")


def _expert_parallel_groups_job(rank, world_size, tmp_dir):
    for name, data_parallel_group, refused in (
        # Left at its default, the data-parallel group is the whole world.
        ("default-data-parallel-group", None, True),
        # The plan's single replica leaves the experts' data-parallel group unused.
        ("unused-data-parallel-group", -1, False),
    ):
        model = _load(tmp_dir / "src")
        set_distribution_plan(model, DistributionPlan(world_size, ep_size=world_size))
        model.model.layers[0].mlp._parallel_state = ParallelState(
            data_parallel_group=data_parallel_group, expert_model_parallel_group=dist.group.WORLD
        )
        try:
            with bounded_collectives():
                _write(model, tmp_dir / name)
        except RuntimeError as error:
            raised = str(error)
        else:
            raised = "no error"
        assert ("ep_size=2 and edp=1" in raised) if refused else raised == "no error", raised


def test_an_expert_parallel_export_checks_its_experts_groups_against_the_plan(
    cpu_dist_workers, tmp_path
):
    """Each rank's expert coordinates come from the routed experts' groups. Taken as the replica
    index, a data-parallel group left at its default, the whole world, would leave every rank but
    rank 0 out of the expert write with no error, so every rank refuses it; the plan's own groups
    pass."""
    _save(_llama_config(), tmp_path / "src")
    cpu_dist_workers.run(_expert_parallel_groups_job, tmp_dir=tmp_path)


def _coordinate(rank, size):
    """A group as the writer reads it: this rank's index in a group of ``size``."""
    return types.SimpleNamespace(
        rank=lambda: rank, world_size=lambda: size, is_initialized=lambda: True
    )


def _expert_replicas_job(rank, world_size, tmp_dir):
    # The four ranks of an (edp=2, ep=2) plan, two per export: each rank keeps its own EP
    # coordinate, first in the replica that writes the experts, then in the one that skips them.
    # The run has two ranks, so the writer is handed the four-rank plan rather than reading the one
    # recorded on the model, which must match the run.
    plan = DistributionPlan(4, ep_size=2)
    written = {}
    for replica in (0, 1):
        model = _load(tmp_dir / "src")  # this EP rank's 2 of the 4 experts
        model.config.num_local_experts = 4
        set_distribution_plan(model, DistributionPlan(world_size, ep_size=world_size))
        state = ParallelState()
        state.expert_model_parallel_group = _coordinate(rank, 2)
        state.data_parallel_group = _coordinate(replica, 2)
        for layer in model.model.layers:
            layer.mlp.experts._parallel_state = state
        keys = []

        def record(local_sd, *args, original=distributed_writer._write_even_shards, **kwargs):
            keys.append(set(local_sd))
            return original(local_sd, *args, **kwargs)

        with (
            mock.patch.object(distributed_writer, "distribution_plan", return_value=plan),
            mock.patch.object(distributed_writer, "_write_even_shards", record),
            bounded_collectives(),
        ):
            _write(model, tmp_dir / f"replica{replica}")
        written[replica] = [None] * world_size
        dist.all_gather_object(written[replica], keys[0])

    expert = re.compile(r"\.experts\.(\d+)\.")
    # The second replica's ranks write no expert, but still write the dense tensors they own.
    for keys in written[1]:
        assert keys and not any(expert.search(k) for k in keys), sorted(keys)
    dense = {k for keys in written[0] for k in keys if not expert.search(k)}
    assert set().union(*written[1]) == dense
    # The first replica writes every one of the four experts, each once, between its EP ranks.
    expert_keys = [k for keys in written[0] for k in keys if expert.search(k)]
    assert len(expert_keys) == len(set(expert_keys)), "an expert written twice"
    indices = {}
    for key in expert_keys:
        indices.setdefault(expert.sub(".experts.#.", key), []).append(
            int(expert.search(key).group(1))
        )
    assert indices and all(sorted(i) == [0, 1, 2, 3] for i in indices.values()), indices


def test_only_the_first_expert_replica_writes_the_experts(cpu_dist_workers, tmp_path):
    """Experts replicated across expert-data-parallel groups are written by the first replica
    alone, each once; the other replica's ranks write only the dense tensors they own. Two gloo
    ranks play the four ranks of an (edp=2, ep=2) plan, one replica per export."""
    _save(_mixtral_config(num_local_experts=2), tmp_path / "src")
    cpu_dist_workers.run(_expert_replicas_job, tmp_dir=tmp_path)


def _replicated(name):
    """A plan replicating the experts' ``name``, as Muse Spark's does its post-expert norm."""
    return {
        "layers.*.mlp.experts": "moe_tp_experts",
        f"layers.*.mlp.experts.{name}": "replicated_with_grad_allreduce",
    }


def _definition(model, name, make):
    """Builds ``model``'s definition on the meta device, each layer's experts given ``make()``."""

    def build():
        with torch.device("meta"):
            definition = AutoModelForCausalLM.from_config(copy.deepcopy(model.config))
            for layer in definition.model.layers:
                setattr(layer.mlp.experts, name, make())
        return definition

    return build


def _norm(weight):
    """A native transformers norm holding ``weight``, as a load may leave it."""
    norm = MixtralRMSNorm(16)
    norm.weight = torch.nn.Parameter(weight)
    return norm


class _LocalShard(torch.nn.Module):
    """Custom code that sizes its buffer by the world size: 8 of 16 elements on each of 2 ranks."""

    def __init__(self):
        super().__init__()
        self.register_buffer("local_bias", torch.zeros(16 // dist.get_world_size()))


class _Wrapper(torch.nn.Module):
    """Custom code holding a transformers model."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner


class _ShardedNorm(torch.nn.Module):
    """Custom code that builds a native norm sized by the world size: 8 of 16 elements on 2 ranks."""

    def __init__(self):
        super().__init__()
        self.norm = MixtralRMSNorm(16 // dist.get_world_size())
        self.norm.weight.data.zero_()


def _expert_numbers_job(rank, world_size, tmp_dir, count_known):
    # Each fused expert weight a DTensor over every expert, as transformers' expert-parallel load
    # leaves it from 5.16, with each rank its own expert-parallel coordinate.
    model = _load(tmp_dir / "src")
    norms = []
    for i, layer in enumerate(model.model.layers):
        # A post-expert norm (transformers 5.20+), replicated whole on every rank.
        layer.mlp.experts.post_expert_norm = MixtralRMSNorm(32)
        with torch.no_grad():
            layer.mlp.experts.post_expert_norm.weight.copy_(torch.arange(32) + 100.0 * i)
        norms.append(layer.mlp.experts.post_expert_norm)
    # As the expert-parallel load records the norm it replicated, before any FSDP2 sharding. The
    # detach while sharding stands in for _fsdp2_shard_dense's ignored_params.
    build = _definition(model, "post_expert_norm", lambda: MixtralRMSNorm(32))
    _record_ep_replicas(model, _replicated("post_expert_norm"), build)
    for layer in model.model.layers:
        del layer.mlp.experts.post_expert_norm
    model = _fsdp2_shard(model, init_device_mesh("cpu", (world_size,)))
    state = ParallelState()
    state.expert_model_parallel_group = _coordinate(rank, world_size)
    state.data_parallel_group = _coordinate(0, 1)
    for layer, norm in zip(model.model.layers, norms):
        layer.mlp.experts._parallel_state = state
        layer.mlp.experts.post_expert_norm = norm
    export = tmp_dir / f"export-{count_known}"
    refused = None
    with (
        mock.patch.object(
            distributed_writer,
            "distribution_plan",
            return_value=DistributionPlan(world_size, ep_size=world_size),
        ),
        mock.patch.object(
            distributed_writer,
            "_num_experts_from_config",
            return_value=model.config.num_local_experts if count_known else 0,
        ),
        bounded_collectives(),
    ):
        # Not pytest.raises: when nothing is raised it fails with a BaseException, which would take
        # the shared worker down instead of failing this test alone.
        try:
            _write(model, export)
        except RuntimeError as e:
            refused = str(e)
    if count_known:
        assert refused is None, refused
        expert = re.compile(r"\.experts\.(\d+)\.")
        found = {int(m.group(1)) for k in _load_checkpoint(export) if (m := expert.search(k))}
        assert found == set(range(model.config.num_local_experts)), found
        norms = {k: v for k, v in _load_checkpoint(export).items() if "post_expert_norm" in k}
        layers = {k.split(".layers.")[1].split(".")[0]: k for k in norms}
        assert sorted(layers) == ["0", "1"] and all(
            k.endswith(".experts.post_expert_norm.weight") for k in norms
        ), sorted(norms)
        for i, key in layers.items():
            torch.testing.assert_close(norms[key], torch.arange(32.0) + 100.0 * int(i))
    else:
        assert refused is not None and "would write experts" in refused, refused
        assert not list(export.glob("*.safetensors"))


def _sliced_bias_job(rank, world_size, tmp_dir, case):
    # Each rank holds its own two of the four experts as plain tensors, as an expert-parallel load
    # leaves them before transformers 5.16, and a fused bias over those two: a slice of the same
    # shape on every rank. Or a submodule's 8-of-16-element slice, the same bytes on every rank:
    # with only a plan entry; of a custom class whose definition declares the slice; of a native
    # norm a custom parent sizes so; already sliced when the load records, against its 16-element
    # definition; or sliced after the load recorded it whole. Or a whole native norm under a custom
    # root, or with no definition to check it against. Or a submodule's tensor the load recorded
    # whole that differs by rank.
    model = _load(tmp_dir / "src")
    model.config.num_local_experts = 4
    set_distribution_plan(model, DistributionPlan(world_size, ep_size=world_size))
    state = ParallelState()
    state.expert_model_parallel_group = _coordinate(rank, world_size)
    state.data_parallel_group = _coordinate(0, 1)
    for layer in model.model.layers:
        layer.mlp.experts._parallel_state = state
        if case == "fused-bias":
            layer.mlp.experts.register_buffer("gate_up_proj_bias", torch.full((2, 64), float(rank)))
        elif case == "custom-shard":
            layer.mlp.experts.extra = _LocalShard()
        elif case == "native-sized-by-parent":
            layer.mlp.experts.extra = _ShardedNorm()
        elif case == "sliced-at-load":
            layer.mlp.experts.extra = _norm(torch.zeros(8))  # this rank's half
        else:
            whole = torch.full((16,), float(rank)) if case == "replica-differs" else torch.zeros(16)
            layer.mlp.experts.extra = _norm(whole)
    if case == "plan-only":
        model.ep_plan = {
            **(getattr(model, "ep_plan", None) or {}),
            "model.layers.*.mlp.experts.extra": "replicated_with_grad_allreduce",
        }
    elif case == "native-sized-by-parent":
        build = _definition(model, "extra", _ShardedNorm)
        _record_ep_replicas(model, _replicated("extra.norm"), build)
    elif case == "custom-root":
        build = _definition(model, "extra", lambda: MixtralRMSNorm(16))
        # The load names the foreign class on rank 0, so a remote-code model learns at load.
        warns = pytest.warns(UserWarning, match="_Wrapper")
        with warns if rank == 0 else contextlib.nullcontext():
            _record_ep_replicas(_Wrapper(model), _replicated("extra"), lambda: _Wrapper(build()))
    elif case == "no-definition":

        def build():
            raise RuntimeError("does not build on the meta device")

        with pytest.warns(UserWarning, match="does not build"):
            _record_ep_replicas(model, _replicated("extra"), build)
    elif case != "fused-bias":
        make = _LocalShard if case == "custom-shard" else lambda: MixtralRMSNorm(16)
        build = _definition(model, "extra", make)
        _record_ep_replicas(model, _replicated("extra"), build)
    if case in ("plan-only", "sliced-since-load"):
        for layer in model.model.layers:
            layer.mlp.experts.extra.weight = torch.nn.Parameter(torch.zeros(8))  # this rank's half
    refused = None
    with bounded_collectives():
        # Not pytest.raises: when nothing is raised it fails with a BaseException, which would take
        # the shared worker down instead of failing this test alone.
        try:
            _write(model, tmp_dir / "export")
        except RuntimeError as e:
            refused = str(e)
    name = {
        "fused-bias": "gate_up_proj_bias",
        "custom-shard": "extra.local_bias",
        "native-sized-by-parent": "extra.norm.weight",
    }.get(case, "extra.weight")
    assert refused is not None and name in refused, refused
    assert not list((tmp_dir / "export").glob("*.safetensors"))


@pytest.mark.parametrize(
    "case",
    [
        "fused-bias",
        "plan-only",
        "custom-shard",
        "native-sized-by-parent",
        "custom-root",
        "no-definition",
        "sliced-at-load",
        "sliced-since-load",
        "replica-differs",
    ],
)
def test_an_expert_parallel_export_refuses_a_sliced_tensor_beside_the_experts(
    cpu_dist_workers, tmp_path, case
):
    """A fused bias under expert parallelism is each rank's own slice, the same shape on every rank,
    which the writer does not split by expert: refused on every rank rather than written from one
    rank alone. So is a submodule's tensor the expert-parallel load did not record as a whole
    replica, even when a plan entry styles it so and every rank holds the same bytes; one of a class
    outside transformers, or of a native norm a parent or root outside transformers builds, even at
    its own definition's shape; one whose definition cannot be built; one the load left short of the shape
    the model's definition gives it; one no longer at the shape the load
    recorded; and one the load recorded that the ranks hold different copies of. A post-expert
    norm the load recorded is written once (:func:`test_the_ranks_write_every_expert_number_once`)."""
    _save(_mixtral_config(num_local_experts=2), tmp_path / "src")
    cpu_dist_workers.run(_sliced_bias_job, tmp_dir=tmp_path, case=case)


@pytest.mark.parametrize("count_known", [True, False], ids=["count-known", "count-unknown"])
def test_the_ranks_write_every_expert_number_once(cpu_dist_workers, tmp_path, count_known):
    """Each rank's experts get their global numbers, and the ranks between them write 0..E-1 once
    each, and a post-expert norm under the experts once, whole. Without the config's expert count,
    the split takes a weight over every expert for its group's slice and would shift rank 1's
    experts past the end: refused on every rank before anything is written."""
    _save(_mixtral_config(), tmp_path / "src")
    cpu_dist_workers.run(_expert_numbers_job, tmp_dir=tmp_path, count_known=count_known)


# FP8 weights, with an FP8 KV cache in layer 0 and an NVFP4 one in layer 1: a mixed-precision KV
# cache, whose per-layer formats the export reads from the quantization config.
_FP8_MIXED_KV_CFG = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
_FP8_MIXED_KV_CFG["quant_cfg"] += [
    {
        "quantizer_name": "*layers.0.*[kv]_bmm_quantizer",
        "cfg": {"num_bits": (4, 3), "axis": None},
        "enable": True,
    },
    {
        "quantizer_name": "*layers.1.*[kv]_bmm_quantizer",
        "cfg": {
            "num_bits": (2, 1),
            "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
            "axis": None,
        },
        "enable": True,
    },
]


def _quantize_with_reference(model, quant_cfg):
    """Quantize ``model`` and return what the single-process export writes for a copy of it."""
    torch.manual_seed(1)
    batch = torch.randint(0, model.config.vocab_size, (2, 8))
    mtq.quantize(model, quant_cfg, lambda m: m(batch))
    ref = copy.deepcopy(model)
    want, _ = _export_transformers_checkpoint(ref, torch.bfloat16)
    want = revert_weight_conversion_quant_aware(ref, dict(want))
    assert any(v.dtype in (torch.float8_e4m3fn, torch.uint8) for v in want.values())
    return want


# ------------------------------------------------------------------ pure helpers


@pytest.mark.parametrize(
    ("sizes", "n", "file_sizes"),
    [
        # max_shard_size is a bound, not a target: two files of 8 rather than 10 + 6.
        ({"a": 4, "b": 3, "c": 3, "d": 2, "e": 2, "f": 2}, 2, [8, 8]),
        # One file per tensor once no two fit together.
        ({"a": 6, "b": 6, "c": 6}, 1, [6, 6, 6]),
        # A tensor over the bound gets a file of its own, and the rest still share one.
        ({"big": 100, "a": 1, "b": 1, "c": 1}, 1, [3, 100]),
        # Never an empty file, asked for more files than tensors or for none.
        ({"a": 1, "b": 1}, 5, [1, 1]),
        ({}, 3, []),
    ],
    ids=["balanced", "grows", "oversized", "more-files-than-tensors", "nothing"],
)
def test_even_bins_balances_the_files_within_the_bound(sizes, n, file_sizes):
    bins = _even_bins(list(sizes), sizes, n, 10)

    assert sorted(sum(sizes[k] for k in b) for b in bins) == file_sizes


def test_nbytes_counts_the_global_size_of_a_dtensor(gloo_world_of_one):
    # This rank holds 2 of 6 rows; every rank must agree on the size, so all 6 count.
    shard = DTensor.from_local(
        torch.zeros(2, 4),
        gloo_world_of_one,
        [Shard(0)],
        run_check=False,
        shape=torch.Size([6, 4]),
        stride=(4, 1),
    )
    assert _nbytes(shard) == 6 * 4 * 4


def test_is_full_world_shard0_answers_from_the_mesh_memo(gloo_world_of_one):
    tensor = distribute_tensor(torch.zeros(4, 3), gloo_world_of_one, [Shard(0)])

    memo = {}
    assert _is_full_world_shard0(tensor, 1, memo) is True
    assert memo == {id(gloo_world_of_one): True}
    # A cached answer is used as is: the mesh is not read back again.
    assert _is_full_world_shard0(tensor, 1, {id(gloo_world_of_one): False}) is False


def _padded_shard(mesh):
    """This rank's 2 rows of a 3-row tensor: a padded local chunk, which would concatenate wrong."""
    return DTensor.from_local(
        torch.zeros(2, 4),
        mesh,
        [Shard(0)],
        run_check=False,
        shape=torch.Size([3, 4]),
        stride=(4, 1),
    )


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (
            lambda mesh: distribute_tensor(torch.zeros(4, 4), mesh, [Shard(1)]),
            "cannot materialize",
        ),
        # A dim-0 shard over a 2-D mesh; a smaller mesh is a two-rank case below.
        (
            lambda mesh: distribute_tensor(
                torch.zeros(4, 3), init_device_mesh("cpu", (1, 1)), [Shard(0), Replicate()]
            ),
            "cannot materialize",
        ),
        (_padded_shard, "do not tile their global shape"),
        # Its shards interleave, so joining them in rank order would permute the rows.
        (
            lambda mesh: DTensor.from_local(
                torch.zeros(4, 3),
                mesh,
                [_StridedShard(0, split_factor=2)],
                run_check=False,
                shape=torch.Size([4, 3]),
                stride=(3, 1),
            ),
            "cannot materialize",
        ),
        # Empty, so there is nothing to assemble, but in a layout it would refuse a non-empty one in.
        (
            lambda mesh: distribute_tensor(torch.zeros(0, 4), mesh, [Shard(1)]),
            "cannot materialize",
        ),
    ],
    ids=["shard1", "2d-mesh", "padded", "strided-shard0", "empty-shard1"],
)
def test_materialize_owned_rejects_a_tensor_it_cannot_assemble(gloo_world_of_one, build, match):
    """Refused before anything moves, rather than assembled wrong."""
    with pytest.raises(RuntimeError, match=match):
        _materialize_owned({"w": build(gloo_world_of_one)}, set(), 0, 1)


# A whole tensor rank 1 holds unlike rank 0: the ranks would assign owners by different sizes, or at
# an equal size write the owner's version of it.
_PLAIN_DISAGREEMENTS = {
    "size": lambda rank: torch.zeros(2, dtype=torch.float32 if rank == 0 else torch.bfloat16),
    "same-size-dtype": lambda rank: torch.zeros(
        2, dtype=torch.float32 if rank == 0 else torch.int32
    ),
    "same-size-shape": lambda rank: torch.zeros((2, 4) if rank == 0 else (4, 2)),
    "empty-shape": lambda rank: torch.zeros((0, 4) if rank == 0 else (0, 2)),
}


def _refusing_materialize_job(rank, world_size, case):
    if case == "smaller-mesh":
        # A dim-0 shard over a mesh smaller than the world: each rank's own 1-rank sub-mesh.
        sub = init_device_mesh("cpu", (world_size, 1), mesh_dim_names=("dp", "sub"))["sub"]
        w = distribute_tensor(torch.zeros(4, 3), sub, [Shard(0)])
    elif case in _PLAIN_DISAGREEMENTS:
        w = _PLAIN_DISAGREEMENTS[case](rank)
    elif case == "grouping":
        # Only rank 1 keeps w with another key: the ranks would assign owners by different units.
        w = torch.zeros(2)
    else:
        mesh = init_device_mesh("cpu", (world_size,))
        if case == "placement":
            # Only rank 1 holds a placement the export cannot materialize.
            local, placement = (
                (torch.zeros(2, 4), Shard(0)) if rank == 0 else (torch.zeros(4, 2), Shard(1))
            )
            gshape = (4, 4)
        elif case == "dtype":
            # Rank 1 cast its shard: the transfer's byte counts would not match.
            dtype = torch.float32 if rank == 0 else torch.bfloat16
            local, placement, gshape = torch.zeros(2, 4, dtype=dtype), Shard(0), (4, 4)
        elif case == "global-shape":
            # A rewrap that re-inferred the global shape per rank: rank 0's own view tiles, rank 1's not.
            local, placement, gshape = torch.zeros(2, 4), Shard(0), (4 if rank == 0 else 3, 4)
        elif case in ("device", "devices"):
            # Only rank 1's shard on another device; or both ranks' shards of a second key.
            on_meta = case == "device" and rank == 1
            local, placement, gshape = (
                torch.zeros(2, 4, device="meta" if on_meta else "cpu"),
                Shard(0),
                (4, 4),
            )
        else:
            # An expert, which each rank writes as it holds it: only rank 1's is still a DTensor.
            local, placement, gshape = torch.zeros(2, 4), Shard(0), (4, 4)
        w = DTensor.from_local(
            local, mesh, [placement], run_check=False, shape=torch.Size(gshape), stride=(4, 1)
        )
        if case == "expert" and rank == 0:
            w = w.to_local()
    local_sd = {"w": w, "b": torch.zeros(1)} if case == "grouping" else {"w": w}
    if case == "devices":
        local_sd["m"] = DTensor.from_local(
            torch.zeros(2, 4, device="meta"),
            mesh,
            [Shard(0)],
            run_check=False,
            shape=(4, 4),
            stride=(4, 1),
        )
    together = [["w", "b"]] if case == "grouping" and rank == 1 else ()
    try:
        with bounded_collectives():
            _materialize_owned(
                local_sd, {"w"} if case == "expert" else set(), rank, world_size, together
            )
    except RuntimeError as error:
        raised = str(error)
    else:
        raised = "no error"
    match = {
        "global-shape": "do not tile their global shape",
        "dtype": "different dtype or device",
        "device": "different dtype or device",
        "devices": "more than one device type",
        "expert": "still DTensors",
        "grouping": "group the keys",
        **dict.fromkeys(_PLAIN_DISAGREEMENTS, "different dtype or shape"),
    }.get(case, "cannot materialize")
    assert match in raised, raised


@pytest.mark.parametrize(
    "case",
    [
        "smaller-mesh",
        "placement",
        "global-shape",
        "dtype",
        "device",
        "devices",
        "expert",
        *_PLAIN_DISAGREEMENTS,
        "grouping",
    ],
)
def test_materialize_owned_refuses_on_every_rank(cpu_dist_workers, case):
    """Every rank refuses, the ranks whose own view looks fine included, instead of waiting in a
    collective the refusing rank never joins."""
    cpu_dist_workers.run(_refusing_materialize_job, case=case)


def _materialize_two_ranks_job(rank, world_size):
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    full = {
        "a.weight": torch.randn(7, 4),  # uneven: 4 + 3 rows
        "b.weight": torch.randn(8, 3).to(torch.bfloat16),  # a second dtype between the same ranks
        "c.weight": torch.randn(2, 5),
        "d.weight": torch.randn(1, 6),  # rank 1's shard is empty
    }
    # Rank 0 owns the larger and holds all of its rows: it assembles having received nothing, so
    # what it sent is all it could still be holding.
    send_only = {"e.weight": torch.randn(1, 60), "f.weight": torch.randn(7, 4)}
    # Two merge groups sharing a key: one owner for all three, where their sizes alone would put x
    # on one rank and y and z on the other.
    grouped = {k: torch.randn(n, 4) for k, n in (("x", 6), ("y", 5), ("z", 4))}
    together = [["x", "y"], ["y", "z"]]
    # The copies this rank sends, and how many of them are still held at each assembled store; the
    # buffers it receives into, and how many of them are still held when the next round starts.
    sent, held, received, stale = [], [], [], []
    batch_isend_irecv = torch.distributed.batch_isend_irecv

    def recording_sends(ops):
        stale.append(sum(not ref.expired() for ref in received))
        for op in ops:
            mine = sent if op.op is torch.distributed.isend else received
            mine.append(StorageWeakRef(op.tensor.untyped_storage()))
        return batch_isend_irecv(ops)

    class CountingHeldSends(dict):
        def __setitem__(self, key, value):
            held.append(sum(not ref.expired() for ref in sent))
            super().__setitem__(key, value)

    for layout, groups in ((full, ()), (send_only, ()), (grouped, together)):
        sd = CountingHeldSends(
            {k: distribute_tensor(v, mesh, [Shard(0)]) for k, v in layout.items()}
        )

        with (
            bounded_collectives(),
            mock.patch.object(torch.distributed, "batch_isend_irecv", recording_sends),
            mock.patch(f"{_WRITER}._KEYS_PER_ROUND", 2),  # rounds of two keys
        ):
            _materialize_owned(sd, set(), rank, world_size, groups)

        for k, v in sd.items():
            assert not isinstance(v, DTensor), k
            assert torch.equal(v, layout[k]), k
        owned: list = [None] * world_size
        torch.distributed.all_gather_object(owned, sorted(sd))
        assert sorted(k for keys in owned for k in keys) == sorted(layout)
        if groups:
            assert sorted(layout) in owned, owned
    assert sent and held and not any(held), held
    assert received and len(stale) > 1 and not any(stale), stale


def test_materialize_owned_moves_each_shard_to_its_owner_over_two_ranks(cpu_dist_workers):
    """Each key ends whole on exactly one rank, its shards packed per peer and dtype, unpacked at
    their offsets and joined in rank order, an uneven and an empty shard included, and merge groups
    that share a key on one rank. What a rank sent is freed before it assembles what it owns, and what
    it received before the next round of transfers starts."""
    cpu_dist_workers.run(_materialize_two_ranks_job)


def _one_rank_cannot_revert_job(rank, world_size, message):
    # Rank 0's subset reverts; rank 1's fails, as a merge whose group ownership split does.
    model = AutoModelForCausalLM.from_config(_mixtral_config())
    sd = {"model.layers.0.mlp.experts.0.up_proj.weight": torch.ones(2)}
    before = dict(sd)
    failure = mock.patch(
        f"{_WRITER}.revert_weight_conversion_quant_aware", side_effect=RuntimeError(message)
    )
    with (
        bounded_collectives(),
        failure if rank == 1 else contextlib.nullcontext(),
        pytest.warns(UserWarning, match=f"rank 1: {message or 'RuntimeError'}"),
    ):
        assert _revert_whole_sd(model, sd) is False

    assert sd == before


@pytest.mark.parametrize("message", ["incomplete merge", ""], ids=["message", "no-message"])
def test_revert_whole_sd_keeps_in_memory_names_on_every_rank_when_one_fails(
    cpu_dist_workers, message
):
    """Rank 0 could revert its own subset, but a checkpoint mixing hub and in-memory names would
    load neither way. An exception with no message is a failure all the same."""
    cpu_dist_workers.run(_one_rank_cannot_revert_job, message=message)


def _merge_group_job(rank, world_size, case):
    # A checkpoint's fused qkv, which the model holds as three projections. Anchored to the weight,
    # the reverse's patterns do not match the projections' scales.
    anchor = "$" if case == "anchored" else ""
    qkv = WeightConverter(
        source_patterns="attn.qkv.weight",
        target_patterns=[f"attn.{part}_proj.weight{anchor}" for part in "qkv"],
        operations=[Chunk(dim=0)],
    )
    model = types.SimpleNamespace(_weight_conversions=[qkv])
    module = "blk.mlp" if case == "unmatched" else "blk.attn"
    # q is the largest key and k, v the smallest: placed one key at a time, the group would split
    # over the ranks (q and v on one, k on the other).
    full = {
        f"{module}.q_proj.weight": torch.full((6, 4), 1.0),
        f"{module}.k_proj.weight": torch.full((2, 4), 2.0),
        f"{module}.v_proj.weight": torch.full((2, 4), 3.0),
        "blk.o_proj.weight": torch.full((5, 4), 4.0),
    }
    if case in ("quantized", "anchored"):
        # Quantized weights the reverse cannot merge: the owner must see their scales to refuse.
        full.update({f"{module}.{part}_proj.weight_scale": torch.tensor(0.5) for part in "qkv"})
    sd = dict(full)
    with bounded_collectives():
        _materialize_owned(sd, set(), rank, world_size, _merge_groups(model, sd))
        if case == "merge":
            assert _revert_whole_sd(model, sd) is True
        elif case in ("quantized", "anchored"):
            with pytest.warns(UserWarning, match="cannot merge quantization state"):
                assert _revert_whole_sd(model, sd) is False
        else:
            with pytest.warns(UserWarning, match="matched no state-dict key"):
                assert _revert_whole_sd(model, sd) is False
    owned: list = [None] * world_size
    torch.distributed.all_gather_object(owned, dict(sd))
    written = {k: v for mine in owned for k, v in mine.items()}
    if case in ("quantized", "anchored"):
        # The rank holding the group, the one that refuses it, also holds the weights' scales.
        group = {
            f"{module}.{part}_proj.{leaf}" for part in "qkv" for leaf in ("weight", "weight_scale")
        }
        assert any(group <= set(mine) for mine in owned), [sorted(mine) for mine in owned]
    if case == "merge":
        assert sorted(written) == ["blk.attn.qkv.weight", "blk.o_proj.weight"]
        want = torch.cat([full[f"blk.attn.{part}_proj.weight"] for part in "qkv"])
        assert torch.equal(written["blk.attn.qkv.weight"], want)
    else:
        assert sorted(written) == sorted(full)


@pytest.mark.parametrize("case", ["merge", "unmatched", "quantized", "anchored"])
def test_revert_whole_sd_merges_a_group_ownership_keeps_on_one_rank(cpu_dist_workers, case):
    """A merge group goes to one owner, which merges it while the other rank skips the rule, as the
    gather export merges it. A rule no rank's keys match is refused, as the gather export refuses
    it, and so is a quantized group, whose scales go to its owner with it, also when the merge's
    patterns are anchored to the weights and do not match the scales."""
    cpu_dist_workers.run(_merge_group_job, case=case)


def test_write_even_shards_writes_even_shards_and_an_index_of_every_tensor(
    gloo_world_of_one, tmp_path
):
    torch.manual_seed(0)
    tensors = {f"model.layers.{i}.weight": torch.randn(16, 8 + 4 * i) for i in range(10)}
    tensors["model.layers.0.weight_scale"] = torch.tensor(0.5)
    tensors["model.layers.1.weight"] = torch.randn(16, 16).to(torch.float8_e4m3fn)
    tensors["model.norm.weight"] = torch.randn(16, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = torch.randn(16, 8).t()  # not contiguous
    max_bytes = 4096
    assert max(_nbytes(t) for t in tensors.values()) <= max_bytes
    local = dict(tensors)

    _write_even_shards(local, tmp_path, "4096", 0, 1)

    assert not local, "a written tensor must be dropped from the rank's set"
    shards = sorted(p.name for p in tmp_path.glob("*.safetensors"))
    n = len(shards)
    assert n == math.ceil(sum(_nbytes(t) for t in tensors.values()) / max_bytes)
    assert shards == [f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)]
    _assert_byte_identical(_load_checkpoint(tmp_path), tensors)
    for shard in shards:
        assert sum(_nbytes(t) for t in load_file(str(tmp_path / shard)).values()) <= max_bytes


def _earlier_checkpoint(export_dir, layout):
    """A checkpoint an earlier export left in ``export_dir``: one shard, three, or one file."""
    export_dir.mkdir(parents=True, exist_ok=True)
    if layout == "single-file":
        save_file({"old": torch.zeros(2)}, str(export_dir / "model.safetensors"))
    else:
        n = 1 if layout == "one-shard" else 3
        names = [f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)]
        for i, name in enumerate(names):
            save_file({f"old{i}": torch.zeros(2)}, str(export_dir / name))
        weight_map = {f"old{i}": name for i, name in enumerate(names)}
        index = {"metadata": {"total_size": 8 * n}, "weight_map": weight_map}
        (export_dir / "model.safetensors.index.json").write_text(json.dumps(index))
    return {p.name: p.read_bytes() for p in export_dir.iterdir()}


def _refuses_a_checkpoint_job(rank, world_size, tmp_dir, layout):
    # Only rank 1's view of the directory holds the checkpoint: rank 0 must not write either.
    export_dir = tmp_dir / f"rank{rank}"
    before = _earlier_checkpoint(export_dir, layout) if rank == 1 else {}
    with bounded_collectives(), pytest.raises((FileExistsError, RuntimeError)) as raised:
        _write_even_shards(
            {f"rank{rank}.weight": torch.ones(2)}, export_dir, "1MB", rank, world_size
        )

    assert "already holds a checkpoint" in str(raised.value), raised.value
    assert {p.name: p.read_bytes() for p in export_dir.iterdir()} == before


@pytest.mark.parametrize("layout", ["one-shard", "three-shards", "single-file"])
def test_write_even_shards_refuses_a_checkpoint_already_there(cpu_dist_workers, tmp_path, layout):
    """Every rank refuses before anything is written, though only one rank sees the checkpoint, and
    the checkpoint is left byte for byte: a rename failing partway through the commit would leave
    it mixed."""
    cpu_dist_workers.run(_refuses_a_checkpoint_job, tmp_dir=tmp_path, layout=layout)


def test_write_even_shards_writes_beside_other_files(gloo_world_of_one, tmp_path):
    """A config and an auxiliary weights file the index does not cover are no checkpoint: the export
    writes beside them and leaves them as they were."""
    others = {"config.json": b"{}", "mtp.safetensors": b"weights the index does not cover"}
    for name, data in others.items():
        (tmp_path / name).write_bytes(data)
    tensors = {"w": torch.ones(2)}

    _write_even_shards(dict(tensors), tmp_path, "1MB", 0, 1)

    _assert_byte_identical(_load_checkpoint(tmp_path), tensors)
    assert all((tmp_path / name).read_bytes() == data for name, data in others.items())


def test_write_even_shards_fails_loudly_when_no_rank_has_anything_to_write(
    gloo_world_of_one, tmp_path
):
    with pytest.raises(RuntimeError, match="produced no shards"):
        _write_even_shards({}, tmp_path, "1MB", 0, 1)


def test_a_failed_write_keeps_its_error_when_the_cleanup_fails_too(gloo_world_of_one, tmp_path):
    """The filesystem that failed the write can fail the cleanup too: the write's error is the one
    raised, not the cleanup's, and the file the cleanup could not remove is named in a warning."""
    with (
        mock.patch(f"{_WRITER}.save_file", side_effect=OSError("disk full")),
        mock.patch("pathlib.Path.unlink", side_effect=OSError("read-only file system")),
        pytest.warns(UserWarning, match="could not remove 1 temporary file"),
        pytest.raises(OSError, match="disk full"),
    ):
        _write_even_shards({"w": torch.ones(2)}, tmp_path, "1MB", 0, 1)


def test_write_even_shards_drops_each_tensor_before_writing_its_file(gloo_world_of_one, tmp_path):
    """A rank drops its own tensor as soon as the host copy exists, so a file's tensors are not
    held on the device while the file is written."""
    local = {f"w{i}": torch.randn(16, 8) for i in range(4)}
    still_held = []

    def spy(tensors, *args, **kwargs):
        still_held.extend(set(tensors) & set(local))
        return save_file(tensors, *args, **kwargs)

    with mock.patch(f"{_WRITER}.save_file", side_effect=spy):
        _write_even_shards(local, tmp_path, "1100", 0, 1)

    assert not still_held and not local


def test_write_even_shards_writes_both_names_of_a_shared_tensor(gloo_world_of_one, tmp_path):
    """Both names of one CPU tensor are written, though ``save_file`` refuses shared memory."""
    shared = torch.arange(4.0)

    _write_even_shards({"a": shared, "b": shared}, tmp_path, "1MB", 0, 1)

    _assert_byte_identical(_load_checkpoint(tmp_path), {"a": shared, "b": shared})


def _write_two_ranks_job(rank, world_size, tmp_dir):
    torch.manual_seed(rank)
    # Two of these 512-byte tensors fit a file, so rank 0 writes one file and rank 1 two: a file
    # number off by a rank's count then lands on another rank's file, or past the total.
    mine = {f"rank{rank}.w{i}": torch.randn(16, 8) for i in range(2 + rank)}
    everyone: list = [None] * world_size
    with bounded_collectives():
        torch.distributed.all_gather_object(everyone, mine)
        _write_even_shards(dict(mine), tmp_dir, "1100", rank, world_size)

    _assert_byte_identical(
        _load_checkpoint(tmp_dir), {k: v for m in everyone for k, v in m.items()}
    )


def test_write_even_shards_numbers_two_ranks_files_into_one_checkpoint(cpu_dist_workers, tmp_path):
    """Each rank's files are numbered after those of the ranks before it, and the index rank 0
    writes names every rank's tensors."""
    cpu_dist_workers.run(_write_two_ranks_job, tmp_dir=tmp_path)

    shards = sorted(p.name for p in tmp_path.glob("*.safetensors"))
    assert shards == [f"model-{i:05d}-of-00003.safetensors" for i in (1, 2, 3)]


def _one_rank_fails_job(rank, world_size, tmp_dir, fails):
    failing_rank, target = {
        "dir": (1, "pathlib.Path.mkdir"),
        "shard": (1, f"{_WRITER}.save_file"),
        "index": (0, "json.dump"),
    }[fails]
    failure = (
        mock.patch(target, side_effect=OSError("disk full"))
        if rank == failing_rank
        else contextlib.nullcontext()
    )
    try:
        with bounded_collectives(), failure:
            _write_even_shards(
                {f"rank{rank}.weight": torch.ones(2)}, tmp_dir, "1MB", rank, world_size
            )
    except (OSError, RuntimeError) as error:
        raised = error
    else:
        raised = None
    # The failing rank raises its own error; its peer gets that error, naming the rank, instead of
    # waiting for it.
    if rank == failing_rank:
        assert isinstance(raised, OSError), raised
    else:
        assert isinstance(raised, RuntimeError), raised
        assert f"rank {failing_rank}" in str(raised) and "disk full" in str(raised), raised


@pytest.mark.parametrize("fails", ["dir", "shard", "index"])
def test_a_write_that_fails_on_one_rank_fails_on_every_rank(cpu_dist_workers, tmp_path, fails):
    """Not just on the rank that failed, while its peers wait in a collective it never joins; and
    the directory is left as it was, with no file of the failed export."""
    cpu_dist_workers.run(_one_rank_fails_job, tmp_dir=tmp_path, fails=fails)

    assert not list(tmp_path.iterdir())


def _shard_commit_fails_job(rank, world_size, tmp_dir):
    # Every file is written; rank 1 then fails to rename its shard into place.
    replace = os.replace

    def failing_shard_rename(src, dst):
        if str(dst).endswith(".safetensors"):
            raise OSError("disk full")
        replace(src, dst)

    failure = (
        mock.patch(f"{_WRITER}.os.replace", side_effect=failing_shard_rename)
        if rank == 1
        else contextlib.nullcontext()
    )
    with bounded_collectives(), failure, pytest.raises((OSError, RuntimeError), match="disk full"):
        _write_even_shards({f"rank{rank}.weight": torch.ones(2)}, tmp_dir, "1MB", rank, world_size)


def test_the_index_goes_in_place_only_after_every_shard(cpu_dist_workers, tmp_path):
    """A rank that fails to put its shard in place leaves no index behind, so an index in the
    directory never names shards that are missing."""
    cpu_dist_workers.run(_shard_commit_fails_job, tmp_dir=tmp_path)

    assert not (tmp_path / "model.safetensors.index.json").exists()


def _cross_rank_collision_job(rank, world_size, tmp_dir):
    try:
        with bounded_collectives():
            _write_even_shards(
                {"model.norm.weight": torch.ones(2)}, tmp_dir, "1MB", rank, world_size
            )
    except RuntimeError as error:
        raised = str(error)
    else:
        raised = "no error"
    assert "name collision across ranks" in raised, raised


def test_a_name_two_ranks_both_write_fails_the_write_on_every_rank(cpu_dist_workers, tmp_path):
    """Before any rank writes a shard, which a retry into the directory would otherwise inherit."""
    cpu_dist_workers.run(_cross_rank_collision_job, tmp_dir=tmp_path)

    assert not list(tmp_path.glob("*.safetensors"))


# ------------------------------------------------------------------ the writer, one rank


@pytest.mark.parametrize("case", ["tied", "untied", "inference-mode", "extra-state-dict"])
def test_distributed_save_writes_the_hub_checkpoint_of_a_sharded_moe(
    gloo_world_of_one, tmp_path, case
):
    """Fused experts are split, every name is reverse-converted, and a declared tie is dropped.

    A caller in inference mode hands the writer inference tensors, which its writes reject. Extra
    tensors already carry hub names, so the reverse conversion must not rename them: the first is
    named like an in-memory Mixtral expert weight, which the reverse would turn into
    ``block_sparse_moe.experts.0.w1``. Only an inference tensor is copied before the transfer: the
    dense shards reach it as the model holds them, since a copy would only add to the rank's memory.
    """
    src = _save(_mixtral_config(tie_word_embeddings=case == "tied"), tmp_path / "src")
    model = _fsdp2_shard(_load(src), gloo_world_of_one)
    shards = {p.to_local().untyped_storage().data_ptr() for p in model.parameters()}
    moved = []  # per dense DTensor reaching the transfer: whether it is the model's own shard

    def materialize_owned(local_sd, *args):
        moved.extend(
            v.to_local().untyped_storage().data_ptr() in shards
            for v in local_sd.values()
            if isinstance(v, DTensor)
        )
        return _materialize_owned(local_sd, *args)

    want = load_file(str(src / "model.safetensors"))
    extra = None
    if case == "extra-state-dict":
        extra = {
            "model.layers.9.mlp.experts.0.gate_proj.weight": torch.arange(
                64, dtype=torch.bfloat16
            ).reshape(8, 8),
            "model.mtp.norm.weight": torch.full((8,), 3.0, dtype=torch.bfloat16),
        }
        want.update(extra)
    elif case == "inference-mode":
        want["model.norm.weight_scale"] = torch.tensor(0.5)

    with (
        torch.inference_mode(case == "inference-mode"),
        mock.patch.object(distributed_writer, "_materialize_owned", materialize_owned),
    ):
        if case == "inference-mode":
            # Made in inference mode, like the scales an inference-mode pack registers.
            model.model.norm.register_buffer("weight_scale", torch.full((), 0.5))
        _write(model, tmp_path / "export", extra_state_dict=extra)

    assert len(list((tmp_path / "export").glob("*.safetensors"))) > 1
    _assert_byte_identical(_load_checkpoint(tmp_path / "export"), want)
    assert moved and all(moved), moved


@pytest.mark.parametrize("wrap_root", [True, False], ids=["root-wrapped", "layers-only"])
@pytest.mark.parametrize(
    "quant_cfg",
    [mtq.FP8_DEFAULT_CFG, mtq.NVFP4_DEFAULT_CFG, _FP8_MIXED_KV_CFG],
    ids=["fp8", "nvfp4", "fp8-mixed-kv-cache"],
)
def test_nogather_export_writes_what_the_single_process_export_writes(
    gloo_world_of_one, tmp_path, quant_cfg, wrap_root
):
    src = _save(_llama_config(), tmp_path / "src")
    sidecar = src / "chat_template.jinja"  # a source file only the exporter carries over
    sidecar.write_text("{{ messages }}")
    model = _load(src)
    want = _quantize_with_reference(model, quant_cfg)

    _nogather_export(_fsdp2_shard(model, gloo_world_of_one, wrap_root), tmp_path / "export")

    _assert_byte_identical(_load_checkpoint(tmp_path / "export"), want)
    for name in ("config.json", "generation_config.json", "hf_quant_config.json"):
        assert (tmp_path / "export" / name).is_file(), name
    assert (tmp_path / "export" / sidecar.name).read_text() == sidecar.read_text()


def test_nogather_export_refuses_an_existing_checkpoint_before_folding(gloo_world_of_one, tmp_path):
    """Refused only by the writer, after the in-place fold, the model would be left packed and could
    not be exported again. Checked first, the refusal leaves it as it was, free to export
    elsewhere."""
    model = _load(_save(_llama_config(), tmp_path / "src"))
    want = _quantize_with_reference(model, mtq.FP8_DEFAULT_CFG)
    model = _fsdp2_shard(model, gloo_world_of_one)
    taken = tmp_path / "taken"
    taken.mkdir()
    save_file({"x": torch.zeros(1)}, str(taken / "model.safetensors"))

    def local(value):
        return value.to_local() if isinstance(value, DTensor) else value

    before = {k: local(v).clone() for k, v in model.state_dict().items()}

    with pytest.raises(FileExistsError, match="already holds a checkpoint"):
        _nogather_export(model, taken)

    after = model.state_dict()
    assert after.keys() == before.keys()
    changed = [k for k, v in before.items() if not torch.equal(local(after[k]), v)]
    assert not changed, changed
    _nogather_export(model, tmp_path / "export")
    _assert_byte_identical(_load_checkpoint(tmp_path / "export"), want)


def test_packing_an_fsdp2_model_outside_the_no_gather_writer_is_refused(
    gloo_world_of_one, tmp_path
):
    """Only the no-gather writer packs an FSDP2 model in place, one shard at a time with its experts
    kept fused; anywhere else packing would need whole tensors. Refused, also under ``python -O``."""
    model = _fsdp2_shard(_load(_save(_llama_config(), tmp_path / "src")), gloo_world_of_one)

    with pytest.raises(RuntimeError, match="cannot pack an FSDP2-sharded model"):
        _process_quantized_modules(model, torch.bfloat16)


def test_nogather_export_saves_modelopt_state(gloo_world_of_one, tmp_path):
    """As the default FSDP2 export does, it writes the ModelOpt state next to the weights."""
    model = _load(_save(_llama_config(), tmp_path / "src"))
    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, lambda m: m(torch.randint(0, 63, (2, 8))))

    _nogather_export(
        _fsdp2_shard(model, gloo_world_of_one), tmp_path / "export", save_modelopt_state=True
    )

    assert (tmp_path / "export" / "modelopt_state.pth").is_file()


def test_nogather_export_refuses_a_writer_it_does_not_know(gloo_world_of_one, tmp_path):
    """A misspelled ``MODELOPT_FSDP2_EXPORT`` raises, rather than quietly taking the default writer,
    the one it was set to avoid."""
    model = _fsdp2_shard(_load(_save(_llama_config(), tmp_path / "src")), gloo_world_of_one)

    with pytest.raises(ValueError, match="MODELOPT_FSDP2_EXPORT='no-gather'"):
        _nogather_export(model, tmp_path / "export", knob="no-gather")


def test_nogather_export_names_modules_in_the_quant_config_as_the_weights_do(
    gloo_world_of_one, tmp_path
):
    """When the weights keep their in-memory names, as every rank's do once one rank cannot revert
    its own, the quant config keeps them too: hub names there would exclude no written module."""
    model = _load(_save(_mixtral_config(), tmp_path / "src"))
    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, lambda m: m(torch.randint(0, 64, (2, 8))))
    failure = mock.patch.object(
        distributed_writer,
        "revert_weight_conversion_quant_aware",
        side_effect=RuntimeError("incomplete merge"),
    )

    with failure, pytest.warns(UserWarning, match="incomplete merge"):
        _nogather_export(_fsdp2_shard(model, gloo_world_of_one), tmp_path / "export")

    modules = {key.rsplit(".", 1)[0] for key in _load_checkpoint(tmp_path / "export")}
    config = json.loads((tmp_path / "export" / "hf_quant_config.json").read_text())
    excluded = config["quantization"]["exclude_modules"]
    assert "model.layers.0.mlp.gate" in excluded
    assert set(excluded) <= modules, sorted(set(excluded) - modules)


@pytest.mark.parametrize(
    "quant_cfg", [mtq.FP8_DEFAULT_CFG, mtq.NVFP4_DEFAULT_CFG], ids=["fp8", "nvfp4"]
)
def test_nogather_export_writes_moe_experts_quantized(gloo_world_of_one, tmp_path, quant_cfg):
    """Qwen2-MoE's shared expert follows its experts in the same FSDP2 unit, and packing it opens a
    weight window on that unit. Unless the experts were folded inside a window of their own, which
    hands FSDP2 the packed weights, that window's reshard puts FSDP2's unquantized shards back."""
    model = _load(_save(_qwen2_moe_config(), tmp_path / "src"))
    want = _quantize_with_reference(model, quant_cfg)

    _nogather_export(_fsdp2_shard(model, gloo_world_of_one), tmp_path / "export")

    _assert_byte_identical(_load_checkpoint(tmp_path / "export"), want)


# ------------------------------------------------------------------ the writer, two ranks


def _mtp_tail():
    """Tensors the model does not own, named like an inlined MTP tail the loader dropped."""
    return {
        "model.layers.99.mtp.weight": torch.arange(64, dtype=torch.bfloat16).reshape(8, 8),
        "model.layers.99.mtp.bias": torch.full((8,), 3.0, dtype=torch.bfloat16),
    }


def _uneven_rows():
    """63 rows: two ranks shard them unevenly."""
    return torch.arange(63, dtype=torch.float32)


def _two_rank_job(rank, world_size, tmp_dir):
    mesh = init_device_mesh("cpu", (world_size,))

    # An unquantized MoE whose vocab rows and experts split unevenly, written with tensors it does
    # not own, which only rank 0 is handed, as the export entry hands them; the test compares what
    # the two ranks wrote between them with the source checkpoint and those tensors. It is written
    # in inference mode, with a buffer made there that shards unevenly, as an inference-mode pack
    # makes its scales: the writer copies each such shard out of inference mode, and the rewrapped
    # DTensor must keep the global shape, which the two uneven shards would otherwise each re-infer
    # differently.
    moe = _fsdp2_shard(_load(tmp_dir / "moe"), mesh)
    with torch.inference_mode():
        rows = _uneven_rows()
        local = rows[:32] if rank == 0 else rows[32:]  # Shard(0) of 63 rows: 32 + 31
        moe.model.norm.register_buffer(
            "uneven_rows",
            DTensor.from_local(
                local.clone(), mesh, [Shard(0)], run_check=False, shape=rows.shape, stride=(1,)
            ),
        )
        _write(moe, tmp_dir / "moe_export", extra_state_dict=_mtp_tail() if rank == 0 else None)

    # A quantized dense model through the export entry point: fp8 weights and bf16 norms travel
    # in separate per-dtype buckets. Every rank quantizes identically, so rank 0's single-process
    # export of its own copy is the reference.
    model = _load(tmp_dir / "dense")
    want = _quantize_with_reference(model, mtq.FP8_DEFAULT_CFG)
    # Only rank 0's environment picks the no-gather writer: its choice holds on every rank.
    _nogather_export(
        _fsdp2_shard(model, mesh),
        tmp_dir / "dense_export",
        knob="nogather" if rank == 0 else "streaming",
    )

    # Each dense tensor ends up whole and plain on exactly one rank, whatever its layout, and the
    # owners are spread out. A zero-row tensor has no rows to move: its owner writes it as it is.
    full = {f"t{i}": torch.full((4, 2), float(i)) for i in range(9)}
    full["t9"] = torch.zeros(0, 4, dtype=torch.bfloat16)
    sd = {}
    for i, (k, v) in enumerate(full.items()):
        layout = ([Shard(0)], [Replicate()], None)[i % 3]
        sd[k] = v if layout is None else distribute_tensor(v, mesh, layout)
    _materialize_owned(sd, set(), rank, world_size)
    owned = [None] * world_size
    dist.all_gather_object(owned, sorted(sd))
    assert all(owned), f"a rank owns nothing: {owned}"
    assert sorted(k for keys in owned for k in keys) == sorted(full)
    for k, v in sd.items():
        assert not isinstance(v, DTensor), k
        assert v.dtype == full[k].dtype and torch.equal(v, full[k]), k

    # Ranks that disagree must fail with a diagnosis, not hang in a collective or drop a tensor.
    w = torch.ones(1, 2)
    if rank == 0:
        w = DTensor.from_local(w, mesh, [Shard(0)], run_check=False)
    cases = [
        ({"shared": torch.ones(2), f"rank{rank}": torch.ones(2)}, "dense key sets differ"),
        ({"w": w}, "disagree on which tensors are dim-0 sharded"),
    ]
    for sd, diagnosis in cases:
        try:
            with bounded_collectives():
                _materialize_owned(sd, set(), rank, world_size)
        except RuntimeError as error:
            raised = str(error)
        else:
            raised = "no error"
        assert diagnosis in raised, raised

    # Tensors handed in that collide with the model's: rank 0 alone adds them, and every rank
    # raises, not rank 0 alone.
    overlap = {k: torch.zeros(1) for k in _load(tmp_dir / "dense").state_dict()}
    try:
        with bounded_collectives():
            _write(
                _fsdp2_shard(_load(tmp_dir / "dense"), mesh),
                tmp_dir / "overlap_export",
                extra_state_dict=overlap if rank == 0 else None,
            )
    except RuntimeError as error:
        raised = str(error)
    else:
        raised = "no error"
    assert "overlaps the exported model weights" in raised, raised

    # Last, after every collective: a failing rank 0 then leaves no rank waiting in one.
    if rank == 0:
        _assert_byte_identical(_load_checkpoint(tmp_dir / "dense_export"), want)


def test_two_ranks_write_one_checkpoint_and_reject_inconsistent_state(cpu_dist_workers, tmp_path):
    """Shards cross ranks point to point, each tensor gets one owner, files share one numbering,
    and the tensors handed to rank 0 alone are written once. A tensor sharded unevenly in
    inference mode is written whole.

    The same job also checks the cross-rank consistency errors.
    """
    src = _save(_mixtral_config(vocab_size=63, num_local_experts=3), tmp_path / "moe")
    _save(_llama_config(), tmp_path / "dense")

    cpu_dist_workers.run(_two_rank_job, tmp_dir=tmp_path)

    shards = sorted(p.name for p in (tmp_path / "moe_export").glob("*.safetensors"))
    n = len(shards)
    assert n > 2, "both ranks should have written several files"
    assert shards == [f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)]
    want = {
        **load_file(str(src / "model.safetensors")),
        **_mtp_tail(),
        "model.norm.uneven_rows": _uneven_rows(),
    }
    _assert_byte_identical(_load_checkpoint(tmp_path / "moe_export"), want)


def _merge_export_job(rank, world_size, tmp_dir):
    model = _load(tmp_dir / "dense")
    # A checkpoint that fuses each layer's q, k and v, which the model holds as three projections:
    # the reverse merges them back, which needs each layer's three on one rank.
    model._weight_conversions = [
        WeightConverter(
            source_patterns="self_attn.qkv_proj.weight",
            target_patterns=[f"self_attn.{part}_proj.weight" for part in "qkv"],
            operations=[Chunk(dim=0)],
        )
    ]
    with bounded_collectives():
        _write(_fsdp2_shard(model, init_device_mesh("cpu", (world_size,))), tmp_dir / "merged")


def test_distributed_save_merges_a_group_its_ranks_hold_apart(cpu_dist_workers, tmp_path):
    """Each layer's q, k and v go to one owner, so the written checkpoint fuses them as the gather
    export does, instead of keeping every in-memory name because one layer's split over the ranks."""
    _save(_llama_config(), tmp_path / "dense")
    cpu_dist_workers.run(_merge_export_job, tmp_dir=tmp_path)

    got = _load_checkpoint(tmp_path / "merged")
    src = _load(tmp_path / "dense").state_dict()
    layers = sorted({k.rsplit(".self_attn.", 1)[0] for k in src if ".self_attn.q_proj." in k})
    assert layers
    for layer in layers:
        attn = f"{layer}.self_attn"
        assert f"{attn}.q_proj.weight" not in got
        want = torch.cat([src[f"{attn}.{part}_proj.weight"] for part in "qkv"])
        assert torch.equal(
            got[f"{attn}.qkv_proj.weight"], want.to(got[f"{attn}.qkv_proj.weight"].dtype)
        )


def _expert_input_scale_job(rank, world_size, tmp_dir):
    mesh = init_device_mesh("cpu", (world_size,))
    model = _load(tmp_dir / "src")
    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, lambda m: m(torch.randint(0, 64, (2, 8))))
    # As if each rank calibrated the experts' shared input quantizer on its own data: each rank folds
    # its own experts with its own scale, and only the writer's reduce makes them agree.
    model.model.layers[0].mlp.experts.gate_up_proj_input_quantizer.amax = torch.tensor(1.0 + rank)
    _nogather_export(_fsdp2_shard(model, mesh), tmp_dir / "export")

    # A scale one rank holds and the other lacks fails on both, named, rather than leave the ranks
    # hanging or mismatched in the reduce.
    real = distributed_writer.get_model_state_dict

    def without_a_scale(*args, **kwargs):
        sd = real(*args, **kwargs)
        return {k: v for k, v in sd.items() if rank == 0 or "gate_up_proj_input_scale" not in k}

    model = _load(tmp_dir / "src")
    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, lambda m: m(torch.randint(0, 64, (2, 8))))
    try:
        with (
            bounded_collectives(),
            mock.patch.object(distributed_writer, "get_model_state_dict", without_a_scale),
        ):
            _nogather_export(_fsdp2_shard(model, mesh), tmp_dir / "diverging")
    except RuntimeError as error:
        raised = str(error)
    else:
        raised = "no error"
    assert "different expert input scales" in raised, raised

    # A scale one rank cannot reduce, two values where one belongs, fails on both rather than leave
    # the other in the reduce. The reduce gives up in seconds here, so that leaving fails fast.
    def with_a_wide_scale(*args, **kwargs):
        return {
            k: torch.ones(2) if rank == 1 and k.endswith("gate_up_proj_input_scale") else v
            for k, v in real(*args, **kwargs).items()
        }

    model = _load(tmp_dir / "src")
    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, lambda m: m(torch.randint(0, 64, (2, 8))))
    reduce_group = dist.new_group(timeout=timedelta(seconds=10))
    try:
        with (
            bounded_collectives(),
            mock.patch.object(distributed_writer, "get_model_state_dict", with_a_wide_scale),
            mock.patch.object(dist, "all_reduce", partial(dist.all_reduce, group=reduce_group)),
        ):
            _nogather_export(_fsdp2_shard(model, mesh), tmp_dir / "wide")
    except RuntimeError as error:
        raised = str(error)
    else:
        raised = "no error"
    finally:
        dist.destroy_process_group(reduce_group)
    assert "input of size 2" in raised, raised


def test_two_ranks_write_every_expert_with_the_largest_input_scale(cpu_dist_workers, tmp_path):
    """The experts' shared input scale is reduced across the ranks that fold them, to its max, and
    ranks that hold different scales, or a scale one rank cannot reduce, fail alike, naming them."""
    _save(_qwen2_moe_config(), tmp_path / "src")

    cpu_dist_workers.run(_expert_input_scale_job, tmp_dir=tmp_path)

    exported = _load_checkpoint(tmp_path / "export")
    scales = [exported[f"model.layers.0.mlp.experts.{e}.gate_proj.input_scale"] for e in range(4)]
    assert all(torch.allclose(s, torch.tensor(2.0 / 448)) for s in scales), scales
