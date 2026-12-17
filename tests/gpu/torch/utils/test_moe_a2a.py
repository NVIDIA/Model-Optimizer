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

"""GPU tests for the ``torch_a2a`` expert-parallel MoE transport (``a2a_moe``), and for a model
loaded expert-parallel on it, calibrated and exported, also through a custom backend's export
converter."""

import copy
import json

import pytest
import torch
import torch.distributed as dist
from _test_utils.torch.distributed.utils import bounded_collectives
from packaging.version import Version
from safetensors.torch import load_file

import modelopt.torch.quantization as mtq
import modelopt.torch.utils.moe as moe
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import (
    NVFP4StaticQuantizer,
    TensorQuantizer,
    register_quant_backend,
    unregister_quant_backend,
)
from modelopt.torch.utils.distributed import (
    DistributionPlan,
    ParallelState,
    distributed_forward_loop,
)

transformers = pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, Qwen3MoeConfig

from modelopt.torch.export.quant_aware_conversion import revert_weight_conversion_quant_aware
from modelopt.torch.export.unified_export_hf import (
    _export_transformers_checkpoint,
    _revert_quant_config_names_best_effort,
    export_hf_checkpoint,
)
from modelopt.torch.utils.plugins.model_load_utils import load_pretrained

# One MoE layer's expert stage, big enough that the order of each token's top-k adds shows in bf16.
TOKENS, HIDDEN, EXPERTS, TOP_K = 4096, 1024, 16, 8


def _grouped_mm_bit_for_bit_job(rank, size):
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    moe.register_torch_a2a()
    group, _ = dist.new_subgroups(1)
    try:
        config = Qwen3MoeConfig(
            hidden_size=HIDDEN,
            moe_intermediate_size=HIDDEN // 2,
            num_experts=EXPERTS,
            num_experts_per_tok=TOP_K,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
        )
        torch.manual_seed(0)
        grouped = Qwen3MoeExperts(config).to("cuda", torch.bfloat16)
        with torch.no_grad():
            grouped.gate_up_proj.normal_(std=0.05)
            grouped.down_proj.normal_(std=0.05)
        a2a = copy.deepcopy(grouped)
        grouped.config._experts_implementation = "grouped_mm"
        a2a.config._experts_implementation = "torch_a2a"
        x = torch.randn(TOKENS, HIDDEN, device="cuda", dtype=torch.bfloat16)
        weights, index = torch.randn(TOKENS, EXPERTS, device="cuda").softmax(-1).topk(TOP_K, dim=-1)
        with torch.no_grad():
            want = grouped(x, index, weights)
            got = a2a(x, index, weights, group)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    finally:
        dist.destroy_process_group(group)


def test_torch_a2a_gives_grouped_mms_result_bit_for_bit(dist_workers):
    """fp32 routing weights, as Mixtral's and DeepSeek-V3's routers return, make each token's top-k
    sum an fp32 one, whose bf16 result depends on the order of its adds. At EP=1 the torch_a2a
    forward adds them in grouped_mm's fixed order, not in the order of CUDA atomics."""
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.6"):
        pytest.skip("expert parallelism needs transformers >= 5.6")
    dist_workers.run(_grouped_mm_bit_for_bit_job)


NUM_LAYERS, NUM_EXPERTS = 2, 8


def _save_tiny_qwen3_moe(ckpt_dir, dtype=torch.bfloat16):
    config = Qwen3MoeConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=2,
        vocab_size=128,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).to(dtype).save_pretrained(ckpt_dir)


def _calibrated(model):
    return {
        name: module.amax.float().cpu()
        for name, module in model.named_modules()
        if isinstance(module, TensorQuantizer) and module.is_enabled and module.amax is not None
    }


def _relative_error(got, want):
    got, want = got.float().cpu(), want.float().cpu()
    return ((got - want).norm() / want.norm().clamp_min(1e-12)).item()


def _raw_bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8)


def _export_problems(export_dir, want):
    """How the checkpoint in ``export_dir`` differs from ``want``, the single-process export's.

    Each tensor sits in exactly one shard, the one the index names for it, under a name ``want``
    has, every expert of every layer among them. Each is byte-identical but the activation and
    KV-cache scales: those come from activations computed in another order, so they agree within
    2e-2.
    """
    weight_map = json.loads((export_dir / "model.safetensors.index.json").read_text())["weight_map"]
    got, problems = {}, []
    for path in sorted(export_dir.glob("*.safetensors")):
        for key, tensor in load_file(path).items():
            if weight_map.get(key) != path.name:  # written twice, or not where the index says
                problems.append(f"{key} is in {path.name}; the index names {weight_map.get(key)}")
            got[key] = tensor
    problems += [f"the index names {key}, but no shard holds it" for key in weight_map.keys() - got]
    experts = [key for key in want if ".mlp.experts." in key and key.endswith("_proj.weight")]
    if len(experts) != NUM_LAYERS * NUM_EXPERTS * 3:  # gate, up and down
        problems.append(f"the single-process export has {len(experts)} expert weights, not all")
    problems += [f"{key} is not written" for key in want.keys() - got.keys()]
    problems += [f"{key} is not in the single-process export" for key in got.keys() - want.keys()]
    for key in want.keys() & got.keys():
        tensor, expected = got[key], want[key].cpu()
        if (tensor.dtype, tensor.shape) != (expected.dtype, expected.shape):
            problems.append(
                f"{key}: {tensor.dtype} {list(tensor.shape)}, not {expected.dtype} "
                f"{list(expected.shape)}"
            )
        elif key.endswith(("input_scale", "k_scale", "v_scale")):
            if not (error := _relative_error(tensor, expected)) < 2e-2:
                problems.append(f"{key}: off by {error:.3g} (relative)")
        elif not torch.equal(_raw_bytes(tensor), _raw_bytes(expected)):
            problems.append(f"{key} is not byte-identical")
    return sorted(problems)


def _expert_parallel_calibration_and_export_job(
    rank, size, ckpt_dir, export_dir, ep_degree, dense="replicate", cfg=None
):
    cfg = cfg or mtq.FP8_DEFAULT_CFG
    device = torch.device("cuda", rank)
    batches = [
        torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(r))
        for r in range(size)
    ]
    with bounded_collectives(seconds=120):
        # The production load: each expert on one rank of every expert-parallel group of ep_degree
        # ranks, the dense part replicated or FSDP2-sharded, and every module's ParallelState
        # seeded for the scales' syncs.
        model = load_pretrained(
            ckpt_dir, distribution=DistributionPlan(size, ep_size=ep_degree, dense=dense)
        )
        # Each rank its own batch, through the quantized model's re-planted torch_a2a forwards.
        forward_loop = distributed_forward_loop(
            model,
            [{"input_ids": batches[rank]}],
            device=device,
            ep_mesh=moe.expert_parallel_mesh(model),
        )
        mtq.quantize(model, cfg, forward_loop)

        # The whole model, calibrated in one process on every rank's batch.
        whole = AutoModelForCausalLM.from_pretrained(ckpt_dir, dtype=torch.bfloat16).to(device)
        for module in whole.modules():
            module._parallel_state = ParallelState(data_parallel_group=-1)
        mtq.quantize(whole, cfg, lambda m: [m(b.to(device)) for b in batches])

        sharded, reference = _calibrated(model), _calibrated(whole)
        problems, compared = [] if sharded else ["no quantizer was calibrated"], []
        per_rank = NUM_EXPERTS // ep_degree
        for name, amax in sharded.items():
            if "_weight_quantizers." in name:  # this rank's local expert -> the global one
                prefix, index = name.rsplit(".", 1)
                # An expert-parallel group's ranks are consecutive.
                name = f"{prefix}.{rank % ep_degree * per_rank + int(index)}"
            compared.append(name)
            want = reference.get(name)
            if want is None:
                problems.append(f"{name} is calibrated here but not in the whole model")
                continue
            # bf16 activations, computed in another order: compare by relative norm.
            error = _relative_error(amax, want)
            if not error < 2e-2:
                problems.append(f"{name}: amax off by {error:.3g} (relative)")

        # The no-gather writer's checkpoint, against what the single-process export writes for the
        # whole model.
        export_hf_checkpoint(model, dtype=torch.bfloat16, export_dir=export_dir)
        if rank == 0:
            written, _ = _export_transformers_checkpoint(whole, torch.bfloat16)
            written = revert_weight_conversion_quant_aware(whole, dict(written))
            problems += _export_problems(export_dir, written)
        gathered = [None] * size
        dist.all_gather_object(gathered, (problems, compared))

    found = [problem for problems, _ in gathered for problem in problems]
    assert not found, "\n".join(found[:20])
    experts = {name for name in reference if "_weight_quantizers." in name}
    assert experts and experts <= {name for _, names in gathered for name in names}, experts


@pytest.mark.parametrize("ep_share", [1, 2], ids=["ep-world", "ep-half"])
def test_expert_parallel_calibration_and_export_match_the_whole_model(
    need_2_gpus, dist_workers, tmp_path, ep_share
):
    """The production expert-parallel load on the torch_a2a transport, with the experts sharded over
    every rank, or over half of them and replicated across the halves, quantized and calibrated
    through distributed_forward_loop, each rank on its own batch, then exported by the no-gather
    writer. Every expert's weight scales and every activation scale match the whole model
    calibrated on every rank's batch, and the checkpoint matches the whole model's single-process
    export (:func:`_export_problems`). Quantizer insertion drops the transport's forward wrappers on
    transformers >= 5.16, which the loop re-plants."""
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("the torch_a2a forward wrappers are pre-hooks below transformers 5.16")
    ep_degree = dist_workers.world_size // ep_share
    if ep_degree < 2 or dist_workers.world_size % ep_share or NUM_EXPERTS % ep_degree:
        pytest.skip(f"{NUM_EXPERTS} experts do not shard over EP {ep_degree} on these GPUs")
    _save_tiny_qwen3_moe(tmp_path / "ckpt")
    dist_workers.run(
        _expert_parallel_calibration_and_export_job,
        ckpt_dir=str(tmp_path / "ckpt"),
        export_dir=tmp_path / "export",
        ep_degree=ep_degree,
    )


def _expert_parallel_auto_quantize_and_export_job(
    rank, size, ckpt_dir, export_dir, plan, search_dir
):
    device = torch.device("cuda", rank)
    batches = [
        torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(r))
        for r in range(size)
    ]

    def search(model, batches, checkpoint=None, forward_step=lambda model, batch: model(**batch)):
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 6.0},
            quantization_formats=[mtq.NVFP4_DEFAULT_CFG, mtq.FP8_DEFAULT_CFG],
            data_loader=[{"input_ids": b.to(device), "labels": b.to(device)} for b in batches],
            forward_step=forward_step,
            loss_func=lambda output, _: output.loss,
            num_calib_steps=len(batches),
            num_score_steps=len(batches),
            checkpoint=checkpoint,
        )[1]

    def amax(model):
        # Each quantizer's own scales. A resume restores them, not the q/k/v shared states that
        # calibration ties them to, which hold the same values (as on main).
        return {
            f"{name}.{buffer}": value.clone()
            for name, module in model.named_modules()
            if isinstance(module, TensorQuantizer)
            for buffer, value in module.named_buffers(recurse=False)
            if "amax" in buffer
        }

    def no_forward(model, batch):
        raise AssertionError("a search that runs no forward ran one")

    def kv_cache_search(model, batches):
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0, "cost_model": "kv_cache"},
            # Each layer's K/V cast to FP8 with its calibrated scale or a constant one.
            quantization_formats=[
                (
                    {
                        "quant_cfg": [
                            {
                                "quantizer_name": "*[kv]_bmm_quantizer",
                                "cfg": {"num_bits": (4, 3), "constant_amax": 1.0}
                                if cast
                                else {"num_bits": (4, 3)},
                            }
                        ],
                        "effective_bits": 8.0,
                        "algorithm": None if cast else "max",
                    },
                    "cast_fp8" if cast else "calibrated_fp8",
                )
                for cast in (False, True)
            ],
            data_loader=[b.to(device) for b in batches],
            forward_step=lambda model, batch: model(input_ids=batch, use_cache=False).logits,
            num_calib_steps=len(batches),
            num_score_steps=len(batches),
            method="kl_div",
        )[1]

    with bounded_collectives(seconds=300):
        # The production load, each rank searching on its own batch; and the whole model in one
        # process searching on every rank's batch, one per step as the ranks do. Then the KV-cache
        # search, as a recipe runs it after the weight search, with each rank holding the weight
        # quantizers of its own experts.
        model = load_pretrained(ckpt_dir, distribution=plan)
        state = search(model, batches[rank : rank + 1], search_dir)
        problems = []
        if search_dir is not None:
            # Resumed on a fresh load from each rank's own file, with no forward: the scores, and
            # each rank's calibrated scales of its own experts, are the ones it saved.
            resumed_model = load_pretrained(ckpt_dir, distribution=plan)
            resumed = search(resumed_model, batches[rank : rank + 1], search_dir, no_forward)
            if (resumed["best"], resumed["candidate_stats"]) != (
                state["best"],
                state["candidate_stats"],
            ):
                problems.append("the resumed search restored other scores or picks")
            saved, restored = amax(model), amax(resumed_model)
            if other := sorted(
                name
                for name in saved.keys() | restored.keys()
                if name not in saved
                or name not in restored
                or not torch.equal(saved[name], restored[name])
            ):
                problems.append(f"the resumed search restored other scales: {other[:5]}")
            del resumed_model
            # A row of ranks unlike the other, each row alike within itself: the first recording no
            # plan, or the second registering its experts in another order. Only the comparisons
            # across every rank refuse them: on every rank, before any runs a forward or converts
            # its model.
            for unlike, match in (
                ("recording no plan", "different distribution plans"),
                ("registering its experts in another order", "different orders"),
            ):
                refused = load_pretrained(ckpt_dir, distribution=plan)
                if unlike == "recording no plan" and rank < plan.ep_size:
                    delattr(refused, "_modelopt_distribution_plan")
                if unlike != "recording no plan" and rank >= plan.ep_size:
                    layers = list(refused.model.layers._modules.items())
                    refused.model.layers._modules.clear()
                    refused.model.layers._modules.update(reversed(layers))
                try:
                    search(refused, batches[rank : rank + 1], forward_step=no_forward)
                    problems.append(f"a row of ranks {unlike} searched")
                except ValueError as refusal:
                    if match not in str(refusal):
                        problems.append(f"a row of ranks {unlike} was refused otherwise: {refusal}")
                if any(isinstance(module, TensorQuantizer) for module in refused.modules()):
                    problems.append(f"a row of ranks {unlike} converted its model")
                del refused
        kv_state = kv_cache_search(model, batches[rank : rank + 1])
        whole = AutoModelForCausalLM.from_pretrained(ckpt_dir, dtype=torch.float32).to(device)
        for module in whole.modules():
            module._parallel_state = ParallelState(data_parallel_group=-1)
        whole_state = search(whole, batches)
        whole_kv_state = kv_cache_search(whole, batches)

        for mine, want in ((state, whole_state), (kv_state, whole_kv_state)):
            if mine["best"]["recipe"] != want["best"]["recipe"]:
                problems.append(f"picked {mine['best']['recipe']}, not {want['best']['recipe']}")
        for name, stat in whole_state["candidate_stats"].items():
            mine = state["candidate_stats"][name]
            if (mine["formats"], mine["costs"]) != (stat["formats"], stat["costs"]):
                problems.append(f"{name}: costs {mine['costs']}, not {stat['costs']}")
            # float32: the scores differ only by their order of summation.
            error = _relative_error(torch.tensor(mine["scores"]), torch.tensor(stat["scores"]))
            if not error < 1e-2:
                problems.append(f"{name}: scores off by {error:.3g} (relative)")
        for layer, stats in whole_kv_state["layers"].items():
            mine = kv_state["layers"][layer]["scores"]
            error = _relative_error(
                torch.tensor([mine[c] for c in stats["scores"]]),
                torch.tensor(list(stats["scores"].values())),
            )
            if not error < 1e-2:
                problems.append(f"{layer}: KV-cache scores off by {error:.3g} (relative)")

        # The mixed-format checkpoint the no-gather writer writes, against the single-process one.
        export_hf_checkpoint(model, dtype=torch.bfloat16, export_dir=export_dir)
        if rank == 0:
            written, quant_config = _export_transformers_checkpoint(whole, torch.bfloat16)
            problems += _export_problems(
                export_dir, revert_weight_conversion_quant_aware(whole, dict(written))
            )
            want = _revert_quant_config_names_best_effort(whole, quant_config)["quantization"]
            got = json.loads((export_dir / "hf_quant_config.json").read_text())["quantization"]
            if want["quant_algo"] != "MIXED_PRECISION" or got != want:
                problems.append(f"hf_quant_config: {got}, not {want}")
        gathered = [None] * size
        dist.all_gather_object(gathered, problems)

    found = [problem for problems in gathered for problem in problems]
    assert not found, "\n".join(found[:20])


@pytest.mark.parametrize(
    ("dense", "ep_share"),
    [("replicate", 1), ("replicate", 2), ("fsdp", 1)],
    ids=["dense-replicated-ep-world", "dense-replicated-ep-half", "dense-sharded-ep-world"],
)
def test_expert_parallel_auto_quantize_and_export_match_the_whole_model(
    need_2_gpus, dist_workers, tmp_path, dense, ep_share
):
    """AutoQuantize of the production expert-parallel load -- experts over every rank or half of
    them, dense replicated or FSDP2-sharded -- each rank scoring its own batch, gives the costs,
    scores and formats of the whole model scoring every rank's batch, in float32, where only their
    order of summation differs; so does the KV-cache search after it. The no-gather writer's
    mixed-format checkpoint, weights, KV-cache scales and quantization config, then matches the
    whole model's single-process export. With the experts over half the ranks, the weight search
    also resumes from each rank's file with no forward, to the scores it saved and each rank's
    calibrated scales of its own experts, and a row of ranks recording no plan, or registering its
    experts in another order than the other row, is refused on every rank before any converts its
    model. From transformers 5.16 the experts load as DTensors behind forward wrappers quantizer
    insertion drops; before it, as each rank's plain share behind forward pre-hooks."""
    if Version(transformers.__version__) < Version(moe._EP_MIN_TRANSFORMERS):
        pytest.skip(f"expert parallelism needs transformers >= {moe._EP_MIN_TRANSFORMERS}")
    ep_degree = dist_workers.world_size // ep_share
    if ep_degree < 2 or dist_workers.world_size % ep_share or NUM_EXPERTS % ep_degree:
        pytest.skip(f"{NUM_EXPERTS} experts do not shard over EP {ep_degree} on these GPUs")
    _save_tiny_qwen3_moe(tmp_path / "ckpt", dtype=torch.float32)
    dist_workers.run(
        _expert_parallel_auto_quantize_and_export_job,
        ckpt_dir=str(tmp_path / "ckpt"),
        export_dir=tmp_path / "export",
        plan=DistributionPlan(dist_workers.world_size, ep_size=ep_degree, dense=dense),
        # A row of expert-parallel ranks and a column of ranks holding the same experts.
        search_dir=str(tmp_path / "search") if ep_share == 2 else None,
    )


# A toy custom backend: it fake-quantizes as static NVFP4 does, with the block and global amax of
# the tensor it quantizes, and its export converter makes each of its expert weight quantizers a
# built-in static NVFP4 one, which the export writes.
TOY_BACKEND = "toy_nvfp4"
NVFP4_BLOCK = 16
# The converter's quantizers take this multiple of a weight's amax as their global amax, so that a
# global scale the export wrote from them differs from one it would compute from the weight.
CONVERTED_GLOBAL_AMAX = 2
STATIC_NVFP4_CFG = {
    "num_bits": (2, 1),
    "block_sizes": {-1: NVFP4_BLOCK, "type": "static", "scale_bits": (4, 3)},
}
# What the recipe gives the backend's quantizers: NVFP4's attributes, quantized by the backend.
TOY_CFG = {
    "num_bits": (2, 1),
    "block_sizes": {-1: NVFP4_BLOCK, "type": "dynamic", "scale_bits": (4, 3)},
    "backend": TOY_BACKEND,
}


def _static_nvfp4_quantizer(weight, global_amax_factor=1):
    """A built-in static NVFP4 quantizer holding ``weight``'s per-block amax and, as its global
    amax, ``global_amax_factor`` times the weight's amax."""
    per_block = weight.detach().float().reshape(-1, NVFP4_BLOCK).abs().amax(dim=-1)
    quantizer = NVFP4StaticQuantizer(QuantizerAttributeConfig(**STATIC_NVFP4_CFG))
    quantizer.amax = per_block
    quantizer.global_amax = per_block.max() * global_amax_factor
    return quantizer


def _toy_nvfp4_fake_quant(inputs, quantizer):
    """The toy backend's fake quantization."""
    return _static_nvfp4_quantizer(inputs)(inputs)


def _convert_toy(model):
    """Replace each enabled weight quantizer of the toy backend with a static NVFP4 one made from
    its weight.

    The export calls it with a module whose weights FSDP2 shards, gathered whole, or with the
    model. Under expert parallelism a fused-experts module holds this rank's experts, and its
    per-expert quantizers and ``get_expert_weight`` both count them from 0. A gated expert's gate
    and up are one fused weight, so they share its global amax.
    """
    for module in model.modules():
        quantizer = getattr(module, "weight_quantizer", None)
        if isinstance(quantizer, TensorQuantizer) and quantizer.backend == TOY_BACKEND:
            module.weight_quantizer = _static_nvfp4_quantizer(module.weight, CONVERTED_GLOBAL_AMAX)
        for proj in ("gate_up_proj", "down_proj"):
            quantizers = getattr(module, f"{proj}_weight_quantizers", None)
            if not isinstance(quantizers, torch.nn.ModuleList):
                continue
            for idx, quantizer in enumerate(quantizers):
                if quantizer.is_enabled and quantizer.backend == TOY_BACKEND:
                    quantizers[idx] = _static_nvfp4_quantizer(
                        module.get_expert_weight(proj, idx), CONVERTED_GLOBAL_AMAX
                    )


def _toy_experts_cfg(attention_too=False):
    """NVFP4 on the experts alone, their weights through the toy backend; with ``attention_too``,
    the attention weights through it as well."""
    cfg = copy.deepcopy(mtq.NVFP4_EXPERTS_ONLY_CFG)
    entries = [e for e in cfg["quant_cfg"] if e["quantizer_name"] == "*.experts.*weight_quantizer"]
    assert len(entries) == 1, entries
    entries[0]["cfg"] = TOY_CFG
    if attention_too:
        cfg["quant_cfg"].append({"quantizer_name": "*self_attn.*weight_quantizer", "cfg": TOY_CFG})
    return cfg


def _export_converter_job(rank, size, ckpt_dir, export_dir, ep_degree, dense, attention_too):
    register_quant_backend(TOY_BACKEND, _toy_nvfp4_fake_quant, export_converter=_convert_toy)
    try:
        _expert_parallel_calibration_and_export_job(
            rank, size, ckpt_dir, export_dir, ep_degree, dense, _toy_experts_cfg(attention_too)
        )
    finally:
        unregister_quant_backend(TOY_BACKEND)  # the workers outlive the job


def _assert_exports_the_converted_experts(ckpt_dir, export_dir):
    """Every expert is written in NVFP4 at the global scale of the quantizer the converter made from
    its weight: from ``CONVERTED_GLOBAL_AMAX`` times the amax of its fused gate and up weight for
    both, and of its down weight."""
    source, written = (
        {key: t for path in sorted(d.glob("*.safetensors")) for key, t in load_file(path).items()}
        for d in (ckpt_dir, export_dir)
    )
    for layer in range(NUM_LAYERS):
        for expert in range(NUM_EXPERTS):
            prefix = f"model.layers.{layer}.mlp.experts.{expert}"
            amax = {
                proj: source[f"{prefix}.{proj}.weight"].float().abs().amax()
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            amax["gate_proj"] = amax["up_proj"] = torch.maximum(amax["gate_proj"], amax["up_proj"])
            for proj, global_amax in amax.items():
                key = f"{prefix}.{proj}"
                assert written[f"{key}.weight"].dtype == torch.uint8, key  # two FP4 values a byte
                # The global scale maps the global amax to FP4's maximum times FP8's, computed on
                # the GPU, which divides by a scalar as a multiply by its reciprocal: within an ulp.
                scale = written[f"{key}.weight_scale_2"].reshape(())
                torch.testing.assert_close(
                    scale,
                    CONVERTED_GLOBAL_AMAX * global_amax / (6 * 448),
                    rtol=1e-6,
                    atol=0,
                    msg=key,
                )
            assert torch.equal(
                written[f"{prefix}.gate_proj.weight_scale_2"],
                written[f"{prefix}.up_proj.weight_scale_2"],
            ), prefix


_LAYOUTS = [
    # dense, the share of the ranks each expert-parallel group spans (None: no expert parallelism),
    # and whether the attention weights go through the backend too.
    pytest.param("replicate", 1, False, id="ep-world"),
    pytest.param("replicate", 2, False, id="ep-half"),
    pytest.param("fsdp", 1, True, id="dense-fsdp-ep-world"),
    pytest.param("fsdp", None, False, id="fsdp2"),
]


@pytest.mark.parametrize(("dense", "ep_share", "attention_too"), _LAYOUTS)
def test_an_export_converter_on_a_sharded_model_writes_the_whole_models_checkpoint(
    need_2_gpus, dist_workers, tmp_path, dense, ep_share, attention_too
):
    """The experts quantized through a custom backend whose export converter makes static NVFP4
    quantizers of them, loaded expert-parallel with the dense part replicated or FSDP2-sharded (the
    hybrid, whose attention weights go through the backend too), or FSDP2-sharded whole, calibrated
    and exported: each rank converts its own experts, and every rank each module with a weight that
    FSDP2 shards, gathered whole. The checkpoint is the whole model's single-process export, byte
    for byte but the activation scales (:func:`_export_problems`), every expert at its converted
    global scale, which its gate and up share."""
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("the torch_a2a forward wrappers are pre-hooks below transformers 5.16")
    ep_degree = dist_workers.world_size // ep_share if ep_share else 1
    if ep_share and (
        ep_degree < 2 or dist_workers.world_size % ep_share or NUM_EXPERTS % ep_degree
    ):
        pytest.skip(f"{NUM_EXPERTS} experts do not shard over EP {ep_degree} on these GPUs")
    _save_tiny_qwen3_moe(tmp_path / "ckpt")
    dist_workers.run(
        _export_converter_job,
        ckpt_dir=str(tmp_path / "ckpt"),
        export_dir=tmp_path / "export",
        ep_degree=ep_degree,
        dense=dense,
        attention_too=attention_too,
    )
    _assert_exports_the_converted_experts(tmp_path / "ckpt", tmp_path / "export")
    if not attention_too:
        quantization = json.loads((tmp_path / "export" / "hf_quant_config.json").read_text())
        assert quantization["quantization"]["quant_algo"] == "NVFP4", quantization
