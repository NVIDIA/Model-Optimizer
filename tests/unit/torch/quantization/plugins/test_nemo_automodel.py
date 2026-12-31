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

"""Tests for the quantization of NeMo AutoModel's grouped MoE experts."""

import copy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import Shard, distribute_tensor
from torch.distributed.tensor.parallel import parallelize_module

pytest.importorskip("nemo_automodel")

from _test_utils.torch.automodel_models import (
    get_routed_inputs,
    get_tiny_grouped_experts,
    reference_quantized_forward,
    repack_with_halved_block_scales,
)
from nemo_automodel.components.moe.parallelizer import ExpertParallel

import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.plugins.nemo_automodel as automodel_plugin
from modelopt.torch.export.quant_utils import get_quant_config
from modelopt.torch.export.unified_export_hf import pack_quantized_weights
from modelopt.torch.quantization.plugins.nemo_automodel import (
    export_hf_experts,
    load_nvfp4_expert_scales,
    set_data_parallel_group,
)
from modelopt.torch.quantization.qtensor import NVFP4QTensor
from modelopt.torch.quantization.tensor_quant import fake_tensor_quant


def _int8_qdq(tensor, amax):
    """INT8 fake quantization, per output channel for a weight, per tensor for an input."""
    return fake_tensor_quant(tensor, amax, None, 8, False, True)


def test_forward_quantizes_each_expert_like_a_linear():
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts()
    x, token_mask, weights, indices = get_routed_inputs(experts)
    mtq.quantize(experts, mtq.INT8_DEFAULT_CFG, lambda m: m(x, token_mask, weights, indices))

    # Max calibration: each expert's weight per output channel, each projection's input over every
    # routed row.
    gate_up, down = experts.gate_and_up_projs.detach(), experts.down_projs.detach()
    for e in range(experts.n_routed_experts):
        torch.testing.assert_close(
            experts.gate_up_proj_weight_quantizers[e].amax, gate_up[e].abs().amax(0)[:, None]
        )
        torch.testing.assert_close(
            experts.down_proj_weight_quantizers[e].amax, down[e].abs().amax(0)[:, None]
        )
    assert experts.gate_up_proj_input_quantizer.amax == x.abs().amax()
    routed = torch.einsum("th,ehi->tei", x, gate_up)[torch.arange(len(x))[:, None], indices]
    gate, up = routed.chunk(2, dim=-1)
    torch.testing.assert_close(
        experts.down_proj_input_quantizer.amax, (F.silu(gate) * up).abs().amax()
    )

    with torch.no_grad():
        out = experts(x, token_mask, weights, indices)
        expected = reference_quantized_forward(experts, x, weights, indices, _int8_qdq)
        torch.testing.assert_close(out, expected)


def test_backward_can_recompute_fake_quantized_weights():
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts()
    x, token_mask, weights, indices = get_routed_inputs(experts)
    mtq.quantize(experts, mtq.INT8_DEFAULT_CFG, lambda m: m(x, token_mask, weights, indices))
    weight_shapes = {w.shape for w in experts.parameters()}

    def saved_and_grads():
        inputs = x.clone().requires_grad_()
        experts.zero_grad()
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = experts(inputs, token_mask, weights, indices)
        out.square().sum().backward()
        grads = [inputs.grad, experts.gate_and_up_projs.grad, experts.down_projs.grad]
        return [t for t in saved if t.shape in weight_shapes], grads

    masters = {w.data_ptr() for w in experts.parameters()}
    saved, expected = saved_and_grads()
    # By default, backward uses the forward's fake-quantized weights.
    assert not {t.data_ptr() for t in saved} <= masters

    experts.recompute_fake_quant_weights = True
    saved, grads = saved_and_grads()
    # The weights are kept for backward, not a fake-quantized copy of them.
    assert saved and {t.data_ptr() for t in saved} <= masters
    for grad, ref in zip(grads, expected, strict=True):
        torch.testing.assert_close(grad, ref)


def test_nvfp4_export_and_scale_load_round_trip():
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts(dtype=torch.bfloat16)
    unquantized = copy.deepcopy(experts)
    inputs = get_routed_inputs(experts)
    mtq.quantize(experts, mtq.NVFP4_DEFAULT_CFG, lambda m: m(*inputs))
    prefix = "mlp.experts"
    exported = export_hf_experts(experts, prefix)

    gate_up, down = experts.gate_and_up_projs.detach(), experts.down_projs.detach()
    for e in range(experts.n_routed_experts):
        gate, up = gate_up[e].T.chunk(2)
        amaxes = [experts.gate_up_proj_weight_quantizers[e].amax] * 2
        amaxes.append(experts.down_proj_weight_quantizers[e].amax)
        for name, weight, amax in zip(
            ("gate_proj", "up_proj", "down_proj"), (gate, up, down[e].T), amaxes
        ):
            key = f"{prefix}.{e}.{name}."
            # The checkpoint holds the weights the forward fake-quantizes, with gate and up at one scale.
            packed = NVFP4QTensor(weight.shape, weight.dtype, exported[key + "weight"])
            dequantized = packed.dequantize(
                scale=exported[key + "weight_scale"],
                double_scale=exported[key + "weight_scale_2"],
                block_sizes={-1: 16},
                dtype=weight.dtype,
            )
            quantized, scale, scale_2 = NVFP4QTensor.quantize(
                weight, 16, None, amax.float() / (6 * 448)
            )
            expected = quantized.dequantize(
                scale=scale, double_scale=scale_2, block_sizes={-1: 16}, dtype=weight.dtype
            )
            assert torch.equal(dequantized, expected)

    # Loading the checkpoint's scales into the same weights exports the same checkpoint.
    mtq.quantize(unquantized, {**mtq.NVFP4_DEFAULT_CFG, "algorithm": None})
    amaxes = [q.amax for q in unquantized._quantizers()]
    missing = {k: v for k, v in exported.items() if k != f"{prefix}.3.down_proj.input_scale"}
    with pytest.raises(KeyError):
        load_nvfp4_expert_scales(unquantized, missing, prefix)
    key = f"{prefix}.3.down_proj.weight_scale"
    with pytest.raises(ValueError):
        load_nvfp4_expert_scales(
            unquantized, {**exported, key: exported[key].view(torch.uint8)}, prefix
        )
    global_key = key + "_2"
    with pytest.raises(ValueError):
        load_nvfp4_expert_scales(
            unquantized, {**exported, global_key: exported[global_key].bfloat16()}, prefix
        )
    invalid = exported[key].clone()
    invalid[0, 0].zero_()
    with pytest.raises(ValueError):
        load_nvfp4_expert_scales(unquantized, {**exported, key: invalid}, prefix)
    assert all(
        a is None if b is None else torch.equal(a, b)
        for a, b in zip(amaxes, (q.amax for q in unquantized._quantizers()))
    )
    load_nvfp4_expert_scales(unquantized, exported, prefix)
    reexported = export_hf_experts(unquantized, prefix)
    assert reexported.keys() == exported.keys()
    for key, tensor in exported.items():
        assert torch.equal(reexported[key], tensor), key

    # The two gate/up weights and all routed inputs sharing one quantizer must agree.
    gate = f"{prefix}.0.gate_proj."
    mismatched = exported.copy()
    for name in ("weight_scale_2", "input_scale"):
        mismatched[gate + name] = exported[gate + name] * 2
    with pytest.warns(UserWarning):
        load_nvfp4_expert_scales(unquantized, mismatched, prefix)
    merged = export_hf_experts(unquantized, prefix)
    for name in ("weight_scale_2", "input_scale"):
        torch.testing.assert_close(merged[f"{prefix}.0.up_proj.{name}"], mismatched[gate + name])

    # Scales load at full precision, not in the dtype the quantizers calibrated in.
    published = {
        k: torch.nextafter(v, torch.tensor(1.0)) if k.endswith("_scale_2") else v
        for k, v in exported.items()
    }
    load_nvfp4_expert_scales(unquantized, published, prefix)
    scale = published[f"{prefix}.0.down_proj.weight_scale_2"]
    assert unquantized.down_proj_weight_quantizers[0].global_amax == scale * (6 * 448)
    assert unquantized.gate_up_proj_input_quantizer.amax.dtype == torch.float32
    assert unquantized.down_proj_input_quantizer.amax.dtype == torch.float32

    # Block scales the weights would not give, as from MSE calibration, are kept, not recomputed.
    halved = repack_with_halved_block_scales(experts, exported, prefix)
    load_nvfp4_expert_scales(unquantized, halved, prefix)
    reexported = export_hf_experts(unquantized, prefix)
    for key, tensor in halved.items():
        assert torch.equal(reexported[key], tensor), key

    # The whole-model export walk should find AutoModel before the HF fused-expert handler.
    model = nn.Module()
    model.mlp = nn.Module()
    model.mlp.experts = unquantized
    config = get_quant_config(model)["quantization"]
    assert config["quant_algo"] == "NVFP4" and config["group_size"] == 16
    pack_quantized_weights(model, torch.bfloat16)
    torch.testing.assert_close(model.state_dict(), halved, rtol=0, atol=0)


def test_nvfp4_dynamic_blocks_with_checkpoint_amax():
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts(dtype=torch.bfloat16)
    inputs = get_routed_inputs(experts)
    mtq.quantize(experts, mtq.NVFP4_DEFAULT_CFG, lambda m: m(*inputs))
    initial = export_hf_experts(experts)
    ranges = {k: v for k, v in initial.items() if k.endswith((".weight_scale_2", ".input_scale"))}
    for q in experts._quantizers():
        q.reset_amax()
    load_nvfp4_expert_scales(experts, ranges, freeze_block_scales=False)
    assert all(q.is_nvfp4_dynamic and q.amax is not None for q in experts._quantizers())
    with torch.no_grad():
        experts.down_projs[0].mul_(0.5)
    trained = export_hf_experts(experts)
    for key, value in ranges.items():
        torch.testing.assert_close(trained[key], value)
    key = "0.down_proj.weight_scale"
    assert not torch.equal(initial[key].float(), trained[key].float())
    load_nvfp4_expert_scales(experts, initial)
    with pytest.raises(ValueError, match="dynamic NVFP4"):
        load_nvfp4_expert_scales(experts, ranges, freeze_block_scales=False)


def test_refuse_unsupported_expert_layouts():
    experts = get_tiny_grouped_experts(expert_activation="quick_geglu")
    mtq.quantize(experts, {**mtq.NVFP4_DEFAULT_CFG, "algorithm": None})
    with pytest.raises(NotImplementedError):
        load_nvfp4_expert_scales(experts, {})
    with pytest.raises(NotImplementedError):
        export_hf_experts(experts)
    experts = get_tiny_grouped_experts(expert_bias=True)
    mtq.quantize(experts, {**mtq.NVFP4_DEFAULT_CFG, "algorithm": None})
    with pytest.raises(NotImplementedError):
        export_hf_experts(experts)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"experts_backend": "torch"}, NotImplementedError),
        ({"expert_activation": "quick_geglu"}, NotImplementedError),
        ({"apply_router_weight_after_down": False}, ValueError),
        ({"apply_router_weight_after_down": False, "deepep": True}, ValueError),
    ],
)
def test_unsupported_forward_is_refused(kwargs, error):
    experts = get_tiny_grouped_experts(**kwargs)
    inputs = get_routed_inputs(experts)
    mtq.quantize(experts, mtq.INT8_DEFAULT_CFG)
    with pytest.raises(error):
        experts(*inputs)


def _all_gather(tensor, size):
    gathered = [torch.empty_like(tensor) for _ in range(size)]
    dist.all_gather(gathered, tensor.contiguous())
    return torch.cat(gathered)


def _fake_ep_dispatcher(experts, rank, size):
    """Route every rank's tokens to the ranks holding their experts, as DeepEP does, on gloo.

    Sets what ``init_token_dispatcher`` would.
    """
    n_local = experts.config.n_routed_experts // size
    first, routed = rank * n_local, {}

    def dispatch(x, token_mask, weights, indices):
        x, weights, indices = (_all_gather(t, size) for t in (x, weights, indices))
        token, slot = ((indices >= first) & (indices < first + n_local)).nonzero(as_tuple=True)
        order = indices[token, slot].argsort(stable=True)
        token, slot = token[order], slot[order]
        routed["token"] = token
        counts = torch.bincount(indices[token, slot] - first, minlength=n_local)
        return x[token], counts, weights[token, slot].unsqueeze(-1)

    def combine(out):
        y = out.new_zeros(size * routed["num_tokens"], out.shape[-1])
        y.index_add_(0, routed["token"], out)
        dist.all_reduce(y)
        return y.view(size, routed["num_tokens"], -1)[rank]

    experts.ep_size, experts.n_routed_experts = size, experts.config.n_routed_experts
    experts._dispatch_tokens = dispatch
    experts.token_dispatcher = SimpleNamespace(token_unpermutation=combine)
    return routed


def _expert_parallel_job(rank, size, deepep):
    torch.manual_seed(0)
    reference = get_tiny_grouped_experts()
    experts = get_tiny_grouped_experts(deepep=deepep)
    experts.load_state_dict(reference.state_dict())
    # Each rank routes its own tokens; the reference calibrates on all of them.
    inputs = []
    for r in range(size):
        torch.manual_seed(r + 1)
        inputs.append(get_routed_inputs(reference))
    mesh = init_device_mesh("cpu", (size,))
    if not deepep:
        # AutoModel distributes existing scale buffers along with the expert parameters.
        preloaded = copy.deepcopy(reference)
        mtq.quantize(preloaded, mtq.INT8_DEFAULT_CFG, lambda m: [m(*i) for i in inputs])
        expected = preloaded(*inputs[rank])
        parallelize_module(preloaded, mesh, ExpertParallel())
        torch.testing.assert_close(preloaded(*inputs[rank]), expected)
        parallelize_module(experts, mesh, ExpertParallel())
    else:
        for name, param in list(experts.named_parameters()):
            setattr(
                experts, name, nn.Parameter(distribute_tensor(param.detach(), mesh, [Shard(0)]))
            )
        routed = _fake_ep_dispatcher(experts, rank, size)
        routed["num_tokens"] = len(inputs[rank][0])

    with torch.no_grad():
        mtq.quantize(reference, mtq.INT8_DEFAULT_CFG, lambda m: [m(*i) for i in inputs])
        mtq.quantize(experts, mtq.INT8_DEFAULT_CFG, lambda m: m(*inputs[rank]))
        # Every rank holds every expert's scales, though it calibrated those of its experts only.
        for quantizer, expected in zip(experts._quantizers(), reference._quantizers(), strict=True):
            torch.testing.assert_close(quantizer.amax, expected.amax)
        torch.testing.assert_close(experts(*inputs[rank]), reference(*inputs[rank]))


@pytest.mark.parametrize("deepep", [False, True], ids=["GroupedExperts", "GroupedExpertsDeepEP"])
def test_expert_parallel_matches_unsharded(cpu_dist_workers, deepep):
    cpu_dist_workers.run(_expert_parallel_job, deepep=deepep)


def _ep_checkpoint_job(rank, size, path):
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts(dtype=torch.bfloat16)
    inputs = get_routed_inputs(experts)
    mtq.quantize(experts, mtq.NVFP4_DEFAULT_CFG, lambda m: m(*inputs))
    checkpoint = export_hf_experts(experts)
    parallelize_module(experts, init_device_mesh("cpu", (size,)), ExpertParallel())
    load_nvfp4_expert_scales(experts, checkpoint)

    # DCP must see a single shape per key, even after calibration filled every expert's amax.
    state = experts.state_dict()
    dcp.save(state, checkpoint_id=path)
    for key, tensor in state.items():
        if key.endswith("_amax"):
            tensor.zero_()
    dcp.load(state, checkpoint_id=path)
    actual = export_hf_experts(experts)
    per_rank = experts.config.n_routed_experts // size
    expected = {k: v for k, v in checkpoint.items() if int(k.split(".")[0]) // per_rank == rank}
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_ep_checkpoint_restores_fixed_scales(cpu_dist_workers, tmp_path):
    cpu_dist_workers.run(_ep_checkpoint_job, path=str(tmp_path))


class _Block(nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.norm, self.experts = nn.Linear(8, 8), experts

    def forward(self, *args):
        return self.experts(*args)


def _fsdp2_job(rank, size):
    torch.manual_seed(0)
    reference = get_tiny_grouped_experts()
    inputs = get_routed_inputs(reference)
    mtq.quantize(reference, mtq.INT8_DEFAULT_CFG, lambda m: m(*inputs))
    mesh = init_device_mesh("cpu", (size,))
    quantize_weights = automodel_plugin._quantize_expert_weights

    def run(wrap_block=None, recompute=None):
        """Quantizations of the two projections in a training step, and the experts' gradients."""
        experts = copy.deepcopy(reference)
        experts.recompute_fake_quant_weights = recompute
        model = _Block(experts)
        if wrap_block is not None:
            # AutoModel wraps the experts on their own, along dimension 1.
            fully_shard(
                model if wrap_block else experts,
                mesh=mesh,
                shard_placement_fn=lambda p: Shard(1) if p.dim() == 3 else Shard(0),
                reshard_after_forward=True,
            )
        with mock.patch.object(
            automodel_plugin, "_quantize_expert_weights", side_effect=quantize_weights
        ) as calls:
            model(*inputs).square().sum().backward()
        grads = [experts.gate_and_up_projs.grad, experts.down_projs.grad]
        return calls.call_count, [g if wrap_block is None else g.full_tensor() for g in grads]

    count, expected = run()
    assert count == 2
    for kwargs, quantizations in (
        ({"wrap_block": False}, 4),
        ({"wrap_block": True}, 4),
        ({"wrap_block": False, "recompute": False}, 2),
    ):
        count, grads = run(**kwargs)
        assert count == quantizations, kwargs
        torch.testing.assert_close(grads, expected)

    # With expert parallelism, FSDP2 marks the experts of a block it wraps but does not shard their
    # weights, unless it also wraps the experts themselves.
    mesh = init_device_mesh("cpu", (1, size), mesh_dim_names=("ep_shard", "ep"))
    for wrap_experts in (False, True):
        experts = copy.deepcopy(reference)
        for name, param in list(experts.named_parameters()):
            param = distribute_tensor(param.detach(), mesh["ep"], [Shard(0)])
            setattr(experts, name, nn.Parameter(param))
        if wrap_experts:
            fully_shard(experts, mesh=mesh["ep_shard"], shard_placement_fn=lambda p: Shard(1))
        fully_shard(_Block(experts), mesh=mesh["ep"], ignored_params=set(experts.parameters()))
        assert experts._recomputes_weights() == wrap_experts


def test_fsdp2_recomputes_fake_quantized_weights_by_default(cpu_dist_workers):
    cpu_dist_workers.run(_fsdp2_job)


def _pipeline_parallel_job(rank, size):
    # Each stage holds other layers, with as many quantizers, at a scale of its own.
    torch.manual_seed(rank)
    stage = nn.Sequential(nn.Linear(8, 8))
    with torch.no_grad():
        stage[0].weight.mul_(10**rank)
    x = torch.randn(4, 8) * 10**rank
    set_data_parallel_group(stage, init_device_mesh("cpu", (size,), mesh_dim_names=("pp",)))
    mtq.quantize(stage, mtq.INT8_DEFAULT_CFG, lambda m: m(x))
    assert stage[0].input_quantizer.amax == x.abs().amax()
    torch.testing.assert_close(
        stage[0].weight_quantizer.amax, stage[0].weight.detach().abs().amax(1, keepdim=True)
    )


def test_pipeline_stages_calibrate_their_own_layers(cpu_dist_workers):
    cpu_dist_workers.run(_pipeline_parallel_job)
