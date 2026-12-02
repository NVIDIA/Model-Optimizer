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

"""Native packed TP projections and VJPs, mesh adoption and four-GPU placement checks."""

import contextlib
import copy
import hashlib
import json
import os
import sys
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from functools import cache
from importlib import import_module
from importlib.metadata import version
from inspect import unwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from _test_utils.torch.distributed.utils import (
    DistributedWorkerPool,
    bounded_collectives,
    default_worker_teardown,
    get_live_pool,
)
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module
from torch.distributed.tensor.placement_types import _StridedShard
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import modelopt.torch.distill as mtd
import modelopt.torch.quantization as mtq
from modelopt.torch.distill._bypass_capture import (
    BypassUnit,
    CaptureRecord,
    ModuleBypassAdapter,
    mse_statistics,
)
from modelopt.torch.distill._bypass_optimizer import Lion
from modelopt.torch.distill._bypass_parallel import (
    BypassMeshContext,
    _all_rank_max,
    _tp_quantizer_layouts,
    prepare_quantizer_partitions,
    torch_mesh_context,
)
from modelopt.torch.distill._bypass_runner import _BypassRunner
from modelopt.torch.distill._bypass_runtime import DistributedBypassRuntime
from modelopt.torch.distill.plugins.transformers.bypass import _require_transformers
from modelopt.torch.distill.plugins.transformers.parallel import (
    _validate_parameter_geometry,
    apply_hf_tensor_parallelism,
    native_mesh_context,
    validate_hf_tensor_parallelism,
)
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.ggml import IQ_FORMAT_REGISTRY
from modelopt.torch.quantization.nn import QuantModuleRegistry, TensorQuantizer
from modelopt.torch.quantization.qtensor import FP8QTensor, NVFP4QTensor, QTensorWrapper
from modelopt.torch.quantization.repair import IQRepairPolicy, plan_iq_repair
from modelopt.torch.quantization.repair_partition import prepare_packed_weights_for_tp
from modelopt.torch.quantization.utils.core_utils import (
    enable_weight_access_and_writeback,
    module_name_maps,
)
from modelopt.torch.quantization.utils.native_weight import get_pinned_native_weight

try:
    _require_transformers()
except ImportError as exc:
    pytest.skip(str(exc), allow_module_level=True)


@cache
def _runtime_mesh(axis):
    # Reuse bounded groups until persistent-worker teardown, including native tensor collectives.
    group = dist.new_group(timeout=timedelta(seconds=10))
    return DeviceMesh.from_group(group, "cpu", mesh_dim_names=(axis,))


@cache
def _singleton_mesh(rank):
    group = dist.new_group([rank], timeout=timedelta(seconds=10), use_local_synchronization=True)
    return DeviceMesh.from_group(group, "cpu", mesh_dim_names=("dp",))


@cache
def _data_tensor_mesh():
    groups = [
        dist.new_group(ranks, timeout=timedelta(seconds=10))
        for ranks in ([0, 2], [1, 3], [0, 1], [2, 3])
    ]
    data_rank, tensor_rank = divmod(dist.get_rank(), 2)
    return DeviceMesh.from_group(
        [groups[tensor_rank], groups[2 + data_rank]],
        "cpu",
        mesh=torch.arange(4).reshape(2, 2),
        mesh_dim_names=("dp", "tp"),
    )


def _measurement_metadata_worker(rank, size, path):
    """Check batched ownership agreement and object-free healthy metadata on real Gloo."""
    mesh = _runtime_mesh("tp")
    config = mtd.BypassConfig(global_batch_size=2, micro_batch_size=1, sequence_length=4)
    runtime = DistributedBypassRuntime(torch_mesh_context(mesh), config)
    model = torch.nn.Identity()
    runner = _BypassRunner(model, model, [], None, config, ModuleBypassAdapter(), runtime)
    batch = torch.ones(2, 4, 8)
    reductions, objects, transfers = [], [], []
    reduce, gather, tolist = dist.all_reduce, dist.all_gather_object, torch.Tensor.tolist

    def observed_reduce(value, *args, **kwargs):
        if not value.is_floating_point():
            reductions.append(value.numel())
        return reduce(value, *args, **kwargs)

    def observed_gather(*args, **kwargs):
        objects.append(True)
        return gather(*args, **kwargs)

    def observed_tolist(value, *args, **kwargs):
        if value.dtype == torch.int32:
            transfers.append(value.numel())
        return tolist(value, *args, **kwargs)

    with (
        bounded_collectives(10),
        patch.object(dist, "all_reduce", observed_reduce),
        patch.object(dist, "all_gather_object", observed_gather),
        patch.object(torch.Tensor, "tolist", observed_tolist),
    ):
        if path == "boundaries":
            units = [BypassUnit(name, "", "") for name in ("one", "two", "three")]
            for unit in units:
                runtime.record(unit, CaptureRecord((), {}, batch))
            for _ in range(2):
                statistics = {unit.name: [torch.tensor(12.0), torch.tensor(6)] for unit in units}
                actual = runtime.reduce_statistics(statistics, list(statistics))
                assert all(error == 12 and count == 6 for error, count in actual.values())
            assert reductions.count(6) == 2, reductions
            assert transfers == [6, 6]
            assert not objects
            # Placement changes must still refuse after successful measurements, including
            # peer disagreement and a locally mixed full/sharded record history.
            runtime.boundary_modes["one"] = 2 if rank else 1
            with pytest.raises(ValueError, match="TP boundary loss ownership"):
                runtime.reduce_statistics(statistics, list(statistics))
            runtime.boundary_modes["one"] = 3
            with pytest.raises(ValueError, match="TP boundary loss ownership"):
                runtime.reduce_statistics(statistics, list(statistics))
        elif path == "window":
            saved = runner._window(iter([batch]))[0]
            torch.testing.assert_close(saved, batch, rtol=0, atol=0)
            assert saved.untyped_storage().data_ptr() != batch.untyped_storage().data_ptr()
            assert not objects
            # Equal sample totals with different microbatch schedules still refuse.
            batches = [batch] if rank == 0 else [batch[:1], batch[1:]]
            config.micro_batch_size = 2
            with pytest.raises(ValueError, match="unequal microbatch schedules"):
                runner._window(iter(batches))
            assert not objects
        else:
            validated = list(runner._validation_batches([batch]))
            assert len(validated) == 1 and validated[0] is batch
            assert not objects
            with pytest.raises(ValueError, match="unequal validation schedules"):
                list(runner._validation_batches([batch] if rank == 0 else []))
            assert not objects

            def broken_reader():
                if rank:
                    raise OSError("held-out read failed")
                yield batch

            with pytest.raises(ValueError, match="held-out read failed"):
                list(runner._validation_batches(broken_reader()))
            assert objects  # Message exchange is reserved for actual reader failures.


@pytest.mark.parametrize("path", ["boundaries", "window", "validation"])
@pytest.mark.timeout(180)
def test_measurement_metadata_uses_batched_integer_collectives(bypass_cpu_workers, path):
    bypass_cpu_workers.run(_measurement_metadata_worker, path)


def _context_preflight_worker(rank, size, failure):
    # This verifies real CPU scope/error coordination, without executing native CUDA SDPA.
    from transformers import LlamaConfig, LlamaForCausalLM

    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter
    from modelopt.torch.distill.plugins.transformers.context_parallel import (
        _ACTIVE_LAYOUT,
        CPSequenceLayout,
    )

    native = import_module("torch.distributed.tensor.experimental._context_parallel._attention")
    mesh = _runtime_mesh("cp")
    dispatcher = DTensor._op_dispatcher
    handlers, balance = dispatcher._custom_op_handlers, native._cp_options.enable_load_balance
    layout = CPSequenceLayout(mesh, 4, load_balance=not balance)
    disable = native._disable_cp_dtensor_dispatcher
    unrelated = object()
    previous = {**handlers, unrelated: object()}
    previous_entries = previous.copy()
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        use_cache=False,
    )
    config._attn_implementation = "sdpa"
    teacher = LlamaForCausalLM(config).to(torch.bfloat16).eval()
    adapter = TransformersBypassAdapter()
    adapter.context = BypassMeshContext(device_mesh=mesh, context_mesh=mesh)
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
    forwards, objects = [], []
    handle = teacher.register_forward_pre_hook(lambda *_: forwards.append(True))
    gather = dist.all_gather_object

    def observed_gather(*args, **kwargs):
        objects.append(True)
        return gather(*args, **kwargs)

    def restored():
        assert dispatcher._custom_op_handlers is previous
        assert dispatcher._custom_op_handlers == previous_entries
        assert native._cp_options.enable_load_balance == balance
        assert _ACTIVE_LAYOUT.get() is None

    dispatcher._custom_op_handlers = previous
    try:
        with bounded_collectives(10), patch.object(dist, "all_gather_object", observed_gather):
            if failure in ("RuntimeError", "AttributeError"):
                exception = {"RuntimeError": RuntimeError, "AttributeError": AttributeError}[
                    failure
                ]
                original = type(teacher).supports_context_parallel

                def support(model):
                    if rank == 0:
                        raise exception("unexpected native admission failure")
                    return original.__get__(model)

                with (
                    patch.object(type(teacher), "supports_context_parallel", property(support)),
                    pytest.raises(ValueError, match=failure),
                ):
                    adapter._document_teacher(teacher, [], batch, lambda *_: None)
                assert not forwards
                assert objects  # Diagnostics are exchanged only after integer error agreement.
                objects.clear()
                adapter._document_teacher(
                    teacher,
                    [],
                    {**batch, "loss_mask": torch.tensor([[int(rank != 0), 1, 1, 1]])},
                    lambda *_: None,
                )
                assert len(forwards) == 1
                assert not objects
            elif failure == "teardown":

                def fail_disable():
                    disable()
                    if rank:
                        raise OSError("rank-local teardown failure")

                with (
                    patch.object(native, "_disable_cp_dtensor_dispatcher", fail_disable),
                    patch.object(teacher, "forward", return_value=None),
                    pytest.raises(ValueError, match="rank-local teardown failure"),
                ):
                    adapter._document_teacher(teacher, [], batch, lambda *_: None)
                restored()
            elif failure == "setup":
                enable = native._enable_cp_dtensor_dispatcher

                def broken_enable():
                    enable()
                    if rank == 0:
                        raise RuntimeError("native setup failure")

                def unexpected_forward(*_):
                    raise OSError("A peer entered forward before setup agreement")

                with (
                    patch.object(native, "_enable_cp_dtensor_dispatcher", broken_enable),
                    teacher.register_forward_pre_hook(unexpected_forward),
                    pytest.raises(ValueError, match="native setup failure"),
                ):
                    adapter._document_teacher(teacher, [], batch, lambda *_: None)
                assert not forwards
                restored()
            elif failure == "api":
                missing = [
                    (native, name)
                    for name in (
                        "_ContextParallel",
                        "_cp_options",
                        "custom_ops",
                        "_enable_cp_dtensor_dispatcher",
                        "_disable_cp_dtensor_dispatcher",
                    )
                ] + [
                    (native._ContextParallel, "AttentionType"),
                ]

                def unavailable():
                    with (
                        pytest.raises(RuntimeError, match="module-wrapper attention API"),
                        layout.attention(),
                    ):
                        pytest.fail("An unavailable API entered the attention body")
                    adapter._document_teacher(teacher, [], batch, lambda *_: None)

                for target, name in missing:
                    with patch.object(target, name):
                        delattr(target, name)
                        unavailable()
                    restored()
                # Deleting a dataclass instance field exposes its class default instead.
                for target, name in (
                    (native, "_cp_options"),
                    (native._ContextParallel, "AttentionType"),
                ):
                    with patch.object(target, name, SimpleNamespace()):
                        unavailable()
                    restored()
                assert len(forwards) == len(missing) + 2
                assert not objects
            elif failure == "mask_allocation":
                # HF mask construction is tested on CPU before native SDPA executes.
                from transformers.masking_utils import create_causal_mask

                tokens = torch.arange(1, 9).reshape(1, 8)
                expected_layout = CPSequenceLayout(mesh, 8)

                def inspect_mask(model, args, kwargs):
                    local_tokens = kwargs["input_ids"]
                    positions = kwargs["position_ids"]
                    attention = kwargs.get("attention_mask")
                    embeddings = torch.zeros(
                        *local_tokens.shape, config.hidden_size, dtype=torch.bfloat16
                    )
                    mask = create_causal_mask(
                        config=config,
                        inputs_embeds=embeddings,
                        attention_mask=attention,
                        past_key_values=None,
                        position_ids=positions,
                    )
                    assert mask is None, "HF allocated a dense mask that native CP discards"
                    assert attention is not None and attention.ndim == 2 and attention.all()
                    torch.testing.assert_close(
                        positions, expected_layout.shard(torch.arange(8).reshape(1, 8), 1)
                    )
                    raise OSError("stopped after actual HF mask construction")

                with (
                    teacher.register_forward_pre_hook(inspect_mask, with_kwargs=True),
                    pytest.raises(OSError, match="actual HF mask construction"),
                ):
                    adapter._document_teacher(teacher, [], {"input_ids": tokens}, lambda *_: None)
                restored()
            elif failure == "scope":
                teacher.vision = torch.nn.Module()
                teacher.vision.self_attn = torch.nn.Linear(16, 16)
                text = teacher.model.layers[0].self_attn
                original = OSError("stop before CPU attention compute")

                def inspect_scope(*_):
                    assert not torch.backends.cuda.math_sdp_enabled()
                    assert text._forward_pre_hooks
                    assert not teacher.vision.self_attn._forward_pre_hooks
                    raise original

                adapter._cp_inputs(teacher, batch)
                with (
                    teacher.register_forward_pre_hook(inspect_scope),
                    patch.object(
                        teacher, "named_modules", side_effect=AssertionError("Repeated model scan")
                    ),
                ):
                    for _ in range(2):
                        with pytest.raises(OSError) as caught:
                            adapter._document_teacher(teacher, [], batch, lambda *_: None)
                        assert caught.value is original
                assert not text._forward_pre_hooks
                assert not objects
                restored()
            else:
                original = OSError("attention body failure")
                cleanup = RuntimeError("attention disable failure")

                def broken_disable():
                    disable()
                    raise cleanup

                with patch.object(native, "_disable_cp_dtensor_dispatcher", broken_disable):
                    if failure == "body_cleanup":
                        with pytest.raises(OSError) as caught, layout.attention():
                            raise original
                        assert caught.value is original
                    else:
                        with pytest.raises(RuntimeError) as caught, layout.attention():
                            assert _ACTIVE_LAYOUT.get() is layout
                        assert caught.value is cleanup
                    restored()
            with layout.attention():
                assert _ACTIVE_LAYOUT.get() is layout
            restored()
    finally:
        handle.remove()
        disable()
        dispatcher._custom_op_handlers = handlers
        native._cp_options.enable_load_balance = balance
        _ACTIVE_LAYOUT.set(None)


@pytest.mark.parametrize(
    "failure",
    [
        "RuntimeError",
        "AttributeError",
        "setup",
        "api",
        "scope",
        "cleanup",
        "body_cleanup",
        "teardown",
        "mask_allocation",
    ],
)
@pytest.mark.timeout(300)
def test_native_cp_preflight_and_scope_failures(bypass_cpu_workers, failure):
    pytest.importorskip("transformers", minversion="5.23")
    native = pytest.importorskip(
        "torch.distributed.tensor.experimental._context_parallel._attention"
    )
    if not hasattr(native, "_ContextParallel"):
        pytest.skip("Native CP needs Torch's scoped module-wrapper attention API")
    timeout = bypass_cpu_workers.job_timeout
    try:
        bypass_cpu_workers.job_timeout = 240
        bypass_cpu_workers.run(_context_preflight_worker, failure)
    finally:
        bypass_cpu_workers.job_timeout = timeout


def _replicated_field_worker(rank, size, expert, full_boundary=False):
    torch.manual_seed(701)
    inputs = [torch.randn(1, 3, 256) * scale for scale in (0.5, 2.0)]
    if full_boundary:
        inputs = [inputs[0]] * size  # Full-loss TP boundaries consume identical samples.
    teacher = torch.nn.Linear(256, 16, bias=False)
    student = mtq.quantize(
        copy.deepcopy(teacher),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": "iq2_s", "backend": "ggml"},
                },
            ],
            "algorithm": "max",
        },
        lambda model: model(inputs[0]),
    )
    reference = copy.deepcopy(student)
    if expert:
        student._is_expert_parallel = True
    mesh = _runtime_mesh("tp")
    context = BypassMeshContext(
        device_mesh=mesh, tensor_mesh=mesh, expert_replica_mesh=mesh if expert else None
    )
    runtime = DistributedBypassRuntime(context, mtd.BypassConfig(global_batch_size=1))
    runtime.student = student
    policy, expected_policy = IQRepairPolicy(), IQRepairPolicy()
    try:
        fields = policy.prepare_plan(plan_iq_repair([student]), 0)
        expected_fields = expected_policy.prepare_plan(plan_iq_repair([reference]), 0)
        if full_boundary:
            # Explicit False declares native partial VJPs, not unknown full-loss replicas.
            runtime.layouts = {
                id(binding.quantizer): dict.fromkeys(dict(state.named_parameters()), False)
                for binding, state, _, _ in policy.adapters
            }
        runtime.register(student, policy)
        runtime.validate_gradient_schedules({"mlp": fields})
        # Native partial VJPs must sum even when the boundary target is a full replica.
        target = teacher(inputs[rank]).detach()
        if not full_boundary:
            target = DTensor.from_local(target, mesh, [Shard(-1)])
        runtime.record(BypassUnit("mlp", "", ""), CaptureRecord((), {}, target))

        def contribution(model, x, owner):
            prediction, target = model(x), teacher(x).detach()
            if full_boundary:
                prediction = prediction.chunk(size, dim=-1)[owner]
                target = target.chunk(size, dim=-1)[owner]
            return F.mse_loss(prediction, target, reduction="sum")

        sum(contribution(reference, x, owner) for owner, x in enumerate(inputs)).backward()
        contribution(student, inputs[rank], rank).backward()
        # Each rank contributes a different real native-field VJP.
        assert any(not torch.allclose(p.grad, q.grad) for p, q in zip(fields, expected_fields))
        runtime.reduce_gradients(fields)
        for actual, expected in zip(fields, expected_fields, strict=True):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-5, atol=1e-8)
        expected_norm = torch.nn.utils.clip_grad_norm_(expected_fields, 1e-4)
        actual_norm = runtime.clip_gradients(fields, 1e-4)
        torch.testing.assert_close(actual_norm, expected_norm)
        for actual, expected in zip(fields, expected_fields, strict=True):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-5, atol=1e-10)
        for masters, active in ((fields, policy), (expected_fields, expected_policy)):
            Lion(masters, lr=1e-3).step()
            active.project_()
            active.finalize_()
        for name, expected in reference.state_dict().items():
            torch.testing.assert_close(student.state_dict()[name], expected, rtol=0, atol=0)
    finally:
        policy.close()
        expected_policy.close()


@pytest.mark.parametrize(
    ("expert", "full_boundary"),
    [(False, False), (True, False), (False, True)],
    ids=["dense-partial", "expert-partial", "explicit-false-full-boundary"],
)
@pytest.mark.timeout(180)
def test_replicated_native_fields_reduce_once_and_match_reference(
    bypass_cpu_workers, expert, full_boundary
):
    bypass_cpu_workers.run(_replicated_field_worker, expert, full_boundary)


class _TPBoundary(torch.nn.Module):
    def __init__(self, mixed):
        super().__init__()
        self.dense = torch.nn.Linear(256, 16, bias=False)
        self.parallel = torch.nn.Linear(256, 16, bias=False) if mixed else None
        self.mesh, self.layout = None, "full"

    def forward(self, inputs):
        output = self.dense(inputs)
        if self.parallel is not None:
            partial = self.parallel(inputs)
            output = output + (partial.full_tensor() if isinstance(partial, DTensor) else partial)
        if self.mesh is not None and self.layout in (
            "replicate",
            "shard",
            "sequence_shard",
            "partial",
        ):
            placement = Replicate()
            if self.layout in ("shard", "sequence_shard"):
                dimension = -1 if self.layout == "shard" else 1
                output = output.chunk(self.mesh.size(), dim=dimension)[self.mesh.get_local_rank()]
                placement = Shard(dimension)
            elif self.layout == "partial":
                output = output / self.mesh.size()
                placement = Partial()
            output = DTensor.from_local(output, self.mesh, [placement])
        return output


class _TPModel(torch.nn.Module):
    def __init__(self, mixed):
        super().__init__()
        self.mlp = _TPBoundary(mixed)

    def forward(self, hidden_states):
        return self.mlp(hidden_states)


def _public_tp_loss_worker(rank, size, layout, max_norm):
    torch.manual_seed(704)
    cross_data = layout == "dp_tp"
    unsupported = layout in (
        "sequence_shard",
        "partial",
        "asymmetric_sequence_shard",
        "asymmetric_partial",
    )
    teacher = _TPModel(layout == "mixed" or unsupported)
    batch = torch.randn(2 if cross_data else 1, 4, 256)
    student = mtq.quantize(
        copy.deepcopy(teacher),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": "iq2_s", "backend": "ggml"},
                },
            ],
            "algorithm": "max",
        },
        lambda model: model(batch),
    )
    reference = copy.deepcopy(student)
    config = {
        "num_steps": 1,
        "global_batch_size": batch.shape[0],
        "micro_batch_size": 1,
        "sequence_length": 4,
        "max_grad_norm": max_norm,
        "warmup_fraction": 0,
        "scheduler": "constant",
    }
    mesh = _data_tensor_mesh() if cross_data else _runtime_mesh("tp")
    tensor_mesh = mesh["tp"] if cross_data else mesh
    data = (
        {"hidden_states": batch, "valid_mask": torch.tensor([[True] * 4, [False] * 4])}
        if cross_data
        else batch
    )
    observations = []
    original = DistributedBypassRuntime.clip_gradients

    def observe(runtime, fields, bound):
        before = [p.grad.detach().clone() for p in fields]
        norm = original(runtime, fields, bound)
        observations.append(
            (
                before,
                norm.detach().clone(),
                [p.grad.detach().clone() for p in fields],
                [id(p) in runtime.tp_parameters for p in fields],
            )
        )
        return norm

    DistributedBypassRuntime.clip_gradients = observe
    try:
        mtd.bypass(
            reference, copy.deepcopy(teacher), [data], config, device_mesh=_singleton_mesh(rank)
        )
        for model in (student, teacher):
            model.mlp.mesh, model.mlp.layout = tensor_mesh, layout
            if cross_data:
                model.mlp.layout = "shard" if mesh["dp"].get_local_rank() else "full"
            if layout == "disagree":
                model.mlp.layout = "shard" if rank else "full"
            if unsupported:
                model.mlp.layout = layout.removeprefix("asymmetric_")
                if layout.startswith("asymmetric_") and rank == 0:
                    model.mlp.layout = "full"
            if layout == "mixed" or unsupported:
                parallelize_module(
                    model.mlp.parallel, mesh, ColwiseParallel(use_local_output=False)
                )
        if unsupported:
            before = {
                name: (value.to_local() if isinstance(value, DTensor) else value).clone()
                for name, value in student.state_dict().items()
            }
            with (
                bounded_collectives(10),
                pytest.raises(ValueError, match="Unsupported TP boundary target placement"),
            ):
                mtd.bypass(student, teacher, [data], config, device_mesh=mesh)
            for name, value in student.state_dict().items():
                local = value.to_local() if isinstance(value, DTensor) else value
                assert local.dtype == before[name].dtype
                torch.testing.assert_close(local, before[name], rtol=0, atol=0)
            assert not any("_local_repair_state" in name for name in student.state_dict())
            return
        if layout == "disagree":
            before = copy.deepcopy(student.state_dict())
            with pytest.raises(ValueError, match="TP boundary loss ownership"):
                mtd.bypass(student, teacher, [data], config, device_mesh=mesh)
            for name, value in student.state_dict().items():
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
            return
        if cross_data:
            lane = mesh["dp"].get_local_rank()
            data = {name: value[lane : lane + 1] for name, value in data.items()}
        mtd.bypass(student, teacher, [data], config, device_mesh=mesh)
    finally:
        DistributedBypassRuntime.clip_gradients = original
    expected, actual = observations
    assert expected[1] > 0
    for index in (0, 2):
        for value, target, sharded in zip(actual[index], expected[index], actual[3], strict=True):
            if sharded:
                target = target.chunk(size, dim=0)[rank]
            # Mixed FP32 matmul/VJP ordering uses a field-scale cancellation budget.
            # Recompute after clipping; final native fields still require exact equality.
            atol = max(1e-10, 2e-5 * target.abs().amax().item()) if layout == "mixed" else 1e-10
            torch.testing.assert_close(value, target, rtol=2e-5, atol=atol)
    torch.testing.assert_close(actual[1], expected[1], rtol=2e-5, atol=1e-10)
    if max_norm < expected[1]:
        assert any(not torch.equal(a, b) for a, b in zip(actual[0], actual[2], strict=True))
    for name, target in reference.state_dict().items():
        value = student.state_dict()[name]
        value = value.full_tensor() if isinstance(value, DTensor) else value
        if value.shape != target.shape:
            target = target.chunk(size, dim=0)[rank]
        assert value.dtype == target.dtype, name
        torch.testing.assert_close(value.to(device=target.device), target, rtol=0, atol=0)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("layout", ["full", "replicate", "shard", "mixed"])
@pytest.mark.parametrize("max_norm", [1e8, 1e-4])
def test_public_tp_bypass_counts_each_boundary_loss_once(bypass_cpu_workers, layout, max_norm):
    bypass_cpu_workers.run(_public_tp_loss_worker, layout, max_norm)


@pytest.mark.timeout(180)
def test_public_tp_boundary_ownership_disagreement_refuses_without_update(bypass_cpu_workers):
    bypass_cpu_workers.run(_public_tp_loss_worker, "disagree", 1e8)


@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "layout", ["sequence_shard", "partial", "asymmetric_sequence_shard", "asymmetric_partial"]
)
def test_public_tp_unsupported_target_placement_refuses_without_update(bypass_cpu_workers, layout):
    timeout = bypass_cpu_workers.job_timeout
    try:
        bypass_cpu_workers.job_timeout = 60
        bypass_cpu_workers.run(_public_tp_loss_worker, layout, 1e8)
    finally:
        bypass_cpu_workers.job_timeout = timeout


def _plain_tp_owner_worker(rank, size, layout):
    torch.manual_seed(718)
    teacher = torch.nn.Sequential(OrderedDict([("mlp", torch.nn.Linear(256, 16, bias=False))]))
    if layout == "equal_slice":
        with torch.no_grad():
            teacher.mlp.weight[8:].copy_(teacher.mlp.weight[:8])
    batch = torch.randn(1, 4, 256)
    student = mtq.quantize(
        copy.deepcopy(teacher),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": "iq2_s", "backend": "ggml"},
                },
            ],
            "algorithm": "max",
        },
        lambda model: model(batch),
    )
    mesh = _runtime_mesh("tp")
    for model in (student, teacher):
        parallelize_module(
            model.mlp,
            mesh,
            ColwiseParallel(
                output_layouts=Replicate() if layout == "local_full" else Shard(-1),
                use_local_output=not (
                    (layout == "asymmetric" and rank == 0)
                    or (layout == "student_local" and model is teacher)
                ),
            ),
        )
    if layout == "equal_slice":
        actual = teacher(batch)
        peers = [torch.empty_like(actual) for _ in range(size)]
        dist.all_gather(peers, actual, group=mesh.get_group())
        assert all(torch.equal(actual, peer) for peer in peers)
    before = {
        name: (value.to_local() if isinstance(value, DTensor) else value).clone()
        for name, value in student.state_dict().items()
    }
    replays = []
    handle = student.mlp.register_forward_pre_hook(lambda *args: replays.append(True))
    try:
        with (
            bounded_collectives(10),
            pytest.raises(
                ValueError, match="Plain TP boundary output from a directly distributed owner"
            ),
        ):
            mtd.bypass(
                student,
                teacher,
                [batch],
                {"num_steps": 1, "global_batch_size": 1, "sequence_length": 4},
                device_mesh=mesh,
            )
    finally:
        handle.remove()
    # A placed teacher target admits the student replay; its plain output then refuses.
    assert not replays or layout == "student_local", "Ambiguous plain output replayed"
    for name, value in student.state_dict().items():
        local = value.to_local() if isinstance(value, DTensor) else value
        assert local.dtype == before[name].dtype
        torch.testing.assert_close(local, before[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "layout", ["local_slice", "equal_slice", "local_full", "asymmetric", "student_local"]
)
@pytest.mark.timeout(180)
def test_plain_tp_native_owner_refuses_erased_output(bypass_cpu_workers, layout):
    timeout = bypass_cpu_workers.job_timeout
    try:
        bypass_cpu_workers.job_timeout = 60
        bypass_cpu_workers.run(_plain_tp_owner_worker, layout)
    finally:
        bypass_cpu_workers.job_timeout = timeout


def _hf_plain_projection_worker(rank, size, style):
    # The native HF runtime is optional; this worker executes its real resolved plan.
    from transformers import LlamaConfig, LlamaForCausalLM

    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

    torch.manual_seed(719)
    teacher = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_cache=False,
        )
    ).eval()
    teacher.config._attn_implementation = "eager"
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
    path = "model.layers.0.mlp.gate_proj"
    student = mtq.quantize(
        copy.deepcopy(teacher),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": path + ".weight_quantizer",
                    "cfg": {"num_bits": "iq2_s", "backend": "ggml"},
                },
            ],
            "algorithm": "max",
        },
        lambda model: model(**batch),
    )
    reference = copy.deepcopy(student)
    config = {
        "num_steps": 1,
        "global_batch_size": 1,
        "sequence_length": 4,
        "modules": [path],
        "max_grad_norm": 1e-5,
        "scheduler": "constant",
        "warmup_fraction": 0,
    }
    observations = []
    original_clip = DistributedBypassRuntime.clip_gradients

    def observe(runtime, fields, bound):
        before = [p.grad.detach().clone() for p in fields]
        norm = original_clip(runtime, fields, bound)
        observations.append(
            (before, norm.detach().clone(), [p.grad.detach().clone() for p in fields])
        )
        return norm

    counts = []
    original_statistics = DistributedBypassRuntime.reduce_statistics

    def count_statistics(runtime, statistics, names):
        result = original_statistics(runtime, statistics, names)
        if runtime.context.tensor_mesh is not None and runtime.context.tensor_mesh.size() > 1:
            counts.append(result[path][1].item())
        return result

    mesh = _runtime_mesh("tp")
    adapter = TransformersBypassAdapter(mesh)
    with (
        patch.object(DistributedBypassRuntime, "clip_gradients", observe),
        patch.object(DistributedBypassRuntime, "reduce_statistics", count_statistics),
    ):
        mtd.bypass(
            reference, copy.deepcopy(teacher), [batch], config, device_mesh=_singleton_mesh(rank)
        )
        for model in (student, teacher):
            plan = dict(model.tp_plan)
            native_style = "colwise" if style == "conflict" else style
            if style == "colwise_rep":
                plan.update(
                    {
                        "model.layers.*.mlp.up_proj": "colwise_rep",
                        "model.layers.*.mlp.down_proj": "rowwise_split_input",
                    }
                )
            if style == "local_params":
                # Keep a valid full MLP while the exact selected output style is unknown.
                plan.update(
                    {
                        "model.layers.*.mlp." + name: "replicate"
                        for name in ("gate_proj", "up_proj", "down_proj")
                    }
                )
            plan[path.replace(".0.", ".*.")] = native_style
            model._tp_plan = plan
            expanded = model._expand_parallel_plan(plan)
            assert expanded[path] == expanded[path + ".weight"] == native_style
            print("HF exact plan", rank, style, path, expanded[path], flush=True)
            adapter.parallelize(model)
            # Fresh public adapters must consume applied facts, not these edited rules.
            model._tp_plan = {"model.layers.*.mlp.gate_proj": "local_params"}
        if style == "conflict":
            teacher.get_submodule(path).register_forward_hook(
                lambda module, args, output: DTensor.from_local(output, mesh, [Replicate()])
            )
        if style in ("local_params", "conflict"):
            before = {
                name: (value.to_local() if isinstance(value, DTensor) else value).clone()
                for name, value in student.state_dict().items()
            }
            diagnostic = (
                "Unsupported native TP boundary output style"
                if style == "local_params"
                else "TP boundary output declaration conflicts with target ownership"
            )
            with bounded_collectives(10), pytest.raises(ValueError, match=diagnostic):
                mtd.bypass(student, teacher, [batch], config, device_mesh=mesh)
            for name, value in student.state_dict().items():
                local = value.to_local() if isinstance(value, DTensor) else value
                torch.testing.assert_close(local, before[name], rtol=0, atol=0)
            return
        boundary = teacher.get_submodule(path)
        outputs = []
        handle = boundary.register_forward_hook(
            lambda module, args, output: outputs.append(tuple(output.shape))
        )
        try:
            mtd.bypass(student, teacher, [batch], config, device_mesh=mesh)
        finally:
            handle.remove()
        width = 512 // size if style == "colwise" else 512
        assert outputs and all(shape == (1, 4, width) for shape in outputs), outputs
        assert counts == [4 * 512], counts
        print("HF boundary output/count", rank, style, outputs, counts, flush=True)
    expected, actual = observations
    for index in (0, 2):
        for value, target in zip(actual[index], expected[index], strict=True):
            target = target.chunk(size, dim=0)[rank] if target.shape != value.shape else target
            torch.testing.assert_close(value, target, rtol=2e-4, atol=1e-9)
    torch.testing.assert_close(actual[1], expected[1], rtol=2e-4, atol=1e-9)
    for name, target in reference.state_dict().items():
        value = student.state_dict()[name]
        value = value.full_tensor() if isinstance(value, DTensor) else value
        if value.shape != target.shape:
            target = target.chunk(size, dim=0)[rank]
        assert value.dtype == target.dtype, name
        torch.testing.assert_close(value, target, rtol=0, atol=0)


@pytest.mark.parametrize("style", ["colwise", "colwise_rep", "local_params", "conflict"])
@pytest.mark.timeout(180)
def test_plain_tp_native_hf_projection_matches_reference(bypass_cpu_workers, style):
    pytest.importorskip("transformers", minversion="5.23")
    timeout = bypass_cpu_workers.job_timeout
    try:
        bypass_cpu_workers.job_timeout = 90
        bypass_cpu_workers.run(_hf_plain_projection_worker, style)
    finally:
        bypass_cpu_workers.job_timeout = timeout


@pytest.fixture
def data_tensor_cpu_workers(_dist_pools):
    pool = get_live_pool(
        _dist_pools,
        ("bypass_cpu", 4),
        lambda: DistributedWorkerPool(
            world_size=4, backend="gloo", teardown_fn=default_worker_teardown, ready_timeout=180
        ),
    )
    pool.job_timeout = 120
    return pool


@pytest.mark.timeout(180)
def test_public_dp_tp_bypass_with_empty_partitioned_lane(data_tensor_cpu_workers):
    data_tensor_cpu_workers.run(_public_tp_loss_worker, "dp_tp", 1e-4)


def _functional_child_worker(rank, size, route):
    native = route != "generic"
    # Optional Transformers integration must not gate the generic Torch workers.
    from modelopt.torch.distill.plugins.transformers.functional_fsdp import (
        install_functional_fsdp_calls,
    )

    class FunctionalParent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1d = torch.nn.Conv1d(4, 8, 3, bias=False)

        def forward(self, inputs):
            return F.conv1d(inputs, self.conv1d.weight)

    torch.manual_seed(702)
    mesh = _runtime_mesh("fsdp")
    if native:
        from _test_utils.torch.transformers_families import build_model, cases
        from transformers.distributed.configuration_utils import DistributedConfig
        from transformers.distributed.utils import TransformersDeviceMesh

        from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

        local = _singleton_mesh(rank).get_group()
        groups = [local, mesh.get_group(), local]
        ranks = torch.arange(size).reshape(1, size, 1)
        manager = TransformersDeviceMesh(
            DeviceMesh.from_group(groups, "cpu", ranks, mesh_dim_names=("pp", "fsdp", "tp")),
            DeviceMesh.from_group(groups, "cpu", ranks, mesh_dim_names=("pp", "efsdp", "ep")),
        )
        model = build_model(cases(["qwen3_next"])[0], "cpu").eval()
        decoder = next(block for block in model.model.layers if hasattr(block, "linear_attn"))
        parent = decoder.linear_attn
        path = next(name for name, module in model.named_modules() if module is parent.conv1d)
        config = DistributedConfig(
            fsdp_size=size,
            **(
                {"fsdp_plan": {"model.layers.*.linear_attn.conv1d": "free_full_weight"}}
                if route == "native-adopted"
                else {}
            ),
        )
        model.config.distributed_config = config
        plan = model._resolve_parallel_plans(config)[2]
        reference = copy.deepcopy(parent)
        original_forward = parent.__dict__.get("forward")
        inputs = torch.randn(1, 4, 256, dtype=next(reference.parameters()).dtype)
        adapter = TransformersBypassAdapter(manager)
        if route == "native-adopted":
            assert plan[path] == "free_full_weight"
            # HF places the model; no ModelOpt saved placement exists before fresh adoption.
            model.maybe_distribute_model(model, config, manager)
            assert not hasattr(model, "_modelopt_bypass_placement")
            assert parent.__dict__.get("forward") is original_forward
            adapter.adopt(model)
        else:
            assert path not in plan
            adapter.parallelize(model)
        retained = adapter.context.parallel_metadata[id(model)]["plans"]["fsdp"]
        assert tuple(retained.items()) == tuple(plan.items())
        outer_group = fully_shard.state(decoder)._fsdp_param_group
        if route == "native-default":
            assert not isinstance(parent.conv1d, torch.distributed.fsdp.FSDPModule)
            assert parent.__dict__.get("forward") is original_forward
            assert any(p._module_info.module is parent.conv1d for p in outer_group.fsdp_params)
        else:
            child_group = fully_shard.state(parent.conv1d)._fsdp_param_group
            assert child_group is not outer_group
            assert {id(p.sharded_param) for p in child_group.fsdp_params}.isdisjoint(
                id(p.sharded_param) for p in outer_group.fsdp_params
            )
    else:
        model = torch.nn.Module()
        model.config = SimpleNamespace(model_type="qwen3_next")
        model.model = torch.nn.Module()
        block = torch.nn.Module()
        block.linear_attn = FunctionalParent()
        model.model.layers = torch.nn.ModuleList([block])
        model.get_decoder = lambda: model.model
        parent = block.linear_attn
        reference = copy.deepcopy(parent)
        inputs = torch.randn(2, 4, 6)
        fully_shard(parent.conv1d, mesh=mesh, reshard_after_forward=True)
    if not native:
        from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

        adapter = TransformersBypassAdapter(mesh)
        adapter.parallelize(model)
        adapter.adopt(model)
        with (
            patch.object(F, "conv1d", side_effect=RuntimeError("parent failed")),
            pytest.raises(RuntimeError, match="parent failed"),
        ):
            parent(inputs)
        assert isinstance(parent.conv1d.weight, DTensor)
    expected_shape = tuple(reference.conv1d.weight.shape)
    if route == "native-adopted":
        assert parent.__dict__.get("forward") is not original_forward
    else:
        install_functional_fsdp_calls(model)
    forward = parent.forward
    install_functional_fsdp_calls(model)
    if route == "native-default":
        assert parent.__dict__.get("forward") is original_forward
    else:
        assert parent.forward is forward
    reads = []
    if native:
        native_module = import_module(type(reference).__module__)
        conv = unwrap(native_module.causal_conv1d_fn)

        def checked_conv(inputs, weight, *args, **kwargs):
            assert tuple(weight.shape) == (expected_shape[0], expected_shape[2])
            torch.testing.assert_close(weight, reference.conv1d.weight.squeeze(1), rtol=0, atol=0)
            reads.append(tuple(weight.shape))
            return conv(inputs, weight, *args, **kwargs)

    with ExitStack() as stack, bounded_collectives(10), torch.no_grad():
        if native:
            # CPU ownership/lifecycle needs native CPU math, independent of installed CUDA kernels.
            for name in (
                "causal_conv1d_fn",
                "causal_conv1d_update",
                "torch_chunk_gated_delta_rule",
                "torch_recurrent_gated_delta_rule",
            ):
                stack.enter_context(
                    patch.object(native_module, name, unwrap(getattr(native_module, name)))
                )
        for _ in range(2):
            expected = reference(inputs)
            if native:
                # Native parent weights belong to the decoder; enter its actual FSDP forward.
                with (
                    patch.object(decoder, "forward", lambda value: parent(value)),
                    patch.object(native_module, "causal_conv1d_fn", checked_conv),
                ):
                    actual = decoder(inputs)
            else:
                actual = parent(inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            weight = parent.conv1d.weight
            assert isinstance(weight, DTensor) and weight.placements == (Shard(0),)
            assert tuple(weight.to_local().shape) == (
                expected_shape[0] // size,
                *expected_shape[1:],
            )
    if native:
        assert len(reads) == 2
    if route == "generic":
        # One rank's replaced child must refuse on every rank before placement is reused.
        if rank == 1:
            parent.conv1d = fully_shard(copy.deepcopy(reference.conv1d), mesh=mesh)
        with bounded_collectives(10), pytest.raises(ValueError, match="children changed"):
            adapter.adopt(model)
    elif route != "native-default":
        parent.conv1d = fully_shard(copy.deepcopy(reference.conv1d), mesh=mesh)
        with pytest.raises(ValueError):
            install_functional_fsdp_calls(model)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("route", ["generic", "native-default", "native-adopted"])
def test_functional_fsdp_child_gathers_weight_and_reshards(bypass_cpu_workers, route):
    pytest.importorskip("transformers", minversion="5.23")
    timeout = bypass_cpu_workers.job_timeout
    try:
        bypass_cpu_workers.job_timeout = 120
        bypass_cpu_workers.run(_functional_child_worker, route)
    finally:
        bypass_cpu_workers.job_timeout = timeout


class _DocumentTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="bypass_document_test", _attn_implementation="sdpa"
        )
        self.mlp = torch.nn.Linear(256, 16, bias=False)
        self.group = None
        self.seen = []

    def forward(self, input_ids, position_ids=None, attention_mask=None, **kwargs):
        if self.group is not None:
            dist.all_reduce(torch.zeros(1), group=self.group)
        self.seen.append((input_ids.shape[-1], attention_mask is None))
        hidden = F.one_hot(input_ids, 256).float().cumsum(1)
        return self.mlp(hidden)


def _unequal_documents_worker(rank, size, padding_failure=False):
    # Optional Transformers integration must not gate the generic Torch workers.
    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

    torch.manual_seed(703)
    teacher = _DocumentTeacher()
    tokens = torch.tensor([[1, 3, 5, 7], [9, 11, 13, 15]])
    docs = torch.tensor([[1, 1, 2, 2], [1, 1, 1, 1]])
    batch = {
        "input_ids": tokens,
        "_packed_seq_ids": docs,
        "attention_mask": torch.ones(2, 1, 4, 4, dtype=torch.bool).tril_(),
    }
    student = mtq.quantize(
        copy.deepcopy(teacher),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": "iq2_s", "backend": "ggml"},
                },
            ],
            "algorithm": "max",
        },
        lambda model: model(tokens),
    )
    reference = copy.deepcopy(student)
    units = [BypassUnit("mlp", "mlp", "mlp")]
    config = mtd.BypassConfig(
        num_steps=1,
        global_batch_size=2,
        sequence_length=4,
        max_grad_norm=1e-5,
        warmup_fraction=0,
        scheduler="constant",
    )
    expected_adapter = TransformersBypassAdapter()
    expected_adapter.student = reference
    records = []
    expected_adapter.teacher_microbatch(
        teacher, units, batch, lambda unit, record: records.append(record)
    )
    expected_statistics = [torch.zeros(()), torch.zeros((), dtype=torch.long)]
    for record in records:
        error, count = mse_statistics(
            expected_adapter.replay(reference.mlp, record), record.target, record.valid_mask
        )
        expected_statistics[0] += error.detach()
        expected_statistics[1] += count
    assert expected_statistics[1] == 8 * 16
    expected_gradients = []
    original_step = Lion.step

    def observed_step(optimizer):
        expected_gradients.append(
            [p.grad.clone() for group in optimizer.param_groups for p in group["params"]]
        )
        return original_step(optimizer)

    def run(model, target, adapter, data, runtime=None):
        plan = plan_iq_repair([model.mlp], root_model=model)
        runner = _BypassRunner(model, target, units, plan, config, adapter, runtime)
        # Observe the actual training statistics without substituting runtime math.
        original = runner._update

        def update(statistics, step):
            for actual, expected in zip(statistics["mlp"], expected_statistics, strict=True):
                torch.testing.assert_close(actual, expected)
            return original(statistics, step)

        runner._update = update
        runner.run([data])

    Lion.step = observed_step
    try:
        run(reference, copy.deepcopy(teacher), expected_adapter, batch)
        mesh = _runtime_mesh("dp")
        adapter = TransformersBypassAdapter()
        adapter.student = student
        adapter.context = torch_mesh_context(mesh)
        teacher.group = mesh.get_group()
        teacher.seen.clear()
        runtime = DistributedBypassRuntime(adapter.context, config)
        local = {key: value[rank : rank + 1] for key, value in batch.items()}
        if padding_failure == "head_setup":

            def decoder():
                if rank == 1:
                    raise OSError("output-head setup failure")
                return teacher

            with (
                bounded_collectives(10),
                # Deciding whether the task head is observed resolves the text decoder.
                patch.object(teacher, "get_decoder", decoder, create=True),
                pytest.raises(ValueError, match="output-head setup failure") as refusal,
            ):
                adapter.teacher_microbatch(teacher, units, local, lambda *_: None)
            errors = [None] * size
            dist.all_gather_object(errors, str(refusal.value), group=mesh.get_group())
            assert len(set(errors)) == 1 and not teacher.seen
            return
        if padding_failure:
            from modelopt.torch.distill.plugins.transformers import bypass as hf_bypass

            pad_document = hf_bypass.empty_document_batch

            def fail_padding(document):
                if rank == 1:
                    raise torch.OutOfMemoryError("Simulated padded document allocation failure")
                return pad_document(document)

            with (
                bounded_collectives(10),
                patch.object(hf_bypass, "empty_document_batch", fail_padding),
                pytest.raises(ValueError, match="padded document allocation") as refusal,
            ):
                adapter.teacher_microbatch(teacher, units, local, lambda *_: None)
            errors = [None] * size
            dist.all_gather_object(errors, str(refusal.value), group=mesh.get_group())
            assert len(set(errors)) == 1 and len(teacher.seen) == 1
            return
        objects = []
        original_gather = dist.all_gather_object

        def observed_gather(*args, **kwargs):
            objects.append(args[1])
            return original_gather(*args, **kwargs)

        dist.all_gather_object = observed_gather
        try:
            with bounded_collectives(10):
                adapter.teacher_microbatch(teacher, units, local, lambda *_: None)
                assert not objects
                invalid = {**local, "_packed_seq_ids": -local["_packed_seq_ids"]} if rank else local
                with pytest.raises(ValueError) as refusal:
                    adapter.teacher_microbatch(teacher, units, invalid, lambda *_: None)
                assert "nonnegative" in str(refusal.value)
                assert len(objects) == 1
        finally:
            dist.all_gather_object = original_gather
        teacher.seen.clear()
        with bounded_collectives(10):
            run(student, teacher, adapter, local, runtime)
    finally:
        Lion.step = original_step
    for actual, expected in zip(expected_gradients[1], expected_gradients[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-10)
    # Rank 1 reuses its real document with no valid loss targets.
    assert teacher.seen == ([(2, False), (2, False)] if rank == 0 else [(4, False), (4, False)])
    for name, expected in reference.state_dict().items():
        torch.testing.assert_close(student.state_dict()[name], expected, rtol=0, atol=0)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("padding_failure", [False, True, "head_setup"])
def test_unequal_document_slots_have_zero_contribution(bypass_cpu_workers, padding_failure):
    pytest.importorskip("transformers", minversion="5.23")
    bypass_cpu_workers.run(_unequal_documents_worker, padding_failure)


def _asymmetric_gradient_schedule_worker(rank, size, mismatch):

    mesh = init_device_mesh("cpu", (size,), mesh_dim_names=("dp",))
    runtime = DistributedBypassRuntime(
        BypassMeshContext(device_mesh=mesh, data_mesh=mesh, data_context_mesh=mesh),
        mtd.BypassConfig(global_batch_size=size),
    )
    parameter = torch.nn.Parameter(torch.ones(2 if rank == 0 or mismatch != "shape" else 3))
    runtime.parameter_names = {id(parameter): "mlp.weight_quantizer.global_delta"}
    runtime.parameter_meshes[id(parameter)] = [mesh]
    fields = [] if mismatch == "missing-group" and rank else [parameter]
    with pytest.raises(ValueError, match=r"gradient.*schedule"):
        runtime.validate_gradient_schedules({"mlp": fields})


@pytest.mark.parametrize("mismatch", ["missing-group", "shape"])
def test_gradient_schedule_asymmetry_is_refused_before_reductions(bypass_cpu_workers, mismatch):
    bypass_cpu_workers.run(_asymmetric_gradient_schedule_worker, mismatch)


def _tied_unit_worker(rank, size):
    mesh = _runtime_mesh("fsdp")
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    model[1].weight = model[0].weight
    fully_shard(model, mesh=mesh)
    runtime = DistributedBypassRuntime(torch_mesh_context(mesh), mtd.BypassConfig())
    # Refuse before training: per-module publication windows cannot share one tensor.
    with pytest.raises(ValueError, match="tied"):
        runtime.initialize(model, model, [BypassUnit("all", "", "")], ModuleBypassAdapter(), None)


def test_tied_unit_parameters_refuse_before_training(bypass_cpu_workers):
    bypass_cpu_workers.run(_tied_unit_worker)


def _device_qualified_backend_worker(rank, size):
    group = dist.new_group(backend="cuda:gloo", timeout=timedelta(seconds=10))
    mesh = DeviceMesh.from_group(group, "cpu", mesh_dim_names=("dp",))
    # A group without a CPU backend needs device agreement tensors.
    context = BypassMeshContext(device_mesh=mesh, process_group=group)
    assert _all_rank_max(context, rank + 1) == size


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for a cuda-only backend")
def test_agreement_uses_a_device_the_group_supports(bypass_cpu_workers):
    bypass_cpu_workers.run(_device_qualified_backend_worker)


def _unique_batch_worker(rank, size, axis, unequal):

    torch.manual_seed(67)
    teacher = torch.nn.Sequential(
        OrderedDict(
            [
                ("mlp", torch.nn.Linear(256, 256, bias=False)),
                ("activation", torch.nn.SiLU()),
                ("moe", torch.nn.Linear(256, 256, bias=False)),
            ]
        )
    )
    batch_size = 2 if axis == "fsdp" else 1
    batches = [torch.randn(batch_size, 4, 256) for _ in range(4)]
    student = mtq.quantize(
        copy.deepcopy(teacher),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": "iq2_s", "backend": "ggml"},
                },
            ],
            "algorithm": "max",
        },
        lambda m: m(batches[0]),
    )
    config = {
        "num_steps": 2,
        "global_batch_size": 2 * batch_size,
        "micro_batch_size": 1,
        "sequence_length": 4,
        "warmup_fraction": 0,
        "scheduler": "constant",
        "max_grad_norm": 1e-8,
    }
    mesh = init_device_mesh("cpu", (size,), mesh_dim_names=(axis,))
    single = init_device_mesh("cpu", (size, 1), mesh_dim_names=("owners", "dp"))["dp"]
    reference = copy.deepcopy(student)
    gradients, norms = [], []
    original_step = Lion.step

    def observed_step(optimizer):
        values = [
            p.grad.detach().clone() for group in optimizer.param_groups for p in group["params"]
        ]
        gradients.append(values)
        norms.append(sum(g.square().sum() for g in values).sqrt())
        return original_step(optimizer)

    Lion.step = observed_step
    try:
        mtd.bypass(reference, copy.deepcopy(teacher), batches, config, device_mesh=single)
    finally:
        Lion.step = original_step
    expected_gradients = gradients[:]
    gradients.clear()
    if axis == "fsdp":
        for model in (student, teacher):
            fully_shard(model.mlp, mesh=mesh)
            fully_shard(model.moe, mesh=mesh)
            fully_shard(model, mesh=mesh)
    local = batches[rank::size] if axis in ("dp", "fsdp") else batches
    if unequal is True and rank == 1:
        local = local[:1]
    if unequal:
        before = copy.deepcopy(student.state_dict())
        if unequal == "warmup" and rank == 0:

            def fail_after_fsdp(module, args, output):
                raise RuntimeError("injected warmup failure")

            # Registered after fully_shard, so FSDP's own post-forward collectives complete.
            student.register_forward_hook(fail_after_fsdp)
        with pytest.raises(ValueError):
            mtd.bypass(student, teacher, local, config, device_mesh=mesh)
        # No partially assembled global update may advance native fields.
        if axis == "dp":
            assert not any("_local_repair_state" in key for key in student.state_dict())
        assert all(torch.equal(value, before[name]) for name, value in student.state_dict().items())
        return
    forward_sizes, handles = {}, []
    if axis == "fsdp":
        for name, module in (
            ("student", student),
            ("teacher", teacher),
            ("mlp", student.mlp),
            ("moe", student.moe),
        ):
            sizes = forward_sizes[name] = []
            handles.append(
                module.register_forward_pre_hook(
                    lambda module, args, sizes=sizes: sizes.append(args[0].shape[0])
                )
            )
    Lion.step = observed_step
    try:
        mtd.bypass(student, teacher, local, config, device_mesh=mesh)
    finally:
        Lion.step = original_step
        for handle in handles:
            handle.remove()
    if axis == "fsdp":
        # One bounded warmup precedes four training microbatches on each data lane.
        assert forward_sizes == {
            "student": [1],
            "teacher": [1] * 5,
            "mlp": [1] * 5,
            "moe": [1] * 5,
        }, forward_sizes
    for actual, expected in zip(gradients, expected_gradients, strict=True):
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=1e-14)
    assert all(norm <= config["max_grad_norm"] for norm in norms)
    for name, value in reference.state_dict().items():
        actual = student.state_dict()[name]
        actual = actual.full_tensor() if isinstance(actual, DTensor) else actual
        assert actual.dtype == value.dtype, name
        actual = actual.to(device=value.device)
        if value.is_floating_point():
            torch.testing.assert_close(actual, value, rtol=0, atol=0)
        else:
            assert torch.equal(actual, value), name


@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    ("axis", "unequal"),
    [("dp", False), ("cp", False), ("fsdp", False), ("dp", True), ("fsdp", "warmup")],
)
def test_distributed_bypass_matches_unique_batch(bypass_cpu_workers, axis, unequal):
    bypass_cpu_workers.run(_unique_batch_worker, axis, unequal)


def _boundary_agreement_worker(rank, size, case):
    if case == "tp_layout":
        mesh = _runtime_mesh("tp")
        reverse = DeviceMesh("cpu", torch.arange(size).flip(0), mesh_dim_names=("tp",))
        runtime = DistributedBypassRuntime(torch_mesh_context(mesh), mtd.BypassConfig())
        target = DTensor.from_local(torch.ones(2, 2), mesh, [Shard(-1)])
        output = DTensor.from_local(torch.ones(2, 2), reverse, [Shard(1)])
        unit = BypassUnit("boundary", "boundary", "boundary")
        record = runtime.record(unit, CaptureRecord((output,), {}, target))
        with pytest.raises(ValueError, match="TP student boundary ownership"):
            runtime.replay(torch.nn.Identity(), record, ModuleBypassAdapter(), False)
        # A partial target on a mesh without a 'tp' axis has unknown ownership, not replicas.
        features = DeviceMesh.from_group(mesh.get_group(), "cpu", mesh_dim_names=("features",))
        partial = DTensor.from_local(torch.ones(2, 2), features, [Partial()])
        with pytest.raises(ValueError, match="without a 'tp' axis"):
            runtime.record(unit, CaptureRecord((partial,), {}, partial))
        return

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.left, self.right = torch.nn.Identity(), torch.nn.Identity()

        def forward(self, x):
            if case == "skip" and rank:
                return self.left(x)
            if case == "order" and rank:
                return self.left(self.right(x))
            return self.right(self.left(x))

    model = Model()
    teacher = copy.deepcopy(model)
    config = mtd.BypassConfig(global_batch_size=size, sequence_length=4)
    runtime = DistributedBypassRuntime(torch_mesh_context(_runtime_mesh("dp")), config)
    units = [BypassUnit(name, name, name) for name in ("left", "right")]
    runner = _BypassRunner(model, teacher, units, None, config, ModuleBypassAdapter(), runtime)
    with bounded_collectives(10), pytest.raises(ValueError, match="boundary execution order"):
        runner._measure([torch.ones(1, 4, 2)], training=False)


@pytest.mark.parametrize("case", ["skip", "order", "tp_layout"])
def test_streaming_boundary_ownership_and_order(bypass_cpu_workers, case):
    bypass_cpu_workers.run(_boundary_agreement_worker, case)


def _rank_preflight_worker(rank, size, failure):
    class Transformers:
        @property
        def PreTrainedModel(self):
            raise RuntimeError("injected dispatch failure")

    mesh = _runtime_mesh("dp")
    student = torch.nn.Module()
    student.mlp = torch.nn.Linear(1, 1)
    recipe = {"num_steps": -1 if failure == "config" and rank else 0, "modules": ["mlp"]}
    # Adapter dispatch inspects the loaded Transformers model class on every rank.
    modules = {"transformers": Transformers()} if rank and failure == "dispatch" else {}
    with (
        bounded_collectives(10),
        patch.dict(sys.modules, modules),
        pytest.raises(ValueError) as refusal,
    ):
        mtd.bypass(student, torch.nn.Module(), [], recipe, device_mesh=mesh)
    assert ("num_steps" if failure == "config" else "injected dispatch failure") in str(
        refusal.value
    )


@pytest.mark.parametrize("failure", ["config", "dispatch"])
def test_distributed_public_dispatch_agrees_before_adoption(bypass_cpu_workers, failure):
    bypass_cpu_workers.run(_rank_preflight_worker, failure)


def test_mask_and_mrope_preflight_validate_token_axes():
    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

    config = mtd.BypassConfig(sequence_length=4)
    with pytest.raises(ValueError, match="token"):
        ModuleBypassAdapter().validate_batch(
            {
                "hidden_states": torch.zeros(2, 4, 3),
                "valid_mask": torch.ones(2, 3, dtype=torch.bool),
            },
            config,
        )
    with pytest.raises(ValueError, match="mRoPE"):
        TransformersBypassAdapter().validate_batch(
            {"input_ids": torch.ones(2, 4, dtype=torch.long), "position_ids": torch.zeros(3, 2, 3)},
            config,
        )


def _nested_writer_read_worker(rank, size):
    from modelopt.torch.quantization.utils import enable_weight_access_and_writeback

    mesh = _runtime_mesh("fsdp")
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    fully_shard(model[1], mesh=mesh)
    fully_shard(model, mesh=mesh)
    with torch.no_grad(), enable_weight_access_and_writeback(model[1], model, rollback=True):
        staged = model[1].weight
        staged.fill_(3)
        with (
            pytest.raises(ValueError, match="overlaps an active writable"),
            enable_weight_access_and_writeback(model, model, writeback=False),
        ):
            pytest.fail("A composite reader replaced the active writer")
        assert model[1].weight is staged
        staged.add_(2)
    torch.testing.assert_close(model[1].weight.full_tensor(), torch.full((4, 4), 5.0))


def test_composite_reader_preserves_active_writer(bypass_cpu_workers):
    bypass_cpu_workers.run(_nested_writer_read_worker)


def _assert_cp_token_owners(peer_masks, valid_mask):
    owners = torch.stack(peer_masks).sum(0)
    torch.testing.assert_close(owners, valid_mask.to(torch.int64), rtol=0, atol=0)


def _flat_expert_mask_worker(rank, size):
    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

    mesh = _runtime_mesh("cp")
    adapter = TransformersBypassAdapter()
    adapter.student = torch.nn.Module()
    config = mtd.BypassConfig(sequence_length=4)
    runtime = DistributedBypassRuntime(torch_mesh_context(mesh), config)
    unit = BypassUnit("mlp", "mlp", "mlp")
    mask = torch.ones(2, 4, dtype=torch.bool)
    mask[0, 1] = False
    record = adapter.capture(unit, (), {}, torch.ones(8, 3), {"valid_mask": mask})
    actual = runtime.record(unit, record).valid_mask
    local = actual.reshape_as(mask).to(torch.int32)
    peer_masks = [torch.empty_like(local) for _ in range(size)]
    # Gather before checking any rank, so one wrong mask cannot strand a peer in the gather.
    dist.all_gather(peer_masks, local, group=mesh.get_group())
    for peer, peer_mask in enumerate(peer_masks):
        expected = torch.zeros_like(mask)
        expected[:, peer * 2 : peer * 2 + 2] = mask[:, peer * 2 : peer * 2 + 2]
        torch.testing.assert_close(peer_mask.bool(), expected)
    _assert_cp_token_owners(peer_masks, mask)
    # Sample validity covers every token of a kept sample, as on the local path (no collective).
    record = adapter.capture(
        unit, (), {}, torch.ones(2, 4, 3), {"valid_mask": torch.tensor([True, False])}
    )
    sample = torch.zeros(2, 4, dtype=torch.bool)
    sample[0, rank * 2 : rank * 2 + 2] = True
    torch.testing.assert_close(runtime.record(unit, record).valid_mask, sample)


def test_replicated_cp_flat_expert_validity(bypass_cpu_workers):
    bypass_cpu_workers.run(_flat_expert_mask_worker)


def _validation_refusal_worker(rank, size, problem):

    group = dist.new_group(timeout=timedelta(seconds=10))

    class CollectiveTeacher(torch.nn.Sequential):
        def forward(self, inputs=None, hidden_states=None):
            inputs = hidden_states if inputs is None else inputs
            inputs = inputs.clone()
            dist.all_reduce(inputs, group=group)
            return super().forward(inputs / size)

    class ResolveStudent(torch.nn.Sequential):
        def get_submodule(self, target):
            if getattr(self, "fail_lookup", False):
                raise OSError()
            return super().get_submodule(target)

    torch.manual_seed(97)
    teacher = CollectiveTeacher(OrderedDict([("mlp", torch.nn.Linear(256, 256, bias=False))]))
    batch = torch.randn(2, 4, 256)
    student = mtq.quantize(
        ResolveStudent(OrderedDict([("mlp", copy.deepcopy(teacher.mlp))])),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": "iq2_s", "backend": "ggml"},
                },
            ],
            "algorithm": "max",
        },
        lambda model: model(batch),
    )
    before = copy.deepcopy(student.state_dict())
    axis = "dp" if problem == "global_batch" else "cp"
    mesh = (
        _runtime_mesh(axis)
        if problem in ("finalization_format", "train_mask", "validation_mask")
        else init_device_mesh("cpu", (size,), mesh_dim_names=(axis,))
    )
    recipe = {"num_steps": 1, "global_batch_size": 2, "sequence_length": 4}
    if problem == "global_batch" and rank == 0:
        recipe["global_batch_size"] = 1
    if problem in ("iterator", "length", "advance", "microbatches", "validation_mask"):
        reference = copy.deepcopy(student)
        mtd.bypass(reference, copy.deepcopy(teacher), [batch], recipe, device_mesh=mesh)
        before = copy.deepcopy(reference.state_dict())
    student.fail_lookup = problem == "resolve" and rank == 1
    mutations = []
    if problem == "finalization_format" and rank == 1:

        def change_format(module, args, output):
            mutations.append(True)
            module.weight_quantizer.num_bits = "iq1_s"

        student.mlp.register_forward_hook(change_format)

    class Validation:
        def __iter__(self):
            if problem == "iterator" and rank == 1:
                raise OSError("validation iterator failure")
            return self.read()

        def read(self):
            if problem == "validation_mask" and rank == 1:
                yield {"hidden_states": batch, "valid_mask": torch.ones(1, 4, dtype=torch.bool)}
            else:
                yield batch[:1] if problem == "microbatches" and rank == 1 else batch
            if problem == "advance" and rank == 1:
                raise OSError("validation reader failure")
            if problem != "length" or rank == 0:
                yield batch

    class Training:
        def __iter__(self):
            if problem == "train_advance" and rank == 1:
                raise RuntimeError("injected training reader failure")
            if problem == "train_mask" and rank == 1:
                yield {"hidden_states": batch, "valid_mask": torch.ones(1, 4, dtype=torch.bool)}
            else:
                yield batch

    if problem == "policy" and rank:

        def fail_policy(*args, **kwargs):
            raise ValueError("injected rank-local preparation failure")
    else:
        fail_policy = IQRepairPolicy.prepare_plan

    validation = None if problem == "presence" and rank == 1 else Validation()
    try:
        with (
            patch.object(IQRepairPolicy, "prepare_plan", fail_policy),
            bounded_collectives(seconds=10),
            pytest.raises(ValueError) as refusal,
        ):
            mtd.bypass(
                student,
                teacher,
                Training(),
                recipe,
                validation_dataloader=validation,
                device_mesh=mesh,
            )
        diagnostic = {
            "presence": "validation presence must agree",
            "iterator": "validation iterator failure",
            "length": "unequal validation schedules",
            "advance": "validation reader failure",
            "microbatches": "unequal validation schedules",
            "resolve": "OSError",
            "global_batch": "Global batch must divide",
        }.get(problem)
        # Each injected fault, not an unrelated refusal, must stop the run.
        assert diagnostic is None or diagnostic in str(refusal.value), str(refusal.value)
        if problem == "policy":
            assert "injected rank-local preparation failure" in str(refusal.value)
        if problem == "train_advance":
            assert "injected training reader failure" in str(refusal.value)
        if problem in ("train_mask", "validation_mask"):
            assert "Bypass loss mask must match the original batch's sample dimension" in str(
                refusal.value
            )
        if problem == "finalization_format":
            assert "native IQ format changed during repair" in str(refusal.value)
            assert bool(mutations) == (rank == 1)
        # A rank-local finalization refusal names the failure only on its own rank.
        if problem in ("global_batch", "train_mask", "validation_mask"):
            errors = [None] * size
            dist.all_gather_object(errors, str(refusal.value), group=group)
            assert len(set(errors)) == 1
        assert all(torch.equal(value, before[name]) for name, value in student.state_dict().items())
        assert not any("_local_repair_state" in name for name in student.state_dict())
    finally:
        dist.destroy_process_group(group)


@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "problem",
    [
        "presence",
        "iterator",
        "length",
        "advance",
        "microbatches",
        "train_advance",
        "policy",
        "resolve",
        "global_batch",
        "finalization_format",
        "train_mask",
        "validation_mask",
    ],
)
def test_distributed_bypass_refuses_unequal_validation(bypass_cpu_workers, problem):
    timeout = bypass_cpu_workers.job_timeout
    try:
        bypass_cpu_workers.job_timeout = 60
        bypass_cpu_workers.run(_validation_refusal_worker, problem)
    finally:
        bypass_cpu_workers.job_timeout = timeout


@pytest.mark.timeout(180)
def test_native_geometry_preflight_matches_physical_field_ownership(bypass_cpu_workers):
    pytest.importorskip("transformers", minversion="5.23")
    bypass_cpu_workers.run(_native_geometry_preflight_worker)


def _linear_pair():
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8, bias=False), torch.nn.Linear(8, 8, bias=False)
    )
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        ],
        "algorithm": "max",
    }
    return mtq.quantize(model, config, lambda model: model(torch.randn(2, 8)))


def _native_packed_tp_worker(rank, size, format_name, style, device_type):
    # The native HF TP interface is optional and requires Transformers 5.23.
    from modelopt.torch.distill.plugins.transformers.parallel import (
        apply_hf_tensor_parallelism,
        validate_hf_tensor_parallelism,
    )

    assert size == (4 if device_type == "cuda" else 2)
    if device_type == "cuda":
        torch.cuda.set_device(rank)
    device = torch.device(device_type)
    dtype = torch.bfloat16 if device_type == "cuda" else torch.float32
    mesh = init_device_mesh(device_type, (size,), mesh_dim_names=("tp",))
    context = torch_mesh_context(mesh)
    torch.manual_seed(73)
    model = mtq.quantize(
        torch.nn.Sequential(torch.nn.Linear(256, 16, bias=False, device=device, dtype=dtype)),
        {"quant_cfg": [{"quantizer_name": "*", "enable": False}], "algorithm": None},
    )
    layer = model[0]
    quantizer = layer.weight_quantizer
    if format_name == "fp8":
        native, scale = FP8QTensor.quantize(layer.weight.detach(), axis=0)
        double_scale = None
        attributes = {"num_bits": (4, 3), "axis": 0}
    else:
        native, scale, double_scale = NVFP4QTensor.quantize(
            layer.weight.detach(), 16, try_tensorrt=False
        )
        attributes = {
            "num_bits": (2, 1),
            "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
        }
    quantizer.set_from_attribute_config(
        QuantizerAttributeConfig(**attributes, fake_quant=False, enable=True)
    )
    quantizer._set_buffer("_scale", scale)
    if double_scale is not None:
        quantizer._set_buffer("_double_scale", double_scale)
    layer.weight = QTensorWrapper(native)
    original_codes = native._quantized_data.contiguous().view(torch.uint8).clone()
    decoded = native.dequantize(
        scale=scale, double_scale=double_scale, block_sizes=quantizer.block_sizes
    )
    plan = {"0.weight": style, "0": style}
    validate_hf_tensor_parallelism(model, mesh, plan)
    prepare_packed_weights_for_tp(model)
    apply_hf_tensor_parallelism(model, mesh, plan)
    prepare_quantizer_partitions(model, context)

    dim = 0 if style == "colwise" else 1
    width = decoded.shape[dim] // size
    expected_weight = decoded.narrow(dim, rank * width, width)
    assert isinstance(layer.weight, DTensor)
    assert layer.weight.device_mesh == mesh
    assert layer.weight.placements == (Shard(dim),)
    assert tuple(layer.weight.shape) == (16, 256)
    assert not layer.weight.requires_grad
    local = layer.weight.to_local()
    assert local.shape == expected_weight.shape
    torch.testing.assert_close(local, expected_weight, rtol=0, atol=0)
    assert quantizer.is_enabled and quantizer.fake_quant
    pinned = get_pinned_native_weight(quantizer, local)
    assert type(pinned) is type(native)
    assert pinned.metadata["shape"] == tuple(expected_weight.shape)
    columns_per_byte = 2 if format_name == "nvfp4" else 1
    physical_codes = original_codes.reshape(16, 256 // columns_per_byte)
    code_width = width // columns_per_byte if dim == 1 else width
    expected_codes = physical_codes.narrow(dim, rank * code_width, code_width)
    assert torch.equal(quantizer._native_weight_codes.flatten(), expected_codes.flatten())
    torch.testing.assert_close(quantizer(local), expected_weight, rtol=0, atol=0)

    inputs = torch.randn(
        3, expected_weight.shape[1], device=device, dtype=dtype, requires_grad=True
    )
    reference_inputs = inputs.detach().clone().requires_grad_()
    projection = F.linear(inputs, quantizer(local))
    reference_projection = F.linear(reference_inputs, expected_weight)
    torch.testing.assert_close(projection, reference_projection, rtol=0, atol=0)
    cotangent = torch.randn_like(projection)
    projection.backward(cotangent)
    reference_projection.backward(cotangent)
    torch.testing.assert_close(inputs.grad, reference_inputs.grad, rtol=0, atol=0)

    dense_inputs = torch.randn(3, 256, device=device, dtype=dtype, requires_grad=True)
    dense_output = F.linear(dense_inputs, decoded)
    dense_cotangent = torch.randn_like(dense_output)
    dense_output.backward(dense_cotangent)
    # HF colwise accepts replicated inputs; rowwise accepts the local input-column shard.
    model_inputs = (
        (
            dense_inputs.detach()
            if dim == 0
            else dense_inputs.detach().narrow(1, rank * width, width)
        )
        .clone()
        .requires_grad_()
    )
    actual = model(model_inputs)
    assert not isinstance(actual, DTensor)
    expected = (
        dense_output.detach().narrow(1, rank * width, width) if dim == 0 else dense_output.detach()
    )
    output_cotangent = (
        dense_cotangent.narrow(1, rank * width, width) if dim == 0 else dense_cotangent
    )
    # Only rowwise forward and colwise input backward reorder sums across ranks.
    tolerance = (
        {"rtol": 0.015, "atol": 0.02} if dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 1e-6}
    )
    exact = {"rtol": 0, "atol": 0}
    torch.testing.assert_close(
        actual, expected, **(exact if dim == 0 and device_type == "cpu" else tolerance)
    )
    actual.backward(output_cotangent)
    expected_grad = (
        dense_inputs.grad if dim == 0 else dense_inputs.grad.narrow(1, rank * width, width)
    )
    torch.testing.assert_close(
        model_inputs.grad,
        expected_grad,
        **(tolerance if dim == 0 or device_type == "cuda" else exact),
    )
    assert layer.weight.grad is None
    assert get_pinned_native_weight(quantizer, layer.weight.to_local()) is not None
    assert torch.equal(quantizer._native_weight_codes.flatten(), expected_codes.flatten())


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("format_name", ["fp8", "nvfp4"])
@pytest.mark.parametrize("style", ["colwise", "rowwise"])
@pytest.mark.timeout(180)
def test_native_packed_tp_preserves_codes_projection_and_input_vjp(
    request, format_name, style, device_type
):
    workers = request.getfixturevalue(
        "native_workers" if device_type == "cuda" else "bypass_cpu_workers"
    )
    workers.run(_native_packed_tp_worker, format_name, style, device_type)


@pytest.mark.parametrize("format_name", ["iq", "fp8", "nvfp4"])
@pytest.mark.timeout(60)
def test_native_mesh_adoption_preserves_forward_and_hooks(tmp_path, format_name):
    pytest.importorskip("transformers", minversion="5.23")
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.distributed.utils import TransformersDeviceMesh

    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

    if dist.is_initialized():
        pytest.skip("This single-process adoption case owns its isolated Gloo group")
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        manager = TransformersDeviceMesh(
            init_device_mesh(
                "cpu", (1, 1, 1, 1), mesh_dim_names=("pp", "dp_replicate", "fsdp", "tp")
            ),
            init_device_mesh(
                "cpu", (1, 1, 1, 1), mesh_dim_names=("pp", "dp_replicate", "efsdp", "ep")
            ),
        )
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_cache=False,
        )
        config._attn_implementation = "eager"
        teacher = LlamaForCausalLM(config).eval()
        batch = {"input_ids": torch.randint(3, 32, (1, 4))}
        adapter = TransformersBypassAdapter(manager)
        student = mtq.quantize(
            copy.deepcopy(teacher),
            {
                "quant_cfg": [
                    {"quantizer_name": "*", "enable": False},
                    *[
                        {"quantizer_name": pattern, "cfg": {"num_bits": "iq2_s", "backend": "ggml"}}
                        for pattern in adapter.weight_patterns(teacher)
                    ],
                ],
                "algorithm": "max",
            },
            lambda m: m(**batch),
        )
        if format_name != "iq":
            layer = student.model.layers[0].self_attn.q_proj
            attributes = (
                {"num_bits": (4, 3), "axis": 0}
                if format_name == "fp8"
                else {
                    "num_bits": (2, 1),
                    "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                }
            )
            quantizer = layer.weight_quantizer = TensorQuantizer(
                QuantizerAttributeConfig(**attributes)
            )
            quantizer.pre_quant_scale = torch.linspace(0.75, 1.25, 256)
            mtq.compress(
                student,
                config={"compress": {"default": False, "*self_attn.q_proj*": True}},
            )
            layer._use_real_quant_gemm = True
            packed = layer.weight
            assert isinstance(packed, QTensorWrapper)
            native = packed.get_qtensor()
            assert type(native) is (FP8QTensor if format_name == "fp8" else NVFP4QTensor)
            native_metadata = copy.deepcopy(native.metadata)
            codes = native._quantized_data.contiguous().view(torch.uint8).clone()
            buffers = {name: value.clone() for name, value in quantizer.named_buffers()}
            assert not quantizer.fake_quant
            assert quantizer._enable_pre_quant_scale and not quantizer.rotate_is_enabled
        with torch.no_grad():
            expected = student(**batch).logits
        hooks = [(m, len(m._forward_hooks), len(m._forward_pre_hooks)) for m in student.modules()]
        assert (
            mtd.bypass(student, teacher, [batch], {"num_steps": 0}, device_mesh=manager) is student
        )
        if format_name != "iq":
            assert layer.weight is packed
            assert isinstance(layer.weight, QTensorWrapper)
            restored = layer.weight.get_qtensor()
            assert type(restored) is type(native)
            assert restored.metadata == native_metadata
            assert torch.equal(restored._quantized_data.contiguous().view(torch.uint8), codes)
            assert dict(quantizer.named_buffers()).keys() == buffers.keys()
            for name, value in quantizer.named_buffers():
                assert torch.equal(
                    value.contiguous().reshape(-1).view(torch.uint8),
                    buffers[name].contiguous().reshape(-1).view(torch.uint8),
                )
            assert not quantizer.fake_quant
            assert quantizer._enable_pre_quant_scale and not quantizer.rotate_is_enabled
            assert layer._use_real_quant_gemm
        assert student._mesh_manager is manager
        assert adapter.parallelize(student) is student
        assert adapter.parallelize(student) is student
        with torch.no_grad():
            torch.testing.assert_close(student(**batch).logits, expected, rtol=0, atol=0)
        assert all(
            len(m._forward_hooks) == after and len(m._forward_pre_hooks) == before
            for m, after, before in hooks
        )
    finally:
        dist.destroy_process_group()


def _native_projection_worker(rank, size, frozen_format, layout=None):
    from _test_utils.torch.transformers_models import get_tiny_qwen3_moe
    from transformers.distributed.utils import TransformersDeviceMesh

    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

    assert size == 4
    torch.cuda.set_device(rank)
    torch.manual_seed(61)
    with torch.device("cuda", rank):
        model = get_tiny_qwen3_moe(
            vocab_size=128,
            hidden_size=256,
            intermediate_size=512,
            moe_intermediate_size=256,
            num_attention_heads=4,
            max_position_embeddings=1024,
            mlp_only_layers=[0],
            num_experts_per_tok=1,
            use_cache=False,
            attn_implementation="eager",
            experts_implementation="eager",
        ).eval()
    with torch.no_grad():
        model.model.layers[1].mlp.gate.weight.zero_()
    teacher = copy.deepcopy(model) if layout is not None else None
    batch = {"input_ids": torch.randint(3, 100, (2, 8), device=torch.device("cuda", rank))}
    frozen_cfg = (
        {"num_bits": (4, 3), "axis": None}
        if frozen_format == "fp8"
        else {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}}
    )
    mtq.quantize(
        model,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*mlp*weight_quantizer*",
                    "cfg": {"num_bits": "iq1_m", "backend": "ggml"},
                },
                {"quantizer_name": "*mlp.gate.weight_quantizer*", "enable": False},
                {"quantizer_name": "*mlp.experts.down_proj_weight_quantizers*", "cfg": frozen_cfg},
            ],
            "algorithm": "max",
        },
        lambda m: m(**batch),
    )
    with torch.no_grad():
        expected = model(**batch).logits.detach().cpu()
    batches = [
        {"input_ids": torch.randint(3, 100, (1, 8), device=torch.device("cuda", rank))}
        for _ in range(16)
    ]
    recipe = {
        "num_steps": 2,
        "global_batch_size": 8,
        "sequence_length": 8,
        "warmup_fraction": 0,
        "scheduler": "constant",
        "max_grad_norm": 1e-8,
    }
    traces, phase, trace_index = [], "reference", 0
    original_clip = DistributedBypassRuntime.clip_gradients

    def observed_clip(runtime, fields, max_norm):
        nonlocal trace_index
        selected = {id(p) for p in fields}
        values = {}
        for quantizer in runtime.student.modules():
            state = getattr(quantizer, "_local_repair_state", None)
            if state is None:
                continue
            for _, parameter in state.named_parameters():
                if id(parameter) in selected:
                    values[runtime.parameter_names[id(parameter)]] = (
                        None if parameter.grad is None else parameter.grad.detach().float().cpu(),
                        state.weight_shape,
                        state.format.block_size,
                    )
        norm = original_clip(runtime, fields, max_norm)
        if phase == "reference":
            traces.append((values, norm.detach().cpu()))
        else:
            expected_values, expected_norm = traces[trace_index]
            trace_index += 1
            torch.testing.assert_close(norm.detach().cpu(), expected_norm, rtol=0.03, atol=0)
            for key, (actual, shape, block) in values.items():
                expected, full_shape, _ = expected_values[key]
                if expected is None:
                    assert actual is None or not bool(actual.count_nonzero())
                    continue
                assert actual is not None
                if shape != full_shape:
                    # This fixture has ordinary gate/up/down matrices: align
                    # native TP rows or complete K blocks with the full oracle.
                    view = expected.reshape(
                        full_shape[0], full_shape[1] // block, *expected.shape[1:]
                    )
                    dimension = 0 if shape[0] != full_shape[0] else 1
                    expected = view.chunk(runtime.context.tensor_mesh.size(), dim=dimension)[
                        runtime.context.tensor_mesh.get_local_rank()
                    ].reshape_as(actual)
                error = (actual - expected).norm() / expected.norm().clamp_min(1e-20)
                assert error < 0.03, (key, error.item())
        return norm

    if layout is not None:
        single = init_device_mesh("cuda", (4, 1), mesh_dim_names=("owners", "dp"))["dp"]
        reference = copy.deepcopy(model)
        DistributedBypassRuntime.clip_gradients = observed_clip
        try:
            mtd.bypass(reference, copy.deepcopy(teacher), batches, recipe, device_mesh=single)
        finally:
            DistributedBypassRuntime.clip_gradients = original_clip
        with torch.no_grad():
            expected = reference(**batch).logits.detach().cpu()
    fsdp, tp, efsdp, ep = (4, 1, 2, 2) if layout == "ep2-replica2" else (2, 2, 1, 4)
    manager = TransformersDeviceMesh(
        init_device_mesh(
            "cuda", (1, 1, fsdp, tp), mesh_dim_names=("pp", "dp_replicate", "fsdp", "tp")
        ),
        init_device_mesh(
            "cuda", (1, 1, efsdp, ep), mesh_dim_names=("pp", "dp_replicate", "efsdp", "ep")
        ),
    )
    adapter = TransformersBypassAdapter(manager)
    adapter.parallelize(model)
    metadata = adapter.context.parallel_metadata[id(model)]
    assert all(len(ids) == 4 // ep for ids in metadata["expert_global_ids"].values())
    if layout is not None:
        adapter.parallelize(teacher)
        frozen = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
            if "experts.down_proj" in name or ".mlp.gate." in name
        }
        lane = adapter.context.data_mesh.get_local_rank()
        local = [
            batches[step * 8 + index]
            for step in range(2)
            for index in range(lane, 8, adapter.context.dp_size)
        ]
        phase = "native"
        DistributedBypassRuntime.clip_gradients = observed_clip
        try:
            mtd.bypass(model, teacher, local, recipe, device_mesh=manager)
        finally:
            DistributedBypassRuntime.clip_gradients = original_clip
        assert trace_index == len(traces)
        for name, value in frozen.items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    with torch.no_grad():
        actual = model(**batch).logits
        actual = actual.full_tensor() if isinstance(actual, DTensor) else actual
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.015, atol=0.02)


@pytest.mark.parametrize("frozen_format", ["fp8", "nvfp4"])
@pytest.mark.timeout(300)
def test_native_iq_placement_preserves_projection(native_workers, frozen_format):
    pytest.importorskip("transformers", minversion="5.23")
    native_workers.run(_native_projection_worker, frozen_format)


@pytest.mark.parametrize("layout", ["tp2-fsdp2-ep4", "ep2-replica2"])
@pytest.mark.parametrize("frozen_format", ["fp8", "nvfp4"])
@pytest.mark.timeout(300)
def test_native_owner_updates_match_reference(native_workers, layout, frozen_format):
    pytest.importorskip("transformers", minversion="5.23")
    native_workers.run(_native_projection_worker, frozen_format, layout)


def _native_geometry_preflight_worker(rank, size):
    # Stable 5.23 private modules exist only after the module-level version gate.
    from transformers import Qwen3MoeConfig
    from transformers.distributed.expert_parallel import MoEParamShard
    from transformers.distributed.tensor_parallel import ALL_PARALLEL_STYLES
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    from modelopt.torch.quantization.plugins.huggingface import register_fused_experts_on_the_fly

    mesh = init_device_mesh("cpu", (size,), mesh_dim_names=("tp",))
    with pytest.raises(ValueError, match="one-dimensional"):
        validate_hf_tensor_parallelism(
            torch.nn.Module(), init_device_mesh("cpu", (1, size), mesh_dim_names=("dp", "tp"))
        )
    pair = _linear_pair()
    for plan in (
        # HF would shard the weight before failing on the module style.
        {"0.weight": "colwise", "0": "unknown_style"},
        # A colwise forward hook cannot consume a rowwise local weight.
        {"0.weight": "rowwise", "0": "colwise"},
    ):
        with pytest.raises(ValueError):
            validate_hf_tensor_parallelism(pair, mesh, plan)
    validate_hf_tensor_parallelism(pair, mesh, {"0.weight": "colwise", "0": "colwise_rep"})
    # One threshold cannot serve both a sharded and an unsharded weight.
    pair[1].weight_quantizer = pair[0].weight_quantizer
    before = copy.deepcopy(pair.state_dict())
    with pytest.raises(ValueError, match="incompatible TP layouts"):
        validate_hf_tensor_parallelism(pair, mesh, {"0.weight": "colwise"})
    validate_hf_tensor_parallelism(pair, mesh, {"0.weight": "colwise", "1.weight": "colwise"})
    assert all(torch.equal(value, before[name]) for name, value in pair.state_dict().items())
    apply_hf_tensor_parallelism(pair, mesh, {"0.weight": "colwise"})
    with pytest.raises(ValueError, match="incompatible TP layouts"):
        _tp_quantizer_layouts(pair)
    expert_mesh = init_device_mesh("cpu", (size,), mesh_dim_names=("ep",))
    torch.manual_seed(54)
    config = Qwen3MoeConfig(
        hidden_size=8, moe_intermediate_size=8, num_experts=4, num_experts_per_tok=1
    )
    config._experts_implementation = "eager"
    original = torch.nn.Module()
    original.experts = Qwen3MoeExperts(config)
    with torch.no_grad():
        for parameter in original.parameters():
            parameter.normal_(std=0.3)
    register_fused_experts_on_the_fly(original)
    mtq.quantize(
        original,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*gate_up_proj_weight_quantizers*",
                    # Clipped STE saves the placed threshold for backward.
                    "cfg": {"num_bits": 8, "axis": 0, "pass_through_bwd": False},
                },
            ],
            "algorithm": "max",
        },
        lambda model: model.experts(
            torch.randn(4, 8), torch.arange(4).reshape(4, 1), torch.ones(4, 1)
        ),
    )
    before = copy.deepcopy(original.state_dict())
    parameter = original.experts.gate_up_proj
    quantizers = original.experts.gate_up_proj_weight_quantizers
    with pytest.raises(ValueError, match="physical matrix or fused expert views"):
        validate_hf_tensor_parallelism(original, mesh, {"experts.gate_up_proj": "grouped_gemm"})
    # The same whole-expert placement is legal on EP and must remain metadata-only here.
    _validate_parameter_geometry(
        original.experts,
        "gate_up_proj",
        ALL_PARALLEL_STYLES["grouped_gemm"],
        expert_mesh,
        "experts.gate_up_proj",
        allow_expert_axis=True,
    )
    with pytest.raises(ValueError, match="physical matrix or fused expert views"):
        _validate_parameter_geometry(
            original.experts,
            "gate_up_proj",
            MoEParamShard(_StridedShard(0, split_factor=2), shards_expert_dim=True),
            expert_mesh,
            "experts.gate_up_proj",
            allow_expert_axis=True,
        )
    assert original.experts.gate_up_proj is parameter
    assert original.experts.num_experts == 4 and len(quantizers) == 4
    assert all(torch.equal(value, before[name]) for name, value in original.state_dict().items())
    for style in ("packed_colwise", "rowwise"):
        model = copy.deepcopy(original)
        plan = validate_hf_tensor_parallelism(model, mesh, {"experts.gate_up_proj": style})
        apply_hf_tensor_parallelism(model, mesh, plan)
        # Adoption compares each resolved style with the realized parameter placement.
        for check, matches in (
            (style, True),
            ({"packed_colwise": "rowwise"}.get(style, "packed_colwise"), False),
        ):
            with (
                contextlib.nullcontext()
                if matches
                else pytest.raises(ValueError, match="installed")
            ):
                _validate_parameter_geometry(
                    model.experts,
                    "gate_up_proj",
                    ALL_PARALLEL_STYLES[check],
                    mesh,
                    "experts.gate_up_proj",
                    check_installed=True,
                )
        context = BypassMeshContext(device_mesh=mesh)
        placed = model.experts.gate_up_proj_weight_quantizers
        global_amax = [quantizer.amax for quantizer in placed]
        if rank == 1:
            placed[0].enable_calib()
        # A single rank's refusal stops every rank before any field changes.
        with pytest.raises(ValueError, match="calibration must be disabled"):
            prepare_quantizer_partitions(model, context)
        assert all(q.amax is amax for q, amax in zip(placed, global_amax))
        placed[0].disable_calib()
        # PTQ and evaluation callers may hold inference mode; fields must still train.
        with torch.inference_mode():
            prepare_quantizer_partitions(model, context)
        local = model.experts.gate_up_proj.to_local()
        for index, quantizer in enumerate(model.experts.gate_up_proj_weight_quantizers):
            reference_weight = quantizers[index](parameter[index])
            amax = quantizers[index].amax
            if style == "packed_colwise":
                rows = torch.cat((torch.arange(4) + rank * 4, torch.arange(4) + 8 + rank * 4))
                reference_weight, amax = reference_weight[rows], amax[rows]
            else:
                reference_weight = reference_weight[:, rank * 4 : (rank + 1) * 4]
            torch.testing.assert_close(quantizer.amax, amax, rtol=0, atol=0)
            inputs = torch.randn(3, local.shape[-1], requires_grad=True)
            expected_inputs = inputs.detach().clone().requires_grad_()
            actual = F.linear(inputs, quantizer(local[index]))
            expected = F.linear(expected_inputs, reference_weight)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual.square().sum().backward()
            expected.square().sum().backward()
            torch.testing.assert_close(inputs.grad, expected_inputs.grad, rtol=0, atol=0)


def _native_ep_transport_policy_worker(rank, size):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from transformers.distributed.configuration_utils import DistributedConfig
    from transformers.distributed.expert_parallel import AllReduceEP, AllToAllEP
    from transformers.distributed.utils import TransformersDeviceMesh

    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

    manager = TransformersDeviceMesh(
        init_device_mesh(
            "cpu", (1, 1, 1, size), mesh_dim_names=("pp", "dp_replicate", "fsdp", "tp")
        ),
        init_device_mesh(
            "cpu", (1, 1, 1, size), mesh_dim_names=("pp", "dp_replicate", "efsdp", "ep")
        ),
    )
    torch.manual_seed(109)
    config = Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        num_experts=2,
        num_experts_per_tok=1,
        max_position_embeddings=16,
        use_cache=False,
    )
    config._attn_implementation = config._experts_implementation = "eager"
    reference = Qwen3MoeForCausalLM(config).eval()
    with torch.no_grad():
        reference.model.layers[0].mlp.gate.weight.zero_()
    tokens = torch.tensor([[1, 3, 5, 7]])
    with torch.no_grad():
        expected = reference(tokens).logits

    calls, routed = {}, set()
    original_all_to_all, original_all_reduce = AllToAllEP.__call__, AllReduceEP.__call__

    def observe(implementation, name, inputs, indices, weights):
        calls[name] = calls.get(name, 0) + 1
        local = indices.to_local() if isinstance(indices, DTensor) else indices
        routed.update(local.reshape(-1).tolist())
        original = original_all_to_all if name == "all_to_all" else original_all_reduce
        return original(implementation, inputs, indices, weights)

    def traced_all_to_all(implementation, inputs, indices, weights):
        return observe(implementation, "all_to_all", inputs, indices, weights)

    def traced_all_reduce(implementation, inputs, indices, weights):
        return observe(implementation, "all_reduce", inputs, indices, weights)

    AllToAllEP.__call__, AllReduceEP.__call__ = traced_all_to_all, traced_all_reduce
    try:
        for policy in ("auto", "all_to_all", "all_reduce"):
            calls.clear()
            routed.clear()
            model = copy.deepcopy(reference)
            model.config.distributed_config = DistributedConfig(
                tp_size=size, fsdp_size=1, ep_size=size, ep_implementation=policy
            )
            adapter = TransformersBypassAdapter(manager)
            if policy == "all_reduce":
                before = copy.deepcopy(model.state_dict())
                parameters = dict(model.named_parameters())
                plans = {
                    name: (name in model.__dict__, copy.deepcopy(getattr(model, name, None)))
                    for name in ("_tp_plan", "_ep_plan", "_fsdp_plan")
                }
                hooks = [
                    (module, tuple(module._forward_hooks), tuple(module._forward_pre_hooks))
                    for module in model.modules()
                ]
                with pytest.raises(ValueError, match="ep_implementation"):
                    adapter.parallelize(model)
                assert all(model.get_parameter(name) is value for name, value in parameters.items())
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, before[name], rtol=0, atol=0)
                for name, (owned, plan) in plans.items():
                    assert (name in model.__dict__) == owned
                    assert getattr(model, name, None) == plan
                for module, forward, pre in hooks:
                    assert tuple(module._forward_hooks) == forward
                    assert tuple(module._forward_pre_hooks) == pre
                assert getattr(model, "_mesh_manager", None) is None
                assert "_modelopt_bypass_placement" not in model.__dict__
                assert id(model) not in adapter.context.parallel_metadata
                assert not calls
                with torch.no_grad():
                    torch.testing.assert_close(model(tokens).logits, expected, rtol=0, atol=0)
                continue
            adapter.parallelize(model)
            metadata = adapter.context.parallel_metadata[id(model)]
            assert metadata["ep_implementation"] == policy
            with torch.no_grad():
                actual = model(tokens).logits
                actual = actual.full_tensor() if isinstance(actual, DTensor) else actual
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            transport = "all_reduce" if policy == "auto" else "all_to_all"
            assert calls == {transport: 1}, (policy, calls)
            assert len(routed) == 1
            local_ids = metadata["expert_global_ids"]["model.layers.0.mlp.experts"]
            empty_owner = torch.tensor(int(not routed.intersection(local_ids)))
            dist.all_reduce(empty_owner)
            assert empty_owner.item() == size - 1
    finally:
        AllToAllEP.__call__, AllReduceEP.__call__ = original_all_to_all, original_all_reduce


@pytest.mark.timeout(240)
def test_native_ep_transport_policy_reaches_hf_dispatcher(bypass_cpu_workers):
    bypass_cpu_workers.run(_native_ep_transport_policy_worker)


def _native_context_replica_worker(rank, size):
    from transformers.distributed.utils import TransformersDeviceMesh

    shards = size // 4
    assert size in (4, 8)
    shape = (1, 2, 2, shards, 1)
    dense = init_device_mesh(
        "cpu", shape, mesh_dim_names=("pp", "dp_replicate", "cp", "fsdp", "tp")
    )
    expert = init_device_mesh(
        "cpu", shape, mesh_dim_names=("pp", "dp_replicate", "cp", "efsdp", "ep")
    )
    manager = TransformersDeviceMesh(dense, expert)
    if size == 4:
        # Shared pipeline/replica axes must name the same rank groups in both views.
        mismatched = TransformersDeviceMesh(
            init_device_mesh(
                "cpu", (1, 2, 1, 2), mesh_dim_names=("pp", "dp_replicate", "fsdp", "tp")
            ),
            init_device_mesh(
                "cpu", (2, 1, 1, 2), mesh_dim_names=("pp", "dp_replicate", "efsdp", "ep")
            ),
        )
        with pytest.raises(ValueError, match="rank groups"):
            native_mesh_context(mismatched)
    for context in (native_mesh_context(manager), torch_mesh_context(dense)):
        assert context.dp_size == 2 * shards
        assert context.context_mesh.size() == 2
        assert context.data_context_mesh.size() == context.expert_replica_mesh.size() == size
        assert dist.get_process_group_ranks(context.data_mesh.get_group()) == [
            peer for peer in range(size) if (peer // shards) % 2 == (rank // shards) % 2
        ]
        for mesh in (context.data_context_mesh, context.expert_replica_mesh):
            assert dist.get_process_group_ranks(mesh.get_group()) == list(range(size))
        base = rank // (2 * shards) * 2 * shards + rank % shards
        assert dist.get_process_group_ranks(context.context_mesh.get_group()) == [
            base,
            base + shards,
        ]


@pytest.mark.timeout(240)
@pytest.mark.parametrize("bypass_cpu_workers", [4, 8], indirect=True)
def test_native_context_combines_cp_and_data_replicas(bypass_cpu_workers):
    bypass_cpu_workers.run(_native_context_replica_worker)


@pytest.mark.parametrize("input_name", ["input_ids", "inputs_embeds"])
@pytest.mark.parametrize("mask_shape", [(1,), (1, 4), None])
def test_padded_document_retains_forward_context(input_name, mask_shape):
    # Optional HF-backed helper import follows the test's integration admission.
    pytest.importorskip("transformers", minversion="5.23")
    from modelopt.torch.distill.plugins.transformers.packing import empty_document_batch

    batch = {
        "input_ids": torch.tensor([[255, 3, 5, 7]]),
        "position_ids": torch.arange(4).reshape(1, 1, 4).expand(3, 1, 4),
        "pixel_values": torch.randn(1, 3, 2, 2),
        "attention_mask": torch.ones(1, 4, dtype=torch.bool),
        "valid_mask": torch.tensor([[False, True, True, True]]),
        "loss_mask": torch.tensor([[False, True, True, True]]),
    }
    padded = empty_document_batch(batch)
    # Vision placeholders need their image data; mRoPE must retain its three axes.
    for name in ("input_ids", "position_ids", "pixel_values", "attention_mask"):
        assert padded[name] is batch[name]
    assert not padded["valid_mask"].any() and not padded["loss_mask"].any()
    assert batch["valid_mask"].any() and batch["loss_mask"].any()
    if input_name == "inputs_embeds":
        batch["inputs_embeds"] = torch.randn(1, 4, 8)
        del batch["input_ids"]
    if mask_shape is None:
        batch.pop("valid_mask")
    else:
        batch["valid_mask"] = torch.ones(mask_shape, dtype=torch.bool)
    batch["loss_mask"] = None
    padded = empty_document_batch(batch)
    expected_shape = (1, 4) if mask_shape is None else mask_shape
    assert padded["valid_mask"].shape == expected_shape
    assert padded["loss_mask"] is None
    prediction = torch.randn(*expected_shape, 8, requires_grad=True)
    loss, count = mse_statistics(prediction, torch.ones_like(prediction), padded["valid_mask"])
    loss.backward()
    assert loss == count == 0 and not prediction.grad.any()


def _torch_mesh_axis_order_worker(rank, size, axes):
    mesh = init_device_mesh("cpu", (2, size // 2, 1), mesh_dim_names=axes)
    context = torch_mesh_context(mesh)
    tensor_axis = axes.index("tp")
    expected = mesh.mesh.select(tensor_axis, mesh.get_coordinate()[tensor_axis]).flatten().tolist()
    assert dist.get_process_group_ranks(context.data_context_mesh.get_group()) == expected
    assert dist.get_process_group_ranks(context.expert_replica_mesh.get_group()) == expected


@pytest.mark.parametrize("axes", [("dp", "tp", "cp"), ("tp", "cp", "dp"), ("cp", "dp", "tp")])
def test_torch_mesh_axis_order_is_validated(bypass_cpu_workers, axes):
    bypass_cpu_workers.run(_torch_mesh_axis_order_worker, axes)


def test_native_tp_output_registry_aliases():
    # Optional native-HF imports follow stable5.23 admission.
    pytest.importorskip("transformers", minversion="5.23")
    from transformers.distributed.tensor_parallel import ALL_PARALLEL_STYLES

    from modelopt.torch.distill.plugins.transformers.parallel import _tp_output_layouts

    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    with patch.dict(ALL_PARALLEL_STYLES, {"bypass_test_alias": ALL_PARALLEL_STYLES["colwise"]}):
        outputs = _tp_output_layouts(model, {"0": "bypass_test_alias"})
        assert outputs["0"] == Shard(-1)
    # Aliases of built-ins without output_layouts keep their registered output contract.
    aliases = {
        f"bypass_test_{key}": ALL_PARALLEL_STYLES[key] for key in ("all_reduce", "packed_colwise")
    }
    with patch.dict(ALL_PARALLEL_STYLES, aliases):
        assert _tp_output_layouts(model, {"0": "bypass_test_all_reduce"})["0"] == Replicate()
        assert _tp_output_layouts(model, {"0": "bypass_test_packed_colwise"})["0"] == Shard(-1)
    with pytest.raises(ValueError, match="Unregistered native TP style"):
        _tp_output_layouts(model, {"0": "bypass_unregistered_style"})
    for style in ("replicate", "replicated_with_grad_allreduce"):
        assert isinstance(_tp_output_layouts(model, {"0": style})["0"], str)


@patch("torch.cuda.is_available", return_value=False)
def _mixed_owner_entry_worker(rank, size, failure, read_only, _cuda_available):
    assert size == 4
    world = _runtime_mesh("fsdp")
    pairs = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replicate", "fsdp"))
    torch.manual_seed(13)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    )
    fully_shard(model[0], mesh=pairs["fsdp"])
    fully_shard(model[1], mesh=world)
    fully_shard(model, mesh=world)
    runtime = DistributedBypassRuntime(torch_mesh_context(world), mtd.BypassConfig(num_steps=0))
    runtime.student, runtime.names = model, module_name_maps(model)
    if read_only:
        with ExitStack() as active:
            if failure and rank < 2:
                active.enter_context(
                    enable_weight_access_and_writeback(
                        model[0], model, runtime.names, rollback=True
                    )
                )
            originals = list(model.parameters())
            before = [parameter.detach().clone() for parameter in originals]
            if failure:
                with (
                    pytest.raises(ValueError, match="overlaps"),
                    runtime.weight_access(model, writeback=False),
                ):
                    pytest.fail("A composite read entered a later owner after a peer refusal")
            else:
                with runtime.weight_access(model, writeback=False):
                    assert all(
                        not isinstance(parameter, DTensor) for parameter in model.parameters()
                    )
            for parameter, original, value in zip(
                model.parameters(), originals, before, strict=True
            ):
                assert parameter is original
                torch.testing.assert_close(parameter, value)
        return
    if failure and rank < 2:
        model[0].unshard()
    originals = list(model.parameters())
    before = [
        (parameter.to_local() if isinstance(parameter, DTensor) else parameter).detach().clone()
        for parameter in originals
    ]
    try:
        if failure:
            with pytest.raises(ValueError), runtime.weight_access(model, rollback=True):
                pytest.fail("A native-full owner reached a different mesh's writeback")
        else:
            with runtime.weight_access(model, rollback=True), torch.no_grad():
                for parameter in model.parameters():
                    assert not isinstance(parameter, DTensor)
                    parameter.add_(1)
        for parameter, original, value in zip(model.parameters(), originals, before, strict=True):
            assert parameter is original
            local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
            torch.testing.assert_close(local, value + (not failure))
    finally:
        if failure and rank < 2:
            model[0].reshard()


@pytest.mark.parametrize("bypass_cpu_workers", [4], indirect=True)
@pytest.mark.parametrize("read_only", [False, True], ids=["writeback", "read-only"])
def test_physical_owner_entry_failure_agrees_before_another_mesh(bypass_cpu_workers, read_only):
    # Warm imports and real owner scopes before bounding a collective-order regression.
    bypass_cpu_workers.run(_mixed_owner_entry_worker, False, read_only)
    timeout, grace = bypass_cpu_workers.job_timeout, bypass_cpu_workers.failure_grace
    try:
        bypass_cpu_workers.job_timeout = 45 if read_only else 15
        bypass_cpu_workers.failure_grace = 2
        bypass_cpu_workers.run(_mixed_owner_entry_worker, True, read_only)
    finally:
        bypass_cpu_workers.job_timeout, bypass_cpu_workers.failure_grace = timeout, grace


def test_native_context_dict_attention_mask_uses_fallback():
    # Native model APIs are optional outside the dedicated stable-5.23 lane.
    hf = pytest.importorskip("transformers", minversion="5.23")
    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

    model = hf.LlamaForCausalLM(
        hf.LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            use_cache=False,
        )
    ).to(torch.bfloat16)
    model.config._attn_implementation = "sdpa"
    adapter = TransformersBypassAdapter()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "valid_mask": torch.ones(1, 4, dtype=torch.bool),
        "attention_mask": {"full_attention": torch.ones(1, 1, 4, 4, dtype=torch.bool)},
    }
    with pytest.raises(ValueError, match="Native CP"):
        adapter._cp_inputs(model, batch)

    batch.pop("attention_mask")
    with sdpa_kernel(SDPBackend.MATH), pytest.raises(ValueError, match="full-context"):
        adapter._cp_inputs(model, batch)
    adapter.student = copy.deepcopy(model)
    for candidate in (model, adapter.student):
        projection = candidate.model.layers[0].self_attn.k_proj
        projection.float()
        with pytest.raises(ValueError, match="full-context"):
            adapter._cp_inputs(model, batch)
        projection.bfloat16()
    model.model.embed_tokens.float()
    adapter._cp_inputs(model, batch)


@contextmanager
def _native_attention_calls(native, *, optional=False):
    counts = {"forward": 0, "backward": 0}

    def observe(function, direction):
        def delegated(*args, **kwargs):
            result = function(*args, **kwargs)
            counts[direction] += 1
            return result

        return delegated

    # The real handler resolves these functions at dispatch time. Count completed ring calls.
    with ExitStack() as stack:
        for backend in ("flash", "efficient", "cudnn"):
            for suffix, direction in (("", "forward"), ("_backward", "backward")):
                name = f"_scaled_dot_product_ring_{backend}_attention{suffix}"
                if optional and not hasattr(native, name):
                    continue
                stack.enter_context(
                    patch.object(native, name, observe(getattr(native, name), direction))
                )
        yield counts


@contextmanager
def _context_p_attention_calls():
    from modelopt.torch.kernels.common.attention import triton_fa
    from modelopt.torch.quantization.plugins import huggingface as hf_quantization
    from modelopt.torch.quantization.plugins.huggingface import _QuantAttention

    kernel = hf_quantization.triton_attention_forward

    def checked_kernel(*args, **kwargs):
        assert kwargs["p_qdq_amax"] == 3.0
        return kernel(*args, **kwargs)

    counts = {"forward": 0, "replay_forward": 0, "backward": 0}
    original = _QuantAttention._triton_qdq_attention
    original_backward = triton_fa._Attention.backward

    def delegated(module, mode, *args, **kwargs):
        assert mode == module._p_qdq_mode() == "fp8"
        assert module.p_bmm_quantizer.is_enabled and module.p_bmm_quantizer._if_quant
        result = original(module, mode, *args, **kwargs)
        counts["forward"] += 1
        if torch.is_grad_enabled():
            assert result[0].requires_grad
            counts["replay_forward"] += 1
        return result

    def delegated_backward(*args, **kwargs):
        result = original_backward(*args, **kwargs)
        counts["backward"] += 1
        return result

    with (
        patch.object(hf_quantization, "triton_attention_forward", checked_kernel),
        patch.object(_QuantAttention, "_triton_qdq_attention", delegated),
        patch.object(triton_fa._Attention, "backward", staticmethod(delegated_backward)),
    ):
        yield counts


def _context_relative_error(actual, expected):
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    assert expected.norm() > 0 and actual.norm() > 0
    error = ((actual.float() - expected.float()).norm() / expected.float().norm()).item()
    assert error < 0.03, error
    return error


def _context_sdpa_probe(mesh, length, native):
    from modelopt.torch.distill.plugins.transformers.context_parallel import CPSequenceLayout

    device = torch.device("cuda", torch.cuda.current_device())
    layout = CPSequenceLayout(mesh, length, device=device)
    generator = torch.Generator(device=device).manual_seed(719)
    qkv = [torch.randn(1, 2, length, 64, device=device, generator=generator) for _ in range(3)]
    upstream = torch.randn(1, 2, length, 64, device=device, generator=generator)
    # Independent FP32 full-context math oracle: no layout, DTensor, or ring dispatcher.
    expected_inputs = [x.clone().requires_grad_() for x in qkv]
    with sdpa_kernel(SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(*expected_inputs, is_causal=True)
        expected_gradients = torch.autograd.grad(
            expected, expected_inputs, upstream, retain_graph=True
        )
        owned = torch.zeros(length, device=device, dtype=torch.bool)
        indices = layout.local_indices[layout.local_indices < length]
        owned[indices] = True
        partial_gradients = torch.autograd.grad(
            expected, expected_inputs, upstream * owned[None, None, :, None]
        )
    inputs = [layout.shard(x.to(torch.bfloat16), 2).detach().requires_grad_() for x in qkv]
    with _native_attention_calls(native) as calls, layout.attention():
        actual = F.scaled_dot_product_attention(*inputs, is_causal=True)
        # Sharding zero-pads the cotangent, so padded future queries contribute no loss.
        actual.backward(layout.shard(upstream.to(torch.bfloat16), 2))
    assert calls["forward"] > 0 and calls["backward"] > 0, calls
    valid = layout.local_indices < length
    errors = {
        "output": _context_relative_error(
            actual.detach()[:, :, valid].float(), layout.shard(expected.detach(), 2)[:, :, valid]
        )
    }
    for name, value, gradient in zip(("q", "k", "v"), inputs, expected_gradients, strict=True):
        errors[name] = _context_relative_error(
            value.grad[:, :, valid].float(), layout.shard(gradient, 2)[:, :, valid]
        )
    # Each K/V shard must include loss contributions from queries owned by its peer.
    remote = {}
    for name, full, partial in zip(
        ("k", "v"), expected_gradients[1:], partial_gradients[1:], strict=True
    ):
        remote[name] = layout.shard(full - partial, 2)[:, :, valid].norm().item()
        assert remote[name] > 0
    return {"calls": calls, "errors": errors, "remote_kv_vjp_norm": remote}


@contextmanager
def _context_block_observations(model, records):
    def observe(module, args, kwargs, output):
        if not torch.is_grad_enabled():
            return
        value = args[0] if args else kwargs["hidden_states"]
        assert value.requires_grad
        record = {"output": (output[0] if isinstance(output, tuple) else output).detach()}
        records.append(record)
        value.register_hook(lambda gradient: record.update(input_vjp=gradient.detach().clone()))

    handle = model.model.layers[0].register_forward_hook(observe, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def _context_worker(rank, size, fallback, output_dir=None, source=None):
    # Optional native HF and Triton APIs are admitted by the enclosing integration test.
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter
    from modelopt.torch.distill.plugins.transformers.context_parallel import CPSequenceLayout
    from modelopt.torch.quantization.ggml.scale_fields import (
        decode_scale_fields,
        replace_scale_fields,
    )

    torch.cuda.set_device(rank)
    torch.manual_seed(71)
    device = torch.device("cuda", rank)
    qualification = output_dir is not None
    case = fallback if qualification else ("mask" if fallback else "native")
    fallback = case != "native"
    assert size >= 2 and size % 2 == 0
    if not qualification:
        assert size == 4
    dp_size, length = size // 2, 7 if qualification else 8
    global_batch = 2 * dp_size
    mesh = init_device_mesh("cuda", (dp_size, 2), mesh_dim_names=("dp", "cp"))
    assert mesh["cp"].size() == 2 and mesh["dp"].size() == dp_size
    if qualification and torch.cuda.device_count() == 2:
        assert (dp_size, mesh["cp"].size()) == (1, 2)
    try:
        native = import_module("torch.distributed.tensor.experimental._context_parallel._attention")
    except ImportError:
        if not fallback:
            raise
        native = None
    probe = (
        _context_sdpa_probe(mesh["cp"], length, native) if qualification and not fallback else None
    )
    # Keep model initialization and batches independent of the diagnostic probe's work.
    model_config, model_class = (
        (Qwen3Config, Qwen3ForCausalLM) if case == "sliding" else (LlamaConfig, LlamaForCausalLM)
    )
    policy = {}
    if case == "dynamic":
        policy = {
            "max_position_embeddings": 4,
            "rope_parameters": {"rope_type": "dynamic", "factor": 2.0},
        }
    elif case == "sliding":
        policy = {"use_sliding_window": True, "sliding_window": 2, "max_window_layers": 0}
    config = model_config(
        vocab_size=32,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        use_cache=False,
        **policy,
    )
    config._attn_implementation = "sdpa"
    teacher = model_class(config).to(device=device, dtype=torch.bfloat16).eval()
    if case == "sliding":
        assert "sliding_attention" in teacher.config.layer_types
    batches = [
        {"input_ids": torch.randint(3, 32, (1, length), device=device)}
        for _ in range(2 * global_batch)
    ]
    if case == "mask":
        for batch in batches:
            batch["attention_mask"] = torch.ones(
                1, 1, length, length, dtype=torch.bool, device=device
            ).tril()
            batch["valid_mask"] = torch.ones(1, length, dtype=torch.bool, device=device)
    elif case == "loss_mask":
        for batch in batches:
            batch["loss_mask"] = torch.tensor([[0, 0, 1, 1, 1, 1, 1]], device=device)
    student = mtq.quantize(
        copy.deepcopy(teacher),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*mlp*weight_quantizer",
                    "cfg": {"num_bits": "iq2_s", "backend": "ggml"},
                },
            ],
            "algorithm": "max",
        },
        lambda m: m(
            **{k: v for k, v in batches[0].items() if k not in ("valid_mask", "loss_mask")}
        ),
    )
    if case == "p_qdq":
        from modelopt.torch.quantization.plugins.huggingface import (
            _QuantAttention,
            register_hf_attentions_on_the_fly,
        )

        for model in (teacher, student):
            attention = model.model.layers[0].self_attn
            original_attention_type = _QuantAttention.get_attn_type(attention)
            if not isinstance(attention, _QuantAttention):
                register_hf_attentions_on_the_fly(model)
                attention = QuantModuleRegistry.convert(attention)
            assert original_attention_type in type(attention).__mro__
            for name in ("q", "k", "v"):
                getattr(attention, f"{name}_bmm_quantizer").disable()
            pq = attention.p_bmm_quantizer
            pq.num_bits = (4, 3)
            pq.block_sizes = None
            pq.amax = torch.tensor(3.0, device=device)
            pq.enable()
            pq.enable_quant()
            assert attention._p_qdq_mode() == "fp8"
    recipe = {
        "num_steps": 2,
        "global_batch_size": global_batch,
        "sequence_length": length,
        "scheduler": "constant",
        "warmup_fraction": 0,
    }
    if qualification:
        recipe["modules"] = ["model.layers.0"]
    reference = copy.deepcopy(student)
    original_codes = {}
    for projection in ("gate_proj", "up_proj", "down_proj"):
        name = f"model.layers.0.mlp.{projection}"
        owner = student.get_submodule(name)
        quantizer = owner.weight_quantizer
        assert quantizer.backend == "ggml" and quantizer.num_bits == "iq2_s"
        original_codes[f"{name}.weight_quantizer"] = (
            IQ_FORMAT_REGISTRY["iq2_s"].pack(owner.weight, quantizer).clone()
        )
    assert len(original_codes) == 3 and all(
        payload.numel() > 0 for payload in original_codes.values()
    )
    single = init_device_mesh("cuda", (size, 1), mesh_dim_names=("owners", "dp"))["dp"]
    gradients = []
    expected_records, actual_records = [], []
    expected_masks, actual_masks = [], []
    validity_records = expected_masks
    original_record = DistributedBypassRuntime.record
    original_step = Lion.step

    def observed_record(runtime, unit, record, **kwargs):
        result = original_record(runtime, unit, record, **kwargs)
        assert result.valid_mask is not None
        validity_records.append(result.valid_mask.detach().clone())
        return result

    def observed_step(optimizer, closure=None):
        gradients.append(
            [
                p.grad.detach().float().cpu()
                for group in optimizer.param_groups
                for p in group["params"]
            ]
        )
        return original_step(optimizer, closure)

    Lion.step = observed_step
    try:
        with ExitStack() as stack:
            if case == "loss_mask":
                stack.enter_context(
                    patch.object(DistributedBypassRuntime, "record", observed_record)
                )
            reference_p_calls = (
                stack.enter_context(_context_p_attention_calls()) if case == "p_qdq" else None
            )
            if qualification:
                stack.enter_context(_context_block_observations(reference, expected_records))
            mtd.bypass(reference, copy.deepcopy(teacher), batches, recipe, device_mesh=single)
    finally:
        Lion.step = original_step
    expected_gradients = gradients[:]
    gradients.clear()
    adapter = TransformersBypassAdapter(mesh)
    adapter.parallelize(student)
    adapter.parallelize(teacher)
    if case == "native":
        teacher.config.use_cache = True
        original_teacher_forward = teacher.forward

        # Wrappers may hide the HF signature; native replay must still avoid allocating a cache.
        def wrapped_teacher(*args, **kwargs):
            output = original_teacher_forward(*args, **kwargs)
            assert output.past_key_values is None
            return output

        teacher.forward = wrapped_teacher
    local_indices = [
        step * global_batch + index
        for step in range(2)
        for index in range(mesh["dp"].get_local_rank(), global_batch, dp_size)
    ]
    local = [batches[index] for index in local_indices]
    validity_records = actual_masks
    Lion.step = observed_step
    try:
        with ExitStack() as stack:
            calls = stack.enter_context(_native_attention_calls(native, optional=fallback))
            if case == "loss_mask":
                stack.enter_context(
                    patch.object(DistributedBypassRuntime, "record", observed_record)
                )
            p_calls = stack.enter_context(_context_p_attention_calls()) if case == "p_qdq" else None
            if qualification:
                stack.enter_context(_context_block_observations(student, actual_records))
            mtd.bypass(student, teacher, local, recipe, device_mesh=mesh)
    finally:
        Lion.step = original_step
    # BF16 dW rounds before each CP owner's sum; native attention also changes
    # its reduction tree. Validate the actual normalized VJP, rather than
    # demanding bitwise scale updates after Lion amplifies a near-zero sign.
    assert len(gradients) == len(expected_gradients) == 2
    scale_errors = []
    for actual, expected in zip(gradients, expected_gradients, strict=True):
        assert actual and expected
        for a, b in zip(actual, expected, strict=True):
            scale_errors.append(_context_relative_error(a, b))
    assert student._modelopt_bypass_execution["context_parallel_modes"] == [
        "replicated_full_context" if fallback else "native_sdpa"
    ]
    block_errors = []
    validity_receipt = None
    if qualification:
        if fallback:
            assert calls == {"forward": 0, "backward": 0}, calls
        else:
            assert calls["forward"] > 0 and calls["backward"] > 0, calls
        assert len(expected_records) == len(batches)
        assert len(actual_records) == len(local_indices)
        if case == "p_qdq":
            for observed, records in (
                (reference_p_calls, expected_records),
                (p_calls, actual_records),
            ):
                assert observed["forward"] > observed["replay_forward"] > 0, observed
                assert observed["replay_forward"] == observed["backward"] == len(records), observed
        if case == "loss_mask":
            expected_mask = torch.tensor(
                [[False, False, True, True, True, True, True]], device=device
            )
            owned_mask = torch.tensor(
                [[False, False, True, True, False, False, False]]
                if mesh["cp"].get_local_rank() == 0
                else [[False, False, False, False, True, True, True]],
                device=device,
            )
            cp_group = mesh["cp"].get_group()
            counts = torch.tensor(
                [
                    len(expected_masks),
                    len(expected_records),
                    len(actual_masks),
                    len(actual_records),
                ],
                device=device,
            )
            peer_counts = [torch.empty_like(counts) for _ in range(mesh["cp"].size())]
            dist.all_gather(peer_counts, counts, group=cp_group)
            assert all(torch.equal(value, counts) for value in peer_counts)
            assert len(expected_masks) == len(expected_records)
            assert len(actual_masks) == len(actual_records)
            stacked = torch.stack(actual_masks).to(torch.int32)
            peer_masks = [torch.empty_like(stacked) for _ in peer_counts]
            dist.all_gather(peer_masks, stacked, group=cp_group)
            # Every rank has every observation before any per-mask assertion.
            for mask in expected_masks:
                torch.testing.assert_close(mask, expected_mask, rtol=0, atol=0)
                assert mask.sum().item() == 5
            for index, mask in enumerate(actual_masks):
                for peer, observed in enumerate(peer_masks):
                    expected_owned = torch.tensor(
                        [[False, False, True, True, False, False, False]]
                        if peer == 0
                        else [[False, False, False, False, True, True, True]],
                        device=device,
                    )
                    torch.testing.assert_close(
                        observed[index], expected_owned.to(torch.int32), rtol=0, atol=0
                    )
                torch.testing.assert_close(mask, owned_mask, rtol=0, atol=0)
                assert mask.sum().item() == (2 if mesh["cp"].get_local_rank() == 0 else 3)
            _assert_cp_token_owners(peer_masks, expected_mask.expand(len(actual_masks), -1, -1))
            validity_receipt = {
                "effective_valid_tokens_per_sample": 5,
                "effective_valid_elements_per_sample": 5 * config.hidden_size,
                "owned_valid_token_indices": owned_mask[0].nonzero().flatten().tolist(),
                "owned_valid_tokens_per_sample": int(owned_mask.sum()),
                "summed_cp_valid_tokens_per_sample": 5,
                "observed_replays": len(actual_masks),
            }
        layout = CPSequenceLayout(mesh["cp"], length, device=device)
        if fallback:
            for actual in actual_records:
                # Replicated replay differentiates disjoint query losses; recover the full VJP.
                actual["input_vjp"] = actual["input_vjp"].float()
                dist.all_reduce(actual["input_vjp"], group=mesh["cp"].get_group())
        for actual, index in zip(actual_records, local_indices, strict=True):
            expected = expected_records[index]
            errors = {}
            for field in ("output", "input_vjp"):
                a, b = actual[field].float(), expected[field].float()
                if not fallback:
                    valid = layout.local_indices < length
                    a, b = a[:, valid], layout.shard(b, 1)[:, valid]
                errors[field] = _context_relative_error(a, b)
            block_errors.append(errors)
    decoded_errors = []
    for name, module in student.named_modules():
        if isinstance(module, TensorQuantizer) and module.backend == "ggml":
            fmt = IQ_FORMAT_REGISTRY["iq2_s"]
            actual = module._ggml_pinned_iq2_s
            expected = reference.get_submodule(name)._ggml_pinned_iq2_s
            global_scale, local_scale, _ = decode_scale_fields(expected, fmt)
            assert torch.equal(
                replace_scale_fields(actual, fmt, global_scale, local_scale), expected
            )
            global_scale, local_scale, _ = decode_scale_fields(original_codes[name], fmt)
            assert torch.equal(
                replace_scale_fields(actual, fmt, global_scale, local_scale), original_codes[name]
            )
            shape = torch.tensor((actual.shape[0], actual.shape[1] * fmt.block_size))
            a = fmt.dequantize(actual, shape, dtype=torch.float32)
            b = fmt.dequantize(expected, shape, dtype=torch.float32)
            decoded_errors.append(((a - b).norm() / b.norm()).item())
            torch.testing.assert_close(
                a,
                b,
                rtol=0.006,
                atol=1e-6,
            )
    assert decoded_errors
    if qualification:
        receipt = {
            **source,
            "rank": rank,
            "world": size,
            "dp": dp_size,
            "cp": mesh["cp"].size(),
            "dp_rank": mesh["dp"].get_local_rank(),
            "cp_rank": mesh["cp"].get_local_rank(),
            "visible_gpus": torch.cuda.device_count(),
            "gpu": torch.cuda.get_device_name(rank),
            "cuda": torch.version.cuda,
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "native_attention_sha256": hashlib.sha256(
                Path(native.__file__).read_bytes()
            ).hexdigest()
            if native is not None
            else None,
            "case": case,
            "valid_length": length,
            "padded_length": layout.padded_length if not fallback else length,
            "valid_local_tokens": int((layout.local_indices < length).sum())
            if not fallback
            else length,
            "training_ring_calls": calls,
            "loss_validity": validity_receipt,
            "p_attention": {
                "route": "_QuantAttention._triton_qdq_attention:fp8_scalar_amax_3",
                "boundary": "model.layers.0",
                "autograd": "contiguous_P_QDQ_STE_whole_decoder_input_vjp",
                "reference_calls": reference_p_calls,
                "training_calls": p_calls,
            }
            if case == "p_qdq"
            else None,
            "fallback_replays": len(actual_records) if fallback else 0,
            "probe": probe,
            "block_errors": block_errors,
            "scale_vjp_relative_errors": scale_errors,
            "decoded_weight_relative_errors": decoded_errors,
            "immutable_codes": True,
            "reference": "singleton_full_context_masked_sse_two_updates",
            "execution": student._modelopt_bypass_execution,
        }
        Path(output_dir, f"context-{case}-{rank}.json").write_text(
            json.dumps(receipt, sort_keys=True)
        )


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.timeout(300)
def test_native_context_and_replicated_fallback_match_reference(native_workers, fallback):
    import importlib

    if not fallback:
        try:
            native = importlib.import_module(
                "torch.distributed.tensor.experimental._context_parallel._attention"
            )
        except ImportError:
            pytest.skip("Native CP needs Torch's scoped module-wrapper attention API")
        if not hasattr(native, "_ContextParallel"):
            pytest.skip("Native CP needs Torch's scoped module-wrapper attention API")
    timeout = native_workers.job_timeout
    try:
        native_workers.job_timeout = 240
        native_workers.run(_context_worker, fallback)
    finally:
        native_workers.job_timeout = timeout


@pytest.mark.parametrize("case", ["native", "mask", "dynamic", "sliding", "loss_mask", "p_qdq"])
@pytest.mark.timeout(300)
def test_context_attention_and_policy_fallback_qualification(
    need_2_gpus, dist_workers, tmp_path, capsys, case
):
    if torch.cuda.device_count() % 2:
        pytest.skip("CP qualification needs an even number of visible GPUs")
    if case == "native":
        native = pytest.importorskip(
            "torch.distributed.tensor.experimental._context_parallel._attention"
        )
        if not hasattr(native, "_ContextParallel"):
            pytest.skip("Native CP needs Torch's scoped module-wrapper attention API")
    root = Path(__file__).resolve().parents[5]
    paths = [
        "modelopt/torch/distill/plugins/transformers/bypass.py",
        "modelopt/torch/distill/plugins/transformers/context_parallel.py",
        "modelopt/torch/distill/_bypass_runtime.py",
        "modelopt/torch/quantization/plugins/huggingface.py",
        "modelopt/torch/kernels/common/attention/hf_triton_attention.py",
        "modelopt/torch/kernels/common/attention/triton_fa.py",
        "tests/gpu/torch/distill/plugins/test_bypass_parallel.py",
    ]
    source = {
        "event_sha": os.environ.get("GITHUB_SHA"),
        "event": os.environ.get("GITHUB_EVENT_NAME"),
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "ref": os.environ.get("GITHUB_REF"),
        "source_sha256": {
            path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths
        },
    }
    timeout = dist_workers.job_timeout
    try:
        dist_workers.job_timeout = 240
        dist_workers.run(_context_worker, case, str(tmp_path), source)
    finally:
        dist_workers.job_timeout = timeout
    with capsys.disabled():
        for rank in range(torch.cuda.device_count()):
            print(Path(tmp_path, f"context-{case}-{rank}.json").read_text(), flush=True)
