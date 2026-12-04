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
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.nn import functional as F

import modelopt.torch.distill as mtd
import modelopt.torch.quantization as mtq
from modelopt.torch.distill._bypass_parallel import (
    BypassMeshContext,
    _tp_quantizer_layouts,
    prepare_quantizer_partitions,
)
from modelopt.torch.distill.plugins.transformers.bypass import _require_transformers
from modelopt.torch.distill.plugins.transformers.parallel import (
    _validate_parameter_geometry,
    apply_hf_tensor_parallelism,
    native_mesh_context,
    validate_hf_tensor_parallelism,
)
from modelopt.torch.distill.plugins.transformers.parallel import (
    torch_mesh_context as raw_torch_mesh_context,
)
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.quantization.qtensor import FP8QTensor, NVFP4QTensor, QTensorWrapper
from modelopt.torch.quantization.repair_partition import prepare_packed_weights_for_tp
from modelopt.torch.quantization.utils.native_weight import get_pinned_native_weight

try:
    _require_transformers()
except ImportError as exc:
    pytest.skip(str(exc), allow_module_level=True)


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
        torch_mesh_context,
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
    from torch.distributed.device_mesh import init_device_mesh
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


@pytest.fixture
def native_workers(_dist_pools):
    if torch.cuda.device_count() < 4:
        pytest.skip("Native overlapping TP/FSDP/EP projection checks require four GPUs")
    from _test_utils.torch.distributed.utils import (
        DistributedWorkerPool,
        default_worker_teardown,
        get_live_pool,
    )

    return get_live_pool(
        _dist_pools,
        4,
        lambda: DistributedWorkerPool(
            world_size=4, backend="nccl", teardown_fn=default_worker_teardown
        ),
    )


def _native_projection_worker(rank, size, frozen_format):
    from _test_utils.torch.transformers_models import get_tiny_qwen3_moe
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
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
            use_cache=False,
            attn_implementation="eager",
            experts_implementation="eager",
        ).eval()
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
    manager = TransformersDeviceMesh(
        init_device_mesh("cuda", (1, 1, 2, 2), mesh_dim_names=("pp", "dp_replicate", "fsdp", "tp")),
        init_device_mesh(
            "cuda", (1, 1, 1, 4), mesh_dim_names=("pp", "dp_replicate", "efsdp", "ep")
        ),
    )
    adapter = TransformersBypassAdapter(manager)
    adapter.parallelize(model)
    with torch.no_grad():
        actual = model(**batch).logits
        actual = actual.full_tensor() if isinstance(actual, DTensor) else actual
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.015, atol=0.02)


@pytest.mark.parametrize("frozen_format", ["fp8", "nvfp4"])
@pytest.mark.timeout(300)
def test_native_iq_placement_preserves_projection(native_workers, frozen_format):
    native_workers.run(_native_projection_worker, frozen_format)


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


@pytest.mark.timeout(180)
def test_native_geometry_preflight_matches_physical_field_ownership(bypass_cpu_workers):
    bypass_cpu_workers.run(_native_geometry_preflight_worker)


def _native_ep_transport_policy_worker(rank, size):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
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
    for context in (native_mesh_context(manager), raw_torch_mesh_context(dense)):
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
