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

from contextlib import nullcontext

import pytest
import torch
from _test_utils.torch.megatron.models import get_mcore_gpt_model
from _test_utils.torch.megatron.utils import (
    get_forward,
    initialize_for_megatron,
    sharded_state_dict_test_helper,
)
from _test_utils.torch.quantization.linear_attention_reference import (
    install_reference_serving_backend,
)
from megatron.core.packed_seq_params import PackedSeqParams

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.recipe import load_recipe
from modelopt.torch.quantization.linear_attention import linear_attention_training_phase

pytest.importorskip("fla")  # Megatron-Core GatedDeltaNet needs FLA for its baseline kernels.
GatedDeltaNet = pytest.importorskip("megatron.core.ssm.gated_delta_net").GatedDeltaNet
from modelopt.torch.export.plugins.vllm_fakequant_megatron import VllmFqGPTModelExporter
from modelopt.torch.quantization.plugins.megatron import _QuantGatedDeltaNet

SEED = 1234
HAS_SERVING_HOOKS = hasattr(GatedDeltaNet, "_compute_gates") and any(
    hasattr(GatedDeltaNet, name) for name in ("_forward_compute", "forward_pre_attn_and_core_attn")
)


def _make_model(tp_size, num_heads=1):
    model = (
        get_mcore_gpt_model(
            tensor_model_parallel_size=tp_size,
            num_layers=1,
            hidden_size=64,
            num_attention_heads=4,
            vocab_size=32,
            max_sequence_length=128,
            experimental_attention_variant="gated_delta_net",
            linear_num_key_heads=num_heads,
            linear_num_value_heads=num_heads,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
        )
        .cuda()
        .eval()
    )
    # Retain enough history for recurrent-state rounding to affect later tokens.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, GatedDeltaNet):
                module.A_log.fill_(-4)
                module.dt_bias.zero_()
                # Shared hybrid-model KDA settings must not reject a GDN layer.
                module.config.kda_safe_gate = True
                module.config.kda_lower_bound = -5.0
    return model


def _gdn_config():
    return load_recipe("general/ptq/linear_attention_state_nvfp4_dynamic").quantize.model_dump()


def _gdn_forward(model):
    original_forward = get_forward(model)

    def forward(m, *, decode_aware=True):
        with linear_attention_training_phase(m, [64, 64]) if decode_aware else nullcontext():
            return original_forward(m)

    return forward


def _test_gdn_qat_helper(rank, size, checkpoint_path):
    install_reference_serving_backend()
    initialize_for_megatron(
        tensor_model_parallel_size=size, pipeline_model_parallel_size=1, seed=SEED
    )
    model = _make_model(size)
    forward = _gdn_forward(model)
    with torch.no_grad():
        baseline = forward(model, decode_aware=False)
    mtq.quantize(model, _gdn_config())
    module = next(m for m in model.modules() if isinstance(m, _QuantGatedDeltaNet))
    module.linear_attention_config.backend = "fla"
    try:
        with pytest.raises(ValueError, match="requires backend='serving'"):
            forward(model, decode_aware=False)
    finally:
        module.linear_attention_config.backend = "serving"
    calls = []
    hook = module.gdn_state_quantizer.register_forward_hook(lambda *_: calls.append(True))
    try:
        assert torch.isfinite(forward(model)).all()
        assert calls
    finally:
        hook.remove()
    mtq.disable_quantizer(model, "*")
    with torch.no_grad():
        torch.testing.assert_close(forward(model, decode_aware=False), baseline, rtol=0, atol=0)
    mtq.enable_quantizer(model, "*gdn_state_quantizer")
    module.linear_attention_config.state_block_v = 32

    restored = _make_model(size)
    sharded_state_dict_test_helper(checkpoint_path, model, restored, forward)
    restored_gdn = next(m for m in restored.modules() if isinstance(m, _QuantGatedDeltaNet))
    assert restored_gdn.linear_attention_config == module.linear_attention_config
    assert restored_gdn.gdn_state_quantizer.is_enabled
    assert torch.isfinite(restored_gdn.in_proj.weight.grad).all()
    before = restored_gdn.in_proj.weight.detach().clone()
    torch.optim.SGD(restored.parameters(), lr=1e-3).step()
    assert not torch.equal(restored_gdn.in_proj.weight, before)
    _check_packed_forward(restored_gdn)

    for name, value, restore in (
        ("context_parallel_size", 2, True),
        ("recompute_granularity", "full", True),
        ("recompute_granularity", "full", False),
    ):
        receiver = _make_model(size)
        layer = next(m for m in receiver.modules() if isinstance(m, GatedDeltaNet))
        original = getattr(layer.config, name)
        try:
            setattr(layer.config, name, value)
            receiver.train()
            if restore:
                mto.restore_from_modelopt_state(receiver, mto.modelopt_state(model))
            else:
                mtq.quantize(receiver, _gdn_config())
            assert layer.training
            for enabled in (False, True):
                if enabled:
                    layer.gdn_state_quantizer.enable()
                else:
                    layer.gdn_state_quantizer.disable()
                layer.modelopt_post_restore()
            with (
                pytest.raises(NotImplementedError, match=r"context parallelism|full-layer"),
                linear_attention_training_phase(layer, [0]),
            ):
                layer(torch.zeros(1, 1, 64, device="cuda"), attention_mask=None)
        finally:
            setattr(layer.config, name, original)


def _check_packed_forward(module, *, prefill_only=False):
    hidden = torch.randn(128, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=torch.tensor([0, 60, 118], device="cuda", dtype=torch.int32),
        cu_seqlens_kv=torch.tensor([0, 60, 118], device="cuda", dtype=torch.int32),
        cu_seqlens_q_padded=torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32),
        cu_seqlens_kv_padded=torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32),
        max_seqlen_q=64,
        max_seqlen_kv=64,
        total_tokens=128,
    )
    original = getattr(module, "recompute_gdn", None)
    was_training = module.training
    module.train()
    try:
        results = []
        cases = [(False, [60, 58], False), (False, None, False)]
        if original is not None and hasattr(GatedDeltaNet, "_forward_compute"):
            cases.append((True, None, False))
        if hasattr(GatedDeltaNet, "forward_pre_attn_and_core_attn"):
            cases.append((False, None, True))
        for recompute, lengths, two_stage in cases:
            if original is not None:
                module.recompute_gdn = recompute
            module.zero_grad(set_to_none=True)
            hidden.grad = None
            with (
                linear_attention_training_phase(
                    module,
                    [60, 58] if prefill_only else [56, 54],
                    sequence_lengths=lengths,
                    cu_seqlens=packed.cu_seqlens_q_padded,
                ),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                if two_stage:
                    norm = module.forward_pre_attn_and_core_attn(
                        hidden, attention_mask=None, packed_seq_params=packed
                    )
                    output = module.forward_post_core_attn(norm)[0]
                else:
                    output = module(hidden, attention_mask=None, packed_seq_params=packed)[0]
            # Exclude padding from the loss: trained output norms may have a bias.
            # Backward runs after the phase exits, as in pipeline schedules.
            valid_output = torch.cat((output[:60], output[64:122]))
            valid_output.float().square().sum().backward()
            assert not hidden.grad[60:64].count_nonzero()
            assert not hidden.grad[122:].count_nonzero()
            results.append(
                (output.detach(), hidden.grad.clone(), module.in_proj.weight.grad.clone())
            )
        for actual in results[1:]:
            for value, expected in zip(actual, results[0]):
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
    finally:
        if original is not None:
            module.recompute_gdn = original
        module.train(was_training)


def _compile_gdn_qat_kernels(rank, size):
    install_reference_serving_backend()
    initialize_for_megatron(
        tensor_model_parallel_size=size, pipeline_model_parallel_size=1, seed=SEED
    )
    model = _make_model(size)
    forward = _gdn_forward(model)
    with torch.no_grad():
        forward(model)
    if not HAS_SERVING_HOOKS:
        return  # The compatibility test only needs the original Megatron kernel.
    cfg = _gdn_config()
    cfg["linear_attention"][0]["cfg"]["state_block_v"] = 32
    mtq.quantize(model, cfg)
    with torch.no_grad():
        forward(model)
    model.train()
    forward(model).sum().backward()
    _check_packed_forward(next(m for m in model.modules() if isinstance(m, _QuantGatedDeltaNet)))
    torch.cuda.synchronize()


@pytest.fixture(scope="module")
def compiled_gdn_workers(module_dist_workers_size_1):
    """Warm one small QAT model in the same worker, outside the test-call budget."""
    module_dist_workers_size_1.run(_compile_gdn_qat_kernels)
    return module_dist_workers_size_1


def test_gdn_qat_and_sharded_restore(compiled_gdn_workers, tmp_path):
    """Train through QDQ after a Megatron distributed-checkpoint round trip."""
    if not HAS_SERVING_HOOKS:
        pytest.skip("Serving QAT requires Megatron-Core gate and packed-forward hooks")
    compiled_gdn_workers.run(_test_gdn_qat_helper, tmp_path)


def _test_missing_serving_hooks(rank, size):
    install_reference_serving_backend()
    initialize_for_megatron(
        tensor_model_parallel_size=size, pipeline_model_parallel_size=1, seed=SEED
    )
    model = _make_model(size)
    forward = _gdn_forward(model)
    with torch.no_grad():
        baseline = forward(model, decode_aware=False)
    mtq.quantize(model, _gdn_config())
    layer = next(m for m in model.modules() if isinstance(m, _QuantGatedDeltaNet))
    with (
        linear_attention_training_phase(layer, [64, 64]),
        layer._quantized_linear_attention_kernel(),
        pytest.raises(NotImplementedError, match="raw gates captured"),
    ):
        layer.gated_delta_rule()
    for names in (("_compute_gates",), ("_forward_compute", "forward_pre_attn_and_core_attn")):
        with pytest.MonkeyPatch.context() as patch:
            for cls in GatedDeltaNet.__mro__:
                for name in names:
                    if name in vars(cls):
                        patch.delattr(cls, name)
            restored = _make_model(size)
            mto.restore_from_modelopt_state(restored, mto.modelopt_state(model))
            with pytest.raises(NotImplementedError, match="Upgrade Megatron-Core"):
                forward(restored)
    mtq.disable_quantizer(model, "*")
    with torch.no_grad():
        torch.testing.assert_close(forward(model, decode_aware=False), baseline, rtol=0, atol=0)


def test_gdn_missing_serving_hooks(compiled_gdn_workers):
    compiled_gdn_workers.run(_test_missing_serving_hooks)


def _test_gdn_operand_qat(rank, size, format_name, solve_method="exact"):
    initialize_for_megatron(
        tensor_model_parallel_size=size, pipeline_model_parallel_size=1, seed=SEED
    )
    model = _make_model(size)
    cfg = load_recipe(f"general/ptq/gdn_prefill_{format_name}_dynamic").quantize.model_dump()
    if solve_method != "exact":
        cfg["linear_attention"][0]["cfg"]["solve"] = {"method": solve_method, "degree": 7}
    mtq.quantize(model, cfg)
    layer = next(m for m in model.modules() if isinstance(m, _QuantGatedDeltaNet))
    layer.train()
    hidden = torch.randn(128, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    changed = []
    handles = [
        q.register_forward_hook(
            lambda module, args, output: changed.append(not torch.equal(args[0], output))
        )
        for site in layer.gdn_matmul_sites.values()
        for q in site.children()
        if q.is_enabled
    ]
    try:
        with (
            linear_attention_training_phase(layer, [128, 128]),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            output = layer(hidden, attention_mask=None)[0]
        output.float().square().sum().backward()
    finally:
        for handle in handles:
            handle.remove()
    assert changed and any(changed), "Operand QAT must execute enabled QDQ and change operands"
    assert torch.isfinite(hidden.grad).all() and hidden.grad.abs().sum() > 0
    _check_packed_forward(layer, prefill_only=True)


@pytest.mark.parametrize("format_name", ["fp8", "nvfp4"])
@pytest.mark.parametrize("solve_method", ["exact", "guarded_neumann"])
def test_gdn_operand_qat_executes_quantizers(compiled_gdn_workers, format_name, solve_method):
    compiled_gdn_workers.run(_test_gdn_operand_qat, format_name, solve_method)


def _gate_forward_backward(in_proj, x, gates, grad):
    """Gate rows of in_proj(x), and the input / gate-weight gradients of a loss on them alone."""
    x = x.detach().requires_grad_()
    in_proj.weight.grad = None
    output = in_proj(x)[0]
    (output[..., gates] * grad).sum().backward()
    return output.detach(), x.grad, in_proj.weight.grad[gates].clone()


def _test_in_proj_gates_unquantized_helper(rank, size):
    initialize_for_megatron(
        tensor_model_parallel_size=size, pipeline_model_parallel_size=1, seed=SEED
    )
    model = _make_model(size, num_heads=2)
    gdn = next(m for m in model.modules() if isinstance(m, GatedDeltaNet))
    in_proj = gdn.in_proj
    num_rows = in_proj.weight.shape[0]
    gates = slice(num_rows - 2 * 2 // size, num_rows)  # beta + alpha: one row per value head each
    weight = in_proj.weight.detach().clone()
    x = torch.randn(8, 2, 64, device="cuda", dtype=weight.dtype)
    grad = torch.randn(8, 2, gates.stop - gates.start, device="cuda", dtype=weight.dtype)
    reference = _gate_forward_backward(in_proj, x, gates, grad)

    fp8 = {"num_bits": (4, 3), "axis": None}
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*in_proj.weight_quantizer", "cfg": fp8},
            {"quantizer_name": "*in_proj.input_quantizer", "cfg": fp8},
        ],
        "algorithm": "max",
    }
    mtq.quantize(model, config, get_forward(model))

    # The gate rows, and the gradients through them alone, are the BF16 ones; the others are not.
    output, x_grad, gate_weight_grad = _gate_forward_backward(in_proj, x, gates, grad)
    torch.testing.assert_close(output[..., gates], reference[0][..., gates])
    assert not torch.allclose(output[..., : gates.start], reference[0][..., : gates.start])
    torch.testing.assert_close(x_grad, reference[1])
    torch.testing.assert_close(gate_weight_grad, reference[2])

    exporter = object.__new__(VllmFqGPTModelExporter)
    exporter._quantizer_recipe_markers, exporter.exclude_modules = [], []
    exporter._grouped_fq_modules, exporter._packing_experts = set(), False
    exported = exporter._get_quantized_state(in_proj, weight.dtype)[0]["weight"]
    assert torch.equal(exported[gates], weight[gates].cpu())
    assert not torch.equal(exported[: gates.start], weight[: gates.start].cpu())

    # An AWQ / SmoothQuant input scale, which the stored weight compensates for, still applies.
    # Powers of two, so that scaling the input and dividing the weight round nothing.
    scale = 2.0 ** torch.randint(-1, 2, (64,), device="cuda").to(weight.dtype)
    in_proj.input_quantizer.pre_quant_scale = scale
    with torch.no_grad():
        in_proj.weight.div_(scale)
    scaled_weight = in_proj.weight.detach().clone()
    with torch.no_grad():
        output = in_proj(x)[0]
    torch.testing.assert_close(output[..., gates], reference[0][..., gates])

    mtq.fold_weight(model)
    assert torch.equal(in_proj.weight[gates], scaled_weight[gates])
    assert not torch.equal(in_proj.weight[: gates.start], scaled_weight[: gates.start])


def test_in_proj_keeps_gates_unquantized(dist_workers_size_1):
    """The beta / alpha rows of the fused in_proj stay BF16 in fake quant, as in every export."""
    dist_workers_size_1.run(_test_in_proj_gates_unquantized_helper)


def test_in_proj_keeps_gates_unquantized_tp2(dist_workers_size_2):
    """Same with each rank holding its own gate rows (TP <= 2, the number of value heads)."""
    dist_workers_size_2.run(_test_in_proj_gates_unquantized_helper)
