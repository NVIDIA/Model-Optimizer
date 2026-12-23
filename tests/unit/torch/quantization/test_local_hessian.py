# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Tests for local Hessian-weighted MSE calibration (CPU)."""

import warnings
from datetime import timedelta

import pytest
import torch
import torch.nn as nn
from _test_utils.torch.quantization.models import SimpleConv, SimpleLinear

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization import calib, model_calib
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.model_calib import (
    _FP8_SWEEP_CALIBRATOR_REGISTRY,
    _all_reduce_through,
    _LocalHessianAccumulator,
    _make_weight_mse_calibrator,
    _register_fp8_sweep_calibrator,
    _staging_buffer,
    _warn_if_block_size_mismatch,
    local_hessian_calibrate,
    mse_calibrate,
)
from modelopt.torch.quantization.nn import SequentialQuantizer, TensorQuantizer
from modelopt.torch.quantization.nn.modules.tensor_quantizer import (
    _QUANT_FUNCTIONAL_BACKENDS,
    register_quant_backend,
)
from modelopt.torch.quantization.utils import calib_utils
from modelopt.torch.utils.distributed import ParallelState

# Weight-only INT8 per-channel; calibration is re-run explicitly per test.
INT8_WEIGHT_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
    ],
    "algorithm": "max",
}


def _weight_amaxes(model):
    return {
        n: m.amax
        for n, m in model.named_modules()
        if isinstance(m, TensorQuantizer) and m.is_enabled and m.amax is not None
    }


def _make_forward_loop(seed=0):
    def forward_loop(model):
        torch.manual_seed(seed)
        for _ in range(3):
            x = torch.randn(8, 16)
            x[:, 0] *= 40.0  # skew so the Hessian is non-trivial vs plain weight MSE
            model(x)

    return forward_loop


class TestLocalHessianAccumulator:
    def test_accumulate_shape_samples_fp32_buffer(self):
        torch.manual_seed(0)
        acc = _LocalHessianAccumulator(8, 32, 16)
        assert acc.is_enabled
        acc.accumulate(torch.randn(10, 32, dtype=torch.bfloat16))
        assert acc.hessian_per_block.shape == (2, 16, 16)
        assert acc.hessian_per_block.dtype == torch.float32  # fp32 despite bf16 input
        acc.accumulate(torch.randn(5, 32))
        assert acc.num_samples == 15
        assert acc.build_error_func() is not None
        assert acc.hessian_per_block is None  # raw buffer freed

    def test_error_func_matches_explicit_hessian_weighted_loss(self):
        torch.manual_seed(1)
        cout, cin, bs = 4, 32, 16
        n_blocks = cin // bs
        acc = _LocalHessianAccumulator(cout, cin, bs)
        x = torch.randn(7, cin)
        acc.accumulate(x)
        error_func = acc.build_error_func()

        xb = x.reshape(-1, cin).T.reshape(n_blocks, bs, -1)
        hessian = (xb @ xb.transpose(-1, -2)) / acc.num_samples
        w = torch.randn(cout * n_blocks, bs)
        wq = w + 0.05 * torch.randn_like(w)
        err = error_func(w, wq).view(-1, bs)

        assert err.shape == (cout * n_blocks, bs)
        assert torch.allclose(err, err[:, :1].expand(-1, bs))  # per-block scalar broadcast
        dw = (w - wq).view(cout, n_blocks, bs)
        expected = torch.einsum("cnb,nbd,cnd->cn", dw, hessian, dw).reshape(-1)
        assert torch.allclose(err[:, 0], expected, atol=1e-5)

    def test_returns_none_when_disabled_or_no_samples(self):
        not_divisible = _LocalHessianAccumulator(8, 30, 16)
        assert not not_divisible.is_enabled
        not_divisible.accumulate(torch.randn(4, 30))  # no-op
        assert not_divisible.build_error_func() is None
        assert _LocalHessianAccumulator(8, 32, 16).build_error_func() is None  # no samples


class TestLocalHessianCalibrateDense:
    def test_refines_amax_beyond_max_and_plain_mse(self):
        forward_loop = _make_forward_loop()
        torch.manual_seed(0)
        model_lh = SimpleLinear()
        mtq.quantize(model_lh, INT8_WEIGHT_CFG, forward_loop=forward_loop)
        max_amax = {n: a.clone() for n, a in _weight_amaxes(model_lh).items()}
        local_hessian_calibrate(model_lh, forward_loop, fp8_scale_sweep=False, debug=True)

        torch.manual_seed(0)
        model_mse = SimpleLinear()
        mtq.quantize(model_mse, INT8_WEIGHT_CFG, forward_loop=forward_loop)
        mse_calibrate(model_mse, forward_loop, fp8_scale_sweep=False)

        accs = model_lh._local_hessian_accumulators
        assert accs and all(a.num_samples > 0 for a in accs.values())
        lh, mse = _weight_amaxes(model_lh), _weight_amaxes(model_mse)
        assert all(torch.isfinite(a).all() and (a > 0).all() for a in lh.values())
        assert any(not torch.allclose(lh[n], max_amax[n]) for n in lh)  # refined past max-cal
        assert any(not torch.allclose(lh[n], mse[n]) for n in lh)  # Hessian changed the choice

    def test_bf16_hessian_input_on_cpu_gives_the_float32_result_and_warns_once(self):
        """CPU GEMMs take no ``out_dtype``, so ``hessian_input_dtype="bfloat16"`` falls back to
        the float32 Hessians, warning once however many batches they read."""
        calib_utils._warn_bfloat16_hessian_unavailable.cache_clear()
        amaxes = {}
        for hessian_input_dtype in ("float32", "bfloat16"):
            torch.manual_seed(0)
            model = SimpleLinear()
            mtq.quantize(model, INT8_WEIGHT_CFG, forward_loop=_make_forward_loop())
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                local_hessian_calibrate(
                    model,
                    _make_forward_loop(),
                    fp8_scale_sweep=False,
                    hessian_input_dtype=hessian_input_dtype,
                )
            fallbacks = [w for w in caught if "hessian_input_dtype" in str(w.message)]
            assert len(fallbacks) == (hessian_input_dtype == "bfloat16")
            amaxes[hessian_input_dtype] = _weight_amaxes(model)
        for name, amax in amaxes["float32"].items():
            assert torch.equal(amax, amaxes["bfloat16"][name])

    def test_warns_with_module_name_when_cin_not_divisible(self):
        class _OddModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.odd = nn.Linear(24, 32)  # 24 not divisible by block_size 16

            def forward(self, x):
                return self.odd(x)

        torch.manual_seed(0)
        model = _OddModel()
        forward_loop = lambda m: m(torch.randn(4, 24))  # noqa: E731
        mtq.quantize(model, INT8_WEIGHT_CFG, forward_loop=forward_loop)
        with pytest.warns(UserWarning, match=r"odd input features \(24\) not divisible"):
            local_hessian_calibrate(model, forward_loop, fp8_scale_sweep=False)

    def test_no_forward_loop_is_skipped(self):
        torch.manual_seed(0)
        model = SimpleLinear()
        mtq.quantize(model, INT8_WEIGHT_CFG, forward_loop=_make_forward_loop())
        before = {n: a.clone() for n, a in _weight_amaxes(model).items()}
        with pytest.warns(UserWarning, match="forward_loop must be provided"):
            local_hessian_calibrate(model, forward_loop=None)
        assert all(torch.equal(before[n], a) for n, a in _weight_amaxes(model).items())


class TestLocalHessianFallbacks:
    """Weights local-Hessian can't pair with an input fall back to plain MSE (no Hessian)."""

    def test_conv_weight_falls_back_without_crash(self):
        torch.manual_seed(0)
        model = SimpleConv()  # 4-D conv weights — no single 2-D weight to pair
        forward_loop = lambda m: m(SimpleConv.get_input())  # noqa: E731
        mtq.quantize(model, INT8_WEIGHT_CFG, forward_loop=forward_loop)
        local_hessian_calibrate(model, forward_loop, fp8_scale_sweep=False, debug=True)
        conv = model.net[0]
        assert id(conv.weight_quantizer) not in model._local_hessian_accumulators
        assert conv.weight_quantizer.amax is not None  # still calibrated via plain MSE

    def test_sequential_quantizer_weight_falls_back_without_crash(self):
        torch.manual_seed(0)
        model = SimpleLinear()
        mtq.quantize(model, INT8_WEIGHT_CFG, forward_loop=_make_forward_loop())
        linear = model.net[0]
        linear.weight_quantizer = SequentialQuantizer(TensorQuantizer(), TensorQuantizer())
        local_hessian_calibrate(model, _make_forward_loop(), fp8_scale_sweep=False, debug=True)
        assert id(linear.weight_quantizer) not in model._local_hessian_accumulators


class TestBlockSizeMismatchWarning:
    def test_block_size_mismatch_warns_only_on_mismatch(self):
        def q(block):
            return TensorQuantizer(
                QuantizerAttributeConfig(
                    num_bits=(2, 1), block_sizes={-1: block, "type": "static", "scale_bits": (4, 3)}
                )
            )

        with pytest.warns(UserWarning, match="will not align"):
            _warn_if_block_size_mismatch(q(32), 16, "layer")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _warn_if_block_size_mismatch(q(16), 16, "layer")  # matching block
            per_channel = TensorQuantizer(QuantizerAttributeConfig(num_bits=8, axis=0))
            _warn_if_block_size_mismatch(per_channel, 16, "layer")  # no block_sizes


class TestMakeWeightMseCalibratorErrorFunc:
    def setup_method(self):
        self._orig_fp8_registry = dict(_FP8_SWEEP_CALIBRATOR_REGISTRY)
        self._orig_quant_backends = dict(_QUANT_FUNCTIONAL_BACKENDS)

    def teardown_method(self):
        _FP8_SWEEP_CALIBRATOR_REGISTRY.clear()
        _FP8_SWEEP_CALIBRATOR_REGISTRY.update(self._orig_fp8_registry)
        _QUANT_FUNCTIONAL_BACKENDS.clear()
        _QUANT_FUNCTIONAL_BACKENDS.update(self._orig_quant_backends)

    def _make_quantizer(self, backend=None):
        q = TensorQuantizer(QuantizerAttributeConfig(num_bits=8, axis=None, backend=backend))
        q.amax = torch.tensor(1.0)
        return q

    def test_error_func_threaded_to_mse_calibrator(self):
        marker = lambda x, xq: (x - xq) ** 2  # noqa: E731
        cal = _make_weight_mse_calibrator(
            self._make_quantizer(), 0.1, 0.25, 4.0, fp8_scale_sweep=False, error_func=marker
        )
        assert isinstance(cal, calib.MseCalibrator)
        assert cal._error_func is marker

    def test_registered_backend_with_error_func_is_skipped(self):
        register_quant_backend("_lh_test_backend", lambda x, tq: x)
        _register_fp8_sweep_calibrator(
            "_lh_test_backend",
            lambda amax, axis, qf: calib.MseCalibrator(amax=amax, axis=axis, quant_func=qf),
        )
        q = self._make_quantizer(backend="_lh_test_backend")
        with pytest.warns(UserWarning, match="does not support a custom error"):
            cal = _make_weight_mse_calibrator(
                q, 0.1, 0.25, 4.0, fp8_scale_sweep=True, error_func=lambda x, xq: x
            )
        assert cal is None


class _RoutedLinears(nn.Module):
    """A shared linear and an "expert" linear that only routed batches reach, both reading ``x``."""

    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(16, 8)
        self.expert = nn.Linear(16, 8)
        self.route = True

    def forward(self, x):
        y = self.shared(x)
        return y + self.expert(x) if self.route else y


def _rank_batches(rank):
    torch.manual_seed(1 + rank)
    batches = [torch.randn(8, 16) for _ in range(3)]
    for x in batches:
        x[:, 0] *= 40.0  # skew so the Hessian is non-trivial vs plain weight MSE
    return batches


def _pooled_hessian(ranks):
    """The Hessian of the tokens of ``ranks`` pooled in one process: what the ranks must agree on."""
    ref = _LocalHessianAccumulator(8, 16, 16)
    for rank in ranks:
        for x in _rank_batches(rank):
            ref.accumulate(x)
    return ref


def _calibrate_routed(rank, expert_ranks, expert_group=None, shared_group=None, autocast=None):
    torch.manual_seed(0)
    model = _RoutedLinears()
    mtq.quantize(model, INT8_WEIGHT_CFG, forward_loop=lambda m: m(torch.randn(8, 16)))
    for module, group in ((model.expert, expert_group), (model.shared, shared_group)):
        if group is not None:
            module.parallel_state = ParallelState(data_parallel_group=group)

    def forward_loop(m):
        m.route = rank in expert_ranks
        with torch.autocast("cpu", dtype=autocast, enabled=autocast is not None):
            for x in _rank_batches(rank):
                m(x)
        m.route = True

    local_hessian_calibrate(model, forward_loop, fp8_scale_sweep=False, debug=True)
    return model, model._local_hessian_accumulators


def _data_parallel_local_hessian_job(rank, size):
    # Each rank calibrates on its own data, as under FSDP2 / data parallelism; only rank 0 routes
    # tokens to the expert, so the other ranks join its sum with a Hessian they never accumulated.
    model, accs = _calibrate_routed(rank, expert_ranks={0})
    for module, ranks in ((model.shared, range(size)), (model.expert, [0])):
        acc, ref = accs[id(module.weight_quantizer)], _pooled_hessian(ranks)
        assert acc.num_samples == ref.num_samples
        assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)
        # Kept, or for a rank that fed no tokens created, where the weight search runs.
        assert acc.hessian_per_block.device == module.weight_quantizer.amax.device
    for name, amax in sorted(_weight_amaxes(model).items()):
        gathered = [torch.empty_like(amax) for _ in range(size)]
        torch.distributed.all_gather(gathered, amax.contiguous())
        assert all(torch.equal(gathered[0], other) for other in gathered[1:]), name

    # A quantized linear passed as the model itself, whose weight quantizer has no owner prefix.
    torch.manual_seed(0)
    linear = nn.Linear(16, 8)
    mtq.quantize(linear, INT8_WEIGHT_CFG, forward_loop=lambda m: m(torch.randn(8, 16)))
    local_hessian_calibrate(
        linear, lambda m: [m(x) for x in _rank_batches(rank)], fp8_scale_sweep=False, debug=True
    )
    acc = linear._local_hessian_accumulators[id(linear.weight_quantizer)]
    ref = _pooled_hessian(range(size))
    assert acc.num_samples == ref.num_samples
    assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)

    # A staging buffer smaller than one tensor: tensors span flushes and are summed in place.
    parts = [(rank + 1.0) * torch.arange(float(n)) for n in (5, 3, 9)]
    _all_reduce_through(parts, None, _staging_buffer(17, torch.device("cpu"), buffer_numel=4))
    for part in parts:
        assert torch.equal(part, sum(r + 1.0 for r in range(size)) * torch.arange(float(len(part))))


def test_data_parallel_local_hessian_sums_hessians_over_ranks(cpu_dist_workers):
    """Every rank ends with the Hessian and count of the pooled tokens, and the same scales."""
    cpu_dist_workers.run(_data_parallel_local_hessian_job)


def _float64_default_local_hessian_job(rank, size):
    # Only rank 0 routes tokens to the expert. The other ranks create its Hessian, which must be
    # float32 like the one rank 0 captured, whatever the default dtype, or the ranks would stage
    # different dtypes in the same collective.
    torch.set_default_dtype(torch.float64)
    try:
        model, accs = _calibrate_routed(rank, expert_ranks={0})
        for module, ranks in ((model.shared, range(size)), (model.expert, [0])):
            acc, ref = accs[id(module.weight_quantizer)], _pooled_hessian(ranks)
            assert acc.hessian_per_block.dtype == torch.float32
            assert acc.num_samples == ref.num_samples
            assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)
    finally:
        torch.set_default_dtype(torch.float32)


def test_local_hessian_creates_a_missing_hessian_in_float32(cpu_dist_workers):
    """A rank that never fed a weight joins the sum with a float32 Hessian under any default dtype."""
    cpu_dist_workers.run(_float64_default_local_hessian_job)


def _autocast_local_hessian_job(rank, size):
    # Only rank 0 routes tokens to the expert, under autocast: without care its float32 GEMM would
    # run in the autocast dtype, and it would stage a bfloat16 Hessian in the collective the other
    # ranks, which create the expert's Hessian, enter with a float32 one.
    model, accs = _calibrate_routed(rank, expert_ranks={0}, autocast=torch.bfloat16)
    for module, ranks in ((model.shared, range(size)), (model.expert, [0])):
        acc, ref = accs[id(module.weight_quantizer)], _pooled_hessian(ranks)
        assert acc.hessian_per_block.dtype == torch.float32
        assert acc.num_samples == ref.num_samples
        assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)


def test_local_hessian_accumulates_and_sums_float32_under_autocast(cpu_dist_workers):
    """Under autocast every rank accumulates, and stages in the sum, a float32 Hessian."""
    cpu_dist_workers.run(_autocast_local_hessian_job)


def test_accumulate_leaves_autocast_for_the_gemm():
    x = _rank_batches(0)[0]
    ref = _LocalHessianAccumulator(8, 16, 16)
    ref.accumulate(x)
    for dtype in (torch.bfloat16, torch.float16):
        acc = _LocalHessianAccumulator(8, 16, 16)
        with torch.autocast("cpu", dtype=dtype):
            acc.accumulate(x)
        assert acc.hessian_per_block.dtype == torch.float32
        assert torch.equal(acc.hessian_per_block, ref.hessian_per_block)


def test_staging_buffer_is_float32_whatever_it_stages(monkeypatch):
    # One rank's Hessian in another dtype still passes float32 to the collective.
    parts = [torch.arange(5.0, dtype=torch.bfloat16), torch.arange(3.0, dtype=torch.float64)]
    buffer = _staging_buffer(8, torch.device("cpu"), buffer_numel=4)
    assert buffer.dtype == torch.float32 and buffer.numel() == 4
    staged = []
    monkeypatch.setattr(
        model_calib.dist, "all_reduce", lambda t, group=None: staged.append(t.dtype)
    )
    _all_reduce_through(parts, None, buffer)
    assert staged == [torch.float32, torch.float32]
    assert [p.dtype for p in parts] == [torch.bfloat16, torch.float64]
    assert torch.equal(parts[0], torch.arange(5.0, dtype=torch.bfloat16))
    assert _staging_buffer(0, torch.device("cpu"), buffer_numel=4) is None


def _allocation_fails_after_the_vote_job(rank, size):
    # Only rank 0 feeds the expert, so the other ranks create its Hessian. The memory estimate
    # passes on every rank (no probe on the CPU), then one rank's allocation fails all the same:
    # the last rank's missing Hessian, or rank 0's staging buffer. That rank raises its error and
    # every other rank refuses, instead of entering the sum the failing rank left.
    for name, failing in (("_new_hessian", size - 1), ("_staging_buffer", 0)):
        allocate = getattr(model_calib, name)

        def fail(*args, **kwargs):
            raise torch.OutOfMemoryError("injected")

        try:
            if rank == failing:
                setattr(model_calib, name, fail)
            match = "injected" if rank == failing else "could not allocate"
            with pytest.raises(RuntimeError, match=match):
                _calibrate_routed(rank, expert_ranks={0})
        finally:
            setattr(model_calib, name, allocate)
    # The ranks are still in step: the next calibration sums as usual.
    model, accs = _calibrate_routed(rank, expert_ranks={0})
    acc, ref = accs[id(model.expert.weight_quantizer)], _pooled_hessian([0])
    assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)


def test_local_hessian_refuses_together_when_an_allocation_fails_after_the_vote(cpu_dist_workers):
    """A rank whose Hessian or buffer allocation fails after the estimate passed strands no peer."""
    cpu_dist_workers.run(_allocation_fails_after_the_vote_job)


def _hessians_that_do_not_fit_job(rank, size):
    # Only rank 0 feeds the expert, so the other ranks must create its Hessian. Each of the two
    # Hessians is one 16 x 16 block of float32, 1024 bytes, and their sum is staged through a
    # buffer of both: rank 0 needs 2048 bytes, the others 3072. The memory probe is None on the
    # CPU, so stand in for a device's.
    probe = model_calib._free_bytes
    try:
        # Every rank refuses, those with room included, instead of waiting in the sum: when a
        # rank is short for the Hessian it creates, and when one that creates none is short for
        # the buffer.
        for first, others in ((2048, 3071), (2047, 3072)):
            free = first if rank == 0 else others
            model_calib._free_bytes = lambda device, free=free: free
            with pytest.raises(RuntimeError, match="1 MiB short"):
                _calibrate_routed(rank, expert_ranks={0})
        model_calib._free_bytes = lambda device: 2048 if rank == 0 else 3072
        model, accs = _calibrate_routed(rank, expert_ranks={0})
        acc, ref = accs[id(model.expert.weight_quantizer)], _pooled_hessian([0])
        assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)
    finally:
        model_calib._free_bytes = probe


def test_local_hessian_refuses_together_hessians_that_do_not_fit(cpu_dist_workers):
    """If a rank has no room for its peers' Hessians or the staging buffer, every rank refuses."""
    cpu_dist_workers.run(_hessians_that_do_not_fit_job)


def _one_replica_group_short_job(rank, size):
    # Experts as an expert-parallel load seeds them: ranks 0 and 2 hold one shard of the experts and
    # ranks 1 and 3 the other, so each pair sums its own Hessians. new_group is collective over
    # every rank, members or not.
    pairs = [torch.distributed.new_group([0, 2]), torch.distributed.new_group([1, 3])]
    probe = model_calib._free_bytes
    try:
        # Ranks 0 and 1 feed their pair's expert, so ranks 2 and 3 create its Hessian, 1024 bytes,
        # and every rank stages a sum through a 1024-byte buffer. Only rank 2 is short, by a byte.
        model_calib._free_bytes = lambda device: (1024, 1024, 2047, 2048)[rank]
        # Rank 2 says so in the first group it sums over, the shared weight's, which every rank is
        # in: ranks 1 and 3 refuse too, before any Hessian is created or summed.
        with pytest.raises(RuntimeError, match="1 MiB short"):
            _calibrate_routed(rank, expert_ranks={0, 1}, expert_group=pairs[rank % 2])
        model_calib._free_bytes = lambda device: (1024, 1024, 2048, 2048)[rank]
        model, accs = _calibrate_routed(rank, expert_ranks={0, 1}, expert_group=pairs[rank % 2])
        for module, ranks in ((model.shared, range(size)), (model.expert, [rank % 2])):
            acc, ref = accs[id(module.weight_quantizer)], _pooled_hessian(ranks)
            assert acc.num_samples == ref.num_samples
            assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)
    finally:
        model_calib._free_bytes = probe
        for group in pairs:
            if isinstance(group, torch.distributed.ProcessGroup):
                torch.distributed.destroy_process_group(group)


def test_local_hessian_refuses_on_every_rank_when_one_replica_group_is_short(cpu_dist_workers_x4):
    """A rank short for its replicas' Hessians refuses every rank of a group they all sum over."""
    cpu_dist_workers_x4.run(_one_replica_group_short_job)


def _overlapping_groups_short_job(rank, size):
    # The shared weight is pooled over ranks 0 and 1, the expert over ranks 0 and 2; elsewhere each
    # is the rank's own. Rank 0 sums over both groups, the first before the second, and rank 3
    # over none. new_group is collective over every rank, members or not.
    own = [torch.distributed.new_group([r]) for r in range(size)]
    first, second = torch.distributed.new_group([0, 1]), torch.distributed.new_group([0, 2])
    groups = {
        "shared_group": first if rank in (0, 1) else own[rank],
        "expert_group": second if rank in (0, 2) else own[rank],
    }
    probe = model_calib._free_bytes
    try:
        # Every rank feeds both weights, so no Hessian is created: a rank needs the 1024-byte
        # staging buffer, and rank 3, which sums over no group, nothing.
        for short, refusing in ((1, {0, 1, 2}), (2, {0, 2})):
            # Rank 1 short: rank 0 refuses with it in the first group and says so in the second,
            # so rank 2 refuses too instead of waiting for rank 0 in the expert's sum. Rank 2
            # short: ranks 0 and 2 refuse in the second group, after the first summed, and rank 1
            # calibrates on. Rank 3 joins no verdict.
            model_calib._free_bytes = lambda device, short=short: 1023 if rank == short else 1024
            if rank in refusing:
                with pytest.raises(RuntimeError, match="1 MiB short"):
                    _calibrate_routed(rank, set(range(size)), **groups)
                continue
            model, accs = _calibrate_routed(rank, set(range(size)), **groups)
            pooled = [0, 1] if rank == 1 else [rank]
            for module, ranks in ((model.shared, pooled), (model.expert, [rank])):
                acc, ref = accs[id(module.weight_quantizer)], _pooled_hessian(ranks)
                assert acc.num_samples == ref.num_samples
                assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)
    finally:
        model_calib._free_bytes = probe
        for group in [*own, first, second]:
            if isinstance(group, torch.distributed.ProcessGroup):
                torch.distributed.destroy_process_group(group)


def test_local_hessian_refuses_only_the_ranks_sharing_a_group_left_to_sum(cpu_dist_workers_x4):
    """A refusal reaches the ranks of every group the refusing ranks have left to sum, no others."""
    cpu_dist_workers_x4.run(_overlapping_groups_short_job)


def _one_rank_calibrates_job(rank, size):
    own = [torch.distributed.new_group([r]) for r in range(size)]
    try:
        torch.manual_seed(0)
        model = _RoutedLinears()
        # Set up in step on every rank; each rank's weights are then its own, as a pipeline stage's.
        mtq.quantize(model, INT8_WEIGHT_CFG, forward_loop=lambda m: m(torch.randn(8, 16)))
        for module in (model.shared, model.expert):
            module.parallel_state = ParallelState(data_parallel_group=own[rank])
        if rank != 0:
            return  # runs no calibration, so joins no collective rank 0 might wait in
        local_hessian_calibrate(
            model, lambda m: [m(x) for x in _rank_batches(rank)], fp8_scale_sweep=False, debug=True
        )
        acc = model._local_hessian_accumulators[id(model.shared.weight_quantizer)]
        ref = _pooled_hessian([rank])
        assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)
    finally:
        for group in own:
            if isinstance(group, torch.distributed.ProcessGroup):
                torch.distributed.destroy_process_group(group)


def test_local_hessian_calibration_on_one_rank_waits_for_no_other(cpu_dist_workers, monkeypatch):
    """A calibration only one rank runs, over weights of its own, joins no collective of the job."""
    monkeypatch.setattr(cpu_dist_workers, "job_timeout", 60)  # fails here instead of hanging
    cpu_dist_workers.run(_one_rank_calibrates_job)


def test_free_bytes_leaves_out_what_a_new_tensor_cannot_take(monkeypatch):
    """A CUDA device's room leaves out the free pieces of partly used blocks; the CPU's is unknown."""
    stats = {
        "reserved_bytes.all.current": 500,
        "allocated_bytes.all.current": 200,
        "inactive_split_bytes.all.current": 120,
    }
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000, 8000))
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: stats)
    assert model_calib._free_bytes(torch.device("cuda", 0)) == 1180
    assert model_calib._free_bytes(torch.device("cpu")) is None


def _replica_group_local_hessian_job(rank, size):
    # new_group is collective over every rank, members or not.
    own = [torch.distributed.new_group([r]) for r in range(size)]
    try:
        # The expert's module names a data-parallel group of this rank alone, as an expert-parallel
        # shard, a tensor-parallel shard or a pipeline stage does: the same-named weight on another
        # rank is a different weight, so its Hessian stays local while the shared one is pooled.
        model, accs = _calibrate_routed(rank, set(range(size)), expert_group=own[rank])
        for module, ranks in ((model.shared, range(size)), (model.expert, [rank])):
            acc, ref = accs[id(module.weight_quantizer)], _pooled_hessian(ranks)
            assert acc.num_samples == ref.num_samples
            assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)
    finally:
        for group in own:
            if isinstance(group, torch.distributed.ProcessGroup):
                torch.distributed.destroy_process_group(group)


def test_local_hessian_sums_only_over_the_weights_data_parallel_group(cpu_dist_workers):
    """A weight is pooled over its module's data-parallel group, not over every rank."""
    cpu_dist_workers.run(_replica_group_local_hessian_job)


def _stage_local_job(rank, size):
    own = [torch.distributed.new_group([r]) for r in range(size)]
    # Times out in seconds instead of hanging if one rank waits in it for the others.
    spanning = torch.distributed.new_group(list(range(size)), timeout=timedelta(seconds=5))
    try:
        # Pipeline stages: each rank's weights are its own, but only rank 0 holds a module whose
        # quantizers are all disabled (as a recipe skips a conv) naming a group across the stages.
        torch.manual_seed(0)
        model = _RoutedLinears()
        mtq.quantize(model, INT8_WEIGHT_CFG, forward_loop=lambda m: m(torch.randn(8, 16)))
        model.shared.parallel_state = ParallelState(data_parallel_group=own[rank])
        model.expert.parallel_state = ParallelState(
            data_parallel_group=spanning if rank == 0 else own[rank]
        )
        model.expert.weight_quantizer.disable()
        local_hessian_calibrate(
            model, lambda m: [m(x) for x in _rank_batches(rank)], fp8_scale_sweep=False, debug=True
        )
        acc = model._local_hessian_accumulators[id(model.shared.weight_quantizer)]
        ref = _pooled_hessian([rank])
        assert torch.allclose(acc.hessian_per_block, ref.hessian_per_block, rtol=1e-5)
    finally:
        for group in [*own, spanning]:
            if isinstance(group, torch.distributed.ProcessGroup):
                torch.distributed.destroy_process_group(group)


def test_local_hessian_skips_groups_of_disabled_modules(cpu_dist_workers):
    """A module with every quantizer disabled joins no Hessian collective, so stages do not hang."""
    cpu_dist_workers.run(_stage_local_job)
