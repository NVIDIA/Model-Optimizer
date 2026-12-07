# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""CPU unit tests for GPTQ utilities."""

import copy
import warnings

import pytest
import torch

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization import model_calib
from modelopt.torch.quantization.utils import calib_utils
from modelopt.torch.quantization.utils.calib_utils import (
    GPTQHelper,
    compute_hessian_inverse,
    update_hessian,
)
from modelopt.torch.utils.distributed import ParallelState


def test_update_hessian():
    """Test for update_hessian function with both random and known inputs."""
    # Test 1: Random input - general functionality test
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 3
    features = 4
    input_tensor = torch.randn(batch_size, seq_len, features, dtype=torch.float32)

    hessian = torch.zeros(features, features, dtype=torch.float32)
    n_samples = 0

    updated_hessian, new_n_samples = update_hessian(input_tensor, hessian, n_samples)

    # Verify output shape
    assert updated_hessian.shape == (features, features), (
        f"Expected hessian shape ({features}, {features}), got {updated_hessian.shape}"
    )

    # Verify sample count is updated correctly (incremented by total tokens = batch * seq_len)
    expected_n_samples = batch_size * seq_len
    assert new_n_samples == expected_n_samples, (
        f"Expected n_samples={expected_n_samples}, got {new_n_samples}"
    )

    # Verify hessian is not all zeros after update
    assert not torch.allclose(updated_hessian, torch.zeros_like(updated_hessian)), (
        "Hessian should not be all zeros after update"
    )

    # Verify hessian is symmetric (should be for outer product X @ X.T)
    assert torch.allclose(updated_hessian, updated_hessian.t()), "Hessian should be symmetric"

    # Test 2: Known input - verify correct hessian calculation
    batch_size = 6
    seq_len = 2
    features = 2
    input_tensor = torch.ones(batch_size, seq_len, features, dtype=torch.float32)

    hessian = torch.zeros(features, features, dtype=torch.float32)
    n_samples = 0

    updated_hessian, new_n_samples = update_hessian(input_tensor, hessian, n_samples)

    # Manual calculation:
    # input_flat shape: (features, batch*seq) = (2, 12), all ones
    # n_samples = batch * seq = 12 (token count after flattening)
    # scaled_input = sqrt(2/12) * ones(2, 12)
    # outer_product = (2/12) * ones(2,12) @ ones(12,2) = [[2,2], [2,2]]
    expected_n_samples = batch_size * seq_len  # 12 tokens
    expected_hessian = torch.ones(features, features, dtype=torch.float32) * 2.0

    assert torch.allclose(updated_hessian, expected_hessian, atol=1e-5), (
        f"Expected hessian {expected_hessian}, got {updated_hessian}"
    )
    assert new_n_samples == expected_n_samples

    # Test 3: Accumulated hessians - verify equivalence
    # Processing [6,2,2] in one step should equal processing [2,2,2] three times
    seq_len = 2
    features = 2

    # Process in 3 steps of batch_size=2 (4 tokens each, 12 total)
    hessian_accumulated = torch.zeros(features, features, dtype=torch.float32)
    n_samples_accumulated = 0

    for _ in range(3):
        input_batch = torch.ones(2, seq_len, features, dtype=torch.float32)
        hessian_accumulated, n_samples_accumulated = update_hessian(
            input_batch, hessian_accumulated, n_samples_accumulated
        )

    # Verify that accumulated result matches single-step result from Test 2
    assert torch.allclose(hessian_accumulated, updated_hessian, atol=1e-5), (
        f"Accumulated hessian should match single-step: expected {updated_hessian}, got {hessian_accumulated}"
    )
    assert torch.allclose(hessian_accumulated, expected_hessian, atol=1e-5), (
        f"Accumulated hessian should match expected: expected {expected_hessian}, got {hessian_accumulated}"
    )
    # 3 batches * 2 batch_size * 2 seq_len = 12 tokens
    assert n_samples_accumulated == 12, f"Expected n_samples=12, got {n_samples_accumulated}"


def test_update_hessian_zero_token_input_noops():
    """Empty activations must not mutate the Hessian or sample count."""
    features = 4
    hessian = torch.eye(features, dtype=torch.float32)
    expected_hessian = hessian.clone()
    n_samples = 7

    updated_hessian, new_n_samples = update_hessian(
        torch.empty(0, features, dtype=torch.float32), hessian, n_samples
    )

    assert updated_hessian is hessian
    assert new_n_samples == n_samples
    torch.testing.assert_close(hessian, expected_hessian)


def test_round_to_covariance_precision_absorbs_summation_noise():
    """Another batching's float64 sums differ by about 1e-15 of sqrt(H_ii H_jj) in the elements that
    cancel; rounded to a covariance's precision both give the same matrix, exact in float32."""
    torch.manual_seed(0)
    x = torch.randn(512, 32, dtype=torch.float64) * torch.logspace(-3, 3, 32, dtype=torch.float64)
    hessian = x.T @ x
    std = hessian.diagonal().sqrt()
    noisy = hessian + 1e-15 * std[:, None] * std[None, :] * torch.randn_like(hessian)
    assert not torch.equal(hessian, noisy)
    rounded = calib_utils.round_to_covariance_precision_(hessian.clone())
    assert torch.equal(rounded, calib_utils.round_to_covariance_precision_(noisy))
    assert torch.equal(rounded.float().double(), rounded)
    assert ((rounded - hessian).abs() <= 2.0**-20 * std[:, None] * std[None, :]).all()


def test_hessians_under_deterministic_algorithms_do_not_depend_on_the_batching():
    """The same tokens, batched or ordered otherwise, give the same Hessians bit for bit: float32
    sums differ with the batching, float64 sums of bfloat16 products are mostly exact."""
    torch.manual_seed(0)
    tokens = (torch.randn(96, 64) * torch.logspace(-2, 2, 64)).bfloat16()
    layouts = [tokens.split(32), tokens.flip(0).split(24), tokens[torch.randperm(96)].split(8)]
    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        results = []
        for batches in layouts:
            helper = GPTQHelper(torch.nn.Linear(64, 8), "linear")
            local = model_calib._LocalHessianAccumulator(8, 64, 16)
            for batch in batches:
                helper.accumulate(batch)
                local.accumulate(batch)
            helper.sync_hessian_across_dp()
            results.append((helper.hessian, local.normalized_hessian()))
    finally:
        torch.use_deterministic_algorithms(was)
    for gptq_hessian, local_hessian in results[1:]:
        assert torch.equal(gptq_hessian, results[0][0])
        assert torch.equal(local_hessian, results[0][1])


def test_hessian_inverse_is_the_upper_cholesky_factor_of_the_damped_inverse():
    inputs = torch.randn(64, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    hessian = inputs.T @ inputs
    weight = torch.randn(4, 16, dtype=torch.float64)
    weight[:, 3] = 0  # a dead column decouples from the others
    damped = hessian.clone()
    damped[3, :] = damped[:, 3] = 0
    damped[3, 3] = 1
    damped += 0.1 * damped.diagonal().mean() * torch.eye(16, dtype=torch.float64)

    upper = compute_hessian_inverse(hessian, weight, perc_damp=0.1)

    assert torch.equal(upper, upper.triu())
    torch.testing.assert_close(upper.T @ upper, torch.linalg.inv(damped))


@pytest.mark.parametrize(
    ("lowest_eigenvalue", "damping"), [(-0.05, 0.1), (-0.5, 1.0), (-2.0, None)]
)
def test_a_hessian_that_does_not_factor_is_retried_with_more_damping(lowest_eigenvalue, damping):
    # Against a mean diagonal near 1.4, 1% damping leaves each Hessian indefinite. The lowest
    # eigenvalue -0.05 factors at 10x the damping, -0.5 at 100x, and -2 never does, so it falls
    # back to the identity, which would leave the weight to plain rounding.
    generator = torch.Generator().manual_seed(0)
    basis, _ = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64, generator=generator))
    eigenvalues = torch.linspace(1.0, 2.0, 16, dtype=torch.float64)
    eigenvalues[0] = lowest_eigenvalue
    hessian = basis @ torch.diag(eigenvalues) @ basis.T
    eye = torch.eye(16, dtype=torch.float64)

    upper = compute_hessian_inverse(hessian, torch.ones(4, 16, dtype=torch.float64), 0.01)

    if damping is None:
        assert torch.equal(upper, eye)
    else:
        assert torch.equal(upper, upper.triu())
        damped = hessian + damping * hessian.diagonal().mean() * eye
        torch.testing.assert_close(upper.T @ upper, torch.linalg.inv(damped))


@pytest.mark.parametrize(
    ("hessian", "perc_damp"),
    [
        (torch.zeros(16, 16), 0.01),  # a never-routed expert's
        (torch.diag(torch.tensor([1.0] * 15 + [-1.0])), 0.0),  # undamped, as gptq() accepts
    ],
)
def test_a_hessian_damping_cannot_change_is_not_retried(monkeypatch, hessian, perc_damp):
    # Damping scales perc_damp by the diagonal's mean; with either zero, a retry would factor the
    # same matrix again.
    factorizations = []
    cholesky_ex = torch.linalg.cholesky_ex
    monkeypatch.setattr(
        torch.linalg, "cholesky_ex", lambda h: factorizations.append(h) or cholesky_ex(h)
    )

    upper = compute_hessian_inverse(hessian, torch.ones(4, 16), perc_damp)

    assert torch.equal(upper, torch.eye(16))
    assert len(factorizations) == 1


@pytest.mark.parametrize(("input_quantized", "forwards"), [(False, 1), (True, 2)])
def test_gptq_runs_a_max_calibration_forward_only_for_activation_amax(input_quantized, forwards):
    """Weight amax comes from the weights; only an input quantizer needs a forward before GPTQ's."""
    quant_cfg = [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}, "enable": True},
    ]
    if input_quantized:
        quant_cfg.append(
            {
                "quantizer_name": "*input_quantizer",
                "cfg": {"num_bits": 8, "axis": None},
                "enable": True,
            }
        )
    calls = []

    def forward_loop(model):
        calls.append(model)
        model(torch.randn(4, 32))

    config = {"quant_cfg": quant_cfg, "algorithm": {"method": "gptq", "block_size": 16}}
    mtq.quantize(torch.nn.Linear(32, 8, bias=False), config, forward_loop)

    assert len(calls) == forwards


def test_bf16_hessian_input_on_cpu_gives_the_float32_result_and_warns_once():
    """CPU GEMMs take no ``out_dtype``, so ``hessian_input_dtype: bfloat16`` falls back to the
    float32 Hessian, warning once however many batches it reads."""
    calib_utils._warn_bfloat16_hessian_unavailable.cache_clear()
    torch.manual_seed(0)
    model = torch.nn.Linear(32, 8, bias=False)
    batches = [torch.randn(4, 32) for _ in range(3)]
    weights = {}
    for hessian_input_dtype in ("float32", "bfloat16"):
        quantized = copy.deepcopy(model)
        config = {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
            ],
            "algorithm": {
                "method": "gptq",
                "block_size": 16,
                "hessian_input_dtype": hessian_input_dtype,
            },
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mtq.quantize(quantized, config, lambda m: [m(batch) for batch in batches])
        fallbacks = [w for w in caught if "hessian_input_dtype" in str(w.message)]
        assert len(fallbacks) == (hessian_input_dtype == "bfloat16")
        weights[hessian_input_dtype] = quantized.weight
    assert torch.equal(weights["float32"], weights["bfloat16"])


@pytest.mark.parametrize("phase", ["setup", "calibration", "update"])
def test_a_failed_gptq_run_restores_forwards_and_frees_every_hessian(monkeypatch, phase):
    """Whichever phase raises, no linear keeps accumulating into a helper the run abandoned, and
    no helper the traceback reaches holds its Hessian, including those whose update never ran."""
    helpers = []
    init = GPTQHelper.__init__

    def record_init(helper, *args, **kwargs):
        init(helper, *args, **kwargs)
        helpers.append(helper)

    monkeypatch.setattr(GPTQHelper, "__init__", record_init)
    bind = calib_utils.bind_forward_method
    bound = []

    def bind_then_fail(module, forward, cache_name):
        if bound:
            # As when Ctrl-C, or running out of memory for a later helper's Hessian, lands after
            # the first linear's forward was patched, here midway through the second's bind.
            setattr(module, cache_name, module.forward)
            raise RuntimeError
        bind(module, forward, cache_name)
        bound.append(module)

    def fail(*args, **kwargs):
        raise RuntimeError

    if phase == "setup":
        monkeypatch.setattr(calib_utils, "bind_forward_method", bind_then_fail)
    if phase == "update":
        monkeypatch.setattr(GPTQHelper, "_update_weights", fail)
    model = torch.nn.Sequential(*(torch.nn.Linear(128, 128, bias=False) for _ in range(2)))
    inputs = torch.randn(4, 128)

    def forward_loop(m):
        m(inputs)
        if phase == "calibration":
            raise RuntimeError

    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 4, "axis": 0}},
        ],
        "algorithm": {"method": "gptq", "block_size": 128},
    }
    with pytest.raises(RuntimeError):
        mtq.quantize(model, config, forward_loop)

    assert len(helpers) == 2
    if phase == "setup":
        assert bound == [model[0]]  # the failure came after the first linear was patched
    assert all(helper.hessian is None for helper in helpers)
    assert not any(hasattr(layer, GPTQHelper.CACHE_NAME) for layer in model)
    model(inputs)  # a restored forward reaches no freed helper


def test_a_windowed_linear_updates_before_a_later_one_sharing_its_weight(monkeypatch):
    """Each update of a shared weight reads the last one's result, so a tensor-parallel linear tied
    to a later plain one updates first, as it does when every linear is tensor-parallel."""
    torch.manual_seed(0)
    inputs = torch.randn(16, 32)
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 4, "axis": 0}},
        ],
        "algorithm": {"method": "gptq", "block_size": 16},
    }
    weights = []
    for parallel in (2, 1):  # every linear, then only the first
        torch.manual_seed(0)
        model = torch.nn.Sequential(*(torch.nn.Linear(32, 32, bias=False) for _ in range(2)))
        model[1].weight = model[0].weight  # the second sees the first's output
        windowed = set(model[:parallel])
        monkeypatch.setattr(model_calib, "is_quantized_parallel_linear", lambda m: m in windowed)
        mtq.quantize(model, config, lambda m: m(inputs))
        weights.append(model[0].weight)
    assert torch.equal(*weights)


def _gptq_hessian_dp_sync_helper(rank, size, token_counts):
    torch.manual_seed(0)
    inputs = [torch.randn(n, 8) for n in token_counts]
    linear = torch.nn.Linear(8, 4)
    linear.parallel_state = ParallelState(data_parallel_group=None)
    helper = GPTQHelper(linear, "linear")
    helper.hessian, helper.n_samples = update_hessian(inputs[rank], helper.hessian, 0)

    helper.sync_hessian_across_dp()

    ref, n_ref = update_hessian(torch.cat(inputs), torch.zeros(8, 8), 0)
    assert helper.n_samples == n_ref
    torch.testing.assert_close(helper.hessian, ref)


def test_gptq_hessian_dp_sync(cpu_dist_workers):
    """Token-weighted merge over a gloo (CPU) group, with one rank that saw no tokens."""
    cpu_dist_workers.run(_gptq_hessian_dp_sync_helper, token_counts=(5, 0))


def test_a_calibration_run_forgets_earlier_forward_measurements(monkeypatch):
    """Another run, maybe of another model, must not size its Hessian reserve from this one."""
    monkeypatch.setattr(calib_utils, "_calib_forward_peak", {0: 2**60})
    model = torch.nn.Linear(16, 16)
    mtq.quantize(model, mtq.INT8_DEFAULT_CFG, forward_loop=lambda m: m(torch.randn(4, 16)))
    assert 2**60 not in calib_utils._calib_forward_peak.values()
