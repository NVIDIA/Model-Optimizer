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

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from _test_utils.torch.quantization.quant_utils import quant

from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization import utils as quant_utils
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.conversion import maybe_promote_nvfp4_static_quantizer
from modelopt.torch.quantization.model_calib import (
    enable_stats_collection,
    finish_stats_collection,
    max_calibrate,
)
from modelopt.torch.quantization.nn import (
    QuantLinear,
    SequentialQuantizer,
    StaticBlockScaleQuantizer,
    TensorQuantizer,
)
from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor


def fp8_upcast_engine_reference(x, amax):
    """Exactly rounded NVFP4 KV write of vLLM and TRT-LLM, read back as FP8.

    Block scale ``block_amax / (6 g)`` in E4M3 with ``g = amax / 448``; E2M1 x block-scale
    products rounded to E4M3. The engines normalize with approximate reciprocals, which can break
    an E2M1 tie the other way.
    """
    g = amax / 448.0
    blocks = x.float().reshape(*x.shape[:-1], -1, 16)
    sf = (blocks.abs().amax(-1, keepdim=True) / (6.0 * g)).to(torch.float8_e4m3fn).float()
    # Normalized by the reciprocal of the block scale, as the engines do; it decides E2M1 ties.
    scaled = blocks * torch.reciprocal(sf * g)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    # Round to nearest E2M1, ties to the even mantissa.
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    mag = scaled.abs()
    idx = torch.bucketize(mag, bounds, right=True)
    tie = torch.isin(mag, bounds) & (idx % 2 == 1)
    e2m1 = grid[idx - tie.long()] * scaled.sign()
    return ((e2m1 * sf).to(torch.float8_e4m3fn).float() * g).reshape(x.shape).to(x.dtype)


class TensorQuantizerTester:
    device = None

    @pytest.mark.parametrize(
        ("bits", "grouping"),
        [
            (bits, grouping)
            for bits in (8, (4, 3))
            for grouping in ({}, {"axis": 0}, {"block_sizes": {-1: 32}})
        ]
        + [((2, 1), {"block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}})],
    )
    def test_stochastic_rounding(self, bits, grouping):
        maximum, gap = {8: (127.0, 1.0), (4, 3): (448.0, 0.125), (2, 1): (6.0, 0.5)}[bits]
        # Known adjacent codes test the distribution independently of the implementation.
        tiny = {8: 1.0, (4, 3): 2.0**-9, (2, 1): 0.5}[bits]
        lower = torch.tensor([1.0, -1 - gap, 0.0, -tiny] * 3, device=self.device)
        spacing = torch.tensor([gap, gap, tiny, tiny] * 3, device=self.device)
        fractions = torch.tensor(
            [0.25, 0.75] * 2 + [0.75, 0.25] * 2 + [0.5] * 4, device=self.device
        )
        values = lower + spacing * fractions
        row = torch.cat([values, torch.zeros(19, device=self.device), values.new_tensor([maximum])])
        if bits == (2, 1):
            row[15] = maximum  # Both block scales are exactly 448; the effective scale is 1.
        x = row.repeat(4096, 1).requires_grad_()
        quantizer = TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=bits, type="dynamic", rounding="stochastic", **grouping
            )
        ).to(self.device)
        devices = [torch.cuda.current_device()] if self.device == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(31)
            actual = quantizer(x)
            torch.manual_seed(31)
            torch.testing.assert_close(actual, quantizer(x), rtol=0, atol=0)
            torch.manual_seed(32)
            assert not torch.equal(actual, quantizer(x))
            rng_state = torch.cuda.get_rng_state() if devices else torch.get_rng_state()
            actual.sum().backward()
            torch.testing.assert_close(
                rng_state, torch.cuda.get_rng_state() if devices else torch.get_rng_state()
            )
        assert ((actual[:, :12] == lower) | (actual[:, :12] == lower + spacing)).all()
        # More than six standard errors of the Bernoulli mean, including FP8 subnormals.
        assert ((actual[:, :12].mean(0) - values).abs() <= 0.05 * spacing).all()
        torch.testing.assert_close(actual[:, 12:], x[:, 12:], rtol=0, atol=0)
        torch.testing.assert_close(x.grad, torch.ones_like(x))
        if self.device == "cuda":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = quantizer(x.detach())
            graph.replay()
            first = captured.clone()
            graph.replay()
            assert not torch.equal(first, captured)
        quantizer.disable()
        torch.testing.assert_close(quantizer(x), x, rtol=0, atol=0)

    def test_simple_run(self):
        """Quantizer calls fake_tensor_quant by default"""
        x = torch.randn(3, 7).to(self.device)
        amax_x = torch.max(torch.abs(x))
        fn_quant_x = tensor_quant.fake_tensor_quant(x, amax_x, None)
        quantizer = TensorQuantizer()
        module_quant_x = quantizer(x)
        assert torch.allclose(fn_quant_x, module_quant_x)

    def test_per_tensor_scale(self):
        """Quantizer performs expected quantization"""
        torch.manual_seed(123)  # an element on a rounding tie rounds differently in the reference
        x = torch.randn(31).to(self.device)

        quant_x = quant(x, torch.max(torch.abs(x)), fake=True)
        quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=8))
        module_quant_x = quantizer(x)
        assert torch.allclose(module_quant_x, quant_x)

    def test_per_channel_scale(self):
        """Quantizer performs per channel scaling"""
        torch.manual_seed(123)  # an element on a rounding tie rounds differently in the reference
        x = torch.randn(5, 5, 4, 8).to(self.device)

        # Pytorch filter layout seems to be KCRS, reduce max to shape [K, 1, 1, 1] to test per channel scale
        # Shrink max a little, so that clip behavior is tested
        amax_x = torch.amax(x.abs(), axis=(1, 2, 3), keepdims=True)

        quant_x_ref = quant(x, amax_x, fake=True)
        quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=8, axis=(0)))
        quantizer.to(self.device)
        module_quant_x = quantizer(x)
        assert torch.allclose(module_quant_x, quant_x_ref, rtol=1e-2)

    def test_disable(self):
        x = torch.randn(3, 7).to(self.device)
        torch.max(torch.abs(x))
        quantizer = TensorQuantizer(QuantizerAttributeConfig(enable=False)).to(self.device)
        module_quant_x = quantizer(x)
        assert torch.allclose(x, module_quant_x)

    def test_state_loading(self):
        """Test quant_attr_cfg loading via state_dict"""
        amax = [3.14, 2.718]
        quant_attr_cfg1 = QuantizerAttributeConfig(num_bits=(4, 3))
        quantizer1 = TensorQuantizer(quant_attr_cfg1, amax=amax).to(self.device)

        # copy state
        quantizer1.load_state_dict(quantizer1.state_dict())
        assert torch.allclose(quantizer1.amax, torch.tensor(amax).to(self.device))

    def test_properties(self):
        quant_attr_cfg1 = QuantizerAttributeConfig()
        quantizer1 = TensorQuantizer(quant_attr_cfg1, amax=3.14).to(self.device)
        quantizer1.amax = 0.577

        assert quantizer1.amax == torch.tensor(0.577).to(self.device)
        assert quantizer1.step_size == 0.577 / 127.0

        quant_attr_cfg2 = QuantizerAttributeConfig()
        quantizer2 = TensorQuantizer(quant_attr_cfg2).to(self.device)
        amax = torch.tensor([3.142, 2.718]).to(self.device)
        quantizer2.amax = amax
        assert torch.allclose(quantizer2.amax, amax)

        quant_attr_cfg3 = QuantizerAttributeConfig()
        quantizer3 = TensorQuantizer(quant_attr_cfg3)
        assert quantizer3.amax is None

    def test_init_calib(self):
        quant_attr_cfg2 = QuantizerAttributeConfig(axis=(0, 1))
        quantizer2 = TensorQuantizer(quant_attr_cfg2, if_calib=True, if_quant=False).to(self.device)

        x_2 = torch.rand(7, 6, 7, 7).to(self.device)
        quantizer2(x_2)
        quantizer2.load_calib_amax()

        assert quantizer2.amax.numel() == 7 * 6

    def test_max_calib(self):
        axis = 0
        reduce_axis = (1, 2, 3)
        quant_attr_cfg1 = QuantizerAttributeConfig(axis=axis)
        quantizer1 = TensorQuantizer(quant_attr_cfg1).to(self.device)
        quantizer1.enable_calib()

        quant_attr_cfg1 = QuantizerAttributeConfig(axis=axis)
        quantizer1 = TensorQuantizer(quant_attr_cfg1).to(self.device)
        quantizer1.enable_calib()

        with pytest.raises(RuntimeError, match="Calibrator returned None"):
            quantizer1.load_calib_amax()

        x_1 = torch.rand(7, 6, 7, 7).to(self.device)
        x_2 = torch.rand(7, 6, 7, 7).to(self.device)
        quantizer1(x_1)
        quantizer1(x_2)
        quantizer1.disable_calib()

        global_amax = torch.max(
            quant_utils.reduce_amax(x_1, axis=reduce_axis, keepdims=True),
            quant_utils.reduce_amax(x_2, axis=reduce_axis, keepdims=True),
        )
        assert torch.allclose(
            quantizer1._calibrator.compute_amax(),
            global_amax,
            atol=0,
            rtol=0,
        )

        quantizer1.load_calib_amax()
        assert torch.allclose(
            quantizer1.amax,
            global_amax,
            atol=0,
            rtol=0,
        )

    def test_entropy_and_percentile_calib(self):
        """Don't really have a good way to test it."""
        quant_attr_cfg1 = QuantizerAttributeConfig(calibrator="histogram")
        quantizer1 = TensorQuantizer(quant_attr_cfg1, if_calib=True, if_quant=False).to(self.device)
        # Reduce histogram bins (default 2048) before the first collect to keep the
        # entropy KL-divergence search ~8x cheaper; the assertion compares two equal
        # computes so the result stays valid.
        quantizer1._calibrator._num_bins = 512

        x_1 = torch.rand(3, 6, 7, 7).to(self.device)
        x_2 = torch.rand(3, 6, 7, 7).to(self.device)
        quantizer1(x_1)
        quantizer1(x_2)

        quantizer1.load_calib_amax("entropy")
        assert torch.allclose(
            quantizer1._calibrator.compute_amax("entropy"),
            quantizer1.amax,
            atol=0,
            rtol=0,
        )
        quantizer1._calibrator.reset()

        quantizer1(x_1)
        quantizer1(x_2)

        quantizer1.load_calib_amax("percentile", percentile=99.99)
        assert torch.allclose(
            quantizer1._calibrator.compute_amax("percentile", percentile=99.99),
            quantizer1.amax,
            atol=0,
            rtol=0,
        )

    def test_setters(self):
        quantizer = TensorQuantizer()
        quantizer.num_bits = 7
        quantizer.unsigned = True

        assert quantizer.num_bits == 7
        assert quantizer.unsigned

    def test_pre_quant_scale(self):
        quant_attr_cfg = QuantizerAttributeConfig(axis=1, num_bits=8)
        quantizer = TensorQuantizer(quant_attr_cfg, amax=127.0).to(self.device)
        quantizer2 = TensorQuantizer(quant_attr_cfg, amax=127.0).to(self.device)

        inputs = torch.Tensor([[0, 0.4, 1.1, 2.0]]).to(self.device)
        outputs_gt = torch.Tensor([[0, 0, 1, 2]]).to(self.device)
        assert torch.allclose(quantizer(inputs), outputs_gt)

        quantizer.pre_quant_scale = 2.0
        outputs_gt = torch.Tensor([[0, 1, 2, 4]]).to(self.device)
        assert torch.allclose(quantizer(inputs), outputs_gt)

        quantizer2.pre_quant_scale = torch.Tensor([[1.0, 2.0, 3.0, 4.0]]).to(self.device)
        outputs_gt = torch.Tensor([[0, 1, 3, 8]]).to(self.device)
        assert torch.allclose(quantizer2(inputs), outputs_gt)

    def test_set_from_attribute_config(self):
        tq = TensorQuantizer()
        tq.set_from_attribute_config({"num_bits": 4})
        assert tq.num_bits == 4
        tq.set_from_attribute_config({"axis": -1})
        assert tq.axis == -1
        tq.set_from_attribute_config({"enable": False})
        assert tq._disabled

    def test_use_constant_amax(self):
        """Test that use_constant_amax sets a fixed amax (FP8 E4M3 max) without calibration."""
        x = torch.randn(4, 8).to(self.device)
        fp8_max = torch.finfo(torch.float8_e4m3fn).max  # 448.0

        tq = TensorQuantizer(QuantizerAttributeConfig(num_bits=8, use_constant_amax=True))
        tq.to(self.device)

        # _use_constant_amax should be stored as a boolean attribute
        assert tq._use_constant_amax is True

        # _get_amax should return a tensor with FP8 E4M3 max and correct device
        returned_amax = tq._get_amax(x)
        assert returned_amax.item() == fp8_max
        assert returned_amax.device == x.device
        assert tq.export_amax() is None
        assert not hasattr(tq, "_amax")

        # Forward pass should use the constant amax
        out = tq(x)
        assert out.shape == x.shape

    def test_use_constant_amax_skips_calibration(self):
        """Test that use_constant_amax quantizers are disabled during calibration and re-enabled after."""
        # Build a small model with one use_constant_amax quantizer and one normal quantizer
        model = nn.ModuleDict(
            {
                "tq_const": TensorQuantizer(
                    QuantizerAttributeConfig(num_bits=8, use_constant_amax=True)
                ),
                "tq_calib": TensorQuantizer(QuantizerAttributeConfig(num_bits=8)),
            }
        ).to(self.device)

        enable_stats_collection(model)

        # use_constant_amax quantizer: quant disabled during calibration, not in calib mode
        assert not model["tq_const"]._disabled
        assert not model["tq_const"]._if_calib
        assert not model["tq_const"]._if_quant

        # normal quantizer with a calibrator should be in calib mode (quant disabled)
        assert not model["tq_calib"]._disabled
        assert model["tq_calib"]._if_calib
        assert not model["tq_calib"]._if_quant

        finish_stats_collection(model)

        # After finish, use_constant_amax quantizer is re-enabled
        assert not model["tq_const"]._disabled
        assert model["tq_const"]._if_quant

    def test_constant_amax_registers_amax(self):
        """constant_amax pins the _amax buffer to the configured value (used by fwd and export)."""
        tq = TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=(2, 1),
                block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                constant_amax=2688.0,
            )
        ).to(self.device)

        assert tq._constant_amax == 2688.0
        assert hasattr(tq, "_amax")
        assert float(tq._amax) == 2688.0

        # Default (unset) constant_amax must not register an _amax buffer.
        tq_default = TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=(2, 1),
                block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
            )
        ).to(self.device)
        assert tq_default._constant_amax is None
        assert not hasattr(tq_default, "_amax")

    def test_constant_amax_nvfp4_input_scale(self):
        """For NVFP4, constant_amax=2688 (= E2M1_MAX * E4M3_MAX) exports input_scale == 1.0."""
        tq = TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=(2, 1),
                block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                constant_amax=2688.0,
            )
        ).to(self.device)

        input_scale = NVFP4QTensor.get_activation_scaling_factor(tq)
        assert torch.allclose(input_scale.float(), torch.ones_like(input_scale.float()))

    def test_constant_amax_skips_calibration(self):
        """constant_amax quantizers are excluded from calibration and keep their fixed amax."""
        model = nn.ModuleDict(
            {
                "tq_const": TensorQuantizer(
                    QuantizerAttributeConfig(
                        num_bits=(2, 1),
                        block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                        constant_amax=2688.0,
                    )
                ),
                "tq_calib": TensorQuantizer(QuantizerAttributeConfig(num_bits=8)),
            }
        ).to(self.device)

        enable_stats_collection(model)
        # constant_amax quantizer: quant disabled during calibration, not collecting stats.
        assert not model["tq_const"]._if_calib
        assert not model["tq_const"]._if_quant
        assert float(model["tq_const"]._amax) == 2688.0

        finish_stats_collection(model)
        # Re-enabled and amax is NOT overwritten by calibration.
        assert model["tq_const"]._if_quant
        assert float(model["tq_const"]._amax) == 2688.0

    def test_constant_amax_must_be_positive(self):
        """constant_amax must be a positive value."""
        with pytest.raises(Exception, match="constant_amax must be a positive value"):
            QuantizerAttributeConfig(num_bits=(2, 1), constant_amax=-1.0)
        with pytest.raises(Exception, match="constant_amax must be a positive value"):
            QuantizerAttributeConfig(num_bits=(2, 1), constant_amax=0.0)

    def test_constant_amax_mutually_exclusive_with_use_constant_amax(self):
        """use_constant_amax and constant_amax cannot both be set."""
        with pytest.raises(Exception, match="mutually exclusive"):
            QuantizerAttributeConfig(num_bits=8, use_constant_amax=True, constant_amax=2688.0)

    @pytest.mark.parametrize(
        "cfg",
        [
            {"num_bits": (4, 3)},
            {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (8, 0)}},
            {"num_bits": (2, 1), "block_sizes": {-1: 32, "type": "dynamic", "scale_bits": (4, 3)}},
            {
                "num_bits": (2, 1),
                "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                "bias": {-1: None, "type": "static"},
            },
            {
                "num_bits": (2, 1),
                "block_sizes": {
                    -1: 16,
                    "type": "dynamic",
                    "scale_bits": (4, 3),
                    "four_over_six": True,
                },
            },
        ],
    )
    def test_fp8_upcast_requires_dynamic_nvfp4(self, cfg):
        upcast_block_sizes = {**(cfg.get("block_sizes") or {}), "fp8_upcast": True}
        with pytest.raises(Exception, match="fp8_upcast requires symmetric dynamic"):
            QuantizerAttributeConfig(**{**cfg, "block_sizes": upcast_block_sizes})
        # A partial update bypasses the config validator; the quantizer refuses to run instead.
        quantizer = TensorQuantizer(QuantizerAttributeConfig(**cfg)).to(self.device)
        quantizer.set_from_attribute_config({"block_sizes": upcast_block_sizes})
        with pytest.raises(ValueError, match="fp8_upcast requires symmetric dynamic"):
            quantizer(torch.randn(2, 16, device=self.device))

    def test_fp8_upcast_matches_engine_reference(self):
        """``fp8_upcast`` runs everywhere: the Triton kernel on 8.9+ GPUs, else a PyTorch fallback."""
        x = torch.randn(4, 8, 64, 128, dtype=torch.bfloat16) * 0.05
        x[..., :4] *= 40  # outlier channels, as in K
        x = x.to(self.device)
        amax = x.float().abs().amax()
        block_sizes = {-1: 16, "type": "dynamic", "scale_bits": (4, 3), "fp8_upcast": True}
        quantizer = TensorQuantizer(
            QuantizerAttributeConfig(num_bits=(2, 1), block_sizes=block_sizes), amax=amax
        ).to(self.device)
        mismatch = (quantizer(x) != fp8_upcast_engine_reference(x, amax)).float().mean()
        if x.is_cuda and tensor_quant._nvfp4_triton_kernel_enabled():
            # The kernel uses the engines' approximate reciprocals; see the reference.
            assert mismatch < 1e-4
        else:
            assert mismatch == 0
        # A last dimension that is not a multiple of the block size is zero-padded.
        y = x[..., :40]
        padded = F.pad(y, (0, 8))
        torch.testing.assert_close(quantizer(y), quantizer(padded)[..., :40], rtol=0, atol=0)

    def test_fp8_upcast_refused_on_static_nvfp4(self):
        """Static NVFP4 quantizers override ``_fake_quantize``; promoted or restored, they refuse."""
        tq = TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=(2, 1), block_sizes={-1: 16, "type": "static", "scale_bits": (4, 3)}
            ),
            amax=torch.ones(2, 1),
        )
        quantizer = StaticBlockScaleQuantizer.from_tensor_quantizer(tq, torch.tensor(1.0))
        quantizer.set_from_attribute_config(
            {"block_sizes": {**quantizer.block_sizes, "fp8_upcast": True}}
        )
        restored = TensorQuantizer(amax=torch.ones(2, 1))
        state = quantizer.get_modelopt_state()
        maybe_promote_nvfp4_static_quantizer(restored, state)
        restored.set_from_modelopt_state(state)
        for q in (quantizer, restored):
            with pytest.raises(ValueError, match="fp8_upcast requires symmetric dynamic"):
                q.to(self.device)(torch.randn(2, 16, device=self.device))

    def test_modelopt_state(self):
        # Test loading of amax from ref to test
        tensor_quantizer_ref = TensorQuantizer(QuantizerAttributeConfig(num_bits=4), amax=10.0)
        tensor_quantizer_ref.to(self.device)
        tensor_quantizer_test = TensorQuantizer(QuantizerAttributeConfig())

        state_dict = tensor_quantizer_ref.get_modelopt_state()
        for k in tensor_quantizer_ref._get_properties_for_modelopt_state():
            assert k in state_dict
            assert state_dict[k] == getattr(tensor_quantizer_ref, k)

        assert "_pytorch_state_metadata" in state_dict
        assert (
            "_amax" not in state_dict
            and "_amax" in state_dict["_pytorch_state_metadata"]["buffers"]
        )

        tensor_quantizer_test.set_from_modelopt_state(state_dict)
        tensor_quantizer_test.load_state_dict(tensor_quantizer_ref.state_dict())
        tensor_quantizer_test.to(self.device)

        x = torch.randn(10, 10).to(self.device)
        assert torch.allclose(tensor_quantizer_ref(x), tensor_quantizer_test(x))

        tensor_quantizer_ref._local_repair_open = True
        with pytest.raises(RuntimeError, match=r"Close.*repair"):
            tensor_quantizer_ref.get_modelopt_state()
        tensor_quantizer_ref.get_modelopt_state(properties_only=True)
        del tensor_quantizer_ref._local_repair_open
        tensor_quantizer_ref._local_repair_state = object()
        tensor_quantizer_ref._local_repair_active = True
        tensor_quantizer_ref._fake_quantize = lambda value: value
        saved = tensor_quantizer_ref.get_modelopt_state()
        assert not {"_local_repair_state", "_local_repair_active", "_fake_quantize"} & saved.keys()

    def test_amax_export(self):
        a = torch.randn(4, 6, 8)

        # test block-quantization with amax flattened
        quant_attr_cfg = QuantizerAttributeConfig(num_bits=4, block_sizes={-1: 4})
        quantizer = TensorQuantizer(quant_attr_cfg)
        assert not hasattr(quantizer, "_amax_shape_for_export")
        quantizer(a)
        quantizer.enable_calib()
        quantizer(a)
        quantizer.load_calib_amax()
        amax = quantizer.export_amax()
        assert hasattr(
            quantizer, "_amax_shape_for_export"
        ) and quantizer._amax_shape_for_export == (4, 6, -1)
        assert amax.shape == (4, 6, 2), amax.shape

        # test a different block-quantization case
        quant_attr_cfg = QuantizerAttributeConfig(num_bits=4, block_sizes={-1: 8})
        quantizer = TensorQuantizer(quant_attr_cfg)
        assert not hasattr(quantizer, "_amax_shape_for_export")
        quantizer(a)
        quantizer.enable_calib()
        quantizer(a)
        quantizer.load_calib_amax()
        amax = quantizer.export_amax()
        assert hasattr(
            quantizer, "_amax_shape_for_export"
        ) and quantizer._amax_shape_for_export == (4, 6, -1)
        assert amax.shape == (4, 6, 1), amax.shape

        # test per-channel quantization
        quant_attr_cfg = QuantizerAttributeConfig(num_bits=4, axis=0)
        quantizer = TensorQuantizer(quant_attr_cfg)
        quantizer.enable_calib()
        quantizer(a)
        quantizer.load_calib_amax()
        amax = quantizer.export_amax()
        assert not hasattr(quantizer, "_amax_shape_for_export")
        assert amax.shape == (4,), amax.shape

        # test per-tensor quantization
        quant_attr_cfg = QuantizerAttributeConfig(num_bits=4)
        quantizer = TensorQuantizer(quant_attr_cfg)
        quantizer.enable_calib()
        quantizer(a)
        quantizer.load_calib_amax()
        amax = quantizer.export_amax()
        assert amax.shape == (1,)

    # One config per ``export_amax`` branch.
    UNUSABLE_AMAX_CFGS = {
        "dynamic_nvfp4": QuantizerAttributeConfig(
            num_bits=(2, 1), block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)}
        ),
        "static_per_tensor": QuantizerAttributeConfig(num_bits=4),
    }

    @pytest.mark.parametrize("cfg_name", [*UNUSABLE_AMAX_CFGS])
    @pytest.mark.parametrize("bad_value", [0.0, float("nan")])
    def test_amax_export_unusable_amax(self, bad_value, cfg_name):
        """An unusable amax must export as a positive scale without mutating the quantizer.

        Regression test for NVBug 6768300. The NaN case pins the ``nan_to_num`` half, which the
        zero case alone would not catch.
        """
        quantizer = TensorQuantizer(self.UNUSABLE_AMAX_CFGS[cfg_name]).to(self.device)
        quantizer.amax = torch.full((1,), bad_value).to(self.device)

        amax = quantizer.export_amax()

        assert torch.all(amax > 0), amax
        assert torch.all(amax == quantizer.maxbound), amax
        # export must leave the calibrated state alone
        stored = quantizer.amax
        if bad_value == 0.0:
            assert torch.all(stored == 0), stored
        else:
            assert torch.all(torch.isnan(stored)), stored

    @pytest.mark.parametrize("cfg_name", [*UNUSABLE_AMAX_CFGS])
    def test_amax_export_meta_amax(self, cfg_name):
        """``export_amax()`` must stay usable when amax is on the meta device."""
        quantizer = TensorQuantizer(self.UNUSABLE_AMAX_CFGS[cfg_name])
        quantizer.amax = torch.zeros(1, device="meta")

        amax = quantizer.export_amax()

        # Shape differs per branch (the per-tensor path unsqueezes), so pin only that it stays
        # meta instead of raising.
        assert amax.is_meta, amax
        assert amax.numel() == 1, amax.shape

    def test_save_restore(self):
        ref_quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=4, axis=0))

        ref_quantizer.enable_calib()
        ref_quantizer(torch.randn(4, 6, 8))
        ref_quantizer(torch.randn(4, 6, 8))
        ref_quantizer.load_calib_amax()
        ref_quantizer.disable_calib()

        ref_quantizer_state = ref_quantizer.get_modelopt_state()

        test_quantizer = TensorQuantizer(QuantizerAttributeConfig())
        test_quantizer.set_from_modelopt_state(ref_quantizer_state)
        test_quantizer.load_state_dict(ref_quantizer.state_dict())
        test_quantizer.cpu()

        inp = torch.randn(4, 6, 8)
        out1 = ref_quantizer(inp)
        out2 = test_quantizer(inp)
        assert torch.allclose(out1, out2)

    def test_backward(self):
        x = torch.randn(3, 7, requires_grad=True).to(self.device)
        tq = TensorQuantizer()
        tq(x).sum().backward()

    def test_block_sizes_axis(self):
        # Initialize TensorQuantizer with block_sizes
        test_weight_quantizer = TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=8,
                block_sizes={1: None},
            )
        )
        ref_weight_quantizer = TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=8,
                axis=0,
            )
        )

        input_quantizer = TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=8,
                block_sizes={0: None, 1: None},
            )
        )
        ref_input_quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=8, axis=-1))

        # Create a dummy tensor
        input_tensor = torch.randn(1, 2, 3)
        weight_tensor = torch.randn(3, 3)

        # Test TensorQuantizer with block_sizes and axis
        assert torch.allclose(
            test_weight_quantizer(weight_tensor), ref_weight_quantizer(weight_tensor)
        )
        assert torch.allclose(input_quantizer(input_tensor), ref_input_quantizer(input_tensor))


class BlockQuantTester:
    device = None

    def test_simple(self):
        a = torch.randn(8, 4).to(self.device)
        amax_ref = a.view(-1, 2).abs().amax(dim=-1, keepdim=True)
        a_quant_ref = tensor_quant.fake_tensor_quant(
            a.view(-1, 2), amax_ref, None, 8, False, False
        ).view_as(a)

        block_desc = QuantizerAttributeConfig(num_bits=8, block_sizes={-1: 2})
        block_quantizer = TensorQuantizer(block_desc)

        block_quantizer.enable_calib()
        a_quant = block_quantizer(a)
        block_quantizer.load_calib_amax()

        assert torch.allclose(block_quantizer.amax, amax_ref)
        assert torch.allclose(a_quant, a_quant_ref)

        block_desc = QuantizerAttributeConfig(num_bits=8, block_sizes={1: 2})
        block_quantizer = TensorQuantizer(block_desc)

        block_quantizer.enable_calib()
        a_quant = block_quantizer(a)
        block_quantizer.load_calib_amax()

        assert torch.allclose(block_quantizer.amax, amax_ref)
        assert torch.allclose(a_quant, a_quant_ref)

    def test_complex(self):
        a = torch.randn(2, 6, 4).to(self.device)
        a_max = a.reshape(2, 2, 3, 2, 2).abs().amax(dim=(2, 4), keepdim=True)
        a_quant_ref = tensor_quant.fake_tensor_quant(
            a.reshape(2, 2, 3, 2, 2), a_max, None, 8, False, False
        ).view_as(a)

        block_desc = QuantizerAttributeConfig(num_bits=8, block_sizes={-1: 2, 1: 3})
        block_quantizer = TensorQuantizer(block_desc)

        a_quant = block_quantizer(a)
        assert torch.allclose(a_quant, a_quant_ref)

        # Try a different order for block_size and block_axis
        block_desc = QuantizerAttributeConfig(num_bits=8, block_sizes={1: 3, 2: 2})
        block_quantizer = TensorQuantizer(block_desc)

        a_quant = block_quantizer(a)
        assert torch.allclose(a_quant, a_quant_ref)

    def test_simple_padding(self):
        a = torch.randn(3, 4, 5).to(self.device)
        a_padded = F.pad(a, (0, 1), mode="constant", value=0)
        amax = a_padded.view(-1, 2).abs().amax(dim=-1, keepdim=True)
        a_quant_ref = tensor_quant.fake_tensor_quant(
            a_padded.view(-1, 2), amax, None, 8, False, False
        ).view_as(a_padded)[:, :, :5]

        block_desc = QuantizerAttributeConfig(num_bits=8, block_sizes={-1: 2})
        block_quantizer = TensorQuantizer(block_desc)

        block_quantizer.enable_calib()
        a_quant = block_quantizer(a)
        block_quantizer.load_calib_amax()

        assert torch.allclose(block_quantizer.amax, amax)
        assert torch.allclose(a_quant, a_quant_ref)

        # Try a different format for quantization axis
        block_desc = QuantizerAttributeConfig(num_bits=8, block_sizes={2: 2})
        block_quantizer = TensorQuantizer(block_desc)

        block_quantizer.enable_calib()
        a_quant = block_quantizer(a)
        block_quantizer.load_calib_amax()

        assert torch.allclose(block_quantizer.amax, amax)
        assert torch.allclose(a_quant, a_quant_ref)

    def test_complex_padding(self):
        a = torch.randn(2, 10, 5).to(self.device)
        a_padded = F.pad(a, (0, 1, 0, 2), mode="constant", value=0)
        amax = a_padded.view(2, 4, 3, 3, 2).abs().amax(dim=(2, 4), keepdim=True)
        a_quant_ref = tensor_quant.fake_tensor_quant(
            a_padded.view(2, 4, 3, 3, 2), amax, None, 8, False, False
        ).view_as(a_padded)[:, :10, :5]

        block_desc = QuantizerAttributeConfig(num_bits=8, block_sizes={-1: 2, 1: 3})
        block_quantizer = TensorQuantizer(block_desc)

        block_quantizer.enable_calib()
        a_quant = block_quantizer(a)
        block_quantizer.load_calib_amax()

        assert torch.allclose(amax, block_quantizer.amax)
        assert torch.allclose(a_quant, a_quant_ref)

        # Try a different order for block_size and block_axis
        block_desc = QuantizerAttributeConfig(num_bits=8, block_sizes={1: 3, 2: 2})
        block_quantizer = TensorQuantizer(block_desc)

        a_quant = block_quantizer(a)
        assert torch.allclose(a_quant, a_quant_ref)


class SequentialQuantizerTester:
    device = None

    def test_sequential_quantizer(self):
        nq = SequentialQuantizer(
            TensorQuantizer(QuantizerAttributeConfig()),
            TensorQuantizer(QuantizerAttributeConfig()),
            TensorQuantizer(QuantizerAttributeConfig()),
        )
        nq[0].set_from_attribute_config({"num_bits": 4})
        nq[1].set_from_attribute_config({"block_sizes": {-1: 4}})
        nq[2].set_from_attribute_config({"enable": False})

        tqs = [TensorQuantizer() for _ in range(3)]
        tqs[0].set_from_attribute_config({"num_bits": 4})
        tqs[1].set_from_attribute_config({"block_sizes": {-1: 4}})
        tqs[2].set_from_attribute_config({"enable": False})

        x = torch.randn(2, 16).to(self.device)
        x_quant = nq(x)

        x_ref = x
        for tq in tqs:
            x_ref = tq(x_ref)

        assert torch.allclose(x_ref, x_quant)

    def test_replace_sequential_quantizer(self):
        model = torch.nn.Module()
        model.model = torch.nn.Sequential(QuantLinear(4, 4), torch.nn.ReLU())
        model.model[0].weight_quantizer = SequentialQuantizer(
            TensorQuantizer(QuantizerAttributeConfig()), TensorQuantizer(QuantizerAttributeConfig())
        )
        sequential_quantizer = model.model[0].weight_quantizer

        with SequentialQuantizer.convert_to_single_quantizer(model):
            for name, module in model.model.named_modules():
                assert not isinstance(module, SequentialQuantizer)

        assert (
            isinstance(model.model[0].weight_quantizer, SequentialQuantizer)
            and model.model[0].weight_quantizer is sequential_quantizer
        )
        assert not hasattr(model.model[0], "_original_weight_quantizer")

    def test_sequential_quantizer_attribute(self):
        sq = SequentialQuantizer(
            TensorQuantizer(QuantizerAttributeConfig()),
            TensorQuantizer(QuantizerAttributeConfig()),
        )

        sq.disable()
        assert sq[0].is_enabled is False and sq[1].is_enabled is False
        sq.enable()
        assert sq[0].is_enabled is True and sq[1].is_enabled is True

        max_calibrate(sq, lambda x: x(torch.randn(1, 4)))
        sq.reset_amax()
        assert sq[0].amax is None and sq[1].amax is None

        assert sq.fake_quant is True
        sq[0]._fake_quant = False
        assert sq.fake_quant is False and sq[1]._fake_quant is True
