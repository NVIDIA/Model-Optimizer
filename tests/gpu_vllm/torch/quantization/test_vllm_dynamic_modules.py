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

"""End-to-end tests for the vLLM fakequant dynamic modules.

Boots ``vllm.LLM`` on tiny HF models (saved via
``_test_utils.torch.transformers_models``) and runs ``mtq.quantize`` inside the
worker via ``LLM.collective_rpc``. Asserts every ``_QuantVLLM…`` class is
installed and every enabled quantizer ends up with a registered tensor-level
``_amax`` after calibration. Mirrors the
``examples/vllm_serve/fakequant_worker.py`` production path.

Architectures: TinyLlama (Linear + Attention), TinyQwen3MoE (+ FusedMoE),
TinyDeepseekV3 (+ MLAAttention).
"""

import copy
import functools
import gc
import importlib.util
import inspect
import os
import subprocess
import sys
from functools import partial, wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import yaml
from _test_utils.torch.transformers_models import (
    create_tiny_deepseek_v3_dir,
    create_tiny_deepseek_v4_config_dir,
    create_tiny_glm5_next_config_dir,
    create_tiny_gpt_oss_dir,
    create_tiny_llama_dir,
    create_tiny_qwen3_moe_dir,
)
from vllm import LLM, ModelRegistry, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.inputs import TokensPrompt
from vllm.utils.deep_gemm import _import_deep_gemm
from vllm.utils.import_utils import has_deep_gemm

import modelopt.torch.quantization as mtq
from modelopt.recipe import ModelOptPTQRecipe
from modelopt.torch.models.glm5_next import modeling_ptq_vllm as glm5_next_ptq
from modelopt.torch.models.kimi_k3 import modeling_ptq_vllm as kimi_k3_ptq
from modelopt.torch.opt.config_loader import load_config
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.conversion import set_quantizer_by_cfg
from modelopt.torch.quantization.nn import (
    QuantModuleRegistry,
    SequentialQuantizer,
    TensorQuantizer,
    register_quant_backend,
)
from modelopt.torch.quantization.plugins import vllm as vllm_plugin
from modelopt.torch.quantization.plugins.vllm import (
    _ATTENTION_TYPES,
    VllmMLAAttention,
    _QuantFusedMoEBase,
    _QuantVLLMAttention,
    _VLLMParallelLinear,
    build_vllm_attention_quant_cfg,
    configure_vllm_nvfp4_attention_quantizers,
    disable_compilation,
)
from modelopt.torch.quantization.plugins.vllm_indexer import _QuantVLLMIndexerBase
from modelopt.torch.quantization.utils import (
    is_quantized_column_parallel_linear,
    is_quantized_row_parallel_linear,
)


def _load_example_module(name: str):
    """Import a module from ``examples/vllm_serve/`` by path (not an installed package)."""
    path = Path(__file__).parents[4] / "examples/vllm_serve" / f"{name}.py"
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f"{name}_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _NativeAttention(torch.nn.Module):
    def forward(self, query, key, value, *args, **kwargs):
        return query, key, value


class _TestQuantVLLMAttention(_QuantVLLMAttention, _NativeAttention):
    pass


def _new_attention(cls):
    attention = object.__new__(cls)
    torch.nn.Module.__init__(attention)
    return attention


def _nvfp4_quantizer(*, block_size=16, enabled=True, fp8_upcast=False):
    quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=(2, 1),
            block_sizes={
                -1: block_size,
                "type": "dynamic",
                "scale_bits": (4, 3),
                "fp8_upcast": fp8_upcast,
            },
            enable=enabled,
        )
    )
    return quantizer


def test_attention_setup_keeps_qkv_only_checkpoint_surface(monkeypatch):
    monkeypatch.setattr(
        vllm_plugin,
        "create_parallel_state",
        lambda: vllm_plugin.ParallelState(data_parallel_group=None),
    )
    attention = _new_attention(_TestQuantVLLMAttention)

    attention._setup()

    quantizer_names = ("q_bmm_quantizer", "k_bmm_quantizer", "v_bmm_quantizer")
    assert set(dict(attention.named_children())) == set(quantizer_names)
    for name in quantizer_names:
        getattr(attention, name).amax = torch.tensor(1.0)
    assert set(attention.state_dict()) == {f"{name}._amax" for name in quantizer_names}
    assert not hasattr(attention, "_query_quant_in_kernel")
    assert not hasattr(attention, "_value_quant_in_kernel")

    attention.k_bmm_quantizer = _nvfp4_quantizer()
    attention.v_bmm_quantizer = _nvfp4_quantizer()
    attention.device, attention.dtype = torch.device("cpu"), torch.float32
    attention.modelopt_post_restore()
    assert not hasattr(attention.k_bmm_quantizer, "_amax")
    assert not hasattr(attention.v_bmm_quantizer, "_amax")


def test_configure_vllm_nvfp4_attention_quantizers_is_attention_scoped(monkeypatch):
    monkeypatch.setattr(
        vllm_plugin,
        "create_parallel_state",
        lambda: vllm_plugin.ParallelState(data_parallel_group=None),
    )
    attention = object.__new__(vllm_plugin.vllm_attention.Attention)
    torch.nn.Module.__init__(attention)
    linear = torch.nn.Linear(4, 4)
    attention.unrelated_linear = linear
    original_linear_type = type(linear)

    converted = configure_vllm_nvfp4_attention_quantizers(
        attention, device="cpu", dtype=torch.bfloat16
    )

    assert converted is attention
    assert isinstance(converted, _QuantVLLMAttention)
    assert converted.device == torch.device("cpu")
    assert converted.dtype == torch.bfloat16
    assert type(linear) is original_linear_type
    for name in ("q", "k", "p", "v"):
        quantizer = getattr(converted, f"{name}_bmm_quantizer")
        assert quantizer.is_enabled
        assert quantizer.is_nvfp4_dynamic
        assert quantizer.block_sizes[-1] == 16
    assert not hasattr(converted.q_bmm_quantizer, "_amax")
    assert not hasattr(converted.p_bmm_quantizer, "_amax")
    assert converted.k_bmm_quantizer._amax == 448.0
    assert converted.v_bmm_quantizer._amax == 448.0
    assert not hasattr(converted, "_query_quant_in_kernel")
    assert not hasattr(converted, "_value_quant_in_kernel")


def test_configure_vllm_nvfp4_attention_quantizers_preserves_and_moves_amax(monkeypatch):
    monkeypatch.setattr(
        vllm_plugin,
        "create_parallel_state",
        lambda: vllm_plugin.ParallelState(data_parallel_group=None),
    )
    attention = object.__new__(vllm_plugin.vllm_attention.Attention)
    torch.nn.Module.__init__(attention)
    converted = configure_vllm_nvfp4_attention_quantizers(
        attention, device="cpu", dtype=torch.float16
    )
    for name, value in zip(("q", "k", "p", "v"), (13.0, 17.0, 23.0, 19.0), strict=True):
        getattr(converted, f"{name}_bmm_quantizer").amax = torch.tensor(value)
    reconfigured = configure_vllm_nvfp4_attention_quantizers(
        converted, device="cpu", dtype=torch.float16
    )

    assert reconfigured is converted
    assert converted.q_bmm_quantizer._amax == 13.0
    assert converted.k_bmm_quantizer._amax == 17.0
    assert converted.p_bmm_quantizer._amax == 23.0
    assert converted.v_bmm_quantizer._amax == 19.0

    configure_vllm_nvfp4_attention_quantizers(converted, device="meta", dtype=torch.float16)
    for name in ("q", "k", "p", "v"):
        assert getattr(converted, f"{name}_bmm_quantizer")._amax.device.type == "meta"


def test_quant_vllm_attention_forward_skips_only_in_kernel_qv_quantization():
    attention = _new_attention(_TestQuantVLLMAttention)
    attention.q_bmm_quantizer = Mock(side_effect=lambda inputs: inputs + 1)
    attention.k_bmm_quantizer = Mock(side_effect=lambda inputs: inputs + 2)
    attention.v_bmm_quantizer = Mock(side_effect=lambda inputs: inputs + 3)
    query = torch.tensor(10)
    key = torch.tensor(20)
    value = torch.tensor(30)

    assert not hasattr(attention, "_query_quant_in_kernel")
    assert not hasattr(attention, "_value_quant_in_kernel")
    quantized = attention(query, key, value)
    attention._query_quant_in_kernel = True
    query_in_kernel = attention(query, key, value)
    attention._value_quant_in_kernel = True
    qv_in_kernel = attention(query, key, value)

    assert quantized[:3] == (torch.tensor(11), torch.tensor(22), torch.tensor(33))
    assert query_in_kernel[:3] == (query, torch.tensor(22), torch.tensor(33))
    assert qv_in_kernel[:3] == (query, torch.tensor(22), value)
    assert attention.q_bmm_quantizer.call_count == 1
    assert attention.k_bmm_quantizer.call_count == 3
    assert attention.v_bmm_quantizer.call_count == 2


def test_disable_compilation_warns_without_installing_marker():
    """A non-compile-wrapped model remains unchanged while the no-op risk is visible."""
    model = torch.nn.Module()

    with pytest.warns(UserWarning, match="rerun with --enforce-eager"), disable_compilation(model):
        assert not hasattr(model, "do_not_compile")

    assert not hasattr(model, "do_not_compile")


def test_disable_compilation_updates_all_markers_and_restores_after_error():
    """Every language and vision compile wrapper is restored after an exceptional exit."""

    class CompileWrappedModule(torch.nn.Module):
        do_not_compile = False

    model = CompileWrappedModule()
    model.do_not_compile = False
    model.vision_model = CompileWrappedModule()
    model.vision_model.do_not_compile = True
    model.language_model = CompileWrappedModule()

    with pytest.raises(RuntimeError, match="quantization failed"), disable_compilation(model):
        assert model.do_not_compile is True
        assert model.vision_model.do_not_compile is True
        assert model.language_model.do_not_compile is True
        raise RuntimeError("quantization failed")

    assert model.do_not_compile is False
    assert model.vision_model.do_not_compile is True
    assert model.language_model.do_not_compile is False
    assert "do_not_compile" not in vars(model.language_model)


def test_attention_kv_defaults_set_only_uncalibrated_dynamic_block16_quantizers():
    calibrated_amax = 7.25
    layer = SimpleNamespace(
        q_bmm_quantizer=_nvfp4_quantizer(),
        k_bmm_quantizer=_nvfp4_quantizer(),
        v_bmm_quantizer=_nvfp4_quantizer(),
        p_bmm_quantizer=_nvfp4_quantizer(),
    )
    layer.v_bmm_quantizer.amax = calibrated_amax

    vllm_plugin._set_vllm_attention_kv_default_amax(layer, torch.device("cpu"))

    # The FP8 KV default, so the exported KV-cache scale amax / 448 is one.
    assert layer.k_bmm_quantizer._amax.item() == 448.0
    assert layer.v_bmm_quantizer._amax.item() == calibrated_amax
    layer.k_bmm_quantizer = _nvfp4_quantizer(fp8_upcast=True)
    vllm_plugin._set_vllm_attention_kv_default_amax(layer, torch.device("cpu"))
    assert layer.k_bmm_quantizer._amax.item() == 448.0
    assert not hasattr(layer.q_bmm_quantizer, "_amax")
    assert not hasattr(layer.p_bmm_quantizer, "_amax")


def test_attention_kv_defaults_ignore_unsupported_quantizers():
    for quantizer in (
        TensorQuantizer(QuantizerAttributeConfig(num_bits=(4, 3))),
        _nvfp4_quantizer(block_size=32),
        _nvfp4_quantizer(enabled=False),
    ):
        layer = SimpleNamespace(k_bmm_quantizer=quantizer, v_bmm_quantizer=quantizer)
        vllm_plugin._set_vllm_attention_kv_default_amax(layer, torch.device("cpu"))
        assert not hasattr(quantizer, "_amax")


def test_get_device_dtype_ignores_kv_cache_dtype():
    """The dtype is the layer's compute dtype, whatever the KV-cache format (--kv-cache-dtype)."""

    def attention_like(**attrs):
        module = torch.nn.Module()
        module.register_buffer("_k_scale", torch.tensor(1.0))  # vLLM's float32 KV scales
        module.kv_cache = torch.zeros(2, 16, 8, dtype=torch.uint8)
        for name, value in attrs.items():
            setattr(module, name, value)
        return module

    def linear_like(weight_dtype):
        # vLLM linears keep the model dtype in ``params_dtype``, also with pre-quantized weights.
        linear = torch.nn.Linear(4, 4).to(weight_dtype)
        linear.params_dtype = torch.bfloat16
        return linear

    attention = attention_like(dtype=torch.bfloat16)  # vLLM Attention: dtype but no device attr
    mla = attention_like(kv_b_proj=linear_like(torch.bfloat16))  # MLAAttention: neither
    mla_fp8 = attention_like(kv_b_proj=linear_like(torch.float8_e4m3fn))  # FP8 checkpoint
    for cache_dtype in ("auto", "bfloat16", "float16", "fp8", "fp8_e4m3", "fp8_ds_mla"):
        for module in (attention, mla, mla_fp8):
            module.kv_cache_dtype = cache_dtype
            assert vllm_plugin._get_device_dtype(module) == (torch.device("cpu"), torch.bfloat16)


class _PrequantizedMethod:
    """Stands in for a vLLM real-quant method such as ``Fp8LinearMethod``."""

    def apply(self, layer, x, bias=None):
        return x + 1


class _NativeLinear(torch.nn.Module):
    def forward(self, input_):
        return self.quant_method.apply(self, input_)


class _TestQuantVLLMLinear(_VLLMParallelLinear, _NativeLinear):
    pass


class _TestQuantFusedMoE(_QuantFusedMoEBase):
    pass


def _packed_weight(*shape):
    # An int32 packed weight: any float round trip (e.g. a disabled-quantizer fold) corrupts it.
    return torch.nn.Parameter(
        torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32), requires_grad=False
    )


def _prequantized_module(monkeypatch, cls, prefix, **weights):
    monkeypatch.setattr(
        vllm_plugin,
        "create_parallel_state",
        lambda: vllm_plugin.ParallelState(data_parallel_group=None),
    )
    module = _new_attention(cls)
    module.prefix = prefix
    module.quant_method = _PrequantizedMethod()
    for name, weight in weights.items():
        setattr(module, name, weight)
    module._setup()
    return module


def test_prequantized_linear_passes_through(monkeypatch):
    """A layer of a pre-quantized (e.g. FP8) checkpoint runs untouched under a KV-only config."""
    linear = _prequantized_module(
        monkeypatch,
        _TestQuantVLLMLinear,
        "model.layers.0.mlp.down_proj",
        weight=_packed_weight(4, 4),
    )
    for name in _VLLMParallelLinear._QUANTIZER_NAMES:
        getattr(linear, name).disable()
    weight = linear.weight.detach().clone()

    assert not linear._fake_quant_supported
    assert torch.equal(linear(torch.zeros(2, 4)), torch.ones(2, 4))
    assert isinstance(linear.quant_method, _PrequantizedMethod)
    assert list(linear.iter_weights_for_calibration()) == []
    linear.fold_weight()
    assert torch.equal(linear.weight, weight)


def test_prequantized_linear_rejects_enabled_quantizers(monkeypatch):
    linear = _prequantized_module(
        monkeypatch,
        _TestQuantVLLMLinear,
        "model.layers.0.mlp.down_proj",
        weight=_packed_weight(4, 4),
    )
    linear.input_quantizer.disable()
    with pytest.raises(
        RuntimeError,
        match=r"model\.layers\.0\.mlp\.down_proj uses vLLM's _PrequantizedMethod.*weight_quantizer",
    ):
        linear(torch.zeros(2, 4))

    unquantized = _new_attention(_TestQuantVLLMLinear)
    unquantized.quant_method = vllm_plugin.vllm_linear.UnquantizedLinearMethod()
    unquantized._setup()
    assert unquantized._fake_quant_supported


def test_vllm_linear_restores_method_and_weight_after_fake_quant_forward_error():
    linear = _new_attention(_TestQuantVLLMLinear)
    original_method = Mock()
    original_method.apply.side_effect = [RuntimeError("fake quant failed"), torch.ones(2, 4)]
    original_weight = torch.nn.Parameter(torch.ones(4, 4))
    linear.weight = original_weight
    linear.quant_method = original_method
    linear.fake_quant_method = vllm_plugin.FakeQuantMethod(original_method)
    linear._fake_quant_supported = True
    linear.input_quantizer = Mock(is_enabled=False)
    linear.weight_quantizer = Mock(is_enabled=True, side_effect=lambda weight: weight + 1)
    linear.output_quantizer = Mock(side_effect=lambda output: output)
    inputs = torch.zeros(2, 4)

    with pytest.raises(RuntimeError, match="fake quant failed"):
        linear(inputs)

    assert linear.quant_method is original_method
    assert linear.weight is original_weight
    assert torch.equal(linear(inputs), torch.ones_like(inputs))
    assert linear.quant_method is original_method
    assert linear.weight is original_weight


@pytest.fixture
def fake_parallel_state(monkeypatch):
    monkeypatch.setattr(
        vllm_plugin,
        "create_parallel_state",
        lambda: vllm_plugin.ParallelState(data_parallel_group=None),
    )


@pytest.mark.parametrize(
    ("parent_name", "projection", "dtype", "shape", "expected"),
    [
        ("dense", "gate_up_proj", torch.bfloat16, (4, 4), True),
        ("dense", "down_proj", torch.bfloat16, (4, 4), True),
        ("shared", "gate_up_proj", torch.bfloat16, (4, 4), True),
        ("shared", "down_proj", torch.bfloat16, (4, 4), True),
        ("dense", "gate_up_proj", torch.float16, (4, 4), False),
        ("shared", "down_proj", torch.bfloat16, (4, 4, 4), False),
    ],
)
def test_kimi_mlp_low_latency_linear_fake_quant_support(
    fake_parallel_state, parent_name, projection, dtype, shape, expected
):
    kimi_model = pytest.importorskip("vllm.models.kimi_k3.nvidia.model")
    kimi_method = pytest.importorskip(
        "vllm.models.kimi_k3.nvidia.low_latency_gemm"
    ).KimiK3LowLatencyLinearMethod

    def new_linear(name, weight_dtype, weight_shape):
        cls = (
            vllm_plugin._QuantVLLMMergedColumnParallelLinear
            if name == "gate_up_proj"
            else vllm_plugin._QuantVLLMRowParallelLinear
        )
        linear = _new_attention(cls)
        linear.weight = torch.nn.Parameter(torch.empty(weight_shape, dtype=weight_dtype))
        linear.quant_method = object.__new__(kimi_method)
        linear.prefix = f"arbitrary.{name}"
        linear._fake_quant_supported = False
        return linear

    mlp = object.__new__(kimi_model.KimiMLP)
    torch.nn.Module.__init__(mlp)
    mlp.gate_up_proj = new_linear("gate_up_proj", torch.bfloat16, (4, 4))
    mlp.down_proj = new_linear("down_proj", torch.bfloat16, (4, 4))
    mlp.gemm_rs_ar = None
    target = getattr(mlp, projection)
    target.weight = torch.nn.Parameter(torch.empty(shape, dtype=dtype))

    model = torch.nn.Module()
    setattr(model, parent_name, mlp)
    model.attention_projection = new_linear("down_proj", torch.bfloat16, (4, 4))
    kimi_k3_ptq.prepare_kimi_mlps_on_the_fly(model)
    for linear in (mlp.gate_up_proj, mlp.down_proj, model.attention_projection):
        linear._setup()

    assert target._fake_quant_supported is expected
    assert not model.attention_projection._fake_quant_supported


def test_non_kimi_conversion_never_imports_kimi():
    original_import = __import__

    def reject_kimi_import(name, *args, **kwargs):
        if name.startswith("vllm.models.kimi_k3"):
            raise AssertionError("Kimi imported while converting another model")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=reject_kimi_import):
        linear = SimpleNamespace(quant_method=vllm_plugin.vllm_linear.UnquantizedLinearMethod())
        assert vllm_plugin._supports_fake_quant_linear(linear)
        kimi_k3_ptq.prepare_kimi_mlps_on_the_fly(torch.nn.Linear(2, 2))


# Runs in a fresh interpreter: this file imports the model packages itself.
_CHECK_MODEL_PACKAGES_IMPORTED = """
import sys
from pathlib import Path

import modelopt.torch.quantization
from modelopt.torch import models

expected = {
    f"modelopt.torch.models.{path.parent.name}.modeling_ptq_vllm"
    for path in Path(models.__file__).parent.glob("*/modeling_ptq_vllm.py")
}
missing = sorted(expected - sys.modules.keys())
assert expected and not missing, f"the vLLM plugin did not import {missing}"
"""


# A fresh interpreter importing torch, vLLM and modelopt can outlast the 60 s per-test default.
@pytest.mark.timeout(300)
def test_vllm_plugin_imports_every_model_package():
    """Importing modelopt registers every model package's vLLM wrappers.

    The vLLM plugin finds each ``modelopt/torch/models/<model_type>/modeling_ptq_vllm.py`` itself,
    and the guard around each import would hide one that fails.
    """
    # The child only asserts; tracing its imports for coverage would just slow it down.
    env = {k: v for k, v in os.environ.items() if k != "COVERAGE_PROCESS_START"}
    result = subprocess.run(
        [sys.executable, "-c", _CHECK_MODEL_PACKAGES_IMPORTED],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# The layouts of GLM-5.3-Flash's native indexer that the GLM module supports: the module of the
# indexer, and that of its op. Located here without the module's own lookup, so that a lookup that
# stops finding a supported layout fails the test below rather than skipping its check.
_GLM5NEXT_LAYOUTS = (
    ("vllm.models.glm5next.common.attention", "vllm.models.glm5next.sparse_indexer"),  # vLLM main
    (  # vLLM 0.28 and later releases
        "vllm.models.glm5next.nvidia.attention",
        "vllm.model_executor.layers.sparse_attn_indexer_kpool",
    ),
)

# Runs in a fresh interpreter; the native indexer's module is named on the command line.
_CHECK_GLM5NEXT_INDEXER_REGISTERED = """
import importlib
import sys

import modelopt.torch.quantization
from modelopt.torch.models.glm5_next.modeling_ptq_vllm import _QuantVLLMGlm5NextIndexer
from modelopt.torch.quantization.nn import QuantModuleRegistry

native = importlib.import_module(sys.argv[1]).Indexer
dm_cls = QuantModuleRegistry[native]
assert issubclass(dm_cls, _QuantVLLMGlm5NextIndexer), dm_cls.__mro__
# Quantization configs name the wrapper by this key, as ``parent_class``.
assert QuantModuleRegistry["vllm_Glm5NextIndexer"] is dm_cls
"""


def _supported_glm5next_indexer_module() -> str | None:
    """Return the module of GLM-5.3-Flash's native indexer, for a layout the GLM module supports."""
    for indexer_path, op_path in _GLM5NEXT_LAYOUTS:
        try:
            # Each lookup raises when this vLLM build lacks that part of the layout.
            _ = importlib.import_module(indexer_path).Indexer
            op_cls = importlib.import_module(op_path).SparseAttnIndexerKpool
            _ = importlib.import_module(op_cls.__module__).kpool_ops
        except (ImportError, AttributeError, NotImplementedError):
            continue
        return indexer_path
    return None


@pytest.mark.timeout(300)
def test_vllm_plugin_registers_native_glm5next_indexer():
    """GLM-5.3-Flash's native indexer is registered, under its key, wherever vLLM has a supported
    layout; the other GLM tests convert a stand-in indexer."""
    indexer_path = _supported_glm5next_indexer_module()
    if indexer_path is None:
        pytest.skip("this vLLM build has no supported GLM-5.3-Flash native indexer")
    env = {k: v for k, v in os.environ.items() if k != "COVERAGE_PROCESS_START"}
    result = subprocess.run(
        [sys.executable, "-c", _CHECK_GLM5NEXT_INDEXER_REGISTERED, indexer_path],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# Runs in a fresh interpreter. The module named first fails to import with an error the model
# modules do not catch, as an unexpected failure inside a vLLM build would; the registration named
# second must survive it.
_CHECK_FAILED_IMPORT_IS_ISOLATED = """
import sys

failing, kept = sys.argv[1:]

if kept == "deepseek_v4_indexer":
    # Only the Mega-MoE module fails, as on platforms where vLLM's DeepSeek-V4 package does not
    # import its NVIDIA model module up front: the indexer's module is already importable.
    import vllm.models.deepseek_v4.attention

    sys.modules.pop(failing, None)
elif kept == "kimi_k3_mlp_preparation":
    # vLLM's Kimi-K3 package imports its model module itself, and failing that import inside the
    # package would leave the package half-imported. Fail only the lookup modelopt makes; the module
    # is handed back below, as when vLLM imports it while loading the model.
    import vllm.models.kimi_k3.nvidia.model

    kimi_model = sys.modules.pop(failing)


class _FailingImport:
    def find_spec(self, name, path=None, target=None):
        if name == failing:
            raise RuntimeError(f"simulated failure importing {name}")


failing_import = _FailingImport()
sys.meta_path.insert(0, failing_import)

import modelopt.torch.quantization
from modelopt.torch.quantization.nn import QuantModuleRegistry
from modelopt.torch.quantization.plugins.custom import (
    CUSTOM_MODEL_PLUGINS,
    register_custom_model_plugins_on_the_fly,
)

if kept == "kimi_k3_mlp_preparation":
    # vLLM's Kimi-K3 module failed while modelopt was imported and is loaded now; conversion's
    # first step must still prepare the MLP.
    from unittest.mock import Mock

    import torch
    import vllm.model_executor.layers.linear as vllm_linear

    sys.meta_path.remove(failing_import)
    sys.modules[failing] = kimi_model
    down_proj = object.__new__(vllm_linear.RowParallelLinear)
    torch.nn.Module.__init__(down_proj)
    mlp = object.__new__(kimi_model.KimiMLP)
    torch.nn.Module.__init__(mlp)
    mlp.gate_up_proj = Mock()
    mlp.down_proj = down_proj
    mlp.gemm_rs_ar = Mock()
    # The facts replace_quant_module reads off a bare module, for the callbacks that name them.
    register_custom_model_plugins_on_the_fly(mlp, model_type=None, plan=None)
    guard = type(mlp.gemm_rs_ar).__name__
    assert guard == "_KimiGemmRsArFakeQuantGuard", f"conversion left Kimi-K3's MLP unprepared: {guard}"
elif kept == "kimi_k3_callback":
    kimi = sys.modules.get("modelopt.torch.models.kimi_k3.modeling_ptq_vllm")
    assert kimi is not None, f"failing to import {failing} skipped Kimi-K3's module"
    assert kimi.prepare_kimi_mlps_on_the_fly in CUSTOM_MODEL_PLUGINS
else:
    # The model module still imports: one that failed halfway would fail here, registering the
    # indexer a second time.
    import modelopt.torch.models.deepseek_v4.modeling_ptq_vllm as deepseek_v4
    from vllm.models.deepseek_v4.attention import DeepseekV4Indexer

    assert DeepseekV4Indexer in QuantModuleRegistry, f"failing to import {failing} dropped it"
    assert deepseek_v4.DeepseekV4MegaMoEExperts is None
"""


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    ("failing", "kept"),
    [
        # GLM's module is imported after DeepSeek-V4's and before Kimi-K3's.
        ("modelopt.torch.models.glm5_next.modeling_ptq_vllm", "kimi_k3_callback"),
        ("vllm.models.deepseek_v4.nvidia.model", "deepseek_v4_indexer"),
        ("vllm.models.kimi_k3.nvidia.model", "kimi_k3_mlp_preparation"),
    ],
)
def test_failed_vllm_model_import_keeps_other_registrations(failing, kept):
    """A model module that fails to import leaves the other models' wrappers in place, and a failed
    optional import leaves its model's module complete: DeepSeek-V4's indexer registered, Kimi-K3's
    MLPs prepared once vLLM's Kimi module imports."""
    needs = {
        "deepseek_v4_indexer": "vllm.models.deepseek_v4.attention",
        "kimi_k3_mlp_preparation": "vllm.models.kimi_k3.nvidia.model",
    }.get(kept)
    if needs:
        try:
            importlib.import_module(needs)
        except (ImportError, NotImplementedError):
            pytest.skip(f"this vLLM build has no {needs}")
    env = {k: v for k, v in os.environ.items() if k != "COVERAGE_PROCESS_START"}
    result = subprocess.run(
        [sys.executable, "-c", _CHECK_FAILED_IMPORT_IS_ISOLATED, failing, kept],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_kimi_legacy_gemm_rs_routes_by_down_proj_quantizers(fake_parallel_state, monkeypatch):
    kimi_model = pytest.importorskip("vllm.models.kimi_k3.nvidia.model")
    if "run_gemm_rs" not in kimi_model.KimiMLP.forward.__code__.co_names:
        pytest.skip("Kimi MLP no longer uses the legacy GEMM-RS path")
    kimi_method = pytest.importorskip(
        "vllm.models.kimi_k3.nvidia.low_latency_gemm"
    ).KimiK3LowLatencyLinearMethod
    gemm_rs_module = pytest.importorskip("vllm.models.kimi_k3.nvidia.ops.cute_dsl.gemm_rs")

    x = torch.ones(128, 2)
    fused = Mock(return_value=x + 2)
    fused.should_run.return_value = True
    monkeypatch.setattr(gemm_rs_module, "get_gemm_rs", lambda: fused)

    mlp = object.__new__(kimi_model.KimiMLP)
    torch.nn.Module.__init__(mlp)
    mlp.shard_sequence_parallel = False
    mlp.run_gemm_rs = True
    mlp.gate_up_proj = Mock(return_value=(x, None))
    mlp.act_fn = Mock(side_effect=lambda value: value)

    down_proj = object.__new__(vllm_plugin.vllm_linear.RowParallelLinear)
    torch.nn.Module.__init__(down_proj)
    down_proj.weight = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
    down_proj.quant_method = object.__new__(kimi_method)
    mlp.down_proj = down_proj

    kimi_k3_ptq.prepare_kimi_mlps_on_the_fly(mlp)
    guard = mlp.run_gemm_rs
    kimi_k3_ptq.prepare_kimi_mlps_on_the_fly(mlp)
    assert mlp.run_gemm_rs is guard
    assert vllm_plugin.QuantModuleRegistry.convert(down_proj) is down_proj
    assert guard.down_proj is down_proj
    assert down_proj._fake_quant_supported
    down_proj.forward = Mock(return_value=(x + 1, None))

    assert not guard
    assert torch.equal(mlp(x), x + 1)
    down_proj.forward.assert_called_once()
    fused.assert_not_called()

    for name in _VLLMParallelLinear._QUANTIZER_NAMES:
        getattr(down_proj, name).disable()
    assert guard
    assert torch.equal(mlp(x), x + 2)
    fused.assert_called_once_with(x, down_proj.weight)

    down_proj.weight_quantizer.enable()
    assert not guard
    assert torch.equal(mlp(x), x + 1)
    assert down_proj.forward.call_count == 2


@pytest.mark.parametrize("quantizer_name", _VLLMParallelLinear._QUANTIZER_NAMES)
def test_kimi_gemm_rs_ar_bypasses_enabled_fake_quantizers(quantizer_name):
    kimi_model = pytest.importorskip("vllm.models.kimi_k3.nvidia.model")
    if "gemm_rs_ar" not in kimi_model.KimiMLP.forward.__code__.co_names:
        pytest.skip("Kimi MLP uses the legacy GEMM-RS path")
    x = torch.ones(128, 2)
    mlp = object.__new__(kimi_model.KimiMLP)
    torch.nn.Module.__init__(mlp)
    mlp.shard_sequence_parallel = False
    mlp.gate_up_proj = Mock(return_value=(x, None))
    mlp.act_fn = Mock(side_effect=lambda value: value)

    down_proj = object.__new__(vllm_plugin._QuantVLLMRowParallelLinear)
    torch.nn.Module.__init__(down_proj)
    down_proj.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 2)))
    down_proj.forward = Mock(return_value=(x + 1, None))
    for name in _VLLMParallelLinear._QUANTIZER_NAMES:
        quantizer = TensorQuantizer(QuantizerAttributeConfig())
        quantizer.disable()
        setattr(down_proj, name, quantizer)
    mlp.down_proj = down_proj

    gemm_rs_ar = Mock(side_effect=lambda inputs, weight: inputs + 2)
    gemm_rs_ar.should_run.side_effect = lambda inputs: inputs.shape[0] >= 128
    mlp.gemm_rs_ar = gemm_rs_ar

    kimi_k3_ptq.prepare_kimi_mlps_on_the_fly(mlp)
    kimi_k3_ptq.prepare_kimi_mlps_on_the_fly(mlp)
    assert isinstance(mlp.gemm_rs_ar, kimi_k3_ptq._KimiGemmRsArFakeQuantGuard)
    assert torch.equal(mlp(x), x + 2)
    assert gemm_rs_ar.call_count == 1
    assert down_proj.forward.call_count == 0

    getattr(down_proj, quantizer_name).enable()
    assert torch.equal(mlp(x), x + 1)
    assert gemm_rs_ar.call_count == 1
    assert down_proj.forward.call_count == 1

    getattr(down_proj, quantizer_name).disable()
    assert torch.equal(mlp(x), x + 2)
    assert gemm_rs_ar.call_count == 2


def test_kimi_gemm_rs_guard_tracks_converted_down_projection(fake_parallel_state):
    kimi_model = pytest.importorskip("vllm.models.kimi_k3.nvidia.model")
    if "gemm_rs_ar" not in kimi_model.KimiMLP.forward.__code__.co_names:
        pytest.skip("Kimi MLP uses the legacy GEMM-RS path")
    kimi_method = pytest.importorskip(
        "vllm.models.kimi_k3.nvidia.low_latency_gemm"
    ).KimiK3LowLatencyLinearMethod

    mlp = object.__new__(kimi_model.KimiMLP)
    torch.nn.Module.__init__(mlp)
    mlp.gate_up_proj = Mock()

    down_proj = object.__new__(vllm_plugin.vllm_linear.RowParallelLinear)
    torch.nn.Module.__init__(down_proj)
    down_proj.weight = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
    down_proj.quant_method = object.__new__(kimi_method)
    mlp.down_proj = down_proj
    gemm_rs_ar = Mock()
    gemm_rs_ar.should_run.return_value = True
    mlp.gemm_rs_ar = gemm_rs_ar

    # Conversion runs the registered callbacks first, Kimi-K3's MLP preparation among them.
    mtq.replace_quant_module(mlp)
    guard = mlp.gemm_rs_ar

    assert isinstance(guard, kimi_k3_ptq._KimiGemmRsArFakeQuantGuard)
    assert mlp.down_proj is down_proj
    assert guard.down_proj is down_proj
    assert down_proj._fake_quant_supported
    for name in _VLLMParallelLinear._QUANTIZER_NAMES:
        getattr(down_proj, name).disable()
    assert guard.should_run(torch.ones(128, 2))
    down_proj.weight_quantizer.enable()
    assert not guard.should_run(torch.ones(128, 2))


def test_unregistered_unquantized_subclass_is_unsupported():
    class OtherUnquantizedMethod(vllm_plugin.vllm_linear.UnquantizedLinearMethod):
        pass

    method = object.__new__(OtherUnquantizedMethod)
    assert isinstance(method, vllm_plugin.vllm_linear.UnquantizedLinearMethod)
    linear = SimpleNamespace(quant_method=method)
    assert not vllm_plugin._supports_fake_quant_linear(linear)


@pytest.mark.parametrize(
    ("nn_cls", "row_parallel"),
    [
        (vllm_plugin.vllm_linear.RowParallelLinear, True),
        (vllm_plugin.vllm_linear.ColumnParallelLinear, False),
        (vllm_plugin.vllm_linear.MergedColumnParallelLinear, False),
        (vllm_plugin.vllm_linear.QKVParallelLinear, False),
    ],
)
@pytest.mark.parametrize(
    ("tp_size", "weight_shape", "tp_shard"),
    [(2, (4, 4), True), (1, (4, 4), False), (2, (4, 1, 4), False)],
    ids=["tp_shard", "disable_tp_replica", "conv1d_weight"],
)
def test_vllm_linears_sync_amax_across_tp_and_not_ep(
    monkeypatch, nn_cls, row_parallel, tp_size, weight_shape, tp_shard
):
    """max_calibrate syncs a TP shard's amax across TP by its parallel kind, and not across vLLM's
    EP group, which spans the TP ranks. Replicas and non-2-D weights keep their groups. The layers
    go through the registry, so they get the same quant class as real layers."""
    dp, tp, ep = object(), object(), object()
    monkeypatch.setattr(
        vllm_plugin, "create_parallel_state", lambda: vllm_plugin.ParallelState(dp, tp, ep)
    )
    linear = _new_attention(nn_cls)
    linear.tp_size = tp_size
    linear.weight = torch.nn.Parameter(torch.empty(weight_shape))
    linear.quant_method = vllm_plugin.vllm_linear.UnquantizedLinearMethod()
    linear = vllm_plugin.QuantModuleRegistry.convert(linear)

    assert is_quantized_row_parallel_linear(linear) == (tp_shard and row_parallel)
    assert is_quantized_column_parallel_linear(linear) == (tp_shard and not row_parallel)
    assert linear.parallel_state.data_parallel_group.group is dp
    assert linear.parallel_state.tensor_parallel_group.group is tp
    assert linear.parallel_state.expert_model_parallel_group.group == (-1 if tp_shard else ep)


def test_prequantized_fused_moe_passes_through(monkeypatch):
    moe = _prequantized_module(
        monkeypatch,
        _TestQuantFusedMoE,
        "model.layers.1.mlp.experts",
        w13_weight=_packed_weight(2, 8, 4),
        w2_weight=_packed_weight(2, 4, 4),
    )
    for name in _QuantFusedMoEBase._QUANTIZER_NAMES:
        getattr(moe, name).disable()
    kernels = [getattr(module, name) for module, name in vllm_plugin._FUSED_MOE_KERNEL_TARGETS]
    w13, w2 = moe.w13_weight.detach().clone(), moe.w2_weight.detach().clone()

    assert moe._prequantized
    with moe._fakequant_moe_kernels():
        # The real-quant experts keep vLLM's own kernels.
        assert [getattr(m, n) for m, n in vllm_plugin._FUSED_MOE_KERNEL_TARGETS] == kernels
    assert list(moe.iter_weights_for_calibration()) == []
    moe.fold_weight()
    assert torch.equal(moe.w13_weight, w13)
    assert torch.equal(moe.w2_weight, w2)

    moe.w13_input_quantizer.enable()
    with pytest.raises(RuntimeError, match="w13_input_quantizer"), moe._fakequant_moe_kernels():
        pass


class _StandInPrepareFinalize:
    """Records the fused expert output that a modular prepare/finalize object would send."""

    def __init__(self, asynchronous=False, batched=False):
        self.asynchronous = asynchronous
        # Batched payloads (DeepEP low-latency, NIXL) carry unused padding rows.
        self.activation_format = SimpleNamespace(name="BatchedExperts" if batched else "Standard")
        self.sent = []

    def supports_async(self):
        return self.asynchronous

    def finalize(self, output, fused_expert_output, *args):
        self.sent.append(fused_expert_output.clone())
        output.copy_(fused_expert_output)

    def finalize_async(self, output, fused_expert_output, *args):
        self.sent.append(fused_expert_output.clone())
        return lambda: output.copy_(fused_expert_output)


class _StandInMonolithicPrepareFinalize:
    activation_format = SimpleNamespace(name="Standard")

    def __init__(self, defer=False):
        self.defer = defer  # like vLLM's deferred finalize, which skips finalize
        self.sent = []

    def finalize(self, fused_expert_output):
        self.sent.append(fused_expert_output.clone())
        return fused_expert_output


class _NativeRoutedExperts(torch.nn.Module):
    """Runs ``forward_*`` like vLLM's ``RoutedExperts`` and modular kernel; the experts double x."""

    def forward_modular(
        self, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None
    ):
        self.dispatched = x
        output = torch.empty_like(x)
        prepare_finalize = self.quant_method.moe_kernel.prepare_finalize
        args = (output, 2 * x, topk_weights, topk_ids, False, None)
        if prepare_finalize.supports_async():
            prepare_finalize.finalize_async(*args)()
        else:
            prepare_finalize.finalize(*args)
        return output

    def forward_monolithic(self, x, router_logits=None, input_ids=None):
        self.dispatched = x
        prepare_finalize = self.quant_method.moe_kernel.prepare_finalize
        if prepare_finalize.defer:
            return SimpleNamespace(gemm2_permuted=2 * x)  # stands in for UnfinalizedMoEOutput
        return prepare_finalize.finalize(2 * x)


_requires_routed_experts = pytest.mark.skipif(
    not vllm_plugin._has_routed_experts_cls, reason="this vLLM has no RoutedExperts"
)
if vllm_plugin._has_routed_experts_cls:

    class _TestQuantRoutedExperts(vllm_plugin._QuantVLLMRoutedExperts, _NativeRoutedExperts):
        pass


def _routed_experts_stand_in(monkeypatch, prepare_finalize=None, constant_amax=1.0):
    """Pre-quantized routed experts: the communication quantizers must still apply."""
    moe = _prequantized_module(monkeypatch, _TestQuantRoutedExperts, "model.layers.0.mlp.experts")
    moe.layer_name = moe.prefix
    moe.moe_config = SimpleNamespace(use_passthrough_all2all=False)
    for name in _QuantFusedMoEBase._QUANTIZER_NAMES:
        getattr(moe, name).disable()
    if prepare_finalize is not None:
        moe.quant_method.moe_kernel = SimpleNamespace(prepare_finalize=prepare_finalize)
    for quantizer in (moe.dispatch_quantizer, moe.combine_quantizer):
        quantizer.set_from_attribute_config({"enable": True, "constant_amax": constant_amax})
    return moe


@_requires_routed_experts
@pytest.mark.parametrize("kind", ["finalize", "finalize_async", "batched_finalize", "monolithic"])
def test_routed_experts_quantize_dispatch_and_combine(monkeypatch, kind):
    prepare_finalize = (
        _StandInMonolithicPrepareFinalize()
        if kind == "monolithic"
        else _StandInPrepareFinalize(
            asynchronous=kind == "finalize_async", batched=kind == "batched_finalize"
        )
    )
    moe = _routed_experts_stand_in(monkeypatch, prepare_finalize)
    x = torch.randn(4, 8)
    original_x = x.clone()
    for _ in range(2):  # the second forward must not wrap finalize again
        if kind == "monolithic":
            output = moe.forward_monolithic(x=x, router_logits=None)
        else:
            output = moe.forward_modular(x=x, topk_weights=None, topk_ids=None)

    dispatched = moe.dispatch_quantizer(original_x)
    combined = moe.combine_quantizer(2 * dispatched)
    # Out of place: the router and the shared experts keep the unquantized input.
    assert torch.equal(x, original_x)
    assert torch.equal(moe.dispatched, dispatched)
    assert len(prepare_finalize.sent) == 2
    assert all(torch.equal(sent, combined) for sent in prepare_finalize.sent)
    assert torch.equal(output, combined)
    finalize = getattr(
        prepare_finalize, "finalize_async" if kind == "finalize_async" else "finalize"
    )
    assert not isinstance(finalize.args[0], partial)


class _StandInRenamedPayload(_StandInMonolithicPrepareFinalize):
    def finalize(self, payload):  # an API change: no fused_expert_output argument
        return payload


@_requires_routed_experts
@pytest.mark.parametrize(
    ("prepare_finalize", "constant_amax", "match"),
    [
        (None, 1.0, "needs a vLLM modular MoE kernel"),
        (_StandInMonolithicPrepareFinalize(defer=True), 1.0, "did not call the finalize step"),
        (_StandInRenamedPayload(), 1.0, "takes no fused_expert_output"),
        (_StandInPrepareFinalize(batched=True), None, "sends unused padding rows"),
    ],
    ids=("no_modular_kernel", "deferred_finalize", "renamed_payload", "padded_payload"),
)
def test_routed_experts_combine_rejects_unhooked_paths(
    monkeypatch, prepare_finalize, constant_amax, match
):
    moe = _routed_experts_stand_in(monkeypatch, prepare_finalize, constant_amax)
    with pytest.raises(RuntimeError, match=match):
        moe.forward_monolithic(x=torch.zeros(2, 8), router_logits=None)


_MXFP8_CFG = {"num_bits": (4, 3), "block_sizes": {-1: 32, "type": "dynamic", "scale_bits": (8, 0)}}


@_requires_routed_experts
@pytest.mark.parametrize(
    ("combine_cfgs", "accepted"),
    [
        ([_MXFP8_CFG], True),
        ([{"num_bits": 8, "block_sizes": {-1: None, "type": "dynamic"}}], False),  # calibrated
        ([{"constant_amax": 1.0}, {"num_bits": (4, 3), "use_constant_amax": True}], True),
        ([{"constant_amax": 1.0}, {"num_bits": 8}], False),  # the second one calibrates its scale
    ],
    ids=("mx", "per_row", "sequential", "sequential_calibrated"),
)
def test_routed_experts_combine_scale_on_padded_payload(monkeypatch, combine_cfgs, accepted):
    moe = _routed_experts_stand_in(monkeypatch, _StandInPrepareFinalize(batched=True))
    quantizers = [TensorQuantizer(QuantizerAttributeConfig(**cfg)) for cfg in combine_cfgs]
    moe.combine_quantizer = (
        quantizers[0] if len(quantizers) == 1 else SequentialQuantizer(*quantizers)
    )
    if accepted:
        moe._hook_combine()
    else:
        with pytest.raises(RuntimeError, match="sends unused padding rows"):
            moe._hook_combine()


@_requires_routed_experts
def test_routed_experts_combine_scale_rechecked_after_reconfiguration(monkeypatch):
    moe = _routed_experts_stand_in(monkeypatch, _StandInPrepareFinalize(batched=True))
    moe._hook_combine()  # constant_amax: accepted, and finalize is hooked
    # e.g. a later mtq.quantize switches to a calibrated or per-call global scale
    moe.combine_quantizer.set_from_attribute_config({"constant_amax": None})
    with pytest.raises(RuntimeError, match="sends unused padding rows"):
        moe._hook_combine()


class DeepEPV2PrepareAndFinalize(_StandInPrepareFinalize):
    """Named like vLLM's DeepEP v2 prepare/finalize, here in CUDA-graph mode."""

    use_cudagraph = True


class HummingIndexedExperts:
    """Named like the vLLM experts that leave DeepEP v2's unused rows stale."""


@_requires_routed_experts
@pytest.mark.parametrize("experts", [HummingIndexedExperts(), None], ids=("stale", "zeroed"))
def test_routed_experts_combine_scale_on_deepep_v2_rows(monkeypatch, experts):
    moe = _routed_experts_stand_in(monkeypatch, DeepEPV2PrepareAndFinalize(), constant_amax=None)
    moe.quant_method.moe_kernel.fused_experts = experts
    if experts is None:
        moe._hook_combine()
    else:
        with pytest.raises(RuntimeError, match="sends unused padding rows"):
            moe._hook_combine()


@_requires_routed_experts
def test_routed_experts_combine_rejects_backends_that_combine_inside_the_kernel(monkeypatch):
    moe = _routed_experts_stand_in(monkeypatch, _StandInPrepareFinalize())
    moe.moe_config.use_passthrough_all2all = True  # e.g. the flashinfer_moe_ep_* backends
    with pytest.raises(RuntimeError, match="combines inside its kernel"):
        moe.forward_modular(x=torch.zeros(2, 8), topk_weights=None, topk_ids=None)
    moe.combine_quantizer.disable()  # the dispatched tokens still reach dispatch_quantizer
    moe.forward_modular(x=torch.zeros(2, 8), topk_weights=None, topk_ids=None)


class _NativeMLAAttention(torch.nn.Module):
    def forward(self, query, kv_c, k_pe, *args, **kwargs):
        return query, kv_c, k_pe


@pytest.mark.skipif(VllmMLAAttention is None, reason="this vLLM has no MLAAttention")
@pytest.mark.parametrize("rope_dim", [0, 64], ids=("nope", "rope"))  # GLM-5.3-Flash, DeepSeek-V3
def test_kv_nvfp4_mla_unit_quantizes_the_mla_kv_cache(monkeypatch, rope_dim):
    """Like vLLM's ``nvfp4_ds_mla`` cache: an NVFP4 latent and an unscaled FP8 RoPE key ``k_pe``.
    An empty NoPE ``k_pe`` passes through."""
    monkeypatch.setattr(
        vllm_plugin,
        "create_parallel_state",
        lambda: vllm_plugin.ParallelState(data_parallel_group=None),
    )

    class _TestQuantVLLMMLAAttention(vllm_plugin._QuantVLLMMLAAttention, _NativeMLAAttention):
        pass

    mla = _new_attention(_TestQuantVLLMMLAAttention)
    mla._setup()
    set_quantizer_by_cfg(
        mla,
        [{"quantizer_name": "*", "enable": False}, *load_config("configs/ptq/units/kv_nvfp4_mla")],
    )

    assert mla.kv_c_bmm_quantizer.is_enabled
    assert mla.kv_c_bmm_quantizer.amax == 6.0 * 448.0
    assert mla.k_pe_bmm_quantizer.is_enabled
    assert not mla.q_bmm_quantizer.is_enabled

    mla.to("cuda")
    query = torch.randn(5, 4, 512, device="cuda", dtype=torch.bfloat16)
    kv_c = torch.randn(5, 512, device="cuda", dtype=torch.bfloat16)
    k_pe = torch.randn(5, 1, rope_dim, device="cuda", dtype=torch.bfloat16)
    out_query, out_kv_c, out_k_pe = mla(query, kv_c, k_pe)
    assert out_query is query
    assert not torch.equal(out_kv_c, kv_c)
    # NVFP4 with a fixed global scale is idempotent: the output is already on the grid.
    assert torch.equal(mla.kv_c_bmm_quantizer(out_kv_c), out_kv_c)
    if rope_dim:
        assert not torch.equal(out_k_pe, k_pe)
        assert torch.equal(out_k_pe, k_pe.to(torch.float8_e4m3fn).to(torch.bfloat16))
    else:
        assert out_k_pe is k_pe


@pytest.mark.skipif(VllmMLAAttention is None, reason="this vLLM has no MLAAttention")
def test_q_fp8_cast_unit_casts_the_query_except_for_nvfp4_mla(monkeypatch):
    """``q_fp8_cast`` casts the per-head query to FP8 with scale 1; ``kv_nvfp4_mla`` imported after
    it keeps the MLA query in BF16, as vLLM's sparse FlashMLA reads it."""
    monkeypatch.setattr(
        vllm_plugin,
        "create_parallel_state",
        lambda: vllm_plugin.ParallelState(data_parallel_group=None),
    )
    model = torch.nn.Module()
    for name, key in (("attn", "vllm_Attention"), ("mla", "vllm_MLAAttention")):
        module = _new_attention(QuantModuleRegistry[key])
        module._setup()
        model.add_module(name, module)
    set_quantizer_by_cfg(
        model,
        [
            {"quantizer_name": "*", "enable": False},
            *load_config("configs/ptq/units/kv_nvfp4"),
            *load_config("configs/ptq/units/q_fp8_cast"),
            *load_config("configs/ptq/units/kv_nvfp4_mla"),
        ],
    )

    assert not model.mla.q_bmm_quantizer.is_enabled
    q_quantizer = model.attn.q_bmm_quantizer.to("cuda")
    query = 300 * torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
    expected = query.clamp(-448, 448).to(torch.float8_e4m3fn).to(torch.bfloat16)
    assert torch.equal(q_quantizer(query), expected)


@pytest.mark.parametrize(
    ("name", "shape"),
    [("kv_c_bmm_quantizer", (8, 512)), ("k_pe_bmm_quantizer", (8, 1, 64))],
    ids=("kv_c", "k_pe"),
)
def test_kv_nvfp4_mla_quantizer_replays_in_cuda_graph(name, shape):
    """The latent's constant amax is created on the CPU; on the GPU (FakeQuantWorker moves every
    quantizer there before CUDA graph capture) each fake quant of the unit captures and replays
    like eager."""
    layer = torch.nn.Module()
    setattr(layer, name, TensorQuantizer())
    set_quantizer_by_cfg(layer, load_config("configs/ptq/units/kv_nvfp4_mla"))
    quantizer = getattr(layer, name)
    if name == "kv_c_bmm_quantizer":
        assert quantizer._amax.device.type == "cpu"
    quantizer.to("cuda")

    static_in = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        quantizer(static_in)  # compile the kernel before capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = quantizer(static_in)

    new_in = torch.randn_like(static_in)
    static_in.copy_(new_in)
    graph.replay()
    assert torch.equal(static_out, quantizer(new_in))


def _quantize_and_summarize(self, recipe_path=None, quantizer_path=None):
    """Run on the worker via ``LLM.collective_rpc``.

    Module-level so it survives pickle over engine-core IPC. ``self`` is the
    vLLM worker — needed to drive ``model_runner._dummy_run`` from the
    calibration forward_loop. Returns a JSON-able summary.
    """
    model = self.get_model()

    def _forward_loop(_model):
        # ``num_tokens=1`` is enough for the ``"max"`` calibrator.
        self.model_runner._dummy_run(1)

    quant_cfg = mtq.NVFP4_DEFAULT_CFG
    if recipe_path is not None:
        register_quant_backend(
            "test_vllm_recipe",
            lambda inputs, quantizer: inputs + quantizer.backend_extra_args["offset"],
        )
        quant_cfg = _load_example_module("vllm_ptq_utils").get_quant_config(
            {"recipe_path": recipe_path, "quant_cfg": None, "kv_quant_cfg": None}, model
        )
    # Reused workers may already have ranges calibrated with a different axis.
    for module in model.modules():
        if isinstance(module, TensorQuantizer):
            module.reset_amax()
    with disable_compilation(model):
        mtq.quantize(model, quant_cfg, forward_loop=_forward_loop)

    if recipe_path is not None:
        _load_example_module("vllm_reload_utils").validate_quantizer_recipe_for_model(
            model, quant_cfg
        )

    if quantizer_path is not None:
        reload_utils = _load_example_module("vllm_reload_utils")
        model.load_state_dict(reload_utils.load_state_dict_from_path(quantizer_path, model))
        with disable_compilation(model):
            _forward_loop(model)

    parallel_linear_counts: dict[str, int] = {}
    moe_count = 0
    attention_count = 0
    mla_count = 0
    missing_quantizers: list[str] = []
    quantizers_without_amax: list[str] = []
    enabled_quantizers = {}
    restored_amaxes = {}

    def _missing(module, name, slots):
        return (
            f"{name}.{slot}"
            for slot in slots
            if not isinstance(getattr(module, slot, None), TensorQuantizer)
        )

    for name, module in model.named_modules():
        if isinstance(module, _VLLMParallelLinear):
            kind = type(module).__name__
            parallel_linear_counts[kind] = parallel_linear_counts.get(kind, 0) + 1
            missing_quantizers.extend(
                _missing(module, name, ("input_quantizer", "weight_quantizer", "output_quantizer"))
            )
        elif isinstance(module, _QuantFusedMoEBase):
            moe_count += 1
            missing_quantizers.extend(
                _missing(
                    module,
                    name,
                    (
                        "w13_input_quantizer",
                        "w2_input_quantizer",
                        "w13_weight_quantizer",
                        "w2_weight_quantizer",
                    ),
                )
            )
        elif VllmMLAAttention is not None and isinstance(module, VllmMLAAttention):
            mla_count += 1
            missing_quantizers.extend(
                _missing(
                    module, name, ("q_bmm_quantizer", "kv_c_bmm_quantizer", "k_pe_bmm_quantizer")
                )
            )
        elif isinstance(module, _ATTENTION_TYPES):
            attention_count += 1
            missing_quantizers.extend(
                _missing(module, name, ("q_bmm_quantizer", "k_bmm_quantizer", "v_bmm_quantizer"))
            )

        # Static-amax invariant: every enabled quantizer must own an ``_amax``
        # after calibration. ``kv_b_proj`` is exempt — vLLM's MLA decode path
        # reads its weight directly and never calls its forward.
        if isinstance(module, TensorQuantizer) and module.is_enabled:
            enabled_quantizers[name] = {
                "num_bits": module.num_bits,
                "axis": module.axis,
                "block_sizes": module.block_sizes,
            }
            if module.backend is not None:
                enabled_quantizers[name].update(
                    {"backend": module.backend, "backend_extra_args": module.backend_extra_args}
                )
                probe = torch.tensor([-0.5, 0.25, 1.0], device=module.amax.device)
                torch.testing.assert_close(module(probe), probe + 0.25, rtol=0, atol=0)
            if quantizer_path is not None:
                restored_amaxes[name] = module.amax.detach().cpu()
            if not hasattr(module, "_amax") and "kv_b_proj" not in name:
                quantizers_without_amax.append(name)

    return {
        "restored_amaxes": restored_amaxes,
        "parallel_linear_counts": parallel_linear_counts,
        "moe_count": moe_count,
        "attention_count": attention_count,
        "mla_count": mla_count,
        "missing_quantizers": missing_quantizers,
        "quantizers_without_amax": quantizers_without_amax,
        "enabled_quantizer_count": len(enabled_quantizers),
        "enabled_quantizers": enabled_quantizers,
        "quantizer_names": sorted(
            name for name, m in model.named_modules() if isinstance(m, TensorQuantizer)
        ),
    }


def _boot_llm(model_dir, max_model_len=64, max_num_seqs=1, **extra):
    """Construct a vLLM engine on a tiny model.

    MoE fixtures override with ``moe_backend="triton"`` (pins the Triton
    experts kernel whose module-level entries the modelopt plugin patches —
    FlashInfer/TRTLLM kernels bypass them) and ``enable_expert_parallel=True``
    (keeps modelopt's MoE-specific calibration paths live).
    """
    return LLM(
        model=str(model_dir),
        enforce_eager=True,
        gpu_memory_utilization=0.2,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        **extra,
    )


def _shutdown_llm(llm):
    # Stop the worker even while pytest still holds fixture references.
    llm.llm_engine.engine_core.shutdown()
    gc.collect()
    cleanup_dist_env_and_memory(shutdown_ray=False)


def _tiny_llama_llm(tmp_path_factory, **extra):
    tmp = tmp_path_factory.mktemp("tiny_llama")
    # Helper default ``max_position_embeddings=32`` would clash with vLLM's ``max_model_len=64`` set in ``_boot_llm``.
    # head_dim=64 with num_attention_heads=2 is broadly supported by vLLM's attention backends.
    model_dir = create_tiny_llama_dir(
        tmp,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        head_dim=64,
    )
    llm = _boot_llm(model_dir, **extra)
    try:
        yield llm
    finally:
        _shutdown_llm(llm)


@pytest.fixture
def tiny_llama_llm(tmp_path_factory):
    yield from _tiny_llama_llm(tmp_path_factory)


@pytest.fixture
def tiny_llama_tp2_llm(need_2_gpus, tmp_path_factory):
    yield from _tiny_llama_llm(tmp_path_factory, tensor_parallel_size=2)


def _tiny_moe_llm(tmp_path_factory, model_type, **extra):
    tmp = tmp_path_factory.mktemp(model_type)
    create_model = (
        create_tiny_qwen3_moe_dir if model_type == "qwen3_moe" else create_tiny_gpt_oss_dir
    )
    expert_config = (
        {"moe_intermediate_size": 64, "num_experts": 4, "decoder_sparse_step": 1}
        if model_type == "qwen3_moe"
        else {"num_local_experts": 4}
    )
    model_dir = create_model(
        tmp,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
        vocab_size=128,
        head_dim=64,
        num_experts_per_tok=2,
        **expert_config,
    )
    llm = _boot_llm(model_dir, moe_backend="triton", enable_expert_parallel=True, **extra)
    try:
        yield llm
    finally:
        _shutdown_llm(llm)


@pytest.fixture
def tiny_qwen3_moe_llm(tmp_path_factory):
    yield from _tiny_moe_llm(tmp_path_factory, "qwen3_moe")


@pytest.fixture
def tiny_qwen3_moe_tp2_llm(need_2_gpus, tmp_path_factory):
    yield from _tiny_moe_llm(tmp_path_factory, "qwen3_moe", tensor_parallel_size=2)


@pytest.fixture(params=["qwen3_moe", "gpt_oss"])
def tiny_moe_llm(request, tmp_path_factory):
    if request.param == "qwen3_moe":
        yield request.getfixturevalue("tiny_qwen3_moe_llm")
    else:
        yield from _tiny_moe_llm(tmp_path_factory, "gpt_oss")


@pytest.fixture
def tiny_deepseek_llm(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tiny_deepseek")
    # vLLM 0.26's MLA prefill selector rejects the helper's 16/16/16 dimensions,
    # so use DeepSeek's 128/64/128. With the helper's kv_lora_rank=16 that
    # leaves an 80-wide cache row (16 + 64), rejected during vLLM 0.30 warmup.
    # Set kv_lora_rank=512 for a supported 576-wide row (512 + 64).
    model_dir = create_tiny_deepseek_v3_dir(
        tmp, kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128
    )
    llm = _boot_llm(model_dir, moe_backend="triton", enable_expert_parallel=True)
    try:
        yield llm
    finally:
        _shutdown_llm(llm)


_INDEXER_FP8_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*indexer_k_quantizer", "cfg": {"num_bits": (4, 3)}, "enable": True},
        {"quantizer_name": "*indexer_q_quantizer", "cfg": {"num_bits": (4, 3)}, "enable": True},
    ],
    "algorithm": "max",
}

# GLM-5.3-Flash scores the keys only for sequences longer than index_topk (2048 tokens); two
# requests share a prefill chunk.
_GLM5_NEXT = (
    "Glm5NextForCausalLM",
    create_tiny_glm5_next_config_dir,
    {
        "load_format": "dummy",
        "max_model_len": 2304,
        "max_num_batched_tokens": 2304,
        "max_num_seqs": 2,
    },
)
# model -> (architecture vLLM must know, tiny checkpoint builder, extra LLM kwargs)
_SPARSE_ATTN_MODELS = {
    "glm5_next": _GLM5_NEXT,
    # In-kernel scorer numerics, from a DeepGEMM build with them on the Python path.
    "glm5_next_numerics": _GLM5_NEXT,
    # DeepSeek-V4 computes the indexer query only when top-k selection is needed, i.e. beyond
    # compress_ratio * index_topk = 4 * 1024 tokens.
    "deepseek_v4": (
        "DeepseekV4ForCausalLM",
        create_tiny_deepseek_v4_config_dir,
        {"load_format": "dummy", "max_model_len": 4608, "max_num_batched_tokens": 4608},
    ),
}


@pytest.fixture(params=list(_SPARSE_ATTN_MODELS))
def tiny_sparse_attn_llm(request, tmp_path_factory):
    """Tiny sparse-attention models with an indexer K cache: GLM-5.3-Flash and DeepSeek-V4-Pro."""
    arch, build, extra = _SPARSE_ATTN_MODELS[request.param]
    if arch not in ModelRegistry.get_supported_archs():
        pytest.skip(f"this vLLM release has no {arch}")
    if not has_deep_gemm():
        pytest.skip("vLLM's sparse-attention indexer needs DeepGEMM")
    if torch.cuda.get_device_capability()[0] not in (9, 10):
        pytest.skip("vLLM's sparse-attention indexer backends need Hopper or Blackwell")
    if request.param == "glm5_next_numerics":
        if not getattr(_import_deep_gemm(), "MQA_LOGITS_NUMERICS", None):
            pytest.skip(
                "vLLM's DeepGEMM has no scorer numerics: install a build with them or put one "
                "first on PYTHONPATH"
            )
        if torch.cuda.get_device_capability()[0] != 10:
            pytest.skip("the in-kernel scorer numerics need an SM100 GPU")
    llm = _boot_llm(build(tmp_path_factory.mktemp(request.param)), **extra)
    try:
        yield llm
    finally:
        _shutdown_llm(llm)


def _cache_row_signature(kv_cache, chunk=2048):
    """Per-row checksum of the uint8 indexer cache, chunked to avoid copying the KV pool."""
    weights = torch.arange(1, kv_cache.shape[-1] + 1, device=kv_cache.device) * 1000003 % 998244353
    return torch.cat(
        [
            (kv_cache[i : i + chunk].to(torch.int64) * weights).sum(-1)
            for i in range(0, kv_cache.shape[0], chunk)
        ]
    )


def _indexer_cache_rows(kv_cache, mask):
    """Dequantized values and raw fp32 scale bits of the cache rows selected by ``mask``."""
    num_blocks, block_size, row_bytes = kv_cache.shape
    head_dim = row_bytes - 4
    block, pos = mask.nonzero(as_tuple=True)
    flat = kv_cache.view(num_blocks, block_size * row_bytes)
    values = flat[block[:, None], pos[:, None] * head_dim + torch.arange(head_dim).cuda()]
    scales = flat[block[:, None], block_size * head_dim + pos[:, None] * 4 + torch.arange(4).cuda()]
    values = values.contiguous().view(torch.float8_e4m3fn).float()
    return values, scales.contiguous().view(torch.int32).squeeze(-1)


def _glm5_next_scorer_cfg(in_kernel):
    """GLM-5.3-Flash scorer kernel arguments: in-kernel numerics, or DeepGEMM's BF16 head reduction.

    Both run inside DeepGEMM's scorer, which applies them on SM100 GPUs only; elsewhere, none.
    """
    if in_kernel:  # BF16 post-ReLU products and FP16 Q.K accumulation
        scorer_kwargs = {"mma_accum": "fp16", "post_relu": "bf16"}
    elif torch.cuda.get_device_capability()[0] == 10:  # stock DeepGEMM has it too
        scorer_kwargs = {"logits_dtype": "bfloat16"}
    else:
        return []
    cfg = {"backend": "scorer_kwargs", "backend_extra_args": scorer_kwargs}
    return [{"quantizer_name": "*indexer_scorer_kwargs_quantizer", "cfg": cfg}]


def _calibrate_and_clip_indexer_k(self, cfg):
    """Run on the worker: calibrate FP8 indexer q and K quantizers, then clip K to 1/8 of its amax.

    Calibration goes through real scheduled prefills: the fused indexers write their cache only
    when ``attn_metadata`` is set, which a dummy run does not do. The second prompt fills the
    context, so that DeepSeek-V4 selects top-k and computes its query. From then on, the calls of
    the GLM-5.3-Flash scorer quantizers are recorded.
    """
    model = self.get_model()
    lengths = (40, self.model_config.max_model_len - 8)
    batches = [{"input_ids": torch.randint(1, 100, (1, n))} for n in lengths]
    forward_loop = _load_example_module("vllm_ptq_utils").calibrate_fun(batches, self)
    with disable_compilation(model):
        mtq.quantize(model, cfg, forward_loop=forward_loop)

    amaxes, self.indexer_k_snapshots, self.indexer_scorer_calls = {"k": {}, "q": {}}, {}, []
    for name, module in model.named_modules():
        if isinstance(module, _QuantVLLMIndexerBase):
            for kind in amaxes:
                amax = getattr(module, f"indexer_{kind}_quantizer").amax
                amaxes[kind][name] = None if amax is None else amax.item()
            if amaxes["k"][name]:
                module.indexer_k_quantizer.amax = module.indexer_k_quantizer.amax / 8
            self.indexer_k_snapshots[name] = _cache_row_signature(module.k_cache.kv_cache)
        if isinstance(module, glm5_next_ptq._QuantVLLMGlm5NextIndexer):
            module._score = functools.partial(
                _record_scorer_call, module._score, name, self.indexer_scorer_calls
            )
    return amaxes


def _record_scorer_call(score, name, calls, original, bound, paged):
    """Spy on ``_QuantVLLMGlm5NextIndexer._score``: the layer, the path, what top-k reads and the
    in-kernel numerics passed to DeepGEMM."""
    passed = {}
    call_scorer = glm5_next_ptq._call_deep_gemm_scorer

    def spy(deep_gemm_utils, arguments, weights, scorer_kwargs, paged):
        passed.update(scorer_kwargs)
        return call_scorer(deep_gemm_utils, arguments, weights, scorer_kwargs, paged)

    glm5_next_ptq._call_deep_gemm_scorer = spy
    try:
        logits = score(original, bound, paged)
    finally:
        glm5_next_ptq._call_deep_gemm_scorer = call_scorer
    numerics = {key: passed[key] for key in ("mma_accum", "post_relu") if key in passed}
    calls.append((name, paged, str(logits.dtype), bool(logits.isnan().any()), numerics))
    return logits


def _indexer_scorer_calls(self):
    """Run on the worker: the scorer calls recorded since the calibration."""
    return self.indexer_scorer_calls


def _indexer_k_rows_written(self):
    """Run on the worker: rows the indexer kernels wrote since the snapshot, max over the clip."""
    torch.cuda.synchronize()
    result = {}
    for name, module in self.get_model().named_modules():
        if name not in self.indexer_k_snapshots:
            continue
        cache = module.k_cache.kv_cache
        changed = (_cache_row_signature(cache) != self.indexer_k_snapshots[name]).view(
            cache.shape[:2]
        )
        changed[0] = False  # vLLM's null block, where other layers write scratch data
        values, scale_bits = _indexer_cache_rows(cache, changed)
        # Hybrid models alias one KV pool across cache groups; the indexer kernels' own rows have a
        # power-of-two scale and use the FP8 range (or the fixed scale of the 1e-4 amax floor).
        fp8_max = values.abs().amax(-1)
        power_of_two = (scale_bits > 0) & ((scale_bits & 0x7FFFFF) == 0)
        floor_scale = scale_bits == torch.tensor(2.0**-22).view(torch.int32).item()
        kernel_rows = power_of_two & (((fp8_max > 224) & (fp8_max <= 448)) | floor_scale)
        scale = torch.ldexp(torch.ones_like(fp8_max), ((scale_bits >> 23) & 0xFF) - 127)
        row_max = (fp8_max * scale)[kernel_rows]
        clip = module.indexer_k_quantizer.amax.item()
        result[name] = (
            int(kernel_rows.sum()),
            row_max.max().item() / clip if row_max.numel() else 0,
        )
    return result


def _assert_quantizer_amax_is_static(summary):
    """Every enabled quantizer must own a registered ``_amax`` after
    calibration. Missing ``_amax`` → repr ``amax=dynamic`` → regression.
    """
    assert summary["enabled_quantizer_count"] > 0, summary
    assert summary["quantizers_without_amax"] == [], summary["quantizers_without_amax"]


def test_tiny_llama_quantize(tiny_llama_llm, tmp_path):
    """Covers QKV/Row/MergedColumn ParallelLinear + Attention on a dense Llama."""
    summaries = tiny_llama_llm.collective_rpc(_quantize_and_summarize)
    summary = summaries[0]

    assert summary["missing_quantizers"] == [], summary["missing_quantizers"]

    parallel_linear_counts = summary["parallel_linear_counts"]
    # Each decoder layer contributes one of each. With num_hidden_layers=2:
    assert parallel_linear_counts.get("QuantQKVParallelLinear", 0) >= 2, parallel_linear_counts
    # o_proj + down_proj per layer
    assert parallel_linear_counts.get("QuantRowParallelLinear", 0) >= 4, parallel_linear_counts
    assert parallel_linear_counts.get("QuantMergedColumnParallelLinear", 0) >= 2, (
        parallel_linear_counts
    )

    # Llama uses the base Attention type — one per decoder layer.
    assert summary["attention_count"] >= 2, summary

    # No MoE in a dense Llama.
    assert summary["moe_count"] == 0

    _assert_quantizer_amax_is_static(summary)

    # Broadcast scalar ranges exported by MCore must reload without losing FP32 precision.
    name = "model.layers.0.self_attn.o_proj.input_quantizer"
    scalar_recipe = tmp_path / "scalar_recipe.yaml"
    scalar_recipe.write_text(
        yaml.safe_dump({name: {"_disabled": False, "_num_bits": 8, "_axis": None}})
    )
    scalar_state = tmp_path / "scalar_state.pth"
    scalar_amax = torch.tensor(1.001, dtype=torch.float32)
    for shape in ((1,), (1, 1, 1)):
        torch.save({name + "._amax": scalar_amax.reshape(shape)}, scalar_state)
        summaries = tiny_llama_llm.collective_rpc(
            _quantize_and_summarize, args=(str(scalar_recipe), str(scalar_state))
        )
        for item in summaries:
            restored = item["restored_amaxes"][name]
            assert restored.dtype == torch.float32
            assert torch.equal(restored, scalar_amax)

    # A range in vLLM's own layout must remain loadable through the shared HF/MCore loader.
    recipe_path = tmp_path / "channel_recipe.yaml"
    recipe_path.write_text(
        yaml.safe_dump({name: {"_disabled": False, "_num_bits": 8, "_axis": -1}})
    )
    amax = torch.full((1, tiny_llama_llm.llm_engine.model_config.hf_config.hidden_size), 4.001)
    state_path = tmp_path / "channel_state.pth"
    torch.save({name + "._amax": amax}, state_path)
    summaries = tiny_llama_llm.collective_rpc(
        _quantize_and_summarize, args=(str(recipe_path), str(state_path))
    )
    assert all(torch.equal(item["restored_amaxes"][name], amax) for item in summaries)

    recipe = ModelOptPTQRecipe(
        metadata={},
        quantize={
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "model.layers.0.self_attn.qkv_proj.input_quantizer",
                    "cfg": {"num_bits": 8},
                },
                {"quantizer_name": "*", "enable": False},
            ],
            "algorithm": None,
        },
    )
    path = tmp_path / "ptq_recipe.yaml"
    path.write_text(yaml.safe_dump(recipe.model_dump(mode="json")))
    summaries = tiny_llama_llm.collective_rpc(_quantize_and_summarize, args=(str(path),))
    assert all(not item["enabled_quantizers"] for item in summaries)


def test_tiny_moe_quantize(tiny_moe_llm, tmp_path):
    """Calibrate default NVFP4 on Qwen3, then restore MoE recipes and ranges."""
    active = {"_disabled": False, "_num_bits": [4, 3], "_axis": None, "_block_sizes": None}
    custom = {
        **active,
        "_num_bits": "test_format",
        "_backend": "test_vllm_recipe",
        "_backend_extra_args": {"offset": 0.25},
    }
    is_gpt_oss = tiny_moe_llm.llm_engine.model_config.hf_config.model_type == "gpt_oss"
    if not is_gpt_oss:
        # Preserve default NVFP4 expert weight/input calibration coverage before reload.
        summary = tiny_moe_llm.collective_rpc(_quantize_and_summarize)[0]
        assert summary["missing_quantizers"] == [], summary["missing_quantizers"]
        assert summary["parallel_linear_counts"].get("QuantQKVParallelLinear", 0) >= 2
        assert summary["parallel_linear_counts"].get("QuantRowParallelLinear", 0) >= 2
        assert summary["moe_count"] >= 2
        assert summary["attention_count"] >= 2
        _assert_quantizer_amax_is_static(summary)
        for layer in range(2):
            for projection in ("w13", "w2"):
                for kind in ("input", "weight"):
                    assert any(
                        name.startswith(f"model.layers.{layer}.mlp.experts.")
                        and name.endswith(f"{projection}_{kind}_quantizer")
                        for name in summary["enabled_quantizers"]
                    ), summary["enabled_quantizers"]

    recipe = {}
    for layer in range(2):
        if not is_gpt_oss:
            for projection in ("q", "k", "v"):
                recipe[f"model.layers.{layer}.self_attn.{projection}_proj.input_quantizer"] = custom
        projections = (
            ("gate_up_proj" if layer == 0 else "up_proj", "down_proj")
            if layer == 0 or is_gpt_oss
            else tuple(
                f"{expert}.{projection}_proj"
                for expert in range(4)
                for projection in ("gate", "up", "down")
            )
        )
        for projection in projections:
            prefix = f"model.layers.{layer}.mlp.experts.{projection}"
            separator = "_" if is_gpt_oss and layer == 1 else "."
            recipe[f"{prefix}{separator}input_quantizer"] = active
            recipe[f"{prefix}{separator}weight_quantizer"] = {"_disabled": True}
    path = tmp_path / "quant_recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    state_path = tmp_path / "quantizer_state.pth"
    amax = torch.tensor(4.001, dtype=torch.float32)
    torch.save(
        {name + "._amax": amax for name, cfg in recipe.items() if not cfg["_disabled"]}, state_path
    )
    summaries = tiny_moe_llm.collective_rpc(
        _quantize_and_summarize, args=(str(path), str(state_path))
    )
    summary = summaries[0]

    assert summary["missing_quantizers"] == [], summary["missing_quantizers"]

    parallel_linear_counts = summary["parallel_linear_counts"]
    assert parallel_linear_counts.get("QuantQKVParallelLinear", 0) >= 2, parallel_linear_counts
    assert parallel_linear_counts.get("QuantRowParallelLinear", 0) >= 2, parallel_linear_counts

    # decoder_sparse_step=1 → every layer is MoE. With 2 layers we expect ≥2 FusedMoE.
    assert summary["moe_count"] >= 2, summary
    assert summary["attention_count"] >= 2, summary

    _assert_quantizer_amax_is_static(summary)
    enabled = summary["enabled_quantizers"]
    assert len(enabled) == (4 if is_gpt_oss else 6)  # Two experts and optional QKV per layer.
    assert summary["restored_amaxes"].keys() == enabled.keys()
    assert all(torch.equal(value, amax) for value in summary["restored_amaxes"].values())
    assert all("weight_quantizer" not in name for name in enabled)
    assert all(
        cfg
        == (
            {key[1:]: value for key, value in custom.items() if key != "_disabled"}
            if name.endswith("qkv_proj.input_quantizer")
            else {"num_bits": (4, 3), "axis": None, "block_sizes": None}
        )
        for name, cfg in enabled.items()
    )

    # The vllm_serve reload helper must map HF expert keys onto module paths that exist here:
    # a stale mapping is dropped silently at load and serves uncalibrated experts.
    reload_utils = _load_example_module("vllm_reload_utils")
    for hf_key, expected_quantizer in (
        ("model.layers.0.mlp.experts.gate_up_proj.input_quantizer._amax", "w13_input_quantizer"),
        ("model.layers.0.mlp.experts.down_proj.weight_quantizer._amax", "w2_weight_quantizer"),
        ("model.layers.1.mlp.experts.0.gate_proj.input_quantizer._amax", "w13_input_quantizer"),
        ("model.layers.1.mlp.experts.gate_up_proj_input_quantizer._amax", "w13_input_quantizer"),
        ("model.layers.1.mlp.experts.up_proj_input_quantizer._amax", "w13_input_quantizer"),
        ("model.layers.1.mlp.experts.down_proj_weight_quantizer._amax", "w2_weight_quantizer"),
    ):
        action, vllm_key, _ = reload_utils._convert_key_for_vllm(hf_key, 1.0)
        assert action == "group", (hf_key, action)
        module_path = vllm_key.rsplit("._amax", 1)[0]
        assert module_path.endswith(expected_quantizer), vllm_key
        assert module_path in summary["quantizer_names"], (vllm_key, summary["quantizer_names"])

    # A partial tensor file must fail instead of retaining the worker's calibration range.
    saved = torch.load(state_path, weights_only=True)
    missing = next(name for name in saved if "layers.0.mlp.experts" in name)
    saved.pop(missing)
    torch.save(saved, state_path)
    errors = tiny_moe_llm.collective_rpc(_check_missing_range, args=(str(state_path),))
    assert all("missing" in error and "w13_input_quantizer" in error for error in errors)

    recipe["model.layers.0.mlp.missing.input_quantizer"] = active
    path.write_text(yaml.safe_dump(recipe))
    errors = tiny_moe_llm.collective_rpc(_check_unmatched_recipe, args=(str(path),))
    assert all("model.layers.0.mlp.missing.input_quantizer" in error for error in errors)


def _calibrate_linears(self, quant_cfg):
    """Run on each TP worker: calibrate, then return the linears' amax and local weight row amax."""
    model = self.get_model()
    with disable_compilation(model):
        mtq.quantize(model, quant_cfg, forward_loop=lambda _: self.model_runner._dummy_run(1))
    amaxes = {}
    for name, module in model.named_modules():
        if isinstance(module, _VLLMParallelLinear):
            for quantizer in ("input_quantizer", "weight_quantizer"):
                if (amax := getattr(module, quantizer).amax) is not None:
                    amaxes[f"{name}.{quantizer}"] = amax.float().cpu()
            amaxes[f"{name}.weight_row_amax"] = module.weight.float().abs().amax(dim=1).cpu()
    return amaxes


def test_tp2_linear_amax_is_synced_across_tp(tiny_llama_tp2_llm):
    """Per-tensor ranges match on both TP ranks, also those of the row-parallel inputs and of the
    weights, which each rank holds a shard of."""
    rank0, rank1 = tiny_llama_tp2_llm.collective_rpc(
        _calibrate_linears, args=(mtq.NVFP4_DEFAULT_CFG,)
    )
    names = [name for name in rank0 if name.endswith("_quantizer")]
    for linear in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj"):
        for quantizer in ("input_quantizer", "weight_quantizer"):
            assert any(name.endswith(f"{linear}.{quantizer}") for name in names), names
    mismatched = [name for name in names if not torch.equal(rank0[name], rank1[name])]
    assert not mismatched, mismatched


def test_tp2_moe_column_parallel_channel_amax_stays_per_rank(tiny_qwen3_moe_tp2_llm):
    """vLLM's EP group spans the TP ranks; a max over it would mix the per-channel ranges of the
    different output channels that each column-parallel rank holds."""
    per_channel_weights = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*proj.weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        ],
        "algorithm": "max",
    }
    for amaxes in tiny_qwen3_moe_tp2_llm.collective_rpc(
        _calibrate_linears, args=(per_channel_weights,)
    ):
        names = [name for name in amaxes if name.endswith("qkv_proj.weight_quantizer")]
        assert names, list(amaxes)
        for name in names:
            row_amax = amaxes[name.replace("weight_quantizer", "weight_row_amax")]
            assert torch.equal(amaxes[name].flatten(), row_amax), name


def _check_missing_range(self, quantizer_path):
    with pytest.raises(ValueError, match="Active quantizer ranges") as error:
        _load_example_module("vllm_reload_utils").load_state_dict_from_path(
            quantizer_path, self.get_model()
        )
    return str(error.value)


def _check_unmatched_recipe(self, recipe_path):
    model = self.get_model()
    cfg = _load_example_module("vllm_ptq_utils").get_quant_config(
        {"recipe_path": recipe_path, "quant_cfg": None, "kv_quant_cfg": None}, model
    )
    mtq.quantize(model, {**cfg, "algorithm": None})
    with pytest.raises(ValueError, match="no enabled match on any serving rank") as error:
        _load_example_module("vllm_reload_utils").validate_quantizer_recipe_for_model(model, cfg)
    return str(error.value)


_MOE_COMMUNICATION_FP8_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*dispatch_quantizer", "cfg": {"num_bits": (4, 3)}},
        {"quantizer_name": "*combine_quantizer", "cfg": {"num_bits": (4, 3)}},
    ],
    "algorithm": "max",
}


def _quantize_moe_communication(self):
    """Run on the worker: calibrate FP8 dispatch/combine quantizers, spying on prepare/finalize.

    Returns, per routed-experts module, whether each quantizer calibrated to the amax of the
    tensors that the MoE kernel's prepare (dispatch) and finalize (combine) received, and whether
    those tensors are fake-quantized once calibration is done.
    """
    model = self.get_model()
    experts = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, vllm_plugin.RoutedExperts)
    }
    received = {name: {"dispatch": [], "combine": []} for name in experts}

    def spy(method, tensors, argument):
        signature = inspect.signature(method)

        @wraps(method)  # keeps the signature that the combine hook looks up
        def record(*args, **kwargs):
            tensors.append(signature.bind(*args, **kwargs).arguments[argument].clone())
            return method(*args, **kwargs)

        return record

    for name, module in experts.items():
        prepare_finalize = module.quant_method.moe_kernel.prepare_finalize
        dispatch, combine = received[name]["dispatch"], received[name]["combine"]
        prepare_finalize.prepare = spy(prepare_finalize.prepare, dispatch, "a1")
        prepare_finalize.finalize = spy(prepare_finalize.finalize, combine, "fused_expert_output")
    try:
        with disable_compilation(model):
            mtq.quantize(
                model,
                _MOE_COMMUNICATION_FP8_CFG,
                forward_loop=lambda _: self.model_runner._dummy_run(4),
            )
        quantizers = {
            name: {"dispatch": module.dispatch_quantizer, "combine": module.combine_quantizer}
            for name, module in experts.items()
        }
        calibrated = {
            name: [
                quantizer.amax.item() == max(t.abs().amax().item() for t in received[name][phase])
                for phase, quantizer in quantizers[name].items()
            ]
            for name in experts
        }
        for phases in received.values():
            for tensors in phases.values():
                tensors.clear()
        self.model_runner._dummy_run(4)
        # A fake-quantized tensor is its own fake quantization.
        return {
            name: calibrated[name]
            + [
                all(torch.equal(quantizer(t), t) for t in received[name][phase])
                for phase, quantizer in quantizers[name].items()
            ]
            for name in experts
        }
    finally:  # the fixture's engine is shared: restore the kernels' own prepare/finalize
        for module in experts.values():
            prepare_finalize = module.quant_method.moe_kernel.prepare_finalize
            for attribute in ("prepare", "finalize", "finalize_async", "_combine_quantizer_owner"):
                vars(prepare_finalize).pop(attribute, None)


@_requires_routed_experts
def test_tiny_qwen3_moe_communication_quantize(tiny_qwen3_moe_llm):
    """dispatch/combine quantizers act on exactly what the MoE kernel's prepare/finalize get."""
    (results,) = tiny_qwen3_moe_llm.collective_rpc(_quantize_moe_communication)
    assert len(results) >= 2, results
    assert all(all(checks) for checks in results.values()), results


def test_tiny_deepseek_mla_quantize(tiny_deepseek_llm):
    """Tiny DeepSeek-V3 covers MLAAttention (and again FusedMoE)."""
    summaries = tiny_deepseek_llm.collective_rpc(_quantize_and_summarize)
    summary = summaries[0]

    assert summary["missing_quantizers"] == [], summary["missing_quantizers"]
    assert summary["mla_count"] >= 2, summary
    # ``first_k_dense_replace=0`` → every layer is MoE.
    assert summary["moe_count"] >= 2, summary

    _assert_quantizer_amax_is_static(summary)

    # ``n_shared_experts=1``: vLLM merges the shared expert's gate/up into ``gate_up_proj``, so
    # the reload helper must merge those HF keys too rather than copying them through.
    reload_utils = _load_example_module("vllm_reload_utils")
    action, vllm_key, _ = reload_utils._convert_key_for_vllm(
        "model.layers.0.mlp.shared_experts.gate_proj.input_quantizer._amax", 1.0
    )
    assert action == "group", (action, vllm_key)
    assert vllm_key.rsplit("._amax", 1)[0] in summary["quantizer_names"], vllm_key


@pytest.mark.timeout(600)  # engine boot and the DeepGEMM JIT dominate
def test_tiny_sparse_attn_indexer_quantize(tiny_sparse_attn_llm, request):
    """The indexer query is fake-quantized and the K cache the kernels read holds QDQ keys.

    On GLM-5.3-Flash on SM100 the scorer quantizers run too: a prompt longer than index_topk reaches
    the DeepGEMM scorer in prefill, sharing its chunk with a short prompt, and in decode. With
    ``glm5_next_numerics``, DeepGEMM's scorer kernel rounds the post-ReLU products to BF16 and
    accumulates Q.K in FP16, which needs a DeepGEMM build with these numerics on the Python path.
    """
    model = request.node.callspec.params["tiny_sparse_attn_llm"]
    glm, in_kernel = model.startswith("glm5_next"), model == "glm5_next_numerics"
    cfg = copy.deepcopy(_INDEXER_FP8_CFG)
    scorer_cfg = _glm5_next_scorer_cfg(in_kernel) if glm else []
    cfg["quant_cfg"] += scorer_cfg
    amaxes = tiny_sparse_attn_llm.collective_rpc(_calibrate_and_clip_indexer_k, args=(cfg,))[0]
    assert amaxes["k"], "no indexer was converted"
    for kind_amaxes in amaxes.values():  # calibrated: the quantizer saw the kernels' tensors
        assert all(a is not None and 0 < a < float("inf") for a in kind_amaxes.values()), amaxes

    # Prefill plus decode steps that complete further pools / compression groups.
    lengths = (2100, 40) if glm else (40, 40)
    prompts = [
        TokensPrompt(prompt_token_ids=list(range(1 + i, n + 1 + i))) for i, n in enumerate(lengths)
    ]
    params = SamplingParams(max_tokens=12, ignore_eos=True, temperature=0.0, detokenize=False)
    outputs = tiny_sparse_attn_llm.generate(prompts, params)
    assert [len(output.outputs[0].token_ids) for output in outputs] == [12, 12]

    for name, (rows, max_over_clip) in tiny_sparse_attn_llm.collective_rpc(_indexer_k_rows_written)[
        0
    ].items():
        assert rows > 0, f"{name}: the serving step wrote no indexer cache rows"
        # Re-storing a clipped key in the FP8 cache rounds it up by at most 2**-4.
        assert max_over_clip <= 1.07, (name, rows, max_over_clip)

    if scorer_cfg:
        calls = tiny_sparse_attn_llm.collective_rpc(_indexer_scorer_calls)[0]
        # Every indexer scored prefill and decode rows; vLLM's top-k reads FP32 without NaN.
        assert {(name, paged) for name, paged, *_ in calls} == {
            (name, paged) for name in amaxes["k"] for paged in (False, True)
        }, calls
        assert all(dtype == "torch.float32" and not nan for _, _, dtype, nan, _ in calls), calls
        # The scorer passed the recipe's in-kernel numerics to DeepGEMM.
        numerics = {"mma_accum": "fp16", "post_relu": "bf16"} if in_kernel else {}
        assert all(kernel == numerics for *_, kernel in calls), calls


def _quantize_kv_preset_and_summarize(self):
    """Worker RPC: ``KV_QUANT_CFG=NVFP4_KV_CFG`` as FakeQuantWorker resolves it, fold, one more
    forward; JSON-able summary."""
    model = self.get_model()
    config = _load_example_module("vllm_ptq_utils").get_quant_config(
        {"recipe_path": None, "quant_cfg": None, "kv_quant_cfg": "NVFP4_KV_CFG"}, model
    )
    with disable_compilation(model):
        mtq.quantize(model, config, forward_loop=lambda _: self.model_runner._dummy_run(1))
    mtq.fold_weight(model)
    self.model_runner._dummy_run(1)

    methods: dict[str, list[str]] = {"passthrough": [], "fake_quant": []}
    enabled = []
    for name, module in model.named_modules():
        if isinstance(module, _VLLMParallelLinear):
            kind = "fake_quant" if module._fake_quant_supported else "passthrough"
            methods[kind].append(type(module.quant_method).__name__)
        elif isinstance(module, _QuantFusedMoEBase):
            kind = "passthrough" if module._prequantized else "fake_quant"
            methods[kind].append(type(module.quant_method).__name__)
        if isinstance(module, TensorQuantizer) and module.is_enabled:
            enabled.append((name, float(module.amax)))
    return {**methods, "enabled": enabled}


@pytest.fixture
def tiny_deepseek_fp8_llm(tmp_path):
    # vLLM's online FP8 quantization turns the linears and experts into real-quant FP8 layers.
    # kv_lora_rank=512 gives a 576-wide cache row, accepted by the tested vLLM versions.
    model_dir = create_tiny_deepseek_v3_dir(
        tmp_path, kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128
    )
    llm = _boot_llm(
        model_dir, quantization="fp8", moe_backend="triton", enable_expert_parallel=True
    )
    try:
        yield llm
    finally:
        _shutdown_llm(llm)


def test_tiny_deepseek_fp8_kv_quant_cfg(tiny_deepseek_fp8_llm):
    """FP8 layers pass through while the KV_QUANT_CFG preset fake-quantizes the MLA KV cache."""
    summary = tiny_deepseek_fp8_llm.collective_rpc(_quantize_kv_preset_and_summarize)[0]

    assert summary["passthrough"], summary
    assert any("MoE" in method for method in summary["passthrough"]), summary
    enabled = {name.rsplit(".", 1)[-1] for name, _ in summary["enabled"]}
    assert enabled == {"kv_c_bmm_quantizer", "k_pe_bmm_quantizer"}, summary
    assert all(amax > 0 for _, amax in summary["enabled"]), summary


def test_configure_vllm_attention_quantizers_fp8_bmm2(monkeypatch):
    monkeypatch.setattr(
        vllm_plugin,
        "create_parallel_state",
        lambda: vllm_plugin.ParallelState(data_parallel_group=None),
    )
    attention = object.__new__(vllm_plugin.vllm_attention.Attention)
    torch.nn.Module.__init__(attention)

    converted = configure_vllm_nvfp4_attention_quantizers(
        attention,
        device="cpu",
        dtype=torch.bfloat16,
        cfg=build_vllm_attention_quant_cfg(p_format="fp8", v_format="fp8"),
    )

    # BMM1 unchanged: Q/K dynamic block-16 NVFP4 (F1)
    for name in ("q", "k"):
        quantizer = getattr(converted, f"{name}_bmm_quantizer")
        assert quantizer.is_enabled and quantizer.is_nvfp4_dynamic
        assert quantizer.block_sizes[-1] == 16
    assert converted.k_bmm_quantizer._amax == 448.0
    # BMM2: P/V per-tensor FP8 E4M3 with fixed amax (P=1.0, V=448) (F3)
    for name, amax in (("p", 1.0), ("v", 448.0)):
        quantizer = getattr(converted, f"{name}_bmm_quantizer")
        assert quantizer.is_enabled
        assert quantizer.num_bits == (4, 3)
        assert not quantizer.block_sizes
        assert float(quantizer._amax) == amax
    # idempotent: calibrated amax survives reconfiguration
    converted.v_bmm_quantizer.amax = torch.tensor(96.0)
    reconfigured = configure_vllm_nvfp4_attention_quantizers(
        converted,
        device="cpu",
        dtype=torch.bfloat16,
        cfg=build_vllm_attention_quant_cfg(p_format="fp8", v_format="fp8"),
    )
    assert float(reconfigured.v_bmm_quantizer._amax) == 96.0
