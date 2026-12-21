# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import copy
import gc
import json
import os
import shutil
import weakref
from contextlib import nullcontext

import pytest
import torch
import torch.nn as nn
from _test_utils.torch.quantization.models import TOY_MOE_HIDDEN, ToyFusedExperts, ToyMoE
from _test_utils.torch.quantization.offload import (
    make_cpu_offloaded_model,
    make_layerwise_cfg,
    make_layerwise_checkpoint_cfg,
    make_tiny_llama_and_inputs,
)
from _test_utils.torch.quantization.quant_utils import (
    assert_nvfp4_static_amaxes_fp32,
    nvfp4_static_amax_dtypes,
)
from _test_utils.torch.transformers_models import create_tiny_llama_dir
from accelerate import hooks as accelerate_hooks
from accelerate import init_empty_weights, load_checkpoint_and_dispatch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from transformers import AutoConfig, AutoModelForCausalLM

import modelopt.torch.quantization as mtq
from modelopt.torch.export.model_utils import _release_exported_tensors
from modelopt.torch.export.moe_utils import _export_fused_experts
from modelopt.torch.quantization.extensions import get_cuda_ext_mx
from modelopt.torch.quantization.nn import QuantModuleRegistry, TensorQuantizer
from modelopt.torch.quantization.utils import (
    enable_weight_access_and_writeback,
    is_quantized_linear,
    persistent_materialization,
)
from modelopt.torch.quantization.utils.layerwise_calib import (
    LayerActivationCollector,
    _layer_dir,
    _SkipLayer,
)

NVFP4_WEIGHT_MSE_FP8_SWEEP_CFG = {
    "quant_cfg": [
        {
            "quantizer_name": "*weight_quantizer",
            "cfg": {
                "num_bits": (2, 1),
                "block_sizes": {-1: 16, "type": "static", "scale_bits": (4, 3)},
                "axis": None,
            },
            "enable": True,
        },
        {"quantizer_name": "*input_quantizer", "enable": False},
    ],
    "algorithm": {
        "method": "mse",
        "fp8_scale_sweep": True,
    },
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_transformers_mse_calibrate_fp32_amax_save_restore(tmp_path, dtype):
    if get_cuda_ext_mx() is None:
        pytest.skip("cuda_ext_mx is not available")

    tiny_llama_dir = create_tiny_llama_dir(tmp_path, dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(tiny_llama_dir, torch_dtype=dtype).cuda()
    input_ids = torch.randint(0, model.config.vocab_size, (1, 4), device="cuda")
    cfg = copy.deepcopy(NVFP4_WEIGHT_MSE_FP8_SWEEP_CFG)

    mtq.quantize(model, cfg, lambda model: model(input_ids))
    amax_dtypes = nvfp4_static_amax_dtypes(model)
    assert_nvfp4_static_amaxes_fp32(amax_dtypes, dtype, "mse calibrated")

    with torch.no_grad():
        output = model(input_ids).logits.detach().clone()
    assert output.dtype == dtype

    ckpt_path = tmp_path / f"transformers_mse_{str(dtype).rpartition('.')[-1]}"
    model.save_pretrained(ckpt_path)
    assert os.path.exists(ckpt_path / "modelopt_state.pth")
    restored_model = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=dtype).cuda()
    restored_amax_dtypes = nvfp4_static_amax_dtypes(restored_model)
    assert_nvfp4_static_amaxes_fp32(restored_amax_dtypes, dtype, "restored")

    with torch.no_grad():
        restored_output = restored_model(input_ids).logits.detach().clone()
    assert restored_output.dtype == dtype
    assert torch.equal(output, restored_output)


def test_cpu_offloaded_tinyllama(tmp_path):
    quant_cfg = mtq.NVFP4_AWQ_LITE_CFG
    tiny_llama_dir = create_tiny_llama_dir(tmp_path, num_hidden_layers=2)

    config = AutoConfig.from_pretrained(tiny_llama_dir)

    model_ref = AutoModelForCausalLM.from_pretrained(
        tiny_llama_dir, torch_dtype=config.torch_dtype
    ).cuda()
    inputs = torch.randint(0, model_ref.config.vocab_size, (1, 4)).cuda()

    mtq.quantize(model_ref, quant_cfg, lambda model: model(inputs))
    output_ref = model_ref(inputs)

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)

    device_map = {
        n: 0
        for n, m in model.named_modules()
        if "layers" not in n or n.split("layers.")[-1].isdigit()
    }
    device_map["model.layers.0"] = "cpu"

    model = load_checkpoint_and_dispatch(model, tiny_llama_dir, device_map=device_map)

    assert all(p.device == torch.device("meta") for p in model.model.layers[0].parameters())

    mtq.quantize(model, quant_cfg, lambda model: model(inputs))
    output_test = model(inputs)

    for name, module in model.named_modules():
        if is_quantized_linear(module):
            with enable_weight_access_and_writeback(module, model):
                assert torch.allclose(module.weight, model_ref.get_submodule(name).weight)

    assert torch.allclose(output_ref.logits, output_test.logits)


def test_offloaded_quantizer_keeps_what_its_setter_wrote(tmp_path):
    """A setter writes through ``.data``, which leaves ``_version`` alone; the offload must keep it."""
    model, _, _, inputs = make_cpu_offloaded_model(tmp_path)
    mtq.quantize(model, mtq.INT8_DEFAULT_CFG, lambda model: model(inputs))
    linear = model.model.layers[0].self_attn.q_proj
    quantizer = linear.weight_quantizer
    with enable_weight_access_and_writeback(linear, model):
        pass
    assert quantizer._amax.device.type == "cpu"

    amax = quantizer._amax * 2
    with enable_weight_access_and_writeback(linear, model):
        quantizer.amax = amax
    assert quantizer._amax.device.type == "cpu"
    assert torch.equal(quantizer._amax, amax)


def test_offloaded_layer_keeps_bias_calibration_off_the_gpu(tmp_path):
    """A static-bias quantizer's bias calibrator leaves the GPU with the offloaded layer's weights."""
    model, _, _, inputs = make_cpu_offloaded_model(tmp_path)
    input_cfg = {"num_bits": 8, "axis": None, "bias": {-1: None, "type": "static"}}
    quant_cfg = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*input_quantizer", "cfg": input_cfg},
        ],
        "algorithm": "max",
    }
    mtq.quantize(model, make_layerwise_cfg(quant_cfg), lambda model: model(inputs))
    bias_state = [
        tensor
        for quantizer in model.model.layers[0].modules()
        if isinstance(quantizer, TensorQuantizer) and quantizer._bias_calibrator is not None
        for tensor in vars(quantizer._bias_calibrator).values()
        if isinstance(tensor, torch.Tensor)
    ]
    assert bias_state
    assert all(tensor.device.type == "cpu" for tensor in bias_state)


@pytest.mark.parametrize("use_checkpoint", [False, True], ids=["no_ckpt", "ckpt"])
def test_layerwise_calibrate_cpu_offloaded(tmp_path, use_checkpoint):
    """Layerwise calibration on CPU-offloaded model matches GPU-only reference."""
    quant_cfg = mtq.NVFP4_AWQ_LITE_CFG
    num_layers = 3
    tiny_llama_dir, config, inputs = make_tiny_llama_and_inputs(tmp_path, num_layers)

    if use_checkpoint:
        ckpt_dir = str(tmp_path / "seq_ckpt")
        seq_cfg = make_layerwise_checkpoint_cfg(quant_cfg, ckpt_dir)
    else:
        seq_cfg = make_layerwise_cfg(quant_cfg)

    # Reference: GPU-only model with layerwise calibration
    ref_cfg = make_layerwise_cfg(quant_cfg)
    model_ref = AutoModelForCausalLM.from_pretrained(
        tiny_llama_dir, torch_dtype=config.torch_dtype
    ).cuda()
    mtq.quantize(model_ref, ref_cfg, lambda model: model(inputs))
    output_ref = model_ref(inputs)

    # Test: CPU-offloaded model
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
    device_map = {
        n: 0
        for n, m in model.named_modules()
        if "layers" not in n or n.split("layers.")[-1].isdigit()
    }
    device_map["model.layers.0"] = "cpu"
    model = load_checkpoint_and_dispatch(model, tiny_llama_dir, device_map=device_map)

    mtq.quantize(model, seq_cfg, lambda model: model(inputs))
    output_test = model(inputs)

    for name, module in model.named_modules():
        if is_quantized_linear(module):
            with enable_weight_access_and_writeback(module, model):
                assert torch.allclose(module.weight, model_ref.get_submodule(name).weight), (
                    f"Weight mismatch at {name}"
                )

    assert torch.allclose(output_ref.logits, output_test.logits)

    # Between uses, the offloaded layer's quantizer state stays off the GPU like its weights.
    offloaded_state = [
        tensor
        for quantizer in model.model.layers[0].modules()
        if isinstance(quantizer, TensorQuantizer)
        for tensor in [
            *quantizer.buffers(recurse=False),
            *(vars(quantizer._calibrator).values() if quantizer._calibrator is not None else ()),
        ]
        if isinstance(tensor, torch.Tensor)
    ]
    assert offloaded_state
    assert all(tensor.device.type == "cpu" for tensor in offloaded_state)

    if use_checkpoint:
        manifest_path = os.path.join(ckpt_dir, "manifest.json")
        assert os.path.isfile(manifest_path)
        with open(manifest_path) as f:
            manifest = json.load(f)
        assert manifest["last_completed_layer"] == num_layers - 1
        assert manifest["num_layers"] == num_layers


def test_layerwise_calibrates_lm_head_with_accelerate_offload(tmp_path):
    config = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    config["quant_cfg"].append({"quantizer_name": "*lm_head*", "enable": True})
    config = make_layerwise_cfg(config)
    model, _, _, inputs = make_cpu_offloaded_model(tmp_path, num_hidden_layers=1)
    offloaded_layer = model.model.layers[0]

    assert isinstance(offloaded_layer._hf_hook, AlignDevicesHook)
    assert all(parameter.device.type == "meta" for parameter in offloaded_layer.parameters())

    mtq.quantize(model, config, lambda target: target(inputs))

    assert model.lm_head.input_quantizer.amax is not None


def test_sequential_checkpoint_resume_cpu_offloaded(tmp_path):
    """Resume from a partial checkpoint on a CPU-offloaded model matches a full run."""
    quant_cfg = mtq.NVFP4_AWQ_LITE_CFG
    num_layers = 3
    tiny_llama_dir, config, inputs = make_tiny_llama_and_inputs(tmp_path, num_layers)

    ckpt_dir = str(tmp_path / "seq_ckpt")
    seq_ckpt_cfg = make_layerwise_checkpoint_cfg(quant_cfg, ckpt_dir)

    # Full reference run with checkpointing
    with init_empty_weights():
        model_ref = AutoModelForCausalLM.from_config(config)
    device_map = {
        n: 0
        for n, m in model_ref.named_modules()
        if "layers" not in n or n.split("layers.")[-1].isdigit()
    }
    device_map["model.layers.0"] = "cpu"
    model_ref = load_checkpoint_and_dispatch(model_ref, tiny_llama_dir, device_map=device_map)
    mtq.quantize(model_ref, seq_ckpt_cfg, lambda model: model(inputs))
    output_ref = model_ref(inputs)

    # Simulate crash after layer 0 by truncating the manifest and removing later layers
    last_completed_layer = 0
    manifest_path = os.path.join(ckpt_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump({"last_completed_layer": last_completed_layer, "num_layers": num_layers}, f)
    for i in range(last_completed_layer + 1, num_layers):
        d = _layer_dir(ckpt_dir, i)
        if os.path.isdir(d):
            shutil.rmtree(d)

    # Resume from a fresh CPU-offloaded model
    with init_empty_weights():
        model_resumed = AutoModelForCausalLM.from_config(config)
    device_map = {
        n: 0
        for n, m in model_resumed.named_modules()
        if "layers" not in n or n.split("layers.")[-1].isdigit()
    }
    device_map["model.layers.0"] = "cpu"
    model_resumed = load_checkpoint_and_dispatch(
        model_resumed, tiny_llama_dir, device_map=device_map
    )
    mtq.quantize(model_resumed, seq_ckpt_cfg, lambda model: model(inputs))
    output_resumed = model_resumed(inputs)

    assert torch.allclose(output_ref.logits, output_resumed.logits), (
        "Resumed checkpoint should produce identical output to full run"
    )


def test_sequential_checkpoint_resume_multi_offload(tmp_path):
    """Resume with multiple layers offloaded exercises per-layer device resolution."""
    num_layers = 3
    tiny_llama_dir, config, inputs = make_tiny_llama_and_inputs(tmp_path, num_layers)

    ckpt_dir = str(tmp_path / "seq_ckpt")
    seq_ckpt_cfg = make_layerwise_checkpoint_cfg(mtq.INT4_AWQ_CFG, ckpt_dir)

    def _make_multi_offload_model():
        with init_empty_weights():
            m = AutoModelForCausalLM.from_config(config)
        dmap = {
            n: 0
            for n, mod in m.named_modules()
            if "layers" not in n or n.split("layers.")[-1].isdigit()
        }
        dmap["model.layers.0"] = "cpu"
        dmap["model.layers.1"] = "cpu"
        return load_checkpoint_and_dispatch(m, tiny_llama_dir, device_map=dmap)

    # Full reference run
    model_ref = _make_multi_offload_model()
    mtq.quantize(model_ref, seq_ckpt_cfg, lambda model: model(inputs))
    output_ref = model_ref(inputs)

    # Simulate crash after layer 0
    last_completed_layer = 0
    manifest_path = os.path.join(ckpt_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump({"last_completed_layer": last_completed_layer, "num_layers": num_layers}, f)
    for i in range(last_completed_layer + 1, num_layers):
        d = _layer_dir(ckpt_dir, i)
        if os.path.isdir(d):
            shutil.rmtree(d)

    # Resume from fresh model with same offload layout
    model_resumed = _make_multi_offload_model()
    mtq.quantize(model_resumed, seq_ckpt_cfg, lambda model: model(inputs))
    output_resumed = model_resumed(inputs)

    assert torch.allclose(output_ref.logits, output_resumed.logits), (
        "Resumed checkpoint with multi-offload should match full run"
    )


def _make_gptq_sequential_cfg(base_cfg):
    """Create a sequential GPTQ config from a base quantization config."""
    cfg = copy.deepcopy(base_cfg)
    cfg["algorithm"] = {"method": "gptq", "layerwise": {"enable": True}}
    return cfg


def _make_gptq_sequential_checkpoint_cfg(base_cfg, checkpoint_dir):
    """Create a sequential GPTQ config with checkpoint dir."""
    cfg = _make_gptq_sequential_cfg(base_cfg)
    cfg["algorithm"]["layerwise"]["checkpoint_dir"] = checkpoint_dir
    return cfg


@pytest.mark.parametrize("use_checkpoint", [False, True], ids=["no_ckpt", "ckpt"])
def test_sequential_gptq_cpu_offloaded(tmp_path, use_checkpoint):
    """Sequential GPTQ (weight-modifying) on CPU-offloaded model matches GPU-only reference."""
    num_layers = 3
    tiny_llama_dir, config, inputs = make_tiny_llama_and_inputs(tmp_path, num_layers)

    if use_checkpoint:
        ckpt_dir = str(tmp_path / "gptq_ckpt")
        seq_cfg = _make_gptq_sequential_checkpoint_cfg(mtq.NVFP4_AWQ_LITE_CFG, ckpt_dir)
    else:
        seq_cfg = _make_gptq_sequential_cfg(mtq.NVFP4_AWQ_LITE_CFG)

    # Reference: GPU-only model
    ref_cfg = _make_gptq_sequential_cfg(mtq.NVFP4_AWQ_LITE_CFG)
    model_ref = AutoModelForCausalLM.from_pretrained(
        tiny_llama_dir, torch_dtype=config.torch_dtype
    ).cuda()
    mtq.quantize(model_ref, ref_cfg, lambda model: model(inputs))
    output_ref = model_ref(inputs)

    # Test: CPU-offloaded model
    model, _, _, _ = make_cpu_offloaded_model(tmp_path / "offloaded", num_hidden_layers=num_layers)
    mtq.quantize(model, seq_cfg, lambda model: model(inputs))
    output_test = model(inputs)

    for name, module in model.named_modules():
        if is_quantized_linear(module):
            with enable_weight_access_and_writeback(module, model):
                assert torch.allclose(module.weight, model_ref.get_submodule(name).weight), (
                    f"Weight mismatch at {name}"
                )

    assert torch.allclose(output_ref.logits, output_test.logits)


def test_sequential_gptq_checkpoint_resume_cpu_offloaded(tmp_path):
    """GPTQ checkpoint resume with CPU offloading restores modified weights correctly."""
    num_layers = 3
    tiny_llama_dir, config, inputs = make_tiny_llama_and_inputs(tmp_path, num_layers)

    ckpt_dir = str(tmp_path / "gptq_ckpt")
    seq_ckpt_cfg = _make_gptq_sequential_checkpoint_cfg(mtq.NVFP4_AWQ_LITE_CFG, ckpt_dir)

    # Full reference run with checkpointing
    with init_empty_weights():
        model_ref = AutoModelForCausalLM.from_config(config)
    device_map = {
        n: 0
        for n, m in model_ref.named_modules()
        if "layers" not in n or n.split("layers.")[-1].isdigit()
    }
    device_map["model.layers.0"] = "cpu"
    model_ref = load_checkpoint_and_dispatch(model_ref, tiny_llama_dir, device_map=device_map)
    mtq.quantize(model_ref, seq_ckpt_cfg, lambda model: model(inputs))
    output_ref = model_ref(inputs)

    # Simulate crash after layer 0
    last_completed_layer = 0
    manifest_path = os.path.join(ckpt_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump({"last_completed_layer": last_completed_layer, "num_layers": num_layers}, f)
    for i in range(last_completed_layer + 1, num_layers):
        d = _layer_dir(ckpt_dir, i)
        if os.path.isdir(d):
            shutil.rmtree(d)

    # Resume from fresh CPU-offloaded model
    with init_empty_weights():
        model_resumed = AutoModelForCausalLM.from_config(config)
    device_map = {
        n: 0
        for n, m in model_resumed.named_modules()
        if "layers" not in n or n.split("layers.")[-1].isdigit()
    }
    device_map["model.layers.0"] = "cpu"
    model_resumed = load_checkpoint_and_dispatch(
        model_resumed, tiny_llama_dir, device_map=device_map
    )
    mtq.quantize(model_resumed, seq_ckpt_cfg, lambda model: model(inputs))
    output_resumed = model_resumed(inputs)

    assert torch.allclose(output_ref.logits, output_resumed.logits), (
        "GPTQ resumed checkpoint should produce identical output to full run"
    )


class _TupleReturningBlock(torch.nn.Module):
    """Decoder layer that returns a tuple, mimicking HuggingFace decoder layers."""

    def __init__(self, dim=16):
        super().__init__()
        self.linear = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x, **kwargs):
        return (self.linear(x), None)


class _TupleUnpackingModel(torch.nn.Module):
    """Parent model that unpacks layer outputs as tuples."""

    def __init__(self, n_layers=4, dim=16):
        super().__init__()
        self.layers = torch.nn.ModuleList([_TupleReturningBlock(dim) for _ in range(n_layers)])

    def forward(self, x):
        for layer in self.layers:
            x, _ = layer(x)
        return x


def test_skip_dummy_has_no_hf_hook(monkeypatch):
    """Dummies must not carry _hf_hook from the original layer."""
    monkeypatch.setattr(
        LayerActivationCollector,
        "_decoder_layer_support",
        [(lambda m: hasattr(m, "layers"), lambda m: m.layers)],
    )

    model = _TupleUnpackingModel(n_layers=4, dim=16)
    data = [torch.randn(2, 16)]

    for layer in model.layers:
        hook = AlignDevicesHook(execution_device=torch.device("cpu"))
        add_hook_to_module(layer, hook)

    def forward_loop(m):
        for d in data:
            m(d)

    collector = LayerActivationCollector(model)
    collector._patch_all_layers()
    try:
        for i, layer in enumerate(list(model.layers)):
            run_layer_context = (
                persistent_materialization(model.layers[i - 1]) if i > 0 else nullcontext()
            )
            with run_layer_context:
                collector.get_input_activations(layer, forward_loop)

        for i in range(2):
            dummy = model.layers[i]
            assert isinstance(dummy, _SkipLayer)
            assert not hasattr(dummy, "_hf_hook"), f"Dummy at {i} should not have _hf_hook"
    finally:
        collector._unpatch_all_layers()


def _assert_persistent_materialization_bypasses_top_hook(layer):
    assert hasattr(layer, "_hf_hook")
    original_old_forward = layer._old_forward

    def sentinel_forward(*args, **kwargs):
        return "unhooked"

    layer._old_forward = sentinel_forward
    try:
        with persistent_materialization(layer):
            assert layer.forward is sentinel_forward
            assert layer("unused") == "unhooked"

        assert layer.forward is not sentinel_forward
    finally:
        layer._old_forward = original_old_forward


def test_persistent_materialization_cpu_offloaded(tmp_path):
    """persistent_materialization keeps CPU-offloaded weights on GPU and writes back modifications."""
    model, config, _, inputs = make_cpu_offloaded_model(tmp_path)
    offloaded_layer = model.model.layers[0]

    # Verify offloaded (meta device)
    assert all(p.device.type == "meta" for p in offloaded_layer.parameters())

    _assert_persistent_materialization_bypasses_top_hook(offloaded_layer)

    # Save reference weight
    linear = None
    with enable_weight_access_and_writeback(offloaded_layer, model):
        linear = next(m for m in offloaded_layer.modules() if isinstance(m, nn.Linear))
        ref_weight = linear.weight.clone()

    with persistent_materialization(offloaded_layer):
        # Params materialized on GPU
        assert all(
            p.device.type == "cuda" for p in offloaded_layer.parameters() if p.device.type != "meta"
        )

        # Run multiple forward passes (hooks don't re-offload)
        for _ in range(3):
            model(inputs)

        # Modify a weight
        linear.weight.data.add_(1.0)

        # Verify hooks have offload=False during context
        for mod in offloaded_layer.modules():
            if hasattr(mod, "_hf_hook"):
                hook = mod._hf_hook
                if isinstance(hook, AlignDevicesHook):
                    assert not hook.offload

    # After context: back to meta device (offloaded)
    assert all(p.device.type == "meta" for p in offloaded_layer.parameters())

    # Verify weight modification persisted through writeback
    with enable_weight_access_and_writeback(offloaded_layer, model):
        assert torch.allclose(linear.weight, ref_weight + 1.0)


def _make_disk_offload_device_map(model):
    """Build a device_map with layer 0 on disk, everything else on GPU 0.

    Ancestor modules (``""`` and ``"model"``) are excluded so that
    ``dispatch_model`` does not attach a ``place_submodules=True`` hook that
    would try to move disk-offloaded meta tensors to GPU (which fails because
    no ``value`` is available — unlike CPU offload where weights are on CPU and
    can be moved directly).
    """
    device_map = {
        n: 0
        for n, m in model.named_modules()
        if n not in ("", "model") and ("layers" not in n or n.split("layers.")[-1].isdigit())
    }
    device_map["model.layers.0"] = "disk"
    return device_map


def _make_disk_offloaded_model(tmp_path, num_hidden_layers=3):
    """Create a tiny LLaMA model with layer 0 offloaded to disk via accelerate."""
    tiny_llama_dir = create_tiny_llama_dir(tmp_path, num_hidden_layers=num_hidden_layers)
    config = AutoConfig.from_pretrained(tiny_llama_dir)

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)

    device_map = _make_disk_offload_device_map(model)
    offload_dir = str(tmp_path / "offload")
    model = load_checkpoint_and_dispatch(
        model, tiny_llama_dir, device_map=device_map, offload_folder=offload_dir
    )
    inputs = torch.randint(0, config.vocab_size, (1, 4)).cuda()
    return model, config, tiny_llama_dir, inputs


def test_disk_offloaded_tinyllama(tmp_path):
    quant_cfg = mtq.NVFP4_AWQ_LITE_CFG
    tiny_llama_dir = create_tiny_llama_dir(tmp_path, num_hidden_layers=2)

    config = AutoConfig.from_pretrained(tiny_llama_dir)

    model_ref = AutoModelForCausalLM.from_pretrained(
        tiny_llama_dir, torch_dtype=config.torch_dtype
    ).cuda()
    inputs = torch.randint(0, model_ref.config.vocab_size, (1, 4)).cuda()

    mtq.quantize(model_ref, quant_cfg, lambda model: model(inputs))
    output_ref = model_ref(inputs)

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)

    device_map = _make_disk_offload_device_map(model)
    offload_dir = str(tmp_path / "offload")
    model = load_checkpoint_and_dispatch(
        model, tiny_llama_dir, device_map=device_map, offload_folder=offload_dir
    )

    assert all(p.device == torch.device("meta") for p in model.model.layers[0].parameters())

    mtq.quantize(model, quant_cfg, lambda model: model(inputs))
    output_test = model(inputs)

    for name, module in model.named_modules():
        if is_quantized_linear(module):
            with enable_weight_access_and_writeback(module, model):
                assert torch.allclose(module.weight, model_ref.get_submodule(name).weight)

    assert torch.allclose(output_ref.logits, output_test.logits)


def test_persistent_materialization_disk_offloaded(tmp_path):
    """persistent_materialization keeps disk-offloaded weights on GPU and writes back modifications."""
    model, config, _, inputs = _make_disk_offloaded_model(tmp_path)
    offloaded_layer = model.model.layers[0]

    # Verify offloaded (meta device)
    assert all(p.device.type == "meta" for p in offloaded_layer.parameters())

    _assert_persistent_materialization_bypasses_top_hook(offloaded_layer)

    # Save reference weight
    linear = None
    with enable_weight_access_and_writeback(offloaded_layer, model):
        linear = next(m for m in offloaded_layer.modules() if isinstance(m, nn.Linear))
        ref_weight = linear.weight.clone()

    with persistent_materialization(offloaded_layer):
        # Params materialized on GPU
        assert all(
            p.device.type == "cuda" for p in offloaded_layer.parameters() if p.device.type != "meta"
        )

        # Run multiple forward passes (hooks don't re-offload)
        for _ in range(3):
            model(inputs)

        # Modify a weight
        linear.weight.data.add_(1.0)

        # Verify hooks have offload=False during context
        for mod in offloaded_layer.modules():
            if hasattr(mod, "_hf_hook"):
                hook = mod._hf_hook
                if isinstance(hook, AlignDevicesHook):
                    assert not hook.offload

    # After context: back to meta device (offloaded)
    assert all(p.device.type == "meta" for p in offloaded_layer.parameters())

    # Verify weight modification persisted through writeback
    with enable_weight_access_and_writeback(offloaded_layer, model):
        assert torch.allclose(linear.weight, ref_weight + 1.0)


@pytest.mark.parametrize("use_checkpoint", [False, True], ids=["no_ckpt", "ckpt"])
def test_layerwise_calibrate_disk_offloaded(tmp_path, use_checkpoint):
    """Layerwise calibration on disk-offloaded model matches GPU-only reference."""
    quant_cfg = mtq.NVFP4_AWQ_LITE_CFG
    num_layers = 3
    tiny_llama_dir, config, inputs = make_tiny_llama_and_inputs(tmp_path, num_layers)

    if use_checkpoint:
        ckpt_dir = str(tmp_path / "seq_ckpt")
        seq_cfg = make_layerwise_checkpoint_cfg(quant_cfg, ckpt_dir)
    else:
        seq_cfg = make_layerwise_cfg(quant_cfg)

    # Reference: GPU-only model with layerwise calibration
    ref_cfg = make_layerwise_cfg(quant_cfg)
    model_ref = AutoModelForCausalLM.from_pretrained(
        tiny_llama_dir, torch_dtype=config.torch_dtype
    ).cuda()
    mtq.quantize(model_ref, ref_cfg, lambda model: model(inputs))
    output_ref = model_ref(inputs)

    # Test: disk-offloaded model
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
    device_map = _make_disk_offload_device_map(model)
    offload_dir = str(tmp_path / "offload")
    model = load_checkpoint_and_dispatch(
        model, tiny_llama_dir, device_map=device_map, offload_folder=offload_dir
    )

    mtq.quantize(model, seq_cfg, lambda model: model(inputs))
    output_test = model(inputs)

    for name, module in model.named_modules():
        if is_quantized_linear(module):
            with enable_weight_access_and_writeback(module, model):
                assert torch.allclose(module.weight, model_ref.get_submodule(name).weight), (
                    f"Weight mismatch at {name}"
                )

    assert torch.allclose(output_ref.logits, output_test.logits)


def test_failed_composite_cleanup_releases_onloaded_weights(monkeypatch):
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    for owner in model:
        add_hook_to_module(
            owner,
            AlignDevicesHook(
                execution_device="cuda:0", offload=True, weights_map=dict(owner.state_dict())
            ),
        )
    native_set = accelerate_hooks.set_module_tensor_to_device

    def fail_offload(module, name, device, *args, **kwargs):
        # model[0] still offloads successfully; only its sibling fails native cleanup.
        if module is model[1] and name == "weight" and device == "meta":
            raise RuntimeError("native cleanup failed")
        return native_set(module, name, device, *args, **kwargs)

    monkeypatch.setattr(accelerate_hooks, "set_module_tensor_to_device", fail_offload)
    with (
        pytest.raises(RuntimeError, match="native cleanup failed") as error,
        enable_weight_access_and_writeback(model, model),
        torch.no_grad(),
    ):
        onloaded = weakref.ref(model[0].weight)
        assert model[0].weight.is_cuda
        model[0].weight.add_(1)
    monkeypatch.undo()
    # The retained exception must not pin the sibling's onloaded CUDA parameter.
    assert error.value is not None and model[0].weight.is_meta
    gc.collect()
    assert onloaded() is None


@pytest.mark.parametrize(
    "failure_stage",
    ["body", "cleanup", "carry_cleanup", "rebind", "transpose_rebind", "double_rebind"],
)
def test_offloaded_quantizer_releases_carried_state_on_failure(failure_stage, monkeypatch):
    owner = nn.Linear(4, 4, bias=False)
    mtq.replace_quant_module(owner)
    quantizer = owner.input_quantizer
    quantizer.pre_quant_scale = torch.ones(4)
    rebind = failure_stage.endswith("rebind")
    original_stat = (
        torch.tensor(2.0).expand(2)
        if failure_stage == "carry_cleanup"
        else torch.tensor([[2.0, 3.0], [4.0, 5.0]])
        if failure_stage == "transpose_rebind"
        else torch.tensor(2.0)
    )
    expected_stat = (
        original_stat.t().clone()
        if failure_stage == "transpose_rebind"
        else torch.full_like(original_stat, 4.0 if rebind else 2.0)
    )
    quantizer._calibrator._calib_amax = original_stat
    hook = AlignDevicesHook(
        execution_device="cuda:0", offload=True, weights_map=dict(owner.state_dict())
    )
    add_hook_to_module(owner, hook)
    native_set = accelerate_hooks.set_module_tensor_to_device
    failed = False

    def fail_offload(module, name, device, *args, **kwargs):
        nonlocal failed
        if module is owner and name == "weight" and device == "meta" and not failed:
            failed = True
            raise RuntimeError("native cleanup failed")
        return native_set(module, name, device, *args, **kwargs)

    failure = (
        nullcontext()
        if rebind
        else pytest.raises(
            RuntimeError,
            match="single memory location" if failure_stage == "carry_cleanup" else "failed",
        )
    )
    gc.collect()
    allocated = torch.cuda.memory_allocated()
    with (
        failure as error,
        enable_weight_access_and_writeback(owner, owner),
        torch.no_grad(),
    ):
        assert quantizer.pre_quant_scale.is_cuda
        assert quantizer._calibrator._calib_amax.is_cuda
        quantizer.pre_quant_scale.add_(1)
        quantizer._quantizer_cache = {"derived": torch.ones(4, device="cuda")}
        if failure_stage == "body":
            quantizer._calibrator._calib_amax = quantizer._calibrator._calib_amax + 1
            raise RuntimeError("body failed")
        if rebind:
            quantizer.pre_quant_scale.data = torch.full((4,), 3.0)
            # A CUDA rebinding keeps ``_version``; the carried master must still be updated.
            stat = quantizer._calibrator._calib_amax
            if failure_stage == "transpose_rebind":
                # Same storage, offset, shape and dtype; only the stride changes.
                stat.data = stat.t()
            elif failure_stage == "double_rebind":
                # The second result can land on the address freed by the first rebinding.
                stat.data = stat + 1
                stat.data = stat + 1
            else:
                stat.data = torch.tensor(4.0, device="cuda")
        else:
            quantizer._calibrator._calib_amax.add_(1)
            if failure_stage == "cleanup":
                monkeypatch.setattr(accelerate_hooks, "set_module_tensor_to_device", fail_offload)
    assert owner.weight.is_meta and hook.offload
    assert quantizer.pre_quant_scale.device.type == "cpu"
    # Earlier successful copy-backs remain caller-owned if a later statistic fails.
    scale = 3.0 if rebind else 2.0 if failure_stage == "carry_cleanup" else 1.0
    torch.testing.assert_close(quantizer.pre_quant_scale, torch.full((4,), scale))
    assert quantizer._calibrator._calib_amax is original_stat
    assert original_stat.device.type == "cpu"
    torch.testing.assert_close(original_stat, expected_stat, rtol=0, atol=0)
    assert quantizer._quantizer_cache is None
    # A retained error must not pin onloaded CUDA storage, including carried views. A native
    # offload failure is excluded: Accelerate's own raising frame still holds the weight.
    gc.collect()
    assert error is None or error.value is not None
    if failure_stage != "cleanup":
        assert torch.cuda.memory_allocated() == allocated
    with enable_weight_access_and_writeback(owner, owner):
        assert owner.weight.is_cuda


def test_offloaded_experts_release_the_quantizers_export_detaches():
    """Fused-expert export replaces the per-expert weight quantizers inside the offload window.

    Their onloaded amax and calibrator state must still leave the GPU when the window closes:
    whatever still references them (the streaming export's module-name map) would otherwise keep
    one layer of NVFP4 static amaxes on the GPU per exported layer.
    """
    torch.manual_seed(0)
    model = ToyMoE().cuda()
    inputs = torch.randn(8, TOY_MOE_HIDDEN, device="cuda")
    try:
        mtq.quantize(model, NVFP4_WEIGHT_MSE_FP8_SWEEP_CFG, lambda m: m(inputs))
    finally:
        QuantModuleRegistry.unregister(ToyFusedExperts)
    experts = model.mlp.experts
    detached = [*experts.gate_up_proj_weight_quantizers, *experts.down_proj_weight_quantizers]

    def state():
        for quantizer in detached:
            yield from quantizer._buffers.values()
            yield from vars(quantizer._calibrator).values()

    # Where an offloaded calibration leaves it: model.cpu() does not move calibrator attributes.
    model.cpu()
    for quantizer in detached:
        calibrator = vars(quantizer._calibrator)
        for name, tensor in calibrator.items():
            if isinstance(tensor, torch.Tensor):
                calibrator[name] = tensor.cpu()
    add_hook_to_module(
        experts,
        AlignDevicesHook(
            execution_device="cuda:0", offload=True, weights_map=dict(experts.state_dict())
        ),
    )

    with (
        enable_weight_access_and_writeback(experts, model, writeback=False),
        _release_exported_tensors(experts),
    ):
        assert all(quantizer._amax.is_cuda for quantizer in detached)
        _export_fused_experts(experts, torch.bfloat16)
    assert not hasattr(experts, "gate_up_proj_weight_quantizers")

    tensors = [tensor for tensor in state() if isinstance(tensor, torch.Tensor)]
    assert tensors
    assert [tensor.shape for tensor in tensors if tensor.is_cuda] == []
