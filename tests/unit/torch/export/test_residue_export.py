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

import json
from copy import deepcopy

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file

import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint, export_speculative_decoding
from modelopt.torch.export.registry import ExportContext
from modelopt.torch.export.residue_export import (
    collect_residue_export_metadata,
    export_residue_weight,
)
from modelopt.torch.export.unified_export_hf import (
    _dispatch_export_handler,
    _export_quantized_weight,
    _process_quantized_modules,
    pack_quantized_weights,
)
from modelopt.torch.quantization.qtensor import NVFP4QTensor


def _tiny_llama(**kwargs):
    # The shared model factory skips when Transformers is absent.
    from _test_utils.torch.transformers_models import get_tiny_llama

    return get_tiny_llama(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=64,
        tie_word_embeddings=False,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("invalid", "error", "match"),
    [
        ("indices", ValueError, "channels must be sorted, unique and in range"),
        ("pre_scale", NotImplementedError, "Fuse pre_quant_scale"),
        ("rotate", NotImplementedError, "requires paired dynamic NVFP4 or MXFP4"),
        ("no_quant", NotImplementedError, "requires paired dynamic NVFP4 or MXFP4"),
        ("bias", NotImplementedError, "requires paired dynamic NVFP4 or MXFP4"),
        ("weight_shape", ValueError, "weight dimensions do not match"),
        ("modelopt_state", ValueError, "Save a residue ModelOpt checkpoint separately"),
    ],
)
def test_residue_export_rejects_invalid_state_before_writing(tmp_path, invalid, error, match):
    config = deepcopy(mtq.MXFP4_DEFAULT_CFG)
    config["algorithm"] = {"method": "residue_max", "residue_ratio": 1.0}
    model = mtq.quantize(nn.Linear(128, 32), config, lambda m: m(torch.ones(2, 128)))
    if invalid == "indices":
        model.input_quantizer._salient_indices = torch.arange(127, -1, -1)
    elif invalid == "pre_scale":
        model.input_quantizer.pre_quant_scale = torch.ones(128)
    elif invalid == "rotate":
        model.weight_quantizer._rotate = True
    elif invalid == "no_quant":
        model.input_quantizer.disable_quant()
    elif invalid == "bias":
        model.input_quantizer._bias = {-1: None, "type": "dynamic"}
    elif invalid == "weight_shape":
        model.weight = nn.Parameter(torch.cat([model.weight, model.weight], dim=-1))
    before = deepcopy(model.state_dict())
    parameter = model.weight
    target = tmp_path / "checkpoint"
    with pytest.raises(error, match=match):
        # Export drops the residue indices, so a ModelOpt state saved with it could not restore.
        export_hf_checkpoint(
            model, export_dir=target, save_modelopt_state=invalid == "modelopt_state"
        )
    assert not target.exists()
    assert model.weight is parameter
    assert model.state_dict().keys() == before.keys()
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("stale_location", "export_residue"),
    [("destination", False), ("source", False), ("source", True)],
)
def test_export_owns_residue_metadata(tmp_path, stale_location, export_residue):
    """Only the current export should generate residue metadata."""
    target = tmp_path / "checkpoint"
    config = deepcopy(mtq.MXFP4_DEFAULT_CFG)
    config["algorithm"] = {"method": "residue_max", "residue_ratio": 0.25}
    tokens = torch.randint(0, 64, (2, 8))
    residue = mtq.quantize(_tiny_llama(num_hidden_layers=1), config, lambda m: m(tokens))
    export_hf_checkpoint(residue, export_dir=target)
    metadata = target / "residue_kernel_metadata.json"
    assert metadata.exists()

    next_config = deepcopy(mtq.MXFP4_DEFAULT_CFG)
    if export_residue:
        next_config["algorithm"] = {"method": "residue_max", "residue_ratio": 0.5}
    next_model = mtq.quantize(_tiny_llama(num_hidden_layers=1), next_config, lambda m: m(tokens))
    if stale_location == "source":
        # Exercise the final auxiliary-file copy with a fresh output directory.
        source = tmp_path / "source"
        source.mkdir()
        (source / "README.md").write_text("Source checkpoint", encoding="utf-8")
        (source / metadata.name).write_bytes(metadata.read_bytes())
        next_model.config._name_or_path = str(source)
        target = tmp_path / "next_checkpoint"
    if export_residue:
        quantizer = next_model.model.layers[0].self_attn.q_proj.input_quantizer
        expected_indices = quantizer._salient_indices.tolist()

    export_hf_checkpoint(next_model, export_dir=target)

    if stale_location == "source":
        assert (target / "README.md").is_file()
        assert (source / metadata.name).read_bytes() == metadata.read_bytes()
    exported_metadata = target / metadata.name
    if export_residue:
        layer = json.loads(exported_metadata.read_text(encoding="utf-8"))["layers"][
            "model.layers.0.self_attn.q_proj"
        ]
        assert layer["salient_indices"] == expected_indices
        assert layer["num_salient"] == 64
    else:
        assert not exported_metadata.exists()


def test_export_residue_calibrated_language_submodel(tmp_path):
    # The shared VLM fixture skips when Transformers is absent.
    from _test_utils.torch.transformers_models import get_tiny_qwen3vl

    model = get_tiny_qwen3vl(
        hidden_size=128,
        intermediate_size=256,
        head_dim=32,
        num_hidden_layers=1,
        rope_parameters={"rope_type": "default", "mrope_section": [4, 6, 6]},
    )
    config = deepcopy(mtq.MXFP4_DEFAULT_CFG)
    config["algorithm"] = {"method": "residue_max", "residue_ratio": 0.25}
    inputs = torch.arange(8).unsqueeze(0)
    language_model = model.model.language_model
    mtq.quantize(language_model, config, lambda m: m(input_ids=inputs))
    attention = language_model.layers[0].self_attn
    projections = ("q_proj", "k_proj", "v_proj")
    relative_group = tuple(f"layers.0.self_attn.{name}" for name in projections)
    assert attention.q_proj._residue_group == relative_group

    quantizer = attention.k_proj.input_quantizer
    original = quantizer._salient_indices
    quantizer._salient_indices = ((original // 8 * 8) + (original % 8 + 1) % 8).sort().values
    invalid_dir = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Incompatible declared residue input group"):
        export_hf_checkpoint(model, export_dir=invalid_dir)
    assert not invalid_dir.exists()
    quantizer._salient_indices = original

    export_dir = tmp_path / "checkpoint"
    export_hf_checkpoint(model, export_dir=export_dir)
    metadata = json.loads((export_dir / "residue_kernel_metadata.json").read_text())
    for relative_name in relative_group:
        assert metadata["layers"][f"model.language_model.{relative_name}"]["salient_indices"] == (
            original.tolist()
        )
        assert relative_name not in metadata["layers"]


@pytest.mark.parametrize("ordinary_sibling", [False, True])
def test_residue_export_preserves_independent_projection_channels(ordinary_sibling):
    config = deepcopy(mtq.MXFP4_DEFAULT_CFG)
    config["algorithm"] = {"method": "residue_max", "residue_ratio": 0.25}
    linear = mtq.quantize(nn.Linear(128, 32), config, lambda m: m(torch.ones(2, 128)))
    model = nn.ModuleDict({name: deepcopy(linear) for name in ("q_proj", "k_proj", "v_proj")})
    indices = model["v_proj"].input_quantizer._salient_indices
    model["v_proj"].input_quantizer._salient_indices = (
        (indices // 8 * 8 + (indices % 8 + 1) % 8).sort().values
    )
    if ordinary_sibling:
        model["k_proj"] = nn.Linear(128, 32)
    names = ["q_proj", "v_proj"] if ordinary_sibling else list(model)
    selected = {name: model[name].input_quantizer._salient_indices.tolist() for name in names}
    expected = {name: export_residue_weight(model[name], torch.bfloat16) for name in names}
    metadata = collect_residue_export_metadata(model)
    assert set(metadata["layers"]) == set(names)
    _process_quantized_modules(model, torch.bfloat16, allow_residue=True)
    tensors = model.state_dict()
    for name in names:
        assert metadata["layers"][name]["salient_indices"] == selected[name]
        for key, value in expected[name].items():
            torch.testing.assert_close(tensors[f"{name}.{key}"], value, rtol=0, atol=0)


@pytest.mark.parametrize("ratio", [0.25, 1.0])
def test_residue_handler_preserves_packed_tensors(ratio):
    config = deepcopy(mtq.MXFP4_DEFAULT_CFG)
    config["algorithm"] = {"method": "residue_max", "residue_ratio": ratio}
    model = mtq.quantize(nn.Linear(128, 32), config, lambda m: m(torch.ones(2, 128)))
    expected = export_residue_weight(model, torch.bfloat16)
    parameter = model.weight
    with pytest.raises(NotImplementedError, match="Residue weights require layout metadata"):
        _export_quantized_weight(model, torch.bfloat16)
    assert model.weight is parameter

    _dispatch_export_handler("linear", model, ExportContext(model, torch.bfloat16))
    for name, tensor in expected.items():
        torch.testing.assert_close(getattr(model, name), tensor, rtol=0, atol=0)
    assert model.weight.dtype == torch.uint8
    assert not model.weight.requires_grad
    assert not any("salient_indices" in name for name in model.state_dict())


@pytest.mark.parametrize("ratio", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("weight_value", [0.0, 0.5])
def test_residue_nvfp4_export_scales(ratio, weight_value):
    """Export zero weights finitely while preserving nonzero scales and live state."""
    config = deepcopy(mtq.NVFP4_DEFAULT_CFG)
    config["algorithm"] = {"method": "residue_max", "residue_ratio": ratio}
    model = nn.Linear(128, 32, bias=False)
    with torch.no_grad():
        model.weight.fill_(weight_value)
    model = mtq.quantize(model, config, lambda m: m(torch.ones(2, 128)))
    before = deepcopy(model.state_dict())
    parameter = model.weight
    packed = export_residue_weight(model, torch.float32)
    for name in ("weight_scale", "weight_scale_2"):
        assert torch.isfinite(packed[name].float()).all()
        assert (packed[name].float() > 0).all()
    expected_amax = model.weight_quantizer.maxbound if weight_value == 0 else weight_value
    torch.testing.assert_close(packed["weight_scale_2"], torch.tensor(expected_amax / (6 * 448)))
    shape = (32, packed["weight"].shape[-1] * 2)
    restored = NVFP4QTensor(shape, torch.float32, packed["weight"]).dequantize(
        scale=packed["weight_scale"], double_scale=packed["weight_scale_2"], block_sizes={-1: 16}
    )
    torch.testing.assert_close(restored, torch.full(shape, weight_value))
    assert model.weight is parameter
    assert model.state_dict().keys() == before.keys()
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)


def test_speculative_export_rejects_dflash_residue(tmp_path):
    # DFlash is an optional Transformers integration.
    pytest.importorskip("transformers")
    from _test_utils.torch.speculative.dflash import get_dflash_config

    import modelopt.torch.speculative as mtsp

    model = _tiny_llama(num_hidden_layers=4)
    mtsp.convert(model, [("dflash", get_dflash_config())])
    draft_linear = model.dflash_module.fc
    inputs = torch.ones(2, draft_linear.in_features, dtype=draft_linear.weight.dtype)
    config = deepcopy(mtq.MXFP4_DEFAULT_CFG)
    config["quant_cfg"] = [
        {"quantizer_name": "*", "enable": False},
        *(
            {**entry, "quantizer_name": f"dflash_module.fc.{entry['quantizer_name'][1:]}"}
            for entry in config["quant_cfg"]
            if entry["quantizer_name"] in ("*weight_quantizer", "*input_quantizer")
        ),
    ]
    config["algorithm"] = {"method": "residue_max", "residue_ratio": 0.5}
    mtq.quantize(model, config, lambda m: m.dflash_module.fc(inputs))
    draft_linear = model.dflash_module.fc
    assert draft_linear.input_quantizer._salient_indices.numel() > 0
    parameter = draft_linear.weight
    export_dir = tmp_path / "draft"

    with pytest.raises(NotImplementedError, match="Residue weights require layout metadata"):
        export_speculative_decoding(model, export_dir=export_dir)
    with pytest.raises(NotImplementedError, match="Residue weights require layout metadata"):
        model.get_exporter().export(tmp_path / "direct_draft")
    with pytest.raises(NotImplementedError, match="Residue weights require layout metadata"):
        pack_quantized_weights(model, torch.bfloat16)

    assert not export_dir.exists()
    assert not (tmp_path / "direct_draft" / "model.safetensors").exists()
    assert draft_linear.weight is parameter
    assert draft_linear.weight.is_floating_point()


@pytest.mark.parametrize("field", ["weight", "weight_scale", "weight_scale_2", "input_scale", None])
def test_residue_export_extra_state_dict(tmp_path, field):
    config = deepcopy(mtq.NVFP4_DEFAULT_CFG)
    config["algorithm"] = {"method": "residue_max", "residue_ratio": 1.0}
    tokens = torch.arange(8).unsqueeze(0)
    model = mtq.quantize(_tiny_llama(num_hidden_layers=1), config, lambda m: m(tokens))
    layer = "model.layers.0.self_attn.q_proj"
    parameter = model.get_submodule(layer).weight
    target = tmp_path / "checkpoint"
    extra = torch.ones(1)
    if field is None:
        export_hf_checkpoint(model, export_dir=target, extra_state_dict={"extra": extra})
        assert (target / "residue_kernel_metadata.json").is_file()
        torch.testing.assert_close(load_file(target / "model.safetensors")["extra"], extra)
    else:
        key = f"{layer}.{field}"
        with pytest.raises(
            ValueError, match=rf"extra_state_dict cannot override residue tensor .*{field}"
        ):
            export_hf_checkpoint(model, export_dir=target, extra_state_dict={key: extra})
        assert not target.exists()
        assert model.get_submodule(layer).weight is parameter


@pytest.mark.parametrize(
    ("kind", "attribute"), [("activation", "input_quantizer"), ("weight", "weight_quantizer")]
)
@pytest.mark.parametrize("bad_amax", [-1.0, float("nan"), float("inf"), 1e-43])
def test_residue_export_checks_all_amaxes_before_packing(tmp_path, kind, attribute, bad_amax):
    config = deepcopy(mtq.NVFP4_DEFAULT_CFG)
    config["algorithm"] = {"method": "residue_max", "residue_ratio": 0.25}
    model = nn.Sequential(nn.Linear(128, 128), nn.Linear(128, 32))
    model = mtq.quantize(model, config, lambda m: m(torch.ones(2, 128)))
    getattr(model[1], attribute).amax = bad_amax
    parameters = [layer.weight for layer in model]
    target = tmp_path / "checkpoint"

    with pytest.raises(ValueError, match=f"Invalid NVFP4 residue {kind} amax"):
        export_hf_checkpoint(model, export_dir=target)

    assert not target.exists()
    for layer, parameter in zip(model, parameters):
        assert layer.weight is parameter
        assert layer.weight.is_floating_point()
