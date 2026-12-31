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
"""Unit coverage for the image checkpoint's NVFP4 scale inventory."""

import json
from types import SimpleNamespace

import pytest
import torch
from _test_utils.image_deploy_utils import _check_static_nvfp4, _validate_video_output
from safetensors.torch import save_file

_QUANT_CONFIG = {
    "quantization_config": {
        "quant_algo": "NVFP4",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {"dynamic": False},
                "input_activations": {"dynamic": False},
            }
        },
    }
}

_WEIGHT = "transformer_blocks.0.attn.to_q.weight"


def _make_component(snapshot, files, index=None, *, name="transformer"):
    """Write config.json plus the given safetensors files under snapshot/<name>."""
    component = snapshot / name
    component.mkdir(parents=True)
    (component / "config.json").write_text(json.dumps(_QUANT_CONFIG), encoding="utf-8")
    for filename, tensors in files.items():
        save_file(tensors, component / filename)
    if index is not None:
        (component / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index}), encoding="utf-8"
        )
    return component


def _valid_tensors(**scale_overrides):
    scales = {
        "weight_scale": torch.ones(4, 4).to(torch.float8_e4m3fn),
        "weight_scale_2": torch.ones(1),
        "input_scale": torch.ones(1),
    }
    scales.update(scale_overrides)
    return {
        _WEIGHT: torch.zeros(4, 32, dtype=torch.uint8),
        **{f"{_WEIGHT[:-7]}.{name}": value for name, value in scales.items()},
    }


def test_static_nvfp4_accepts_valid_scales(tmp_path):
    component = _make_component(
        tmp_path / "snapshot", {"diffusion_pytorch_model.safetensors": _valid_tensors()}
    )
    _check_static_nvfp4(component.parent, tmp_path)
    evidence = json.loads((tmp_path / "static-activation-scales.json").read_text())
    assert evidence["packed_modules"] == [_WEIGHT[: -len(".weight")]]
    assert not any(evidence["missing_scales"].values())
    assert not evidence["invalid_scales"]


@pytest.mark.parametrize(
    "bad_scale",
    [
        {"weight_scale": torch.full((4, 4), torch.nan).to(torch.float8_e4m3fn)},
        {"weight_scale": torch.ones(4, 1).to(torch.float8_e4m3fn)},  # too few blocks per output row
        {"weight_scale": torch.ones(4, 4, dtype=torch.int64)},  # block scales are F8_E4M3
        {"weight_scale_2": torch.ones(4)},  # global scale must be a single scalar
        {"weight_scale_2": torch.ones(1, dtype=torch.float16)},  # global scale is FP32
        {"input_scale": torch.zeros(1)},  # nonpositive
    ],
    ids=["nan", "wrong-block-count", "int-dtype", "non-scalar-global", "fp16-dtype", "zero"],
)
def test_static_nvfp4_rejects_invalid_scales(tmp_path, bad_scale):
    component = _make_component(
        tmp_path / "snapshot", {"model.safetensors": _valid_tensors(**bad_scale)}
    )
    with pytest.raises(AssertionError, match="invalid scales"):
        _check_static_nvfp4(component.parent, tmp_path)


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "unsharded"])
def test_static_nvfp4_ignores_unreferenced_shards(tmp_path, indexed):
    weights = (
        "model-00001-of-00002.safetensors" if indexed else "diffusion_pytorch_model.safetensors"
    )
    active = {_WEIGHT: torch.zeros(4, 32, dtype=torch.uint8)}
    scales_only = {name: value for name, value in _valid_tensors().items() if name != _WEIGHT}
    component = _make_component(
        tmp_path / "snapshot",
        {
            weights: active,
            "model-00002-of-00002.safetensors": scales_only,
        },
        index={_WEIGHT: weights} if indexed else None,
    )
    with pytest.raises(AssertionError, match="missing scales"):
        _check_static_nvfp4(component.parent, tmp_path)
    evidence = json.loads((tmp_path / "static-activation-scales.json").read_text())
    assert evidence["unreferenced_shards"] == ["model-00002-of-00002.safetensors"]


def test_static_nvfp4_indexed_shard_cannot_be_shadowed(tmp_path):
    """A scale duplicated into a second active shard must not hide the indexed copy."""
    indexed = _valid_tensors(weight_scale=torch.zeros(4, 4).to(torch.float8_e4m3fn))
    duplicate = {**_valid_tensors(), "extra.bias": torch.ones(2)}
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    component = _make_component(
        tmp_path / "snapshot",
        {first: indexed, second: duplicate},
        index={**dict.fromkeys(indexed, first), "extra.bias": second},
    )
    with pytest.raises(AssertionError, match="invalid scales"):
        _check_static_nvfp4(component.parent, tmp_path)


def test_static_fp8_accepts_valid_and_rejects_invalid_scales(tmp_path):
    fp8_quant = {
        "quantization_config": {
            "quant_algo": "FP8",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"dynamic": False},
                    "input_activations": {"dynamic": False},
                }
            },
        }
    }
    valid = {
        _WEIGHT: torch.zeros(4, 8).to(torch.float8_e4m3fn),
        f"{_WEIGHT[:-7]}.weight_scale": torch.tensor(1.0),
        f"{_WEIGHT[:-7]}.input_scale": torch.tensor(0.5),
    }
    ok_dir = tmp_path / "ok"
    comp = ok_dir / "snapshot/transformer"
    comp.mkdir(parents=True)
    (comp / "config.json").write_text(json.dumps(fp8_quant), encoding="utf-8")
    save_file(valid, comp / "diffusion_pytorch_model.safetensors")
    _check_static_nvfp4(comp.parent, ok_dir, expected_quant_algo="FP8")
    evidence = json.loads((ok_dir / "static-activation-scales.json").read_text())
    assert evidence["quant_algo"] == "FP8"
    assert evidence["packed_modules"] == [_WEIGHT[: -len(".weight")]]

    with pytest.raises(AssertionError, match="Expected published NVFP4"):
        _check_static_nvfp4(comp.parent, ok_dir)

    bad_dir = tmp_path / "bad"
    bad_comp = bad_dir / "snapshot/transformer"
    bad_comp.mkdir(parents=True)
    (bad_comp / "config.json").write_text(json.dumps(fp8_quant), encoding="utf-8")
    save_file(
        {**valid, f"{_WEIGHT[:-7]}.weight_scale": torch.ones(4)}, bad_comp / "model.safetensors"
    )
    with pytest.raises(AssertionError, match="invalid scales"):
        _check_static_nvfp4(bad_comp.parent, bad_dir, expected_quant_algo="FP8")


def test_static_scales_validates_dual_transformer_components(tmp_path):
    snap = tmp_path / "ok/snapshot"
    _make_component(snap, {"diffusion_pytorch_model.safetensors": _valid_tensors()})
    _make_component(
        snap, {"diffusion_pytorch_model.safetensors": _valid_tensors()}, name="transformer_2"
    )
    (snap / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "WanPipeline",
                "transformer": ["diffusers", "WanTransformer3DModel"],
                "transformer_2": ["diffusers", "WanTransformer3DModel"],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "ok/out"
    out.mkdir()
    _check_static_nvfp4(snap, out)
    assert (out / "transformer-config.json").is_file()
    assert (out / "transformer_2-config.json").is_file()
    evidence = json.loads((out / "static-activation-scales.json").read_text())
    prefix = _WEIGHT[: -len(".weight")]
    assert evidence["packed_modules"] == [f"transformer.{prefix}", f"transformer_2.{prefix}"]
    assert set(evidence["components"]) == {"transformer", "transformer_2"}

    # An invalid scale in transformer_2 must fail even when transformer is valid.
    bad_snap = tmp_path / "bad/snapshot"
    _make_component(bad_snap, {"diffusion_pytorch_model.safetensors": _valid_tensors()})
    _make_component(
        bad_snap,
        {"diffusion_pytorch_model.safetensors": _valid_tensors(input_scale=torch.zeros(1))},
        name="transformer_2",
    )
    bad_out = tmp_path / "bad/out"
    bad_out.mkdir()
    with pytest.raises(AssertionError, match="transformer_2 has invalid scales"):
        _check_static_nvfp4(bad_snap, bad_out)

    # An optional null placeholder in model_index.json does not require transformer_2,
    # while a declared transformer_2 missing on disk fails loudly.
    single_snap = tmp_path / "single/snapshot"
    _make_component(single_snap, {"diffusion_pytorch_model.safetensors": _valid_tensors()})
    (single_snap / "model_index.json").write_text(
        json.dumps({"_class_name": "WanPipeline", "transformer_2": [None, None]}),
        encoding="utf-8",
    )
    single_out = tmp_path / "single/out"
    single_out.mkdir()
    _check_static_nvfp4(single_snap, single_out)

    (single_snap / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "WanPipeline",
                "transformer_2": ["diffusers", "WanTransformer3DModel"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        _check_static_nvfp4(single_snap, single_out)


def test_validate_video_output_requires_audio_for_minimax_h3():
    params = SimpleNamespace(num_frames=2, height=4, width=6)
    video = torch.zeros((1, 2, 4, 6, 3), dtype=torch.uint8)
    audio = torch.zeros((1, 2, 16), dtype=torch.float32)

    _validate_video_output(
        SimpleNamespace(video=video, audio=audio), params, "MiniMaxH3ModularPipeline"
    )
    _validate_video_output(SimpleNamespace(video=video, audio=None), params, "WanPipeline")

    with pytest.raises(AssertionError, match="generated no audio"):
        _validate_video_output(
            SimpleNamespace(video=video, audio=None), params, "MiniMaxH3ModularPipeline"
        )

    bad_audio = audio.clone()
    bad_audio[0, 0, 0] = float("nan")
    with pytest.raises(AssertionError, match="non-finite"):
        _validate_video_output(
            SimpleNamespace(video=video, audio=bad_audio), params, "MiniMaxH3ModularPipeline"
        )
