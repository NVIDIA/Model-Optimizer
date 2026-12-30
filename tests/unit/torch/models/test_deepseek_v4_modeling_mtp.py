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

"""Native DSV4 checkpoint loading and real decoder training on small CPU tensors."""

import builtins
import io
import json
import os
import re
import runpy
import shutil
import stat
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

pytest.importorskip("transformers.models.deepseek_v4.modeling_deepseek_v4")

from _test_utils.examples.run_command import MODELOPT_ROOT
from _test_utils.torch.speculative.mtp import write_dsv4_mtp_checkpoint

from modelopt.torch.export import export_speculative_decoding
from modelopt.torch.export.plugins import hf_spec_export
from modelopt.torch.models.deepseek_v4.modeling_mtp import DeepSeekV4MTPAdapter, DeepSeekV4MTPModule
from modelopt.torch.opt import modelopt_state
from modelopt.torch.speculative.mtp import (
    NativeMTPCheckpointError,
    create_native_mtp_boost_model,
    load_native_mtp_for_export,
)
from modelopt.torch.utils.plugins.hf_checkpoint_utils import indexed_weight_map


def _write_fp16_norm(source):
    key = "mtp.0.enorm.weight"
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"][key] = "fp16.safetensors"
    index_path.write_text(json.dumps(index))
    save_file({key: torch.ones(128, dtype=torch.float16)}, source / "fp16.safetensors")
    return key


@pytest.mark.parametrize("layout", ["sharded", "single", "hub_snapshot"])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.int8, torch.float8_e8m0fnu])
def test_native_load_maps_weights_and_freezes_target(tmp_path, layout, scale_dtype):
    tied = layout == "single"
    path = tmp_path
    if layout == "hub_snapshot":
        path = tmp_path / "snapshots" / "abc123"
        path.mkdir(parents=True)
    expected = write_dsv4_mtp_checkpoint(path, tied=tied, sharded=not tied, scale_dtype=scale_dtype)
    if layout == "hub_snapshot":
        blobs = tmp_path / "blobs"
        blobs.mkdir()
        for entry in list(path.iterdir()):
            blob = entry.rename(blobs / entry.name)
            entry.symlink_to(blob)
    model = create_native_mtp_boost_model(path)
    mtp = model.eagle_module
    assert model.mtp_config.mtp_adapter == "deepseek_v4"
    assert mtp.state_shape == (2, 128)
    assert not list(model.model.parameters())
    assert torch.equal(model.embed_tokens.weight, expected["embed.weight"])
    assert torch.equal(model.lm_head.weight, expected["embed.weight" if tied else "head.weight"])
    assert torch.equal(model.norm.weight, expected["norm.weight"])
    assert (model.embed_tokens.weight is model.lm_head.weight) == tied
    router = mtp.decoder.mlp.gate
    _, _, experts = router(torch.zeros(1, 128, dtype=torch.bfloat16))
    assert experts.item() == 1
    for source, target in [
        ("e_proj.weight", mtp.e_proj.weight),
        ("h_proj.weight", mtp.h_proj.weight),
        ("attn.wq_a.weight", mtp.decoder.self_attn.q_a_proj.weight),
        ("hc_attn_fn", mtp.decoder.attn_hc.fn),
        ("hc_head_fn", mtp.hc_head.hc_fn),
        ("ffn.gate.bias", mtp.decoder.mlp.gate.e_score_correction_bias),
    ]:
        torch.testing.assert_close(target, expected["mtp.0." + source], rtol=0, atol=0)
    inputs = torch.randn(2, 128, dtype=torch.bfloat16)
    indices = torch.arange(2).unsqueeze(1)
    actual = mtp.decoder.mlp.experts(inputs, indices, torch.ones_like(indices, dtype=inputs.dtype))
    limit = mtp.config.swiglu_limit
    for i, x in enumerate(inputs):
        prefix = f"mtp.0.ffn.experts.{i}"
        gate = F.linear(x, expected[f"{prefix}.w1.weight"]).clamp(max=limit)
        up = F.linear(x, expected[f"{prefix}.w3.weight"]).clamp(-limit, limit)
        reference = F.linear(F.silu(gate) * up, expected[f"{prefix}.w2.weight"])
        torch.testing.assert_close(actual[i], reference)
    for name, param in model.named_parameters():
        assert param.requires_grad == (
            name.startswith("eagle_module.") and not name.endswith("e_score_correction_bias")
        )


@pytest.mark.parametrize("mix", [True, False])
def test_native_decoder_trains_through_shared_eagle(tmp_path, mix):
    write_dsv4_mtp_checkpoint(tmp_path)
    model = create_native_mtp_boost_model(
        tmp_path, mtp_ttt_steps=3, mtp_mix_hidden_states=mix, mtp_use_torch_compile=False
    )
    inputs = {
        "input_ids": torch.arange(7).unsqueeze(0),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0]]),
        "loss_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0]]),
        "base_model_outputs": {
            "draft_hidden_states": torch.randn(1, 7, 2, 128).bfloat16(),
            "base_model_hidden_states": torch.randn(1, 7, 128).bfloat16(),
        },
    }
    output = model(**inputs)
    assert torch.isfinite(output.loss)
    assert len(output.train_acc[0]) == 3
    output.loss.backward()
    assert model.eagle_module.e_proj.weight.grad is not None
    assert model.eagle_module.decoder.mlp.experts.gate_up_proj.grad is not None
    assert all(
        p.grad is None for n, p in model.named_parameters() if not n.startswith("eagle_module.")
    )
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.eval()
    with torch.no_grad():
        evaluation = model(**inputs)
    assert torch.isfinite(evaluation.loss)
    assert all(value == 0 for value in evaluation.train_acc[0][1:])
    assert model.eagle_module.config._attn_implementation == "flex_attention"


def test_native_meta_loading_keeps_rotary_buffers_real(tmp_path):
    expected = write_dsv4_mtp_checkpoint(tmp_path)
    meta = DeepSeekV4MTPAdapter.load_mtp(tmp_path, dtype=torch.bfloat16, device="meta")
    assert all(p.is_meta for p in meta.parameters())
    assert all(not b.is_meta for b in meta.rotary_emb.buffers())
    for name, value in DeepSeekV4MTPAdapter._native_tensors(meta.state_dict(), meta.config):
        assert value.dtype == expected[name].dtype

    meta.register_buffer("new_decoder_state", torch.empty(1, device="meta"))
    with pytest.raises(NativeMTPCheckpointError, match="new_decoder_state"):
        DeepSeekV4MTPAdapter._load_targets(meta, None, {})


def test_tied_endpoints_and_mixed_headers_on_cpu_and_meta(tmp_path):
    expected = write_dsv4_mtp_checkpoint(tmp_path, tied=True, sharded=False)
    path = tmp_path / "model.safetensors"
    weights = load_file(path)
    weights["head.weight"] = expected["embed.weight"].clone()
    weights["mtp.0.e_proj.weight"] = expected["mtp.0.e_proj.weight"].float()
    del weights["mtp.0.e_proj.scale"]
    weights["mtp.0.hc_head_scale"] = weights["mtp.0.hc_head_scale"].bfloat16()
    save_file(weights, path)

    for device in ("cpu", "meta"):
        model = create_native_mtp_boost_model(tmp_path, device=device)
        assert model.embed_tokens.weight is model.lm_head.weight
        assert model.eagle_module.hc_head.hc_scale.dtype == torch.float32
        assert model.eagle_module.e_proj.weight.dtype == torch.bfloat16
    weights["head.weight"].zero_()
    save_file(weights, path)
    with pytest.raises(NativeMTPCheckpointError, match="Tied embedding and head"):
        create_native_mtp_boost_model(tmp_path)


@pytest.mark.parametrize(
    ("scale_dtype", "storage_dtype"),
    [(torch.uint8, "U8"), (torch.int8, "I8"), (torch.float8_e8m0fnu, "F8_E8M0")],
)
def test_native_training_checkpoint_saves_export_metadata(tmp_path, scale_dtype, storage_dtype):
    source = tmp_path / "base"
    source.mkdir()
    expected = write_dsv4_mtp_checkpoint(source, scale_dtype=scale_dtype)
    config_path = source / "config.json"
    config_bytes = config_path.read_bytes() + b"\r\n"
    config_path.write_bytes(config_bytes)

    model = create_native_mtp_boost_model(source)
    source.rename(tmp_path / "moved-base")
    checkpoint = tmp_path / "training"
    model.save_pretrained(checkpoint)

    metadata = json.loads((checkpoint / "config.json").read_text())["mtp_export"]
    assert metadata["version"] == 1
    assert metadata["base_config"].encode("utf-8") == config_bytes
    tensors = metadata["tensors"]
    assert set(tensors) == {key for key in expected if key.startswith("mtp.0.")}
    assert tensors["mtp.0.e_proj.weight"] == {
        "dtype": "F8_E4M3",
        "scale": {"dtype": storage_dtype, "shape": [1, 1]},
    }
    assert tensors["mtp.0.ffn.experts.0.w1.weight"] == {
        "dtype": "I8",
        "scale": {"dtype": storage_dtype, "shape": [96, 4]},
    }
    assert tensors["mtp.0.enorm.weight"] == {"dtype": "BF16", "scale": None}
    assert tensors["mtp.0.hc_head_scale"] == {"dtype": "F32", "scale": None}


@pytest.mark.parametrize(
    "filename",
    ["config.json", "model.safetensors.index.json", "model.safetensors", "mtp.safetensors"],
)
def test_native_checkpoint_rejects_external_files(tmp_path, filename):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    write_dsv4_mtp_checkpoint(checkpoint, sharded=filename != "model.safetensors")
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("not a checkpoint file")
    entry = checkpoint / filename
    entry.unlink()
    entry.symlink_to(unrelated)

    if filename != "mtp.safetensors":
        assert not DeepSeekV4MTPAdapter.supports(checkpoint)
    with pytest.raises(ValueError, match="outside the checkpoint directory"):
        DeepSeekV4MTPAdapter.load_mtp(checkpoint, dtype=torch.bfloat16, device="meta")


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_weight",
        "missing_scale",
        "extra_mtp",
        "scale_shape",
        "scalar_packed",
        "reserved_mxfp4_scale",
        "multiple_mtp",
        "compressed_mtp",
    ],
)
def test_invalid_native_checkpoint_fails_before_loading(tmp_path, corruption):
    write_dsv4_mtp_checkpoint(tmp_path)
    index_path = tmp_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    if corruption == "missing_weight":
        del index["weight_map"]["mtp.0.ffn.experts.1.w3.weight"]
    elif corruption == "missing_scale":
        del index["weight_map"]["mtp.0.e_proj.scale"]
    elif corruption == "extra_mtp":
        index["weight_map"]["mtp.1.e_proj.weight"] = "mtp.safetensors"
    elif corruption == "scale_shape":
        save_file(
            {"mtp.0.e_proj.scale": torch.ones(2, 2).to(torch.float8_e8m0fnu)},
            tmp_path / "bad-scale.safetensors",
        )
        index["weight_map"]["mtp.0.e_proj.scale"] = "bad-scale.safetensors"
    elif corruption in ("scalar_packed", "reserved_mxfp4_scale"):
        key = "mtp.0.ffn.experts.0.w1"
        if corruption == "scalar_packed":
            key += ".weight"
            value = torch.tensor(0, dtype=torch.uint8)
        else:
            key += ".scale"
            value = torch.full((96, 4), 255, dtype=torch.uint8)
        save_file({key: value}, tmp_path / "bad-expert.safetensors")
        index["weight_map"][key] = "bad-expert.safetensors"
    else:
        config_path = tmp_path / "config.json"
        config = json.loads(config_path.read_text())
        if corruption == "multiple_mtp":
            config["num_nextn_predict_layers"] = 2
        else:
            config["compress_ratios"][-1] = 128
        config_path.write_text(json.dumps(config))
    index_path.write_text(json.dumps(index))
    with pytest.raises(NativeMTPCheckpointError):
        create_native_mtp_boost_model(tmp_path)


@pytest.mark.parametrize("sharded", [True, False])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.int8, torch.float8_e8m0fnu])
def test_native_export_reloads_trained_mtp_without_backbone(
    tmp_path, monkeypatch, sharded, scale_dtype
):
    source = tmp_path / "native"
    source.mkdir()
    write_dsv4_mtp_checkpoint(source, tied=not sharded, sharded=sharded, scale_dtype=scale_dtype)
    f16_value = 1 + 2**-10
    if sharded:
        f16_key = _write_fp16_norm(source)
    model = create_native_mtp_boost_model(source, mtp_use_torch_compile=False)
    if sharded:
        # FSDP2 saves trainable master weights in FP32 and keeps frozen state in BF16.
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
    with torch.no_grad():
        # Representable changes exercise both FP8 and MXFP4 export without rounding ambiguity.
        model.eagle_module.e_proj.weight.mul_(2)
        model.eagle_module.decoder.mlp.experts.gate_up_proj.mul_(2)
        if sharded:
            model.eagle_module.hc_head.hc_scale.add_(1e-6)
            model.eagle_module.enorm.weight.fill_(f16_value)
    checkpoint = tmp_path / "trained"
    model.save_pretrained(checkpoint, max_shard_size="32KB" if sharded else "5GB")
    config_bytes = (source / "config.json").read_bytes()
    shutil.rmtree(source)
    output = tmp_path / "export"
    export_model = load_native_mtp_for_export(checkpoint)
    assert isinstance(export_model, DeepSeekV4MTPModule)
    assert all(parameter.is_meta for parameter in export_model.parameters())
    if sharded:
        monkeypatch.setattr(hf_spec_export, "_NATIVE_MTP_SHARD_SIZE", 32_000)
        export_speculative_decoding(export_model, export_dir=output)
    else:
        _run_native_export_cli(checkpoint, output, monkeypatch)
    restored = DeepSeekV4MTPAdapter.load_mtp(output, dtype=torch.bfloat16, device="cpu")
    for name, value in model.eagle_module.state_dict().items():
        actual = restored.state_dict()[name]
        torch.testing.assert_close(actual, value.to(actual.dtype), rtol=0, atol=0)
    shards = list(output.glob("*.safetensors"))
    if sharded:
        assert len(shards) > 1
        assert (output / "model.safetensors.index.json").is_file()
    weight_map = indexed_weight_map(output)
    keys = []
    for shard in shards:
        with safe_open(shard, framework="pt") as handle:
            shard_keys = handle.keys()
            keys.extend(shard_keys)
            for key in shard_keys:
                assert weight_map[key] == shard.name
                if key.endswith(".scale"):
                    assert handle.get_tensor(key).dtype == scale_dtype
    if sharded:
        with safe_open(output / weight_map[f16_key], framework="pt") as handle:
            torch.testing.assert_close(
                handle.get_tensor(f16_key),
                torch.full((128,), f16_value, dtype=torch.float16),
                rtol=0,
                atol=0,
            )
    scale_key = "mtp.0.hc_head_scale"
    with safe_open(output / weight_map[scale_key], framework="pt") as handle:
        torch.testing.assert_close(
            handle.get_tensor(scale_key),
            model.eagle_module.hc_head.hc_scale.detach(),
            rtol=0,
            atol=0,
        )
    assert len(keys) == len(set(keys))
    assert set(keys) == set(weight_map)
    assert all(key.startswith("mtp.0.") for key in keys)
    assert (output / "config.json").read_bytes() == config_bytes
    with pytest.raises(FileExistsError):
        export_speculative_decoding(export_model, export_dir=output)
    with pytest.raises(ValueError):
        export_speculative_decoding(
            export_model, export_dir=tmp_path / "invalid", dtype=torch.bfloat16
        )
    assert not (tmp_path / "invalid").exists()
    incomplete_checkpoint = tmp_path / "incomplete-training"
    incomplete_checkpoint.mkdir()
    (incomplete_checkpoint / "config.json").write_bytes((checkpoint / "config.json").read_bytes())
    incomplete_model = load_native_mtp_for_export(incomplete_checkpoint)
    saved = {"eagle_module.e_proj.weight": model.eagle_module.e_proj.weight.detach()}
    save_file(saved, incomplete_checkpoint / "model.safetensors")
    with pytest.raises(NativeMTPCheckpointError):
        export_speculative_decoding(incomplete_model, export_dir=tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()


@pytest.mark.parametrize(
    "filename",
    ["config.json", "model.safetensors.index.json", "model.safetensors", "indexed_shard"],
)
def test_native_export_rejects_external_training_files(tmp_path, filename):
    source = tmp_path / "native"
    source.mkdir()
    write_dsv4_mtp_checkpoint(source)
    model = create_native_mtp_boost_model(source)
    checkpoint = tmp_path / "training"
    sharded = filename in {"model.safetensors.index.json", "indexed_shard"}
    shard_size = "32KB" if sharded else "5GB"
    model.save_pretrained(checkpoint, max_shard_size=shard_size)
    if filename == "indexed_shard":
        filename = indexed_weight_map(checkpoint)["eagle_module.e_proj.weight"]
    entry = checkpoint / filename
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("not a checkpoint file")
    entry.unlink()
    entry.symlink_to(unrelated)

    output = tmp_path / "export"
    with pytest.raises(ValueError, match="outside the checkpoint directory"):
        export_speculative_decoding(load_native_mtp_for_export(checkpoint), export_dir=output)
    assert not output.exists()


def _run_native_export_cli(checkpoint, output, monkeypatch):
    script = MODELOPT_ROOT / "examples/speculative_decoding/scripts/export_hf_checkpoint.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script), "--model_path", str(checkpoint), "--export_path", str(output)],
    )
    runpy.run_path(str(script), run_name="__main__")


@pytest.mark.parametrize("has_unconverted_state", [False, True])
def test_native_export_cli_rejects_external_config_before_opening(
    tmp_path, monkeypatch, has_unconverted_state
):
    checkpoint = tmp_path / "training"
    checkpoint.mkdir()
    if has_unconverted_state:
        torch.save(modelopt_state(torch.nn.Identity()), checkpoint / "modelopt_state.pth")
    external_config = tmp_path / "external-config.json"
    external_config.write_text(json.dumps({"mtp_boost": {}}))
    config = checkpoint / "config.json"
    config.symlink_to(external_config)
    original_open = io.open

    def guard_config_open(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file) in (config, external_config):
            pytest.fail("Export opened the external config before checking containment")
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", guard_config_open)
    monkeypatch.setattr(builtins, "open", guard_config_open)
    output = tmp_path / "export"
    with pytest.raises(ValueError, match=r"place config\.json inside the checkpoint directory"):
        _run_native_export_cli(checkpoint, output, monkeypatch)
    assert not output.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory permissions")
def test_native_export_publishes_with_normal_directory_permissions(tmp_path):
    source = tmp_path / "native"
    source.mkdir()
    write_dsv4_mtp_checkpoint(source)
    checkpoint = tmp_path / "training"
    create_native_mtp_boost_model(source).save_pretrained(checkpoint)
    model = load_native_mtp_for_export(checkpoint)

    output = tmp_path / "export"
    ordinary_directory = tmp_path / "ordinary"
    previous_umask = os.umask(0o027)
    try:
        ordinary_directory.mkdir()
        export_speculative_decoding(model, export_dir=output)
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(output.stat().st_mode) == stat.S_IMODE(ordinary_directory.stat().st_mode)
    assert not list(tmp_path.glob(".mtp-export-*"))


@pytest.mark.parametrize("field", ["sliding_window", "rope_parameters"])
def test_native_export_rejects_same_shape_config_mismatch(tmp_path, field):
    source = tmp_path / "native"
    source.mkdir()
    write_dsv4_mtp_checkpoint(source)
    model = create_native_mtp_boost_model(source)
    checkpoint = tmp_path / "training"
    model.save_pretrained(checkpoint)
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    if field == "sliding_window":
        config["mtp_config"][field] *= 2
    else:
        config["mtp_config"][field]["main"]["rope_theta"] *= 2
    config_path.write_text(json.dumps(config))

    output = tmp_path / "export"
    with pytest.raises(NativeMTPCheckpointError, match=field):
        export_speculative_decoding(load_native_mtp_for_export(checkpoint), export_dir=output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("corruption", "error"),
    [
        ("missing", "Missing mtp_export metadata"),
        ("version", "Unsupported mtp_export metadata version"),
        ("boolean_version", "Unsupported mtp_export metadata version"),
        ("scale", "Invalid native block scales"),
    ],
)
def test_native_export_rejects_invalid_metadata(tmp_path, monkeypatch, corruption, error):
    source = tmp_path / "native"
    source.mkdir()
    write_dsv4_mtp_checkpoint(source)
    checkpoint = tmp_path / "training"
    create_native_mtp_boost_model(source).save_pretrained(checkpoint)
    output = tmp_path / "export"
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    if corruption == "missing":
        del config["mtp_export"]
    elif corruption in ("version", "boolean_version"):
        config["mtp_export"]["version"] = True if corruption == "boolean_version" else 2
    else:
        config["mtp_export"]["tensors"]["mtp.0.e_proj.weight"]["scale"]["shape"] = [2, 2]
    config_path.write_text(json.dumps(config))

    with pytest.raises(NativeMTPCheckpointError, match=error):
        _run_native_export_cli(checkpoint, output, monkeypatch)
    assert not output.exists()


@pytest.mark.parametrize("value", [float("nan"), torch.finfo(torch.bfloat16).max])
def test_native_export_rejects_nonfinite_expert_weights(tmp_path, value):
    source = tmp_path / "native"
    source.mkdir()
    write_dsv4_mtp_checkpoint(source)
    model = create_native_mtp_boost_model(source)
    with torch.no_grad():
        model.eagle_module.decoder.mlp.experts.gate_up_proj[0, 0, 0] = value
    checkpoint = tmp_path / "training"
    model.save_pretrained(checkpoint)

    output = tmp_path / "export"
    with pytest.raises(NativeMTPCheckpointError, match=r"mtp\.0\.ffn\.experts\.0\.w1\.weight"):
        export_speculative_decoding(load_native_mtp_for_export(checkpoint), export_dir=output)
    assert not output.exists()
    assert not list(tmp_path.glob(".mtp-export-*"))


@pytest.mark.parametrize("native_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_native_export_rejects_nonfinite_unquantized_weights(tmp_path, native_dtype):
    source = tmp_path / "native"
    source.mkdir()
    write_dsv4_mtp_checkpoint(source)
    key = "mtp.0.hc_head_scale" if native_dtype == torch.float32 else "mtp.0.enorm.weight"
    if native_dtype == torch.float16:
        _write_fp16_norm(source)
    model = create_native_mtp_boost_model(source)
    with torch.no_grad():
        if native_dtype == torch.float16:
            # The stored FP32 master is finite; only the native FP16 cast overflows.
            model.eagle_module.enorm.weight.data = model.eagle_module.enorm.weight.float()
            model.eagle_module.enorm.weight.fill_(70_000)
        elif native_dtype == torch.bfloat16:
            model.eagle_module.enorm.weight.fill_(float("nan"))
        else:
            model.eagle_module.hc_head.hc_scale.fill_(float("nan"))
    checkpoint = tmp_path / "training"
    model.save_pretrained(checkpoint)

    output = tmp_path / "export"
    with pytest.raises(NativeMTPCheckpointError, match=re.escape(key)):
        export_speculative_decoding(load_native_mtp_for_export(checkpoint), export_dir=output)
    assert not output.exists()
    assert not list(tmp_path.glob(".mtp-export-*"))
