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

"""Tests for shared streaming checkpoint-cast utilities."""

import math
import os
import stat
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

import modelopt.torch.export as modelopt_export
import modelopt.torch.export.shard_cast_utils as shard_cast_utils
from modelopt.torch.export.shard_cast_utils import (
    build_w13_kmax_overrides,
    copy_aux_files,
    dequantize_fp8_ue8m0_to_bf16,
    dequantize_mxfp4_to_bf16,
    mxfp4_kmax,
    quantize_bf16_to_fp8_ue8m0,
    quantize_mxfp4_to_nvfp4_lossless,
    resolve_checkpoint_file,
    validate_aux_files,
)
from modelopt.torch.quantization.qtensor import MXFP4QTensor, NVFP4QTensor


@pytest.fixture(autouse=True)
def _hub_cache_elsewhere(tmp_path, monkeypatch):
    """Keep the test's files out of the configured Hugging Face cache, whatever the environment
    sets; a test that needs a cache sets its own."""
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hf-hub-cache"))


@pytest.mark.parametrize("block", [32, 64, 128])
def test_native_fp8_roundtrip_partial_zero_and_scale_boundary_blocks(block, tmp_path):
    """Native FP8-representable BF16 values survive encode/decode, including edge blocks."""
    exponents = torch.tensor([-127, -8, -1, 0, 8, 119])
    rows, cols = (len(exponents) + 1) * block - 3, block + 5
    codes = torch.tensor([448.0, -224.0, 1.125, -0.5, 0.0]).repeat(rows, (cols + 4) // 5)
    codes = codes[:, :cols]
    row_exponents = torch.cat((exponents, torch.tensor([0]))).repeat_interleave(block)[:rows]
    weight = torch.ldexp(codes, row_exponents[:, None]).to(torch.bfloat16)
    weight[-block + 3 :] = 0
    codes[-block + 3 :] = 0

    encoded, scales = quantize_bf16_to_fp8_ue8m0(weight, block)
    checkpoint = tmp_path / "native.safetensors"
    save_file({"weight": encoded, "scale": scales}, checkpoint)
    restored = load_file(checkpoint)
    encoded, scales = restored["weight"], restored["scale"]
    expected_scales = torch.cat((exponents + 127, torch.tensor([0]))).to(torch.uint8)
    torch.testing.assert_close(scales, expected_scales[:, None].expand(-1, 2))
    torch.testing.assert_close(encoded.float(), codes, rtol=0, atol=0)
    torch.testing.assert_close(
        dequantize_fp8_ue8m0_to_bf16(encoded, scales, block), weight, rtol=0, atol=0
    )
    torch.testing.assert_close(
        dequantize_fp8_ue8m0_to_bf16(encoded, scales.view(torch.float8_e8m0fnu), block),
        weight,
        rtol=0,
        atol=0,
    )
    above = torch.nextafter(weight, torch.full_like(weight, float("inf")))
    _, above_scales = quantize_bf16_to_fp8_ue8m0(above, block)
    torch.testing.assert_close(above_scales[:-1], (expected_scales[:-1] + 1)[:, None].expand(-1, 2))


def test_native_fp8_export_with_flush_denormal():
    weight = torch.zeros(128, 256, dtype=torch.bfloat16)
    weight[:, 128:] = torch.finfo(torch.bfloat16).tiny
    if not torch.set_flush_denormal(True):
        pytest.skip("CPU does not support flushing denormals")
    try:
        encoded, scales = quantize_bf16_to_fp8_ue8m0(weight)
    finally:
        torch.set_flush_denormal(False)

    expected = torch.zeros(128, 256)
    expected[:, 128:] = 2
    torch.testing.assert_close(encoded.float(), expected, rtol=0, atol=0)
    torch.testing.assert_close(scales, torch.zeros(1, 2, dtype=torch.uint8))


def test_native_fp8_export_releases_row_padding():
    weight = torch.ones(1, 512, dtype=torch.bfloat16)
    encoded, scales = quantize_bf16_to_fp8_ue8m0(weight)
    storage_bytes = encoded.untyped_storage().nbytes()
    assert storage_bytes == encoded.nbytes
    torch.testing.assert_close(
        dequantize_fp8_ue8m0_to_bf16(encoded, scales), weight, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        torch.finfo(torch.bfloat16).max,
        -torch.finfo(torch.bfloat16).max,
        math.ldexp(248.0, 120),
        -math.ldexp(248.0, 120),
    ],
)
def test_native_fp8_export_rejects_weights_that_cannot_decode_to_finite_bf16(value):
    weight = torch.zeros(2, 3, dtype=torch.bfloat16)
    weight[0, 0] = value
    with pytest.raises(ValueError):
        quantize_bf16_to_fp8_ue8m0(weight)


def test_native_fp8_export_just_below_bf16_overflow_boundary():
    weight = torch.tensor([[math.ldexp(247.0, 120), -math.ldexp(247.0, 120)]], dtype=torch.bfloat16)
    encoded, scales = quantize_bf16_to_fp8_ue8m0(weight)
    restored = dequantize_fp8_ue8m0_to_bf16(encoded, scales)
    expected = torch.tensor(
        [[math.ldexp(240.0, 120), -math.ldexp(240.0, 120)]], dtype=torch.bfloat16
    )
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("shape", "dtype", "block"),
    [
        ((1, 32, 32), torch.bfloat16, 32),
        ((32, 32), torch.float32, 32),
        ((32, 32), torch.bfloat16, 0),
        ((0, 32), torch.bfloat16, 32),
    ],
)
def test_native_fp8_export_rejects_unsupported_matrices(shape, dtype, block):
    with pytest.raises(ValueError):
        quantize_bf16_to_fp8_ue8m0(torch.zeros(shape, dtype=dtype), block)


@pytest.mark.parametrize(
    "scale",
    [
        torch.ones(2, 1, dtype=torch.uint8),
        torch.ones(1, 1),
        torch.full((1, 1), 255, dtype=torch.uint8),
    ],
)
def test_native_fp8_load_rejects_invalid_scales(scale):
    weight = torch.zeros(32, 32).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError):
        dequantize_fp8_ue8m0_to_bf16(weight, scale, block=32)


def test_mxfp4_to_nvfp4_lossless_cast_preserves_dequantized_values():
    torch.manual_seed(7)
    weight = torch.randn(4, 64, dtype=torch.bfloat16)
    qtensor, scale = MXFP4QTensor.quantize(weight, block_size=32)
    packed = qtensor._quantized_data
    # The NVFP4 encoder canonicalizes negative zero in either nibble.
    packed[0, :3] = torch.tensor([0x88, 0x87, 0x78], dtype=torch.uint8)
    scale = scale.reshape(4, 2)

    nvfp4_packed, nvfp4_scale, scale_2, n_blocks, n_lossless = quantize_mxfp4_to_nvfp4_lossless(
        packed,
        scale,
        mxfp4_kmax(scale),
        "cpu",
    )
    source_dequant = dequantize_mxfp4_to_bf16(packed, scale, "cpu")
    nvfp4_dequant = NVFP4QTensor(weight.shape, weight.dtype, nvfp4_packed).dequantize(
        scale=nvfp4_scale,
        double_scale=scale_2,
        block_sizes={-1: 16},
        dtype=weight.dtype,
    )

    assert torch.equal(nvfp4_dequant, source_dequant)
    assert nvfp4_packed[0, :3].tolist() == [0x00, 0x07, 0x70]
    assert scale_2.ndim == 0 and n_blocks == n_lossless == scale.numel()


def test_w13_pair_requires_both_projections():
    base = "layers.1.ffn.experts.0.w1"

    with pytest.raises(RuntimeError, match="split across shards"):
        build_w13_kmax_overrides(
            [base],
            lambda _: torch.tensor([127], dtype=torch.uint8),
            "cpu",
        )


def test_public_api_contains_only_cast_helpers():
    assert set(shard_cast_utils.__all__) == {
        "build_w13_amax_overrides",
        "build_w13_kmax_overrides",
        "dequantize_fp8_ue8m0_to_bf16",
        "dequantize_mxfp4_to_bf16",
        "mxfp4_kmax",
        "quantize_bf16_to_fp8_ue8m0",
        "quantize_mxfp4_to_nvfp4",
        "quantize_mxfp4_to_nvfp4_lossless",
    }
    assert not hasattr(modelopt_export, "log")


def test_copy_aux_files_preserves_sidecars_and_applies_skips(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    (source / "assets").mkdir(parents=True)
    (source / ".cache").mkdir()
    (source / "tokenizer_config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"shard")
    (source / "assets" / "config.txt").write_text("keep")
    (source / "assets" / "config.txt").chmod(0o600)
    (source / "assets" / "run.sh").write_text("#!/bin/sh\n")
    (source / "assets" / "run.sh").chmod(0o755)
    (source / ".cache" / "stale.json").write_text("{}")

    copy_aux_files(
        source,
        output,
        skip_top_level={".cache"},
        skip_dir_names={".cache"},
        skip_file=lambda path: path.suffix == ".safetensors",
    )

    assert (output / "tokenizer_config.json").read_text() == "{}"
    assert (output / "assets" / "config.txt").read_text() == "keep"
    assert os.access(output / "assets" / "run.sh", os.X_OK)  # a shipped helper still runs
    if sys.platform != "win32":  # Windows keeps only a read-only flag, not POSIX modes
        # A copy is a new file of the output's, so an owner-only source takes the output's mode.
        (output / ".new-file").touch()
        new_file_mode = stat.S_IMODE((output / ".new-file").stat().st_mode)
        assert stat.S_IMODE((output / "assets" / "config.txt").stat().st_mode) == new_file_mode
    assert not (output / "model.safetensors").exists()
    assert not (output / ".cache").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink support")
def test_copy_aux_files_accepts_huggingface_snapshot_blobs(tmp_path, monkeypatch):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    repository = tmp_path / "models--moonshotai--Kimi-K3"
    snapshot = repository / "snapshots" / "revision"
    blob = repository / "blobs" / "tokenizer-blob"
    snapshot.mkdir(parents=True)
    blob.parent.mkdir()
    blob.write_text("tokenizer.json")
    (snapshot / "tokenizer.json").symlink_to(os.path.relpath(blob, snapshot))
    # Since huggingface_hub 1.32, a repo blob may link on into a store the whole cache shares.
    shared = {
        "tiktoken.model": tmp_path / "blobs" / "ab" / "tiktoken-payload",
        "vocab.json": tmp_path / "blobs" / "cd" / "vocab-payload",
    }
    for name, payload in shared.items():
        payload.parent.mkdir(parents=True)
        payload.write_text(name)
        (repository / "blobs" / name).symlink_to(os.path.relpath(payload, repository / "blobs"))
        (snapshot / name).symlink_to(f"../../blobs/{name}")
    shared["tiktoken.model"].chmod(0o400)  # as the hub keeps them in a private cache; vocab.json's
    # stays writable

    assert resolve_checkpoint_file(snapshot, "tokenizer.json") == blob.resolve()
    validate_aux_files(snapshot)
    output = tmp_path / "output"
    output.mkdir()
    (output / "tiktoken.model").symlink_to(tmp_path / "outside")  # a dangling link where it copies
    copy_aux_files(snapshot, output)

    assert not (tmp_path / "outside").exists()
    assert not (output / "tokenizer.json").is_symlink()
    (output / ".new-file").touch()
    new_file_mode = stat.S_IMODE((output / ".new-file").stat().st_mode)
    assert stat.S_IMODE((output / "tiktoken.model").stat().st_mode) == new_file_mode
    # Copies, never links: every output file is writable, and editing it leaves the cache unchanged.
    for name, source in {"tokenizer.json": blob, **shared}.items():
        assert (output / name).read_text() == name
        (output / name).write_text("edited")
        assert source.read_text() == name


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink and FIFO support")
@pytest.mark.parametrize(
    ("source_kind", "message"),
    [("symlink", "outside the checkpoint directory"), ("fifo", "regular file")],
)
def test_copy_aux_files_rejects_unsafe_sources(tmp_path, source_kind, message):
    source = tmp_path / "source"
    source.mkdir()
    unsafe = source / "unsafe"
    if source_kind == "symlink":
        outside = tmp_path / "outside"
        outside.write_text("secret")
        unsafe.symlink_to(outside)
    else:
        os.mkfifo(unsafe)

    with pytest.raises(ValueError, match=message):
        resolve_checkpoint_file(source, unsafe.name)
    with pytest.raises(ValueError, match=message):
        copy_aux_files(source, tmp_path / "output")

    assert not (tmp_path / "output").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink support")
def test_resolve_checkpoint_file_rejects_a_snapshot_whose_blobs_link_out(tmp_path):
    repository, private = tmp_path / "models--org--model", tmp_path / "private"
    snapshot = repository / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    private.mkdir()
    (private / "secret.txt").write_text("secret")
    (repository / "blobs").symlink_to(private)
    (snapshot / "README.md").symlink_to("../../blobs/secret.txt")

    with pytest.raises(ValueError):
        resolve_checkpoint_file(snapshot, "README.md")


def test_resolve_checkpoint_file_rejects_oversized_metadata(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("12345")

    with pytest.raises(ValueError, match="4-byte size limit"):
        resolve_checkpoint_file(source, "config.json", max_bytes=4)
