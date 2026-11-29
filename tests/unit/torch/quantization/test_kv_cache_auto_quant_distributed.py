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

"""Real Gloo KV searches must match a single-process search over all rank data."""

from functools import partial

import pytest
import torch
import torch.distributed as dist
from _test_utils.torch.distributed.utils import bounded_collectives
from _test_utils.torch.transformers_models import get_tiny_llama

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization import kv_cache_auto_quant
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.utils import safe_load, safe_save


def _formats():
    return [
        (
            {
                "quant_cfg": [
                    {
                        "quantizer_name": "*[kv]_bmm_quantizer",
                        "cfg": {"num_bits": (4, 3), **({"constant_amax": 1.0} if cast else {})},
                    }
                ],
                "effective_bits": 8.0,
                "algorithm": None if cast else "max",
            },
            "cast_fp8" if cast else "calibrated_fp8",
        )
        for cast in (False, True)
    ]


def _batches():
    generator = torch.Generator().manual_seed(19)
    return [torch.randint(0, 32, (1, length), generator=generator) for length in (4, 8, 6, 10)]


def _logits(model, batch):
    return model(input_ids=batch, use_cache=False).logits


def _search(batches, steps, checkpoint=None, forward_step=_logits, bits=8.0):
    model = get_tiny_llama(num_attention_heads=2, num_key_value_heads=1)
    return mtq.auto_quantize(
        model,
        constraints={"effective_bits": bits, "cost_model": "kv_cache"},
        quantization_formats=_formats(),
        data_loader=batches,
        forward_step=forward_step,
        num_calib_steps=steps,
        num_score_steps=steps,
        method="kl_div",
        checkpoint=str(checkpoint) if checkpoint is not None else None,
        verbose=False,
    )[1]


def _distributed_search(rank, world_size, directory, expected):
    torch.set_num_threads(1)
    batches = _batches()[rank::world_size]
    state = _search(batches, 2, directory)
    assert state["num_scored_tokens"] == expected["num_scored_tokens"] == 28
    assert state["search_signature"]["distributed_world_size"] == world_size
    assert state["best"]["recipe"] == expected["best"]["recipe"]
    assert state["best"]["constraints"] == expected["best"]["constraints"]
    assert state["best"]["is_satisfied"]
    for layer, stats in state["layers"].items():
        assert stats["scores"] == pytest.approx(expected["layers"][layer]["scores"], abs=1e-7)
        for candidate, quantizers in state["quantizer_state"][layer].items():
            for attr, buffers in quantizers.items():
                torch.testing.assert_close(
                    buffers["_amax"],
                    expected["quantizer_state"][layer][candidate][attr]["_amax"],
                    rtol=0,
                    atol=0,
                )
    gathered = [None] * world_size
    dist.all_gather_object(gathered, (state["layers"], state["best"]))
    assert all(result == gathered[0] for result in gathered)
    assert (directory / f"rank{rank}.pth").is_file()

    def no_forward(*_args):
        pytest.fail("Resume must reuse both calibration and sensitivity scores.")

    resumed = _search(batches, 2, directory, forward_step=no_forward)
    assert resumed["layers"] == state["layers"]
    assert resumed["best"] == state["best"]
    with pytest.raises(ValueError, match=r"solver failed on rank 0.*could not satisfy"):
        _search(batches, 2, directory, forward_step=no_forward, bits=7.0)

    with pytest.raises(ValueError, match="consistent per-rank checkpoint"):
        _search(batches, 2, directory if rank else directory / "missing")
    with pytest.raises(ValueError, match="same number of batches"):
        _search(batches[:1] if rank == 0 else batches, 2)

    def nonfinite(model, batch):
        output = _logits(model, batch)
        return output * float("nan") if rank == 0 else output

    with pytest.raises(ValueError, match="NaN or Inf logits"):
        _search(batches, 2, forward_step=nonfinite)

    for coverage in ("missing", "shape"):

        def inconsistent_scales(model, batch):
            quantizer = model.model.layers[0].self_attn.k_bmm_quantizer
            if rank == 0 and coverage == "missing":
                quantizer.disable_calib()
            output = _logits(model, batch)
            if rank == 0 and coverage == "shape" and quantizer._calibrator._calib_amax is not None:
                quantizer._calibrator._calib_amax = quantizer._calibrator._calib_amax.reshape(1)
            return output

        with pytest.raises(
            ValueError, match="matching candidate scale presence, shapes and dtypes"
        ):
            _search(batches[:1], 1, forward_step=inconsistent_scales)


@pytest.mark.timeout(180)
def test_distributed_kv_search_and_resume_matches_global_data(tmp_path, cpu_dist_workers):
    expected = _search(_batches(), 4)
    cpu_dist_workers.run(
        partial(_distributed_search, directory=tmp_path / "search", expected=expected)
    )


def _resume_from_a_damaged_rank_file(rank, world_size, directory, damage):
    torch.set_num_threads(1)
    batches = _batches()[rank::world_size]
    _search(batches, 2, directory)
    if rank == 1:
        path = directory / "rank1.pth"
        if damage == "truncated":  # by an interrupted save
            path.write_bytes(path.read_bytes()[:64])
        else:  # loads, but its signature or a saved K/V scale does not parse
            state = safe_load(path)
            if damage == "malformed":
                state["search_signature"]["preceding_quantizers"] = None
            else:
                layer = next(iter(state["quantizer_state"].values()))
                next(iter(next(iter(layer.values())).values()))["_amax"] = b"not a tensor"
            safe_save(state, path)
    # Every rank raises, rank 0 naming rank 1's failure, rather than wait for rank 1 to join it.
    error, match = (RuntimeError, "rank 1 failed to compute") if rank == 0 else (Exception, None)
    with bounded_collectives(), pytest.raises(error, match=match):
        _search(batches, 2, directory)


@pytest.mark.parametrize("damage", ["truncated", "malformed", "malformed_scale"])
def test_distributed_kv_search_refuses_a_damaged_rank_file_on_every_rank(
    tmp_path, cpu_dist_workers, damage
):
    cpu_dist_workers.run(
        partial(_resume_from_a_damaged_rank_file, directory=tmp_path, damage=damage)
    )


def _search_with_an_unwritable_rank_file(rank, world_size, directory):
    torch.set_num_threads(1)
    if rank == 1:  # a file where rank 1's checkpoint directory would be
        (directory / "file").write_text("")
    checkpoint = directory / "file" / "search" if rank == 1 else directory / "search"
    error, match = (
        (NotADirectoryError, None)
        if rank == 1
        else (RuntimeError, "rank 1 failed to compute KV-cache AutoQuantize checkpoint save")
    )
    with bounded_collectives(), pytest.raises(error, match=match):
        _search(_batches()[rank::world_size], 2, checkpoint)
    # Rank 0 wrote its file but kept none: a file ahead of rank 1's would fail the next resume.
    assert not checkpoint.exists() or not any(checkpoint.iterdir())


def test_distributed_kv_search_refuses_an_unwritable_rank_file_on_every_rank(
    tmp_path, cpu_dist_workers
):
    cpu_dist_workers.run(partial(_search_with_an_unwritable_rank_file, directory=tmp_path))


def _search_with_a_scale_left_on_meta(rank, world_size):
    torch.set_num_threads(1)
    model = get_tiny_llama(num_attention_heads=2, num_key_value_heads=1)
    mtq.quantize(model, mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    if rank == 1:  # a weight scale before the K/V quantizers that this rank never materialized
        quantizer = next(
            module
            for module in model.modules()
            if isinstance(module, TensorQuantizer) and getattr(module, "_amax", None) is not None
        )
        quantizer._amax = torch.empty_like(quantizer._amax, device="meta")
    error, match = (
        (ValueError, "meta-device")
        if rank == 1
        else (RuntimeError, "rank 1 failed to compute KV-cache AutoQuantize search state")
    )
    with bounded_collectives(), pytest.raises(error, match=match):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0, "cost_model": "kv_cache"},
            quantization_formats=_formats(),
            data_loader=_batches()[rank::world_size],
            forward_step=_logits,
            num_calib_steps=2,
            num_score_steps=2,
            method="kl_div",
            verbose=False,
        )


def test_distributed_kv_search_refuses_a_scale_one_rank_left_on_meta(cpu_dist_workers):
    cpu_dist_workers.run(_search_with_a_scale_left_on_meta)


def _search_refused_on_one_rank(rank, world_size, fault):
    torch.set_num_threads(1)
    # Rank 1 alone asks for another method, disables every layer, fails to fingerprint the
    # quantizers before the K/V ones, or fails to read a batch.
    options = {}
    data_loader = _batches()[rank::world_size]
    if rank == 1 and fault == "method":
        options["method"] = "gradient"
    elif rank == 1 and fault == "no_layers":
        options["disabled_layers"] = ["*"]
    elif rank == 1 and fault == "loader":

        def unreadable():
            raise OSError("an unreadable shard")

        data_loader = (unreadable() for _ in range(2))
    label = "KV-cache AutoQuantize " + {"method": "layout", "loader": "batch"}.get(
        fault, "search state"
    )
    error, match = (
        (Exception, None) if rank == 1 else (RuntimeError, f"rank 1 failed to compute {label}")
    )
    with pytest.MonkeyPatch.context() as patch:
        if rank == 1 and fault == "fingerprint":

            def unreadable(model):
                raise RuntimeError("an unreadable quantizer")

            patch.setattr(kv_cache_auto_quant, "_preceding_quantizer_signature", unreadable)
        with bounded_collectives(), pytest.raises(error, match=match):
            mtq.auto_quantize(
                get_tiny_llama(num_attention_heads=2, num_key_value_heads=1),
                constraints={"effective_bits": 8.0, "cost_model": "kv_cache"},
                quantization_formats=_formats(),
                data_loader=data_loader,
                forward_step=_logits,
                num_calib_steps=2,
                num_score_steps=2,
                **{"method": "kl_div", **options},
            )


@pytest.mark.parametrize("fault", ["method", "no_layers", "fingerprint", "loader"])
def test_distributed_kv_search_refused_on_one_rank_raises_on_every_rank(cpu_dist_workers, fault):
    cpu_dist_workers.run(partial(_search_refused_on_one_rank, fault=fault))
