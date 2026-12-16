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

"""Per-layer export must match whole-model export, and refuse what it cannot match."""

import contextlib
import copy
import json
from unittest.mock import patch

import pytest
import torch
from _test_utils.torch.transformers_models import (
    get_tiny_gemma3vl,
    get_tiny_llama,
    get_tiny_qwen3_moe,
)
from safetensors.torch import load_file, save_file

import modelopt.torch.quantization as mtq
from modelopt.torch.export.layerwise_export import (
    LAYERWISE_EXPORTER_ATTR,
    LayerwiseExporter,
    layer_shard_name,
)
from modelopt.torch.export.model_utils import get_language_model_from_vl
from modelopt.torch.export.unified_export_hf import export_hf_checkpoint

NUM_LAYERS = 4
_ON_ATTENTION = "modelopt.torch.export.layerwise_export._kv_scales_on_attention"
CALIB_BATCHES = [torch.randint(0, 32, (1, 16)) for _ in range(2)]


def _calib(model):
    for batch in CALIB_BATCHES:
        model(batch.cuda())


def _build_model():
    torch.manual_seed(0)
    model = get_tiny_llama(num_hidden_layers=NUM_LAYERS).cuda().eval()
    # get_tiny_llama leaves this unset, but export reads it to detect multimodal models.
    model.config.architectures = ["LlamaForCausalLM"]
    return model


def _layerwise_quantize(model, cfg, extra_state_dict=None, export_model=None):
    """Attach the exporter, calibrate, then finish the checkpoint.

    ``export_model`` names a wider root than the calibrated model, as a VLM pipeline does;
    omitted, calibration builds and announces its own.
    """
    if export_model is not None:
        setattr(
            model,
            LAYERWISE_EXPORTER_ATTR,
            LayerwiseExporter(export_model, cfg["algorithm"]["layerwise"]["export_dir"]),
        )
    mtq.quantize(model, cfg, _calib)
    getattr(model, LAYERWISE_EXPORTER_ATTR).finalize(extra_state_dict=extra_state_dict)
    return model


def _layerwise_cfg(export_dir, checkpoint_dir, base=None):
    cfg = copy.deepcopy(base or mtq.FP8_DEFAULT_CFG)
    cfg["algorithm"] = {
        "method": "max",
        "layerwise": {
            "enable": True,
            "export_dir": str(export_dir),
            "checkpoint_dir": str(checkpoint_dir),
            # max is amax-only, so the layer weights the shard captured stay valid.
            "calib_mutates_weights": False,
        },
    }
    return cfg


def _load_checkpoint(export_dir):
    index = export_dir / "model.safetensors.index.json"
    shards = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.exists()
        else ["model.safetensors"]
    )
    tensors = {}
    for shard in shards:
        tensors.update(load_file(str(export_dir / shard)))
    return tensors


def _assert_same_checkpoint(expected, actual):
    assert set(expected) == set(actual), (
        f"key mismatch: missing={sorted(set(expected) - set(actual))}, "
        f"extra={sorted(set(actual) - set(expected))}"
    )
    for key, want in expected.items():
        got = actual[key]
        assert got.dtype == want.dtype and got.shape == want.shape, f"{key}: dtype/shape differs"
        assert torch.equal(got.float(), want.float()), f"{key}: values differ"


def _assert_same_quant_config(baseline_dir, export_dir):
    """The metadata a loader reads, which tensor equality never covers.

    ``get_quant_config`` reports on the quantizer modules, and per-layer export replaces
    them as it goes, so a config read too late describes an unquantized model while the
    weights are packed.
    """
    for name, key in (
        ("hf_quant_config.json", "quantization"),
        ("config.json", "quantization_config"),
    ):
        want, got = baseline_dir / name, export_dir / name
        assert want.is_file() == got.is_file(), (
            f"{name}: present in baseline={want.is_file()} but exported={got.is_file()}"
        )
        if not want.is_file():
            continue
        expected = json.loads(want.read_text()).get(key)
        actual = json.loads(got.read_text()).get(key)
        assert actual == expected, (
            f"{name}[{key}] differs:\n  baseline={expected}\n  fused={actual}"
        )


def _fp8_cfg():
    return copy.deepcopy(mtq.FP8_DEFAULT_CFG)


def _kv_cache_cfg():
    return mtq.update_quant_cfg_with_kv_cache_quant(
        copy.deepcopy(mtq.FP8_DEFAULT_CFG), copy.deepcopy(mtq.FP8_KV_CFG["quant_cfg"])
    )


def test_layerwise_export_resolves_mixed_kv_cache_formats(tmp_path):
    model = get_tiny_llama(num_hidden_layers=2).eval()
    model.config.architectures = ["LlamaForCausalLM"]
    mtq.quantize(
        model,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "model.layers.0.self_attn.*[kv]_bmm_quantizer",
                    "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
                    "enable": True,
                },
                {
                    "quantizer_name": "model.layers.1.self_attn.*[kv]_bmm_quantizer",
                    "cfg": {
                        "num_bits": (2, 1),
                        "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                        "constant_amax": 1.0,
                    },
                    "enable": True,
                },
            ],
            "algorithm": None,
        },
    )
    exporter = LayerwiseExporter(model, tmp_path)
    exporter.bind(list(model.model.layers))

    assert exporter._kv_cache_format == {
        "model.layers.0.self_attn": {"quant_algo": "FP8"},
        "model.layers.1.self_attn": {"quant_algo": "NVFP4"},
    }


def _nvfp4_cfg():
    """NVFP4 with o_proj left unquantized.

    Layerwise calibration leaves ``self_attn.o_proj``'s input amax at 0 on every layer but
    the last, so a full-NVFP4 model cannot be exported by *any* path -- a pre-existing bug
    unrelated to per-layer export. The shipped NVFP4 layerwise recipes are experts-only and
    never quantize o_proj, which is why it has gone unnoticed. Excluding it here keeps this
    test on the behaviour it is meant to cover: q/k/v and gate/up scale fusion.
    """
    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    cfg["quant_cfg"].append({"quantizer_name": "*o_proj*", "enable": False})
    return cfg


def _mixed_fp8_nvfp4_cfg():
    """FP8 attention, NVFP4 MLP -- a layer whose format depends on where you look.

    ``get_quantization_format`` returns the first format found, so gating fusion on it
    reports fp8 here and silently skips fusing the NVFP4 groups. o_proj stays unquantized
    for the reason in :func:`_nvfp4_cfg`.
    """
    nvfp4 = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    numerics = next(
        e["cfg"] for e in nvfp4["quant_cfg"] if e.get("quantizer_name") == "*weight_quantizer"
    )
    fp8 = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    fp8_numerics = next(
        e["cfg"] for e in fp8["quant_cfg"] if e.get("quantizer_name") == "*weight_quantizer"
    )
    return {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*self_attn*weight_quantizer", "cfg": copy.deepcopy(fp8_numerics)},
            {"quantizer_name": "*self_attn*input_quantizer", "cfg": copy.deepcopy(fp8_numerics)},
            {"quantizer_name": "*mlp*weight_quantizer", "cfg": copy.deepcopy(numerics)},
            {"quantizer_name": "*mlp*input_quantizer", "cfg": copy.deepcopy(numerics)},
            {"quantizer_name": "*o_proj*", "enable": False},
        ]
    }


def _int4_awq_cfg():
    return copy.deepcopy(mtq.INT4_AWQ_CFG)


def _nvfp4_awq_cfg():
    cfg = copy.deepcopy(mtq.NVFP4_AWQ_LITE_CFG)
    cfg["quant_cfg"].append({"quantizer_name": "*o_proj*", "enable": False})
    return cfg


@pytest.fixture(scope="module")
def baseline_checkpoint(tmp_path_factory):
    """A normal layerwise calibration followed by a separate whole-model export."""
    export_dir = tmp_path_factory.mktemp("baseline")
    cfg = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    cfg["algorithm"] = {"method": "max", "layerwise": {"enable": True}}
    model = mtq.quantize(_build_model(), cfg, _calib)
    export_hf_checkpoint(model, export_dir=export_dir)
    return _load_checkpoint(export_dir)


@contextlib.contextmanager
def _dies_at_layer(layer_idx: int):
    """Lose the session mid-model, the way a GPU timeout would."""
    real = LayerwiseExporter.export_layer

    def die(self, idx, *args, **kwargs):
        if idx == layer_idx:
            raise RuntimeError("interrupted")
        return real(self, idx, *args, **kwargs)

    with patch.object(LayerwiseExporter, "export_layer", die):
        yield


@pytest.mark.parametrize("interrupt_at", [None, 2], ids=["fresh", "resumed"])
@pytest.mark.parametrize(
    ("make_cfg", "layerwise_extra", "expected_key_suffix"),
    [
        # NVFP4 fuses q/k/v and gate/up scales, so per-layer rediscovery has to match.
        pytest.param(_nvfp4_cfg, {}, ("weight_scale_2",), id="nvfp4"),
        # The probe runs the layer directly, so the capture must leave it in "original".
        pytest.param(
            _nvfp4_cfg,
            {"get_qdq_activations_from_prev_layer": True},
            ("weight_scale_2",),
            id="nvfp4_qdq_from_prev_layer",
        ),
        # A layer holding two formats must still fuse the one that needs it.
        pytest.param(_mixed_fp8_nvfp4_cfg, {}, None, id="mixed_fp8_nvfp4"),
        # KV scales only survive if the format is read off the whole quant config: from
        # the root module alone it is None, and the per-tensor pass then asserts on the
        # first *_bmm_quantizer._amax it sees.
        pytest.param(_kv_cache_cfg, {}, ("k_scale", "v_scale"), id="kv_cache"),
        pytest.param(_fp8_cfg, {}, None, id="fp8"),
    ],
)
def test_export_matches_whole_model_export(
    tmp_path, make_cfg, layerwise_extra, expected_key_suffix, interrupt_at
):
    """Exporting per layer during calibration must yield the same checkpoint.

    ``interrupt_at`` crosses every config with a lost-session resume, since the two
    interact: a resumed run re-enters the export path part-way through the model.
    """
    baseline_dir = tmp_path / "baseline"
    base = make_cfg()
    base["algorithm"] = {"method": "max", "layerwise": {"enable": True, **layerwise_extra}}
    export_hf_checkpoint(mtq.quantize(_build_model(), base, _calib), export_dir=baseline_dir)

    export_dir = tmp_path / "fused"
    cfg = _layerwise_cfg(export_dir, tmp_path / "ckpt", base=make_cfg())
    cfg["algorithm"]["layerwise"].update(layerwise_extra)
    if interrupt_at is not None:
        with _dies_at_layer(interrupt_at), pytest.raises(RuntimeError, match="interrupted"):
            mtq.quantize(_build_model(), cfg, _calib)
    _layerwise_quantize(_build_model(), cfg)

    exported = _load_checkpoint(export_dir)
    if expected_key_suffix:
        assert any(k.endswith(expected_key_suffix) for k in exported), (
            f"no {expected_key_suffix} keys in the exported checkpoint"
        )
    _assert_same_checkpoint(_load_checkpoint(baseline_dir), exported)
    _assert_same_quant_config(baseline_dir, export_dir)
    # The directory must be loadable on its own, with no follow-up export call.
    for artifact in ("config.json", "hf_quant_config.json", "model.safetensors.index.json"):
        assert (export_dir / artifact).is_file(), f"{artifact} missing"


@pytest.mark.parametrize("save_modelopt_state", [False, True])
def test_config_only_export_is_finishable(tmp_path, recwarn, save_modelopt_state):
    """No caller-supplied exporter: calibration builds one and announces it to be finished.

    Held in a local instead, the run would leave layer shards with no tail, index or config.
    Finalize clears the announcement, or the exporter follows the model into save/deepcopy.
    """
    export_dir = tmp_path / "fused"
    model = _build_model()
    mtq.quantize(model, _layerwise_cfg(export_dir, tmp_path / "ckpt"), _calib)

    exporter = getattr(model, LAYERWISE_EXPORTER_ATTR, None)
    assert exporter is not None, "calibration did not attach the exporter it built"
    recwarn.clear()
    export_hf_checkpoint(model, export_dir=export_dir, save_modelopt_state=save_modelopt_state)
    assert any("save_modelopt_state" in str(w.message) for w in recwarn) == save_modelopt_state
    for artifact in ("model-tail.safetensors", "model.safetensors.index.json", "config.json"):
        assert (export_dir / artifact).is_file(), f"{artifact} missing"
    assert getattr(model, LAYERWISE_EXPORTER_ATTR, None) is None, (
        "the exporter is still attached after the export finished"
    )


def test_only_the_pass_owning_export_dir_exports(tmp_path, baseline_checkpoint):
    """Only the entry that sets export_dir may drive the exporter.

    An earlier layerwise pass reaching it would convert every layer into export form before
    this pass has calibrated it, capturing an intermediate state in the shards.
    """
    export_dir = tmp_path / "fused"
    cfg = _layerwise_cfg(export_dir, tmp_path / "ckpt")
    layerwise = cfg["algorithm"]["layerwise"]
    # Its own checkpoint_dir: a manifest completed by pass 1 would make pass 2 resume past
    # every layer.
    first = copy.deepcopy(layerwise)
    del first["export_dir"]
    first["checkpoint_dir"] = str(tmp_path / "ckpt_first")
    cfg["algorithm"] = [
        {"method": "max", "layerwise": first},
        {"method": "max", "layerwise": copy.deepcopy(layerwise)},
    ]
    model = _build_model()
    setattr(model, LAYERWISE_EXPORTER_ATTR, LayerwiseExporter(model, export_dir))
    exported_by = []
    real = LayerwiseExporter.export_layer

    def record(self, idx, *args, **kwargs):
        exported_by.append(idx)
        return real(self, idx, *args, **kwargs)

    with patch.object(LayerwiseExporter, "export_layer", record):
        mtq.quantize(model, cfg, _calib)
    getattr(model, LAYERWISE_EXPORTER_ATTR).finalize()

    assert exported_by == list(range(NUM_LAYERS)), (
        f"each layer must be exported exactly once, by the owning pass; got {exported_by}"
    )
    _assert_same_checkpoint(baseline_checkpoint, _load_checkpoint(export_dir))


def test_exporter_rooted_off_the_calibrated_layers_is_refused(tmp_path):
    """layer_idx only means the same thing on both sides while the layer lists match."""
    torch.manual_seed(0)
    model = get_tiny_llama(num_hidden_layers=NUM_LAYERS).cuda().eval()
    model.config.architectures = ["LlamaForCausalLM"]
    other = get_tiny_llama(num_hidden_layers=NUM_LAYERS + 1).cuda().eval()
    other.config.architectures = ["LlamaForCausalLM"]

    export_dir = tmp_path / "fused"
    setattr(model, LAYERWISE_EXPORTER_ATTR, LayerwiseExporter(other, export_dir))
    with pytest.raises(RuntimeError, match="layer_idx would not agree"):
        mtq.quantize(model, _layerwise_cfg(export_dir, tmp_path / "ckpt"), _calib)


def test_orphaned_tensors_reach_the_tail_shard(tmp_path):
    """MTP weights load after calibration, so they can only be passed once it is over."""
    export_dir = tmp_path / "fused"
    orphans = {
        "mtp.layers.0.weight": torch.ones(4, 4, dtype=torch.bfloat16),
        "mtp.norm.weight": torch.ones(4, dtype=torch.bfloat16),
    }
    _layerwise_quantize(
        _build_model(), _layerwise_cfg(export_dir, tmp_path / "ckpt"), extra_state_dict=orphans
    )

    exported = _load_checkpoint(export_dir)
    for key, value in orphans.items():
        assert key in exported, f"{key} missing from the exported checkpoint"
        assert torch.equal(exported[key].cpu(), value)
    weight_map = json.loads((export_dir / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(orphans) <= set(weight_map), "orphans written but left out of the index"


def test_vlm_export_follows_the_documented_flow(tmp_path):
    """quantize(language_model) then export_hf_checkpoint(vlm), with no layerwise plumbing.

    The exporter finds the language model itself, and export_hf_checkpoint dispatches to it,
    so a VLM caller writes the same two lines a plain LLM does.
    """
    torch.manual_seed(0)
    # sliding_window past the calibration length: the tiny default (16) masks against a
    # shorter window than the batch and the text forward fails before export is reached.
    vlm = get_tiny_gemma3vl(tie_word_embeddings=False, sliding_window=1024).cuda().eval()
    # The plain attribute is what TiedWeightMap reads; the config kwarg only reaches text_config.
    vlm.all_tied_weights_keys = {}
    language_model = get_language_model_from_vl(vlm)[-1]

    export_dir = tmp_path / "fused"
    cfg = _layerwise_cfg(export_dir, tmp_path / "ckpt")
    LayerwiseExporter(vlm, export_dir)
    mtq.quantize(language_model, cfg, _calib)
    export_hf_checkpoint(vlm, export_dir=export_dir)

    exported = _load_checkpoint(export_dir)
    assert any(k.startswith("language_model.model.layers.") for k in exported), (
        "decoder keys lost the VLM namespace"
    )
    assert any(k.startswith("vision_tower.") for k in exported), "the vision tower was not exported"
    assert getattr(vlm, LAYERWISE_EXPORTER_ATTR, None) is None
    assert getattr(language_model, LAYERWISE_EXPORTER_ATTR, None) is None


def test_exporter_root_widens_the_checkpoint_to_the_parent(tmp_path):
    """Rooting the exporter at the parent is what puts the shards in its namespace."""
    torch.manual_seed(0)
    parent = get_tiny_llama(num_hidden_layers=NUM_LAYERS).cuda().eval()
    parent.config.architectures = ["LlamaForCausalLM"]
    inner = parent.model

    export_dir = tmp_path / "fused"
    _layerwise_quantize(inner, _layerwise_cfg(export_dir, tmp_path / "ckpt"), export_model=parent)

    exported = _load_checkpoint(export_dir)
    assert any(k.startswith("model.layers.") for k in exported), (
        "layer keys lost the parent namespace"
    )
    assert any(k.startswith("lm_head") for k in exported), "the parent's tail was not exported"


def test_index_resolves_every_key_to_the_shard_holding_it(tmp_path):
    """A loader resolves keys through the index; tensor equality never exercises that.

    A weight_map entry naming the wrong shard compares equal to a whole-model export and
    still fails in vLLM or transformers.
    """
    export_dir = tmp_path / "fused"
    _layerwise_quantize(_build_model(), _layerwise_cfg(export_dir, tmp_path / "ckpt"))

    weight_map = json.loads((export_dir / "model.safetensors.index.json").read_text())["weight_map"]
    on_disk = {}
    for shard in sorted(set(weight_map.values())):
        assert (export_dir / shard).is_file(), f"index names a missing shard {shard}"
        on_disk.update(dict.fromkeys(load_file(export_dir / shard), shard))

    assert set(weight_map) == set(on_disk), "index and shards disagree on which keys exist"
    assert all(on_disk[k] == v for k, v in weight_map.items()), "key routed to the wrong shard"


def test_layerwise_export_replaces_resume_artifacts(tmp_path):
    """The shards are the resume artifact, so per-layer weight copies are not written."""
    checkpoint_dir = tmp_path / "ckpt"
    _layerwise_quantize(_build_model(), _layerwise_cfg(tmp_path / "fused", checkpoint_dir))

    assert not list(checkpoint_dir.rglob("weights.pt"))
    assert not list(checkpoint_dir.rglob("quantizer_buffers.pt"))
    # output_meta is not reconstructible from exported weights, so it stays.
    assert list(checkpoint_dir.rglob("output_meta.pt"))
    # The cached activations are the bulk of the resume dir, and only the committed
    # boundary's are resumable -- keeping one per layer would dwarf the checkpoint.
    assert not list(checkpoint_dir.rglob("next_inputs.pt")), (
        "a completed run has nothing to resume from, so no activation cache should remain"
    )


def test_resume_skips_exported_layers(tmp_path, baseline_checkpoint):
    """A run resuming mid-model must still produce the full, correct checkpoint."""
    export_dir = tmp_path / "fused"
    checkpoint_dir = tmp_path / "ckpt"
    # Die partway, the way a lost GPU session would: only the committed boundary is
    # resumable, so rewinding a *finished* run's manifest would not reproduce this state.
    with _dies_at_layer(2), pytest.raises(RuntimeError, match="interrupted"):
        _layerwise_quantize(_build_model(), _layerwise_cfg(export_dir, checkpoint_dir))

    assert (export_dir / layer_shard_name(1)).is_file(), "layer 1 was never committed"
    assert not (export_dir / layer_shard_name(2)).exists(), "layer 2 should not have landed"

    # Shards 0..1 are on disk and must be reused rather than recalculated.
    _layerwise_quantize(_build_model(), _layerwise_cfg(export_dir, checkpoint_dir))

    _assert_same_checkpoint(baseline_checkpoint, _load_checkpoint(export_dir))


def test_resume_without_matching_shards_fails_fast(tmp_path):
    """Mismatched checkpoint/export dirs must fail before recalibrating, not at the end."""
    checkpoint_dir = tmp_path / "ckpt"
    _layerwise_quantize(_build_model(), _layerwise_cfg(tmp_path / "fused", checkpoint_dir))

    manifest_path = checkpoint_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["last_completed_layer"] = 1
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(RuntimeError, match="shards are missing"):
        _layerwise_quantize(
            _build_model(), _layerwise_cfg(tmp_path / "empty_export", checkpoint_dir)
        )


def test_complete_manifest_finalizes_without_recalibrating(tmp_path, baseline_checkpoint):
    """A crash between the last shard and finalize must cost only the finalize.

    detect_resume_point returns None once the manifest is complete, so start_layer falls
    back to 0 and every layer would be recalculated and overwritten.
    """
    export_dir = tmp_path / "fused"
    checkpoint_dir = tmp_path / "ckpt"
    _layerwise_quantize(_build_model(), _layerwise_cfg(export_dir, checkpoint_dir))

    # What a crash after the final ckpt.save looks like: every shard and a complete
    # manifest on disk, but no tail, index or config yet.
    (export_dir / "model-tail.safetensors").unlink()
    (export_dir / "model.safetensors.index.json").unlink()
    layer_mtimes = {p.name: p.stat().st_mtime for p in export_dir.glob("model-layer-*.safetensors")}
    assert layer_mtimes

    _layerwise_quantize(_build_model(), _layerwise_cfg(export_dir, checkpoint_dir))

    # The layer shards must be reused verbatim, not rewritten.
    for name, mtime in layer_mtimes.items():
        assert (export_dir / name).stat().st_mtime == mtime, f"{name} was rewritten"
    _assert_same_checkpoint(baseline_checkpoint, _load_checkpoint(export_dir))


@pytest.mark.parametrize("old_shards", [True, False], ids=["old_shards", "current_shards"])
@pytest.mark.parametrize("finalize_only", [False, True], ids=["partial", "finalize_only"])
def test_resume_refuses_shards_without_attention_kv_scales(tmp_path, old_shards, finalize_only):
    """A model exported with attention-level KV scales must not resume onto shards without them."""
    export_dir = tmp_path / "fused"
    cfg = _layerwise_cfg(export_dir, tmp_path / "ckpt", base=_kv_cache_cfg())
    # Shards from an older ModelOpt, which wrote only the k_proj / v_proj names.
    with patch(_ON_ATTENTION, return_value=not old_shards):
        if finalize_only:
            # A crash after the last shard: no tail, index or config yet.
            _layerwise_quantize(_build_model(), cfg)
            (export_dir / "model-tail.safetensors").unlink()
            (export_dir / "model.safetensors.index.json").unlink()
        else:
            with _dies_at_layer(2), pytest.raises(RuntimeError, match="interrupted"):
                _layerwise_quantize(_build_model(), cfg)

    with patch(_ON_ATTENTION, return_value=True):
        if old_shards:
            with pytest.raises(RuntimeError, match="written by an older ModelOpt"):
                _layerwise_quantize(_build_model(), cfg)
            return
        _layerwise_quantize(_build_model(), cfg)
    keys = _load_checkpoint(export_dir)
    for i in range(NUM_LAYERS):
        attn = f"model.layers.{i}.self_attn"
        for name in ("k_proj.k_scale", "v_proj.v_scale", "k_scale", "v_scale"):
            assert f"{attn}.{name}" in keys


@pytest.mark.parametrize("damage", ["deleted", "no_resume_point"])
def test_shards_without_resume_record_refuse(tmp_path, damage):
    """A lost resume record must not silently overwrite finished shards.

    Either way start_layer falls back to 0, so assert_shards_present checks nothing.
    """
    export_dir = tmp_path / "fused"
    checkpoint_dir = tmp_path / "ckpt"
    _layerwise_quantize(_build_model(), _layerwise_cfg(export_dir, checkpoint_dir))

    manifest = checkpoint_dir / "manifest.json"
    if damage == "deleted":
        manifest.unlink()
    else:
        record = json.loads(manifest.read_text())
        record.pop("last_completed_layer")
        manifest.write_text(json.dumps(record))

    with pytest.raises(RuntimeError, match="no usable resume record"):
        _layerwise_quantize(_build_model(), _layerwise_cfg(export_dir, checkpoint_dir))


def test_export_without_checkpoint_dir_may_overwrite(tmp_path):
    """Used directly, without checkpoint_dir, there is no resume to lose.

    ``hf_ptq`` derives one from ``--export_path`` so its users get resume by default; a
    library caller that omits it is opting out, and re-exporting from scratch is then the
    documented behaviour rather than an error.
    """
    export_dir = tmp_path / "fused"
    cfg = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    cfg["algorithm"] = {
        "method": "max",
        "layerwise": {"enable": True, "export_dir": str(export_dir)},
    }
    mtq.quantize(_build_model(), cfg, _calib)
    mtq.quantize(_build_model(), copy.deepcopy(cfg), _calib)  # must not raise


def _build_moe_model():
    torch.manual_seed(0)
    model = get_tiny_qwen3_moe(num_experts=16, num_experts_per_tok=1).cuda().eval()
    model.config.architectures = ["Qwen3MoeForCausalLM"]
    return model


@pytest.mark.parametrize(
    "make_cfg",
    [
        pytest.param(_fp8_cfg, id="quantized"),
        # `enable: False` leaves the quantizer module in place, so this refuses too --
        # excluding lm_head from quantization is not a way past the gate.
        pytest.param(
            lambda: {**_fp8_cfg(), "quant_cfg": [{"quantizer_name": "*", "enable": False}]},
            id="quantizers_disabled",
        ),
    ],
)
def test_tied_embeddings_are_refused(tmp_path, make_cfg):
    """Every tie_word_embeddings model is refused, which is why export needs no tie handling."""
    torch.manual_seed(0)
    model = get_tiny_llama(num_hidden_layers=NUM_LAYERS, tie_word_embeddings=True).cuda().eval()
    model.config.architectures = ["LlamaForCausalLM"]

    cfg = _layerwise_cfg(tmp_path / "fused", tmp_path / "ckpt", base=make_cfg())
    with pytest.raises(NotImplementedError, match="weight-tied quantized modules"):
        mtq.quantize(model, cfg, _calib)


@pytest.mark.parametrize("carry_auxiliary_weight", [False, True])
def test_moe_export_matches(tmp_path, carry_auxiliary_weight):
    """Packing fused experts must not reclassify their source tensors as unplaced."""
    source = tmp_path / "source"
    source.mkdir()
    baseline, layerwise = _build_moe_model(), _build_moe_model()
    source_state = {k: v.cpu().contiguous() for k, v in baseline.state_dict().items()}
    auxiliary_key = "mtp.eh_proj.weight"
    if carry_auxiliary_weight:
        source_state[auxiliary_key] = torch.ones(2, 2, dtype=torch.bfloat16)
    save_file(source_state, source / "model.safetensors")
    for model in (baseline, layerwise):
        # No load-time record, so the unplaced keys are derived: the layerwise exporter's at
        # bind, before it packs the experts.
        model._modelopt_source_checkpoint = str(source)

    baseline_dir = tmp_path / "baseline"
    base = _nvfp4_cfg()
    base["algorithm"] = {"method": "max", "layerwise": {"enable": True}}
    export_hf_checkpoint(mtq.quantize(baseline, base, _calib), export_dir=baseline_dir)

    export_dir = tmp_path / "fused"
    mtq.quantize(
        layerwise, _layerwise_cfg(export_dir, tmp_path / "ckpt", base=_nvfp4_cfg()), _calib
    )
    export_hf_checkpoint(layerwise, export_dir=export_dir)

    exported = _load_checkpoint(export_dir)
    _assert_same_checkpoint(_load_checkpoint(baseline_dir), exported)
    _assert_same_quant_config(baseline_dir, export_dir)
    if carry_auxiliary_weight:
        assert torch.equal(exported[auxiliary_key], source_state[auxiliary_key])


def test_export_consumes_the_model_without_affecting_the_checkpoint(tmp_path):
    """Per-layer export converts each layer in place; the shard is written first.

    The layer is dead state by then -- the next layer's inputs were captured before the
    call, and resume skips finished layers in favour of their shards. What must not drift
    is the checkpoint, so this pins that the in-place conversion is invisible to it.
    """
    baseline_dir = tmp_path / "baseline"
    base = _nvfp4_cfg()
    base["algorithm"] = {"method": "max", "layerwise": {"enable": True}}
    export_hf_checkpoint(mtq.quantize(_build_model(), base, _calib), export_dir=baseline_dir)

    export_dir = tmp_path / "fused"
    model = _layerwise_quantize(
        _build_model(),
        _layerwise_cfg(export_dir, tmp_path / "ckpt", base=_nvfp4_cfg()),
    )

    _assert_same_checkpoint(_load_checkpoint(baseline_dir), _load_checkpoint(export_dir))
    # The returned model is in export form, which is why hf_ptq forces --skip_generate.
    packed = [
        n
        for n, m in model.named_modules()
        if hasattr(m, "weight_scale") or hasattr(m, "input_scale")
    ]
    assert packed, "expected the exported model to be left in export form"


@pytest.mark.parametrize(
    ("make_cfg", "method", "match"),
    [
        # Visible from the config: int4_awq is keyed on num_bits/SequentialQuantizer.
        pytest.param(_int4_awq_cfg, "max", "awq", id="int4_awq_from_config"),
        # Only visible afterwards: the NVFP4 discriminators (_pre_quant_scale,
        # svdquant_lora_a) are registered by the calibrator, so the constructor's gate
        # sees plain nvfp4 and the check has to run again on the first exported layer.
        pytest.param(_nvfp4_awq_cfg, "awq_lite", "nvfp4_awq", id="nvfp4_awq_after_calibration"),
    ],
)
def test_awq_is_refused(tmp_path, make_cfg, method, match):
    """AWQ needs the pre-quant-scale steps, which are still whole-model."""
    cfg = _layerwise_cfg(tmp_path / "fused", tmp_path / "ckpt", base=make_cfg())
    cfg["algorithm"]["method"] = method
    cfg["algorithm"]["layerwise"]["calib_mutates_weights"] = method != "max"

    with pytest.raises(NotImplementedError, match=match):
        mtq.quantize(_build_model(), cfg, _calib)
