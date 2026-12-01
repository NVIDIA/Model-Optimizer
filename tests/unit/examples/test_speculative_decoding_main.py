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

"""The speculative-decoding entrypoint, examples/speculative_decoding/main.py.

Lives under ``tests/unit`` rather than ``tests/examples/`` so CI runs it on every
change: the example lanes cover a fixed allowlist.
"""

import importlib.util
import json
import pickle
import sys
import types
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

from _test_utils.torch.speculative.dflash import get_dflash_config
from _test_utils.torch.speculative.mtp import (
    TinyMTPAdapter,
    write_dsv4_mtp_checkpoint,
    write_native_mtp_checkpoint,
)
from _test_utils.torch.transformers_models import get_tiny_tokenizer

import modelopt.torch.speculative as mtsp
from modelopt.recipe import load_recipe
from modelopt.recipe.config import (
    ModelOptDFlashRecipe,
    ModelOptEagleRecipe,
    ModelOptExternalDraftRecipe,
    ModelOptMedusaRecipe,
)
from modelopt.torch.speculative.mtp import adapter as adapter_registry

_EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "speculative_decoding"

VOCAB = 64
HIDDEN = 32


@pytest.fixture(scope="module")
def main_mod():
    """Import the entrypoint by path; its sibling modules need the example dir on sys.path."""
    sys.path.insert(0, str(_EXAMPLE_DIR))
    try:
        spec = importlib.util.spec_from_file_location("sd_main", _EXAMPLE_DIR / "main.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except ImportError as e:  # optional example-only deps
        pytest.skip(f"speculative_decoding/main.py not importable: {e}")
    finally:
        sys.path.pop(0)
    return module


def _tiny_causal_lm(vocab_size=VOCAB, hidden=HIDDEN):
    cfg = transformers.LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    return transformers.LlamaForCausalLM(cfg)


class _FakeTok:
    """Enough of a tokenizer for the vocabulary checks; both sides share one vocab."""

    def __init__(self, vocab=None):
        self._vocab = {chr(i): i for i in range(VOCAB)} if vocab is None else dict(vocab)

    def get_vocab(self):
        return dict(self._vocab)

    def __len__(self):
        return len(self._vocab)


def _recipe(**data):
    return ModelOptExternalDraftRecipe.model_validate(
        {
            "metadata": {"description": "d"},
            "model": {"model_name_or_path": "base"},
            "draft_model_name_or_path": "draft",
            "data": data,
        }
    )


@pytest.fixture
def stub_tokenizers(monkeypatch, main_mod):
    monkeypatch.setattr(
        main_mod.transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: _FakeTok()),
    )


def _training_args():
    return types.SimpleNamespace(training_seq_len=128, device=torch.device("cpu"), cp_size=1)


@pytest.fixture
def native_setup(main_mod, tmp_path, monkeypatch):
    monkeypatch.setitem(adapter_registry._ADAPTERS, TinyMTPAdapter.name, TinyMTPAdapter)
    # HF argument normalization writes this variable; keep it local to the test.
    monkeypatch.setenv("FSDP_CPU_RAM_EFFICIENT_LOADING", "false")
    tokenizer = get_tiny_tokenizer()
    source = write_native_mtp_checkpoint(tmp_path, vocab_size=len(tokenizer))
    tokenizer.save_pretrained(source)
    recipe = load_recipe(
        "models/deepseek-ai/DeepSeek-V4-Pro/speculative_decoding/mtp_boost",
        overrides=[
            f"model.model_name_or_path={source}",
            f"data.offline_data_path={tmp_path / 'offline'}",
            f"training.output_dir={tmp_path / 'output'}",
            f"mtp.mtp_adapter={TinyMTPAdapter.name}",
            "mtp.mtp_use_torch_compile=false",
            "training.bf16=false",
            "training.tf32=false",
            "training.report_to=[]",
        ],
    )
    args = main_mod.HfTrainingArguments(**recipe.training.model_dump(), use_cpu=True)
    return recipe, args


@pytest.mark.parametrize("rank", [0, 1])
def test_native_mtp_setup(main_mod, native_setup, monkeypatch, rank):
    """Recipe FSDP2 settings load frozen targets and materialize nonzero-rank parameters."""
    recipe, args = native_setup
    monkeypatch.setattr(main_mod, "is_master", lambda: rank == 0)
    assert recipe.training.fsdp_config["version"] == 2
    assert args.fsdp_plugin_args["fsdp_version"] == 2
    assert args.fsdp_plugin_args["cpu_ram_efficient_loading"] is True
    create = main_mod.mtsp.create_native_mtp_boost_model
    constructed_on = []

    def capture_construction(*a, **kwargs):
        model = create(*a, **kwargs)
        constructed_on.append(kwargs["device"])
        assert all(p.is_meta == (rank != 0) for p in model.parameters())
        return model

    monkeypatch.setattr(main_mod.mtsp, "create_native_mtp_boost_model", capture_construction)
    model, tokenizer = main_mod.setup_native_mtp(recipe, args)
    assert constructed_on == ["meta" if rank else "cpu"]
    assert model.mtp_config.mtp_adapter == TinyMTPAdapter.name
    assert len(tokenizer) == model.config.vocab_size
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert all(p.requires_grad for p in model.eagle_module.parameters())
    for module in (model.embed_tokens, model.lm_head, model.norm):
        assert all(not p.requires_grad for p in module.parameters())
    if rank == 0:
        torch.testing.assert_close(model.embed_tokens.weight, model.lm_head.weight, rtol=0, atol=0)
        monkeypatch.delenv("FSDP_TRANSFORMER_CLS_TO_WRAP", raising=False)
        plugin = main_mod.FullyShardedDataParallelPlugin(**args.fsdp_plugin_args)
        assert plugin.transformer_cls_names_to_wrap is None
        main_mod._validate_native_mtp_fsdp(plugin, model)


def test_native_mtp_materializes_tied_weights_once(main_mod, native_setup, tmp_path, monkeypatch):
    pytest.importorskip("transformers.models.deepseek_v4.modeling_deepseek_v4")
    recipe, args = native_setup
    native = tmp_path / "tied"
    native.mkdir()
    tokenizer = get_tiny_tokenizer()
    write_dsv4_mtp_checkpoint(native, tied=True, vocab_size=len(tokenizer))
    tokenizer.save_pretrained(native)
    recipe.model.model_name_or_path = str(native)
    recipe.mtp.mtp_adapter = "deepseek_v4"
    monkeypatch.setattr(main_mod, "is_master", lambda: False)
    model, _ = main_mod.setup_native_mtp(recipe, args)
    assert model.embed_tokens.weight is model.lm_head.weight
    assert model.lm_head.weight.device.type == "cpu"


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("data", "offline_data_path", None),
        ("training", "cp_size", 2),
        ("training", "remove_unused_columns", True),
        ("training", "ar_validate_steps", 1),
        ("data", "draft_vocab_cache", "unused"),
        ("model", "config_overrides", {"hidden_size": 8}),
        ("data", "offline_feature_key_mapping", None),
        ("data", "offline_feature_key_mapping", {"raw": "draft_hidden_states"}),
        ("model", "model_name_or_path", None),
        ("training", "fsdp_config", {"version": 1}),
        ("training", "fsdp_config", {"version": 2, "auto_wrap_policy": "NO_WRAP"}),
        ("training", "fsdp_config", {"version": 2, "state_dict_type": "SHARDED_STATE_DICT"}),
        ("training", "fsdp_config", {"version": 2, "activation_checkpointing": True}),
        (
            "training",
            "fsdp_config",
            {"version": 2, "transformer_layer_cls_to_wrap": ["Linear"]},
        ),
    ],
)
def test_native_mtp_rejects_unsupported_setup(main_mod, native_setup, section, field, value):
    recipe, args = native_setup
    if section == "training":
        setattr(args, field, value)
        if field == "fsdp_config":
            args.fsdp_plugin_args = args._process_fsdp_args()
    else:
        values = getattr(recipe, section).model_dump()
        values[field] = value
        setattr(recipe, section, type(getattr(recipe, section)).model_validate(values))
    with pytest.raises(ValueError):
        model, _ = main_mod.setup_native_mtp(recipe, args)
        # Wrapping is validated against the effective plugin before Trainer starts training.
        plugin = main_mod.FullyShardedDataParallelPlugin(**args.fsdp_plugin_args)
        main_mod._validate_native_mtp_fsdp(plugin, model)


@pytest.mark.parametrize(
    ("dp_shard_size", "external_fsdp", "world_size"), [(2, False, 1), (1, True, 1), (1, False, 2)]
)
def test_native_mtp_requires_explicit_sharding_config(
    main_mod, native_setup, monkeypatch, dp_shard_size, external_fsdp, world_size
):
    recipe, args = native_setup
    args.fsdp_plugin_args = None
    args.dp_shard_size = dp_shard_size
    monkeypatch.setattr(args.distributed_state, "num_processes", world_size)
    monkeypatch.setenv("ACCELERATE_USE_FSDP", str(external_fsdp).lower())
    with pytest.raises(ValueError):
        main_mod.setup_native_mtp(recipe, args)


@pytest.mark.parametrize("launch_type", ["MULTI_CPU", "DEEPSPEED", "MULTI_GPU"])
def test_native_mtp_requires_active_fsdp2(main_mod, native_setup, monkeypatch, launch_type):
    recipe, args = native_setup
    monkeypatch.setattr(args.distributed_state, "num_processes", 2)
    monkeypatch.setattr(args.distributed_state, "distributed_type", launch_type)
    monkeypatch.setattr(main_mod, "_parse_cli", lambda: ("unused", False, []))
    monkeypatch.setattr(main_mod, "load_recipe", lambda *a, **kw: recipe)
    monkeypatch.setattr(main_mod, "HfTrainingArguments", lambda **kw: args)
    if launch_type != "MULTI_GPU":
        monkeypatch.setattr(
            main_mod.mtsp,
            "create_native_mtp_boost_model",
            lambda *a, **kw: pytest.fail("Unsupported launches must fail before model loading"),
        )
    # A GPU launch can request FSDP2 even if Trainer ends up with plain DDP.
    monkeypatch.setattr(main_mod, "make_speculative_data_module", lambda *a, **kw: {})
    trainer = types.SimpleNamespace(
        accelerator=types.SimpleNamespace(state=types.SimpleNamespace(), is_fsdp2=False),
        is_fsdp_enabled=False,
    )
    monkeypatch.setattr(main_mod, "EagleTrainerWithAccLog", lambda **kw: trainer)
    with pytest.raises(ValueError, match="FSDP2"):
        main_mod.train()


@pytest.mark.parametrize("rank", [0, 2])
def test_native_mtp_dry_run_has_one_global_writer(main_mod, native_setup, monkeypatch, rank):
    recipe, args = native_setup
    args.fsdp_plugin_args = None
    args.dp_shard_size = 1
    monkeypatch.setattr(args.distributed_state, "num_processes", 4)
    monkeypatch.setattr(main_mod, "is_master", lambda: rank == 0)
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setattr(main_mod, "_parse_cli", lambda: ("unused", True, []))
    monkeypatch.setattr(main_mod, "load_recipe", lambda *a, **kw: recipe)
    monkeypatch.setattr(main_mod, "HfTrainingArguments", lambda **kw: args)
    if rank:
        monkeypatch.setattr(
            main_mod.mtsp,
            "create_native_mtp_boost_model",
            lambda *a, **kw: pytest.fail("Nonwriting dry-run ranks must not load a model"),
        )
    main_mod.train()
    assert (Path(args.output_dir) / "model.safetensors").exists() == (rank == 0)


@pytest.mark.parametrize(
    ("artifact", "automatic"),
    [
        ("trainer_state.json", False),
        ("optimizer.pt", False),
        ("rng_state_1.pth", False),
        ("model.safetensors.index.json", False),
        ("index_shard", False),
        ("auto_directory", True),
        ("fsdp_shards", False),
        ("missing_optimizer.pt", True),
        ("missing_scheduler.pt", False),
        ("directory_optimizer.pt", False),
        ("missing_trainer_state.json", False),
        ("directory_trainer_state.json", True),
        ("missing_model.safetensors", True),
        ("directory_model.safetensors", False),
    ],
)
def test_native_mtp_resume_rejects_invalid_artifacts(
    main_mod, native_setup, tmp_path, monkeypatch, artifact, automatic
):
    recipe, args = native_setup
    output = tmp_path / "output"
    checkpoint = output / "checkpoint-2"
    checkpoint.mkdir(parents=True)
    for required in ("trainer_state.json", "scheduler.pt", "optimizer.pt", "model.safetensors"):
        (checkpoint / required).touch()
    outside = tmp_path / "outside"
    outside.write_text("{}")
    if artifact == "auto_directory":
        checkpoint.rename(tmp_path / "original")
        checkpoint.symlink_to(tmp_path, target_is_directory=True)
    elif artifact == "fsdp_shards":
        (checkpoint / "pytorch_model_fsdp_0").mkdir()
    elif artifact == "index_shard":
        (checkpoint / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "../../outside"}})
        )
    elif artifact.startswith(("missing_", "directory_")):
        kind, name = artifact.split("_", 1)
        (checkpoint / name).unlink()
        if kind == "directory":
            (checkpoint / name).mkdir()
    else:
        (checkpoint / artifact).unlink(missing_ok=True)
        (checkpoint / artifact).symlink_to(outside)
    args.resume_from_checkpoint = None if automatic else str(checkpoint)
    monkeypatch.setattr(main_mod, "_parse_cli", lambda: ("unused", False, []))
    monkeypatch.setattr(main_mod, "load_recipe", lambda *a, **kw: recipe)
    monkeypatch.setattr(main_mod, "HfTrainingArguments", lambda **kw: args)
    monkeypatch.setattr(
        main_mod.mtsp,
        "create_native_mtp_boost_model",
        lambda *a, **kw: pytest.fail("Resume artifacts must be checked before loading the model"),
    )
    with pytest.raises(ValueError):
        main_mod.train()


def test_native_mtp_resume_accepts_contained_shards(main_mod, tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "shard.safetensors").touch()
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "shard.safetensors"}})
    )
    (checkpoint / "optimizer.pt").touch()
    (checkpoint / "scheduler.pt").touch()
    (checkpoint / "trainer_state.json").write_text('{"global_step": 2}')
    # Explicit resume paths need not live under the new run's output directory.
    main_mod._validate_native_mtp_resume(checkpoint, fsdp=False)
    # FSDP requires its full model state even when HF weights are present.
    (checkpoint / "optimizer.bin").touch()
    with pytest.raises(ValueError):
        main_mod._validate_native_mtp_resume(checkpoint, fsdp=True)
    (checkpoint / "pytorch_model_fsdp.bin").touch()
    main_mod._validate_native_mtp_resume(checkpoint, fsdp=True)


@pytest.mark.parametrize(
    ("mode", "recipe_cls", "config"),
    [
        ("medusa", ModelOptMedusaRecipe, {"medusa_num_heads": 2}),
        ("eagle", ModelOptEagleRecipe, {"eagle_use_torch_compile": False}),
        ("dflash", ModelOptDFlashRecipe, get_dflash_config()),
    ],
)
def test_converted_model_setup_round_trip(main_mod, tmp_path, mode, recipe_cls, config):
    """Fresh/FSDP setup converts the base; HF resume preserves the saved draft weights."""
    tokenizer = get_tiny_tokenizer()
    base = _tiny_causal_lm(vocab_size=len(tokenizer))
    source = tmp_path / "base"
    base.save_pretrained(source)
    tokenizer.save_pretrained(source)
    recipe = recipe_cls.model_validate(
        {
            "metadata": {"description": "setup round trip"},
            "model": {"model_name_or_path": str(source)},
            mode: config,
        }
    )
    model, tokenizer = main_mod.setup_converted_model(recipe, _training_args(), None, mode=mode)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(0.25)
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    restored, restored_tokenizer = main_mod.setup_converted_model(
        recipe, _training_args(), str(checkpoint), mode=mode
    )
    assert set(dict(main_mod.modelopt_state(restored)["modelopt_state_dict"])) == {mode}
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    assert restored_tokenizer.get_vocab() == tokenizer.get_vocab()

    # A distributed checkpoint has no consolidated HF weights; Trainer will load its shards.
    sharded_checkpoint = tmp_path / "sharded"
    (sharded_checkpoint / "pytorch_model_fsdp_0").mkdir(parents=True)
    rebuilt, _ = main_mod.setup_converted_model(
        recipe, _training_args(), str(sharded_checkpoint), mode=mode
    )
    assert set(dict(main_mod.modelopt_state(rebuilt)["modelopt_state_dict"])) == {mode}
    torch.testing.assert_close(
        rebuilt.get_input_embeddings().weight, base.get_input_embeddings().weight, rtol=0, atol=0
    )


def test_resume_of_a_converted_checkpoint_does_not_reconvert(main_mod, tmp_path):
    """A checkpoint this mode writes carries modelopt_state, so it restores already converted.

    Converting it a second time raises ``TypeError: Cannot create a consistent method
    resolution order``, so any HF-format resume died at startup.
    """
    tokenizer = get_tiny_tokenizer()
    draft = _tiny_causal_lm(vocab_size=len(tokenizer))
    mtsp.convert(draft, [("external", {})])
    draft.save_pretrained(tmp_path / "ckpt")
    tokenizer.save_pretrained(tmp_path / "ckpt")

    restored = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "ckpt")
    assert main_mod.ModeloptStateManager.is_converted(restored), (
        "checkpoint did not restore as converted; this test no longer covers the bug"
    )

    base = _tiny_causal_lm(vocab_size=len(tokenizer), hidden=2 * HIDDEN)
    base.save_pretrained(tmp_path / "base")
    tokenizer.save_pretrained(tmp_path / "base")
    recipe = _recipe(offline_data_path="/tmp/hidden")
    recipe.model.model_name_or_path = str(tmp_path / "base")
    recipe.model.use_fake_base_for_offline = True
    recipe.draft_model_name_or_path = str(tmp_path / "ckpt")
    out, _ = main_mod.setup_external_draft(
        recipe, _training_args(), checkpoint=str(tmp_path / "ckpt")
    )
    assert main_mod.ModeloptStateManager.is_converted(out)
    torch.testing.assert_close(out.state_dict(), draft.state_dict(), rtol=0, atol=0)
    # The head is not part of the draft's own state, so a resume must re-attach it.
    torch.testing.assert_close(
        out._base_lm_head.weight, base.get_output_embeddings().weight, rtol=0, atol=0
    )


def test_exported_architecture_survives_a_resume(main_mod, stub_tokenizers, tmp_path):
    """A second convert would nest the dynamic class and export it as ``architectures``."""
    draft = _tiny_causal_lm()
    mtsp.convert(draft, [("external", {})])
    draft.save_pretrained(tmp_path / "ckpt")
    restored = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "ckpt")

    main_mod.setup_external_draft(
        _recipe(offline_data_path="/tmp/hidden"),
        _training_args(),
        base_model=_tiny_causal_lm(hidden=2 * HIDDEN),
        draft=restored,
    )
    restored.save_pretrained(tmp_path / "out")
    config = transformers.AutoConfig.from_pretrained(tmp_path / "out")
    assert config.architectures == ["LlamaForCausalLM"], (
        f"draft exported as {config.architectures}; serving frameworks key off this name"
    )


def test_dry_run_is_exempt_from_the_data_source_requirement(main_mod, stub_tokenizers):
    """The shipped recipe carries no data path, so it derives mode="online".

    --dry_run only validates the recipe and writes an untrained checkpoint, so it must
    not require a dataset -- matching the data_path check in train().
    """
    recipe = _recipe()
    assert recipe.data.mode == "online"
    base = _tiny_causal_lm(hidden=2 * HIDDEN)

    with pytest.raises(ValueError, match="no online path"):
        main_mod.setup_external_draft(
            recipe, _training_args(), base_model=base, draft=_tiny_causal_lm()
        )

    draft, _ = main_mod.setup_external_draft(
        recipe, _training_args(), base_model=base, draft=_tiny_causal_lm(), dry_run=True
    )
    assert draft is not None


def test_resume_honours_an_edited_external_section(main_mod, stub_tokenizers, tmp_path):
    """An edited `external:` section must take effect on resume, not be silently dropped.

    The restore replays the config saved in the checkpoint, so skipping convert also
    skips modify(). Resuming with a changed objective would then train the old one while
    the printed recipe reports the new -- a plausible loss curve and the wrong draft.
    """
    draft = _tiny_causal_lm()
    mtsp.convert(draft, [("external", {"external_loss": "soft_ce"})])
    draft.save_pretrained(tmp_path / "ckpt")
    restored = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "ckpt")
    assert restored.external_loss == "soft_ce", "checkpoint did not carry the objective"

    recipe = _recipe(offline_data_path="/tmp/hidden")
    recipe.external.external_loss = "tvd_deploy"
    out, _ = main_mod.setup_external_draft(
        recipe,
        _training_args(),
        base_model=_tiny_causal_lm(hidden=2 * HIDDEN),
        draft=restored,
    )
    assert out.external_loss == "tvd_deploy", (
        f"resume trained {out.external_loss!r} while the recipe asked for 'tvd_deploy'"
    )

    # modify() writes only the live attributes, so the stored state has to be updated too:
    # otherwise the next checkpoint records the objective the draft was never trained under
    # and a restore outside main.py hands that back.
    out.save_pretrained(tmp_path / "out")
    again = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "out")
    assert again.external_loss == "tvd_deploy", (
        f"checkpoint recorded {again.external_loss!r}; the draft was trained with 'tvd_deploy'"
    )


def test_context_parallelism_is_rejected(main_mod, stub_tokenizers):
    """Nothing in this mode shards the sequence, so cp_size > 1 must refuse, not run.

    main.py sets model.eagle_cp_size unconditionally further down, so without this the
    draft trains with CP configured and silently ignored.
    """
    args = _training_args()
    args.cp_size = 2
    with pytest.raises(ValueError, match="context parallelism"):
        main_mod.setup_external_draft(
            _recipe(offline_data_path="/tmp/hidden"),
            args,
            base_model=_tiny_causal_lm(hidden=2 * HIDDEN),
            draft=_tiny_causal_lm(),
        )


@pytest.mark.parametrize(("mode", "seq_len"), [("streaming", 128), ("offline", 129)])
def test_dflash_context_parallel_needs_divisible_offline_data(main_mod, mode, seq_len):
    recipe = types.SimpleNamespace(data=types.SimpleNamespace(mode=mode))
    args = types.SimpleNamespace(cp_size=2, training_seq_len=seq_len)
    with pytest.raises(ValueError, match="cp_size"):
        main_mod.check_dflash_context_parallel(None, recipe, args)


def test_caller_supplied_base_tokenizer_is_used(main_mod, monkeypatch):
    """The fresh path already holds the base tokenizer; it must not be re-fetched."""
    calls = []

    def _from_pretrained(cls, *a, **k):
        calls.append(a[0] if a else None)
        return _FakeTok()

    monkeypatch.setattr(
        main_mod.transformers.AutoTokenizer, "from_pretrained", classmethod(_from_pretrained)
    )
    main_mod.setup_external_draft(
        _recipe(offline_data_path="/tmp/hidden"),
        _training_args(),
        base_model=_tiny_causal_lm(hidden=2 * HIDDEN),
        draft=_tiny_causal_lm(),
        base_tokenizer=_FakeTok(),
    )
    assert calls == ["draft"], f"base tokenizer re-loaded: {calls}"


# None: a fresh draft; otherwise the swap flag the checkpoint was trained with
@pytest.mark.parametrize("saved_swap", [None, False, True])
def test_vocab_swap_skips_only_an_already_swapped_draft(main_mod, monkeypatch, saved_swap):
    """Swapping a base-indexed draft again scrambles its trained rows; equal widths hide it."""
    draft_tok = _FakeTok({chr(i): VOCAB - 1 - i for i in range(VOCAB)})  # reversed ids
    monkeypatch.setattr(
        main_mod.transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, name, *a, **k: draft_tok if name == "draft" else _FakeTok()),
    )
    recipe = _recipe(offline_data_path="/tmp/hidden")
    recipe.external.external_vocab_swap = True
    draft = _tiny_causal_lm()
    if saved_swap is not None:
        mtsp.convert(draft, [("external", {"external_vocab_swap": saved_swap})])
    before = draft.get_input_embeddings().weight.data.clone()

    main_mod.setup_external_draft(
        recipe, _training_args(), base_model=_tiny_causal_lm(hidden=2 * HIDDEN), draft=draft
    )
    after = draft.get_input_embeddings().weight.data
    assert torch.equal(after, before if saved_swap else before.flip(0))


def test_resuming_a_different_speculative_mode_is_refused(main_mod, stub_tokenizers, tmp_path):
    """A checkpoint from another speculative mode must fail with a clear message.

    The skip-convert guard only asks whether *some* speculative mode is present, so without
    this an eagle/dflash checkpoint would skip the convert, never become an external draft,
    and die later on an unrelated attribute.
    """
    draft = _tiny_causal_lm()
    mtsp.convert(draft, [("eagle", {})])
    draft.save_pretrained(tmp_path / "ckpt")
    restored = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "ckpt")

    with pytest.raises(ValueError, match="not 'external'"):
        main_mod.setup_external_draft(
            _recipe(offline_data_path="/tmp/hidden"),
            _training_args(),
            base_model=_tiny_causal_lm(hidden=2 * HIDDEN),
            draft=restored,
        )


def test_sparse_requires_a_tvd_objective(main_mod, stub_tokenizers):
    """soft_ce needs full teacher logits; a sparse dump only stores the truncated policy.

    Without the gate the run trains against a zero-padded distribution and the loss curve
    looks ordinary, so the refusal has to happen before training starts.
    """
    recipe = _recipe(sparse_data_path="/tmp/policy")
    recipe.external.external_loss = "soft_ce"
    with pytest.raises(ValueError, match="external_loss"):
        main_mod.setup_external_draft(
            recipe,
            _training_args(),
            base_model=_tiny_causal_lm(hidden=2 * HIDDEN),
            draft=_tiny_causal_lm(),
        )


def test_sparse_path_skips_the_base_head_attach(main_mod, stub_tokenizers):
    """The sparse dump carries the teacher's policy, so the base lm_head is never needed."""
    draft, _ = main_mod.setup_external_draft(
        _recipe(sparse_data_path="/tmp/policy"),
        _training_args(),
        base_model=_tiny_causal_lm(hidden=2 * HIDDEN),
        draft=_tiny_causal_lm(),
    )
    assert getattr(draft, "_base_lm_head", None) is None, (
        "the sparse path attached the base head it does not use"
    )


@pytest.mark.parametrize(
    ("cp_size", "full_determinism", "in_order"),
    [(1, False, False), (2, False, True), (1, True, True)],
)
def test_context_parallelism_and_full_determinism_keep_batches_in_order(
    main_mod, monkeypatch, cp_size, full_determinism, in_order
):
    """CP ranks load the same batches, and a deterministic run must not follow worker timing."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    args = types.SimpleNamespace(
        cp_size=cp_size,
        dp_shard_size=None,
        dataloader_in_order=False,
        full_determinism=full_determinism,
    )
    main_mod.init_distributed_env(args)
    assert args.dataloader_in_order == in_order


class _Scalar(torch.nn.Module):
    """The smallest model the Trainer can train and checkpoint."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, target):
        return {"loss": ((self.weight - target) ** 2).sum()}


def test_stop_step_saves_and_keeps_the_schedule(main_mod, tmp_path):
    """training.stop_step ends a job with a checkpoint; the schedule still ends at max_steps."""
    # HF's defaults: a linear decay, and no save before step 500.
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), max_steps=4, learning_rate=0.1, logging_steps=1, use_cpu=True
    )
    callbacks = [main_mod.StopAtStepCallback(2)]
    dataset = [{"target": torch.ones(1)}] * 8
    trainer = transformers.Trainer(_Scalar(), args, train_dataset=dataset, callbacks=callbacks)
    trainer.train()
    assert trainer.state.global_step == 2
    assert (tmp_path / "checkpoint-2").is_dir()
    # The linear decay still ends at max_steps = 4: update 2 runs at 3/4 of the peak.
    lrs = [log["learning_rate"] for log in trainer.state.log_history if "loss" in log]
    assert lrs == pytest.approx([0.1, 0.075])


def test_training_arguments_pickle(main_mod, monkeypatch, tmp_path):
    """Checkpoints pickle the arguments (training_args.bin), also below Python 3.12."""
    monkeypatch.setitem(sys.modules, main_mod.__name__, main_mod)
    args = main_mod.HfTrainingArguments(output_dir=str(tmp_path), use_cpu=True)
    assert pickle.loads(pickle.dumps(args)) == args
