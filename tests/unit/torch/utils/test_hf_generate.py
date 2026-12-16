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

"""Tests for ``modelopt.torch.utils.plugins.hf_generate``."""

import contextlib
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from _test_utils.torch.transformers_models import get_tiny_llama, get_tiny_tokenizer
from transformers import GenerationMixin

from modelopt.torch.utils.distributed import DistributionPlan, set_distribution_plan
from modelopt.torch.utils.plugins import hf_generate
from modelopt.torch.utils.plugins.hf_generate import (
    generate_excludes_prompt,
    keep_the_experts_implementation,
    run_text_only_generation,
    run_vl_preview_generation,
    run_vlm_preview,
)

_CKPT = "/ckpt/model"


@pytest.mark.parametrize("wrapped", [False, True], ids=["the-model", "a-model-around-it"])
def test_a_preview_keeps_generate_from_switching_the_experts_implementation(monkeypatch, wrapped):
    """On a GPU, ``generate`` switches a ``grouped_mm`` MoE's experts to ``batched_mm`` for decoding,
    which ModelOpt's quantizers do not intercept (the preview after PTQ decodes unquantized experts)
    and which Transformers refuses for an FSDP2-wrapped class (``FSDPQwen3MoeForCausalLM does not
    support setting experts implementation``). The hook ``generate`` enters is out of the way for the
    preview, and back after it, also when the previewed model generates through a submodule, as a
    Nemotron-VL model's ``chat`` generates through its language model."""
    entered = []

    @contextmanager
    def switch(self):
        entered.append(type(self).__name__)
        raise ValueError(f"{type(self).__name__} does not support setting experts implementation.")
        yield

    monkeypatch.setattr(GenerationMixin, "_optimize_model_for_decode", switch)
    model = get_tiny_llama()
    # The model around it has no hook of its own; the preview generates through the inner one.
    previewed = torch.nn.ModuleDict({"language_model": model}) if wrapped else model
    input_ids = torch.tensor([[1, 2, 3]])

    # Some releases enter the hook only for the decode steps after the first token.
    with pytest.raises(ValueError, match="does not support setting experts implementation"):
        model.generate(input_ids, max_new_tokens=3)
    with keep_the_experts_implementation(previewed):
        model.generate(input_ids, max_new_tokens=3)

    assert entered == ["LlamaForCausalLM"]  # only the first, unprotected call reached the hook
    assert "_optimize_model_for_decode" not in vars(model)


def test_a_model_without_the_decode_hook_is_previewed_as_it_is():
    model = torch.nn.Linear(1, 1)

    with keep_the_experts_implementation(model):
        assert "_optimize_model_for_decode" not in vars(model)
    assert not hasattr(model, "_optimize_model_for_decode")


def test_a_decode_hook_on_the_model_itself_is_put_back_and_previews_nest():
    """A hook bound on the model instance is restored rather than dropped, and a preview inside
    another leaves the outer one's stand-in in place."""
    model = torch.nn.Linear(1, 1)
    own = model._optimize_model_for_decode = object()

    with keep_the_experts_implementation(model):
        with keep_the_experts_implementation(model):
            pass
        assert model._optimize_model_for_decode is nullcontext

    assert model._optimize_model_for_decode is own


class _PreviewModel(torch.nn.Module):
    """A model whose ``generate`` records the kwargs each preview passes it, and how often it entered
    the decode hook that Transformers' ``generate`` enters to switch a MoE's experts."""

    def __init__(self, plan=None):
        super().__init__()
        self.config = SimpleNamespace(is_encoder_decoder=False, model_type="qwen3_moe")
        self.calls = []
        self.switches = 0
        if plan is not None:
            set_distribution_plan(self, plan)

    @contextlib.contextmanager
    def _optimize_model_for_decode(self):
        self.switches += 1
        yield

    def generate(self, input_ids, **kwargs):
        self.calls.append(kwargs)
        with self._optimize_model_for_decode():
            return torch.cat([input_ids, input_ids[:, :1]], dim=1)


_PREVIEW_PLANS = pytest.mark.parametrize(
    ("plan", "lockstep"),
    [
        (None, False),
        (DistributionPlan(4), False),
        (DistributionPlan(4, ep_size=4), True),
        (DistributionPlan(4, dense="fsdp"), True),
        (DistributionPlan(1, dense="fsdp"), False),
    ],
    ids=["single_process", "replicated", "expert_parallel", "fsdp2", "one_rank_fsdp2"],
)


@_PREVIEW_PLANS
def test_a_sharded_nemotron_vl_model_previews_in_lockstep(monkeypatch, plan, lockstep):
    """The Nemotron-VL preview's text, fallback and image generations keep a sharded model's ranks
    decoding together too."""
    recorded = {}
    keeps = lambda model: "_optimize_model_for_decode" in vars(model)  # noqa: E731
    monkeypatch.setattr(
        hf_generate,
        "run_text_only_generation",
        lambda model, tokenizer, question, config, *args: recorded.update(
            text=config, text_keeps_the_experts=keeps(model)
        ),
    )
    monkeypatch.setattr(
        hf_generate,
        "run_vl_preview_generation",
        lambda model, tokenizer, path, stage, trust, kwargs, images_dir: recorded.update(
            image=kwargs, image_keeps_the_experts=keeps(model)
        ),
    )
    model = _PreviewModel(plan)

    run_vlm_preview(
        model, get_tiny_tokenizer(), torch.tensor([[1, 2, 3]]), _CKPT, "stage", allow_fallback=True
    )

    expected = {"synced_gpus": True} if lockstep else {}
    assert recorded["text"].get("synced_gpus", False) == lockstep
    assert recorded["image"] == expected
    assert recorded["text_keeps_the_experts"] and recorded["image_keeps_the_experts"]
    assert "_optimize_model_for_decode" not in vars(model)
    assert model.calls[0].get("synced_gpus", False) == lockstep  # the fallback generate


@pytest.mark.parametrize(("lockstep", "raises"), [({}, False), ({"synced_gpus": True}, True)])
def test_a_failed_text_only_vl_preview_stops_a_sharded_run(lockstep, raises):
    class _ChatModel:
        def chat(self, *args, **kwargs):
            raise RuntimeError("the preview failed on this rank")

    run = lambda: run_text_only_generation(  # noqa: E731
        _ChatModel(), None, "question", dict(lockstep), _CKPT
    )

    if raises:
        with pytest.raises(RuntimeError, match="failed on this rank"):
            run()
    else:
        assert run() is None


@pytest.mark.parametrize("generation_kwargs", [None, {"synced_gpus": True}])
def test_the_vl_image_preview_generates_with_the_kwargs_it_is_handed(
    monkeypatch, tmp_path, generation_kwargs
):
    """run_vl_preview_generation hands the kwargs it is given to the model's chat(), in its config."""
    # Pillow is optional: only the image preview needs it.
    pil_image = pytest.importorskip("PIL.Image")

    (tmp_path / "images").mkdir()
    pil_image.new("RGB", (4, 4)).save(tmp_path / "images" / "example1a.jpeg")
    monkeypatch.setattr(
        hf_generate.AutoImageProcessor, "from_pretrained", lambda *args, **kwargs: lambda images: {}
    )
    received = []

    class _ChatModel:
        device = torch.device("cpu")

        def chat(self, tokenizer, question, generation_config, **image_features):
            received.append(generation_config)
            return "a picture"

    run_vl_preview_generation(
        _ChatModel(),
        SimpleNamespace(eos_token_id=0),
        _CKPT,
        "stage",
        False,
        generation_kwargs,
        images_dir=tmp_path / "images",
    )

    assert len(received) == 1
    assert received[0].get("synced_gpus", False) == (generation_kwargs is not None)


@pytest.mark.parametrize(
    "images",
    ["found", "missing", "no_dir"],
    ids=["a_peer_has_none", "no_rank_has_one", "this_rank_has_no_images_dir"],
)
def test_the_ranks_of_a_sharded_model_skip_the_image_preview_together(
    monkeypatch, tmp_path, images
):
    """Each node reads the sample images from its own checkout, which may have none: the repository
    ships none. A rank that previewed alone would wait for its peers in lockstep, so a rank with an
    image skips when a peer has none, and when no rank has one, they all skip without stopping. A
    rank given no images directory looks up no image, so needs no Pillow, and still answers its
    peers, which skip with it even when they found one."""
    if images == "no_dir":
        monkeypatch.setattr(
            hf_generate, "_load_sample_image", lambda images_dir: pytest.fail("looked up an image")
        )
    else:
        # Pillow is optional: only the image preview needs it, its sample-image lookup included.
        pil_image = pytest.importorskip("PIL.Image")
        monkeypatch.setattr(
            hf_generate.AutoImageProcessor,
            "from_pretrained",
            lambda *args, **kwargs: lambda images: {},
        )
        if images == "found":
            (tmp_path / "images").mkdir()
            pil_image.new("RGB", (4, 4)).save(tmp_path / "images" / "example1a.jpeg")
    answers = []

    def all_reduce(label, fn, combine):
        # This rank's answer, and a peer's: one that found an image when this rank has no directory.
        answers.append(fn())
        return combine([answers[-1], images == "no_dir"])

    monkeypatch.setattr(hf_generate, "all_reduce", all_reduce)

    class _ChatModel:
        device = torch.device("cpu")

        def chat(self, *args, **kwargs):
            pytest.fail("this rank previewed without its peers")

    preview = run_vl_preview_generation(
        _ChatModel(),
        SimpleNamespace(eos_token_id=0),
        _CKPT,
        "stage",
        False,
        {"synced_gpus": True},
        **({} if images == "no_dir" else {"images_dir": tmp_path / "images"}),
    )

    assert preview is None
    assert answers == [images == "found"]


def _config(model_type: str, is_encoder_decoder: bool) -> SimpleNamespace:
    return SimpleNamespace(
        model_type=model_type, is_encoder_decoder=is_encoder_decoder, architectures=None
    )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (_config("longt5", True), True),
        (_config("plbart", True), True),
        (_config("t5gemma", True), True),
        (_config("whisper", True), True),
        (_config("llama", False), False),
        # Structurally encoder-decoder, but generate() returns prompt+canvas concatenated.
        (_config("diffusion_gemma", True), False),
    ],
)
def test_generate_excludes_prompt(config: SimpleNamespace, expected: bool):
    assert generate_excludes_prompt(SimpleNamespace(config=config)) is expected
