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

"""Expert-parallel adapter for Kimi-K3 (``kimi_k3``), whose kimi_linear backbone is remote code.

The checkpoint's modeling is not available here, so the tests build a stand-in remote module -- the
classes and functions the adapter patches, with the per-expert ``nn.ModuleList`` MoE the remote code
ships -- and check what the adapter does to it on tiny CPU tensors. Every process-wide patch is
undone after each test.
"""

import copy
import sys
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch
from _test_utils.torch.kimi_k3_remote import remote_module
from torch import nn

transformers = pytest.importorskip("transformers")

from packaging.version import Version

if Version(transformers.__version__) < Version("5.8"):
    pytest.skip("Kimi-K3 expert parallelism needs transformers >= 5.8", allow_module_level=True)

import transformers.conversion_mapping as cm
import transformers.dynamic_module_utils as dmu
import transformers.utils.generic as hf_generic

from modelopt.torch.export.quant_aware_conversion import build_reverse_name_mapper
from modelopt.torch.models import _onfly_decompress, _remote_code, get_spec
from modelopt.torch.models.kimi_k3 import ep as kimi_k3


def _restore(monkeypatch, owner, name):
    """Have ``monkeypatch`` put ``owner.<name>`` back after the test, or remove it if it was absent."""
    if hasattr(owner, name):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    else:
        monkeypatch.setattr(owner, name, None, raising=False)
        monkeypatch.delattr(owner, name)


@pytest.fixture
def private_conversion_registry(monkeypatch):
    """Let a test register conversion mappings without leaking them into transformers' registry."""
    monkeypatch.setattr(cm, "_checkpoint_conversion_mapping_cache", None)  # rebuilt on first use
    if hasattr(cm, "USER_REGISTERED_MAPPINGS"):  # transformers >= 5.13
        monkeypatch.setattr(cm, "USER_REGISTERED_MAPPINGS", set(cm.USER_REGISTERED_MAPPINGS))


def _config(**overrides):
    """A tiny kimi_linear MoE config: 4 routed experts, top-2, run in a 6-wide latent space."""
    fields = {
        "num_experts": 4,
        "num_experts_per_token": 2,
        "hidden_size": 8,
        "routed_expert_hidden_size": 6,
        "moe_intermediate_size": 5,
        "hidden_act": "silu",
        "activation_situ_beta": 1.5,
        "activation_situ_linear_beta": 0.25,
        "latent_moe_use_norm": True,
        "num_shared_experts": 1,
        "num_expert_group": 1,
        "topk_group": 1,
        "moe_renormalize": True,
        "routed_scaling_factor": 2.5,
        "rms_norm_eps": 1e-6,
        "_experts_implementation": "grouped_mm",
    }
    return SimpleNamespace(**{**fields, **overrides})


def _load(converters, checkpoint):
    """Route, collect and fuse ``checkpoint`` the way transformers' loader does."""
    per_target = {}
    for key, tensor in checkpoint.items():
        for conv in converters:
            target, pattern = conv.rename_source_key(key)
            if pattern is not None:
                break
        else:
            raise AssertionError(f"no converter claims {key}")
        future = Future()
        future.set_result(tensor)
        per_target.setdefault(target, copy.deepcopy(conv)).add_tensor(target, key, pattern, future)
    fused = {}
    for target, conv in per_target.items():
        fused.update(conv.convert(target))
    return fused


# --------------------------------------------------------------------------- the fused experts


# The checkpoint's MoE block in the variants its config can select (a reviewer's check of the
# patched block against the shipped code ran the same seven).
_MOE_VARIANTS = {
    "latent-norm-situ": {},
    "latent-no-norm": {"latent_moe_use_norm": False},
    "no-latent": {"routed_expert_hidden_size": None},
    "grouped-routing": {"num_expert_group": 4, "topk_group": 2},
    "no-shared-experts": {"num_shared_experts": None},
    "silu-no-renorm": {"hidden_act": "silu", "moe_renormalize": False},
    "situ-no-linear-beta": {"activation_situ_linear_beta": None},
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("overrides", list(_MOE_VARIANTS.values()), ids=list(_MOE_VARIANTS))
def test_the_patched_block_reproduces_the_remote_per_expert_forward(overrides, dtype):
    """Swapping the per-expert ModuleList for the fused module keeps the output of a block that
    computes what the checkpoint's computes: the latent projections, the latent RMSNorm and the
    shared experts stay around the fused call, w1 / w3 / w2 are the gate rows, the up rows and the
    down of the fused params, the router's picks and scaled weights reach the fused experts as they
    are, and a ``situ`` model hands the full [gate; up] row to the remote ``SituAndMul``. A block
    built before the patch, as a model loaded earlier in the process holds, keeps its per-expert
    experts and its own forward."""
    remote = remote_module()
    config = _config(
        **{
            "num_experts": 16,
            "num_experts_per_token": 4,
            "hidden_size": 64,
            "routed_expert_hidden_size": 48,
            "moe_intermediate_size": 32,
            "hidden_act": "situ",
            "activation_situ_beta": 4.0,
            "activation_situ_linear_beta": 25.0,
            "num_shared_experts": 2,
            **overrides,
        }
    )
    reference = remote.KimiSparseMoeBlock(config)
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in reference.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * 0.5 / param.shape[-1] ** 0.5)
        bias = reference.gate.e_score_correction_bias
        bias.copy_(0.05 * torch.randn(bias.shape, generator=gen))
        if (norm := getattr(reference, "routed_expert_norm", None)) is not None:
            norm.weight.copy_(0.5 + torch.rand(norm.weight.shape, generator=gen))
    reference.to(dtype)
    hidden_states = torch.randn(3, 11, config.hidden_size, generator=gen).to(dtype)
    with torch.no_grad():
        expected = reference(hidden_states)

    kimi_k3._patch_kimi_moe_block(remote)
    with torch.no_grad():
        torch.testing.assert_close(reference(hidden_states), expected, rtol=0, atol=0)
    block = remote.KimiSparseMoeBlock(config)
    assert not isinstance(block.experts, nn.ModuleList)
    dense = {k: v for k, v in reference.state_dict().items() if not k.startswith("experts.")}
    result = block.load_state_dict(dense, strict=False)
    assert sorted(result.missing_keys) == ["experts.down_proj", "experts.gate_up_proj"]
    assert not result.unexpected_keys
    block.to(dtype)
    with torch.no_grad():
        gate_up = [torch.cat([m.w1.weight, m.w3.weight]) for m in reference.experts]
        block.experts.gate_up_proj.copy_(torch.stack(gate_up))
        block.experts.down_proj.copy_(torch.stack([m.w2.weight for m in reference.experts]))
        torch.testing.assert_close(block(hidden_states), expected)


# ---------------------------------------------------------------------------- weight conversion


@pytest.mark.usefixtures("private_conversion_registry")
def test_registered_conversions_fuse_w1_w3_into_gate_up_and_stack_w2():
    """transformers builds no weight conversions for remote code unless they are registered. The
    registered pair fuses the checkpoint's per-expert w1 (gate) and w3 (up) into
    ``gate_up_proj = [w1; w3]`` and stacks w2 into ``down_proj``, under the VLM's prefix."""
    kimi_k3._register_kimi_k3_conversions()
    converters = cm.get_checkpoint_conversion_mapping("kimi_linear")
    n_experts, inter, hidden = 3, 2, 4
    shapes = {"w1": (inter, hidden), "w3": (inter, hidden), "w2": (hidden, inter)}
    gen = torch.Generator().manual_seed(0)
    weights = {
        (name, e): torch.randn(shape, generator=gen)
        for e in range(n_experts)
        for name, shape in shapes.items()
    }
    prefix = "language_model.model.layers.1.block_sparse_moe.experts."

    fused = _load(converters, {f"{prefix}{e}.{name}.weight": w for (name, e), w in weights.items()})

    gate_up = [torch.cat([weights["w1", e], weights["w3", e]]) for e in range(n_experts)]
    assert torch.equal(fused[prefix + "gate_up_proj"], torch.stack(gate_up))
    down = [weights["w2", e] for e in range(n_experts)]
    assert torch.equal(fused[prefix + "down_proj"], torch.stack(down))


@pytest.mark.usefixtures("private_conversion_registry")
def test_packed_experts_export_under_the_checkpoints_names():
    """The decompressor rewrites the registered converters to read the packed experts, and the model
    keeps the rewritten ones as the conversions its load ran. The export names the experts back
    through them, so they reverse as the fusion they rewrote: to the checkpoint's ``w1``/``w3``/``w2``,
    not to ModelOpt's ``gate_proj``/``up_proj``/``down_proj``."""
    kimi_k3._register_kimi_k3_conversions()
    packed = [
        _onfly_decompress._compressedify(conv, None, None, ("weight_packed", "weight_scale"))
        for conv in cm.get_checkpoint_conversion_mapping("kimi_linear")
    ]
    expert = "model.layers.1.block_sparse_moe.experts.0."

    to_checkpoint = build_reverse_name_mapper(
        SimpleNamespace(_weight_conversions=packed), tensor_keys=True
    )

    exported = [
        to_checkpoint(f"{expert}{part}.weight") for part in ("gate_proj", "up_proj", "down_proj")
    ]
    assert exported == [f"{expert}{leaf}.weight" for leaf in ("w1", "w3", "w2")]


# ------------------------------------------------------------------------------------- prepare

_AUTO_MAP = {"AutoModelForCausalLM": "modeling_kimi_k3.KimiK3ForConditionalGeneration"}


@pytest.fixture(autouse=True)
def no_load_patched_for_good(monkeypatch):
    """Each test leaves none of the patches ``prepare`` keeps on the checkpoint's code transformers
    loads later (``_remote_code.keep_patched``)."""
    monkeypatch.setattr(dmu, "get_class_in_module", dmu.get_class_in_module)
    monkeypatch.setattr(_remote_code, "_KEPT_PATCHES", {})


@pytest.fixture(autouse=True)
def unquantized_checkpoints_on_disk(monkeypatch):
    """The checkpoints these tests name are stand-ins with no ``config.json``: prepare reads each as
    an unquantized one. The test of that read puts the real one back."""
    monkeypatch.setattr(kimi_k3, "_checkpoint_quantized", lambda ckpt_path: False)


@pytest.fixture
def remote_checkpoint(monkeypatch):
    """The checkpoint's remote code, a fresh stand-in that importing it registers; the shims
    prepare installs on transformers are undone after the test."""
    remote = remote_module("transformers_modules.stub.modeling_kimi_k3")

    def import_remote_class(class_ref, ckpt_path, **kwargs):
        monkeypatch.setitem(sys.modules, remote.__name__, remote)
        return remote.KimiK3ForConditionalGeneration

    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", import_remote_class)
    monkeypatch.setattr(dmu, "get_cached_module_file", dmu.get_cached_module_file)
    _restore(monkeypatch, hf_generic, "OutputRecorder")
    return remote


def _prepare(config):
    return kimi_k3.prepare(config, ckpt_path="/ckpt", trust_remote_code=True)


@pytest.mark.usefixtures("private_conversion_registry", "remote_checkpoint")
def test_prepare_sets_the_plan_and_a2a_experts_and_hands_the_quant_config_to_the_decompressor(
    monkeypatch,
):
    """The plan goes on the text config (its globs are written against the language model) and is
    the one the spec states for a run that skips prepare, the experts forward is ``torch_a2a``, the
    kimi_linear fusion is registered, and the decompressor sees the compressed-tensors config before
    it is dropped at every level the decompressor reads one (so transformers builds no competing
    quantizer)."""
    seen = []
    monkeypatch.setattr(
        _onfly_decompress,
        "install_onfly_decompress",
        lambda cfg: seen.append((cfg.quantization_config, cfg.text_config.quantization_config)),
    )
    quant = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    text = SimpleNamespace(quantization_config=quant.copy())
    config = SimpleNamespace(text_config=text, quantization_config=quant.copy(), auto_map=_AUTO_MAP)
    config.llm_config = SimpleNamespace(quantization_config=quant.copy())

    assert _prepare(config) is config

    assert text.base_model_ep_plan == kimi_k3.BASE_MODEL_EP_PLAN
    assert text.base_model_ep_plan is not kimi_k3.BASE_MODEL_EP_PLAN
    assert text.base_model_ep_plan == get_spec("kimi_k3").ep_spec.prepared_ep_plan
    assert not hasattr(config, "base_model_ep_plan")
    assert text._experts_implementation == "torch_a2a"
    registered = cm.get_checkpoint_conversion_mapping("kimi_linear")
    assert any("block_sparse_moe.experts.*.w1.weight" in c.source_patterns for c in registered)
    assert seen == [(quant, quant)]
    assert config.quantization_config is None
    assert text.quantization_config is None
    assert config.llm_config.quantization_config is None


@pytest.mark.usefixtures("private_conversion_registry")
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        # Without the checkpoint there is no modeling code to patch: the plan and the fusion would
        # name fused experts the unpatched per-expert modeling never builds.
        ({"trust_remote_code": True}, "needs the checkpoint's path"),
        # transformers' get_class_from_dynamic_module runs the checkpoint's code without checking
        # trust_remote_code.
        ({"ckpt_path": "/ckpt"}, "trust_remote_code=True"),
    ],
    ids=["no-checkpoint", "untrusted-checkpoint"],
)
def test_prepare_refuses_before_changing_anything(monkeypatch, kwargs, match):
    monkeypatch.setattr(
        kimi_k3,
        "_force_load_remote_modeling",
        lambda *args: pytest.fail("the checkpoint's code was imported"),
    )
    text = SimpleNamespace()

    assert match in kimi_k3.prepare_refusal(SimpleNamespace(text_config=text), **kwargs)
    with pytest.raises(ValueError, match=match):
        kimi_k3.prepare(SimpleNamespace(text_config=text), **kwargs)
    assert vars(text) == {}
    registered = cm.get_checkpoint_conversion_mapping("kimi_linear") or []
    assert not any("block_sparse_moe.experts.*.w1.weight" in c.source_patterns for c in registered)
