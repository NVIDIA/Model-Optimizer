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
import json
import os
import shutil
import sys
import types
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
import transformers.core_model_loading as cml
import transformers.dynamic_module_utils as dmu
import transformers.modeling_utils as mu
import transformers.utils.generic as hf_generic
import transformers.utils.versions as versions
from _test_utils.torch import kimi_k3_tiny_modeling
from transformers.core_model_loading import build_glob_alternation
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

from modelopt.torch.export.quant_aware_conversion import build_reverse_name_mapper
from modelopt.torch.models import _onfly_decompress, _remote_code, get_spec
from modelopt.torch.models.kimi_k3 import ep as kimi_k3
from modelopt.torch.utils import distributed as dist
from modelopt.torch.utils import moe
from modelopt.torch.utils.moe import check_distributed_support
from modelopt.torch.utils.plugins import model_load_utils

ROUTES = torch.tensor([[0, 3], [1, 2], [3, 1], [2, 0], [1, 3]])  # top-2 experts of 5 tokens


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


@pytest.fixture
def restore_loader_hooks(monkeypatch):
    """Undo the process-wide transformers hooks the on-the-fly decompressor installs."""
    for owner, name in ((cml, "spawn_materialize"), (mu, "get_model_conversion_mapping")):
        monkeypatch.setattr(owner, name, getattr(owner, name))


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
        "_experts_implementation": "eager",
    }
    return SimpleNamespace(**{**fields, **overrides})


def _randomize(module, seed=0):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(torch.randn(param.shape, generator=gen))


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


def test_fused_experts_dispatch_through_the_experts_interface(monkeypatch):
    """``config._experts_implementation`` picks the forward (``torch_a2a`` under EP), so the module
    must route through transformers' ``ExpertsInterface``; and a stock implementation reading the
    fused params agrees with the eager loop, so the declared layout ([E, out, in], gated) is right."""
    routed = []
    batched_mm = ALL_EXPERTS_FUNCTIONS["batched_mm"]

    def probe(module, *args):
        routed.append(module)
        return batched_mm(module, *args)

    monkeypatch.setitem(ALL_EXPERTS_FUNCTIONS, "modelopt_test_probe", probe)
    config = _config(hidden_act="situ")
    experts = kimi_k3._build_fused_experts_class(remote_module())(
        config, config.routed_expert_hidden_size
    )
    _randomize(experts)
    gen = torch.Generator().manual_seed(1)
    tokens = torch.randn(len(ROUTES), config.routed_expert_hidden_size, generator=gen)
    route_weights = torch.rand(ROUTES.shape, generator=gen)

    with torch.no_grad():
        eager = experts(tokens, ROUTES, route_weights)
        config._experts_implementation = "modelopt_test_probe"
        dispatched = experts(tokens, ROUTES, route_weights)

    assert routed == [experts]
    torch.testing.assert_close(dispatched, eager)


def test_the_eager_loop_sums_a_tokens_results_in_the_routing_weights_dtype():
    """Kimi-K3's gate gives fp32 routing weights. The checkpoint's own ``moe_infer`` weights each
    expert's bf16 result in them, sums a token's results in fp32 and casts once, as transformers'
    grouped forwards and the ``torch_a2a`` combine do. The eager loop, the GPU test's whole-model
    reference, must sum the same way: summed in bf16, every result is rounded on the way."""
    config = _config(hidden_act="situ")
    experts = kimi_k3._build_fused_experts_class(remote_module())(
        config, config.routed_expert_hidden_size
    )
    _randomize(experts)
    experts.to(torch.bfloat16)
    gen = torch.Generator().manual_seed(2)
    num_tokens, width = 64, config.routed_expert_hidden_size
    tokens = torch.randn(num_tokens, width, generator=gen).to(torch.bfloat16)
    # Two experts per token: a sum of two results is the same in either order, so the reference
    # below can match the loop exactly.
    routes = torch.stack(
        [torch.randperm(config.num_experts, generator=gen)[:2] for _ in range(num_tokens)]
    )
    route_weights = torch.rand(routes.shape, generator=gen)

    with torch.no_grad():
        got = experts(tokens, routes, route_weights)
        # Each expert's bf16 result on the tokens routed to it, in the loop's row order, combined as
        # moe_infer combines them.
        results = torch.empty(num_tokens, 2, width, dtype=torch.bfloat16)
        for e in range(config.num_experts):
            slot, token = (e == routes.T).nonzero(as_tuple=True)
            gate_up = nn.functional.linear(tokens[token], experts.gate_up_proj[e])
            results[token, slot] = nn.functional.linear(
                experts._apply_gate(gate_up), experts.down_proj[e]
            )
        want = (results.float() * route_weights[..., None]).sum(dim=1).to(torch.bfloat16)

    assert got.dtype == torch.bfloat16
    assert torch.equal(got, want)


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


# ------------------------------------------------------------------- weight conversion and plan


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


def test_the_registration_raises_without_the_conversion_api(monkeypatch):
    """Unregistered, the checkpoint's experts would load as MISSING: newly initialized, at full
    size on every rank. So a missing conversion API stops the load instead of warning."""
    monkeypatch.setitem(sys.modules, "transformers.conversion_mapping", None)

    with pytest.raises(ImportError):
        kimi_k3._register_kimi_k3_conversions()


@pytest.mark.usefixtures("private_conversion_registry")
def test_the_plan_the_conversions_and_the_fused_params_name_the_same_tensors():
    """Three separately written names must agree, or EP silently shards nothing: the fused module's
    parameters, the conversion targets that fill them, and the EP plan globs (matched the way
    transformers matches them). The router, latent projections and shared experts stay replicated."""
    remote = remote_module()
    kimi_k3._patch_kimi_moe_block(remote)
    layer = nn.Module()
    layer.block_sparse_moe = remote.KimiSparseMoeBlock(_config())
    model = nn.Module()
    model.layers = nn.ModuleList([layer])
    kimi_k3._register_kimi_k3_conversions()
    converters = cm.get_checkpoint_conversion_mapping("kimi_linear")
    plan = kimi_k3.BASE_MODEL_EP_PLAN
    matcher, glob_of_group, _ = build_glob_alternation(list(plan))

    def style(name):
        match = matcher.search(name)
        return plan[glob_of_group[match.lastgroup]] if match else None

    sharded = {name for name, _ in model.named_parameters() if style(name) is not None}

    assert sharded == {
        "layers.0.block_sparse_moe.experts.gate_up_proj",
        "layers.0.block_sparse_moe.experts.down_proj",
    }
    assert {style(name) for name in sharded} == {"grouped_gemm"}
    assert {name.removeprefix("layers.0.") for name in sharded} == {
        target for conv in converters for target in conv.target_patterns
    }
    assert style("layers.0.block_sparse_moe.experts") == "moe_tp_experts"


# ------------------------------------------------------------------------------------- prepare

_AUTO_MAP = {"AutoModelForCausalLM": "modeling_kimi_k3.KimiK3ForConditionalGeneration"}
_CHECKPOINT_QUANTIZED = kimi_k3._checkpoint_quantized


@pytest.fixture(autouse=True)
def no_load_patched_for_good(monkeypatch):
    """Each test starts in a process no expert-parallel Kimi-K3 load has patched, and leaves none:
    neither the record of the model types patched for every later load, nor the patches ``prepare``
    keeps on the checkpoint's code transformers loads later (``_remote_code.keep_patched``)."""
    monkeypatch.setattr(moe, "_PATCHED_EVERY_LOAD", set())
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


@pytest.fixture
def torch_a2a_unregistered(monkeypatch):
    """The process as the plan decision finds it, before anything registered torch_a2a; what the
    test registers is dropped after it."""
    experts = type(ALL_EXPERTS_FUNCTIONS)
    registered = {k: v for k, v in experts._global_mapping.items() if k != "torch_a2a"}
    monkeypatch.setattr(experts, "_global_mapping", registered)
    monkeypatch.setattr(moe, "_TORCH_A2A_REGISTERED", False)


@pytest.mark.usefixtures(
    "private_conversion_registry", "remote_checkpoint", "torch_a2a_unregistered"
)
def test_a_model_builds_from_the_prepared_config_before_the_expert_parallel_load():
    """transformers refuses to build a model whose experts implementation it has not registered, so
    prepare, which only the expert-parallel route runs, registers the one it names: a model built
    from its config before the expert-parallel load registers torch_a2a builds."""
    text = SimpleNamespace()
    _prepare(SimpleNamespace(text_config=text, auto_map=_AUTO_MAP))

    # Kimi-K3's own model is the checkpoint's code; every transformers model runs the same check.
    config = transformers.Qwen3MoeConfig(
        hidden_size=8,
        intermediate_size=8,
        moe_intermediate_size=4,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=16,
    )
    config._experts_implementation = text._experts_implementation
    with torch.device("meta"):
        transformers.Qwen3MoeForCausalLM(config)


@pytest.mark.usefixtures("private_conversion_registry", "remote_checkpoint")
def test_prepare_keeps_a_plan_the_config_already_has(monkeypatch):
    """A plan the checkpoint's config already carries describes its own layout and wins."""
    monkeypatch.setattr(_onfly_decompress, "install_onfly_decompress", lambda cfg: None)
    text = SimpleNamespace(base_model_ep_plan={"layers.*.custom": "grouped_gemm"})

    _prepare(SimpleNamespace(text_config=text, auto_map=_AUTO_MAP))

    assert text.base_model_ep_plan == {"layers.*.custom": "grouped_gemm"}


@pytest.mark.usefixtures("private_conversion_registry")
def test_prepare_with_a_checkpoint_patches_the_loaded_remote_module_once(monkeypatch):
    """Given a checkpoint, prepare imports the remote modeling through the class the config's
    ``auto_map`` names, then patches the module that *defines* the MoE block (found by class, not
    by file name, and not a VLM wrapper that merely imports it) -- a repeat prepare patches nothing
    twice -- and leaves the remote-code staging shim installed."""
    remote = remote_module()
    wrapper = types.ModuleType("kimi_k3_remote_stub_vlm")  # imports the block, defines nothing
    wrapper.KimiSparseMoeBlock = remote.KimiSparseMoeBlock
    loads = []

    def import_remote_class(class_ref, ckpt_path, **kwargs):
        loads.append((class_ref, ckpt_path, kwargs))
        for module in (wrapper, remote):  # what importing the remote code does
            monkeypatch.setitem(sys.modules, module.__name__, module)
        return remote.KimiK3ForConditionalGeneration

    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", import_remote_class)
    staging = dmu.get_cached_module_file
    monkeypatch.setattr(dmu, "get_cached_module_file", staging)
    _restore(monkeypatch, hf_generic, "OutputRecorder")
    monkeypatch.setattr(_onfly_decompress, "install_onfly_decompress", lambda cfg: None)
    auto_map = {"AutoModelForCausalLM": "modeling_kimi_k3.KimiK3ForConditionalGeneration"}

    for _ in range(2):
        config = SimpleNamespace(text_config=SimpleNamespace(), auto_map=auto_map)
        kimi_k3.prepare(config, ckpt_path="/ckpt", trust_remote_code=True)

    assert loads == [(auto_map["AutoModelForCausalLM"], "/ckpt", {"trust_remote_code": True})] * 2
    assert dmu.get_cached_module_file is not staging
    assert hasattr(hf_generic, "OutputRecorder")  # the remote code imports it from there
    # every incompatibility is patched on the module the checkpoint's code defined
    assert not isinstance(remote.KimiSparseMoeBlock(_config()).experts, nn.ModuleList)
    a_log = remote.KimiDeltaAttention(num_heads=3, head_dim=4).A_log
    assert (a_log.shape, a_log.dtype) == (
        (4,),
        torch.bfloat16,
    )  # the checkpoint's shape, same dtype
    remote.chunk_kda(1, 2, 3, 4, beta=torch.zeros(1), use_beta_sigmoid_in_kernel=True)
    _, beta, flag = remote.calls.pop()
    assert (beta.item(), flag) == (0.5, False)
    remote.create_causal_mask(
        config=None, input_embeds=None, attention_mask=None, past_key_values=None, cache_position=0
    )
    assert remote.KimiDynamicCache(seen_tokens=1).get_mask_sizes(2, 0) == (3, 0)
    vlm = remote.KimiK3ForConditionalGeneration()
    assert vlm.tie_weights(recompute_mapping=False) == "tied"
    assert [call for call in remote.calls if call[0] == "tie_weights"] == [("tie_weights", vlm)]


def test_prepare_fails_loudly_when_no_loaded_module_defines_the_moe_block(monkeypatch):
    """Skipping the patch silently would load the per-expert layout that EP cannot shard."""

    class KimiK3ForConditionalGeneration:
        __module__ = "transformers_modules.no_moe_block.modeling_kimi_k3"

    monkeypatch.setattr(
        kimi_k3, "_force_load_remote_modeling", lambda *args: KimiK3ForConditionalGeneration
    )

    with pytest.raises(RuntimeError, match="KimiSparseMoeBlock"):
        kimi_k3.prepare(
            SimpleNamespace(text_config=SimpleNamespace(), auto_map=_AUTO_MAP),
            ckpt_path="/ckpt",
            trust_remote_code=True,
        )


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


def test_a_transformers_older_than_the_validated_one_is_refused_before_prepare(monkeypatch):
    """The spec states the release the adapter's patches were validated against, so a run on an
    older one is refused, with its way around, before prepare touches anything."""
    monkeypatch.setattr(transformers, "__version__", "5.12.0")

    with pytest.raises(RuntimeError, match=r"transformers >= 5\.13"):
        check_distributed_support("kimi_k3")


@pytest.mark.usefixtures("private_conversion_registry")
def test_each_checkpoint_revision_patches_its_own_remote_module(monkeypatch):
    """Two revisions of the remote code import as two packages, each defining its own MoE block. Each
    checkpoint's prepare patches its own revision's module, whichever was imported first, and a
    repeat for the first checkpoint replaces nothing that is already patched."""
    revisions = {
        f"/ckpt/{rev}": remote_module(f"transformers_modules.{rev}.modeling_kimi")
        for rev in ("rev_a", "rev_b")
    }

    def import_remote_class(class_ref, ckpt_path, **kwargs):
        remote = revisions[ckpt_path]
        monkeypatch.setitem(sys.modules, remote.__name__, remote)
        return remote.KimiK3ForConditionalGeneration

    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", import_remote_class)
    monkeypatch.setattr(dmu, "get_cached_module_file", dmu.get_cached_module_file)
    _restore(monkeypatch, hf_generic, "OutputRecorder")
    monkeypatch.setattr(_onfly_decompress, "install_onfly_decompress", lambda cfg: None)
    auto_map = {"AutoModelForCausalLM": "modeling_kimi_k3.KimiK3ForConditionalGeneration"}

    def prepare(ckpt_path):
        config = SimpleNamespace(text_config=SimpleNamespace(), auto_map=auto_map)
        kimi_k3.prepare(config, ckpt_path=ckpt_path, trust_remote_code=True)

    def patched_surface(remote):
        return (
            remote.KimiSparseMoeBlock.__init__,
            remote.KimiSparseMoeBlock.forward,
            remote.KimiDeltaAttention.__init__,
            remote.chunk_kda,
            remote.fused_recurrent_kda,
            remote.create_causal_mask,
            remote.KimiDynamicCache.get_mask_sizes,
            remote.KimiK3ForConditionalGeneration.tie_weights,
        )

    rev_a, rev_b = revisions["/ckpt/rev_a"], revisions["/ckpt/rev_b"]
    shipped_b = patched_surface(rev_b)
    prepare("/ckpt/rev_a")
    assert patched_surface(rev_b) == shipped_b
    prepare("/ckpt/rev_b")
    patched = patched_surface(rev_a), patched_surface(rev_b)
    prepare("/ckpt/rev_a")

    assert (patched_surface(rev_a), patched_surface(rev_b)) == patched
    assert all(new is not old for new, old in zip(patched_surface(rev_b), shipped_b))
    for remote in (rev_a, rev_b):
        assert not isinstance(remote.KimiSparseMoeBlock(_config()).experts, nn.ModuleList)
        assert (
            remote.KimiK3ForConditionalGeneration().tie_weights(recompute_mapping=False) == "tied"
        )


def test_the_remote_modeling_is_imported_through_the_class_the_auto_map_declares(monkeypatch):
    """``AutoModelForCausalLM`` is preferred, then ``AutoModel``; a config declaring neither is an
    error rather than a load that silently skips the patches."""
    loads = []
    monkeypatch.setattr(
        dmu, "get_class_from_dynamic_module", lambda ref, path, **kwargs: loads.append(ref)
    )
    monkeypatch.setattr(dmu, "get_cached_module_file", dmu.get_cached_module_file)
    _restore(monkeypatch, hf_generic, "OutputRecorder")

    for auto_map in (
        {"AutoModel": "remote.Base", "AutoModelForCausalLM": "remote.ForCausalLM"},
        {"AutoModel": "remote.Base"},
    ):
        kimi_k3._force_load_remote_modeling(SimpleNamespace(auto_map=auto_map), "/ckpt", False)

    assert loads == ["remote.ForCausalLM", "remote.Base"]
    config_only = SimpleNamespace(auto_map={"AutoConfig": "remote.Config"})
    with pytest.raises(RuntimeError, match="auto_map"):
        kimi_k3._force_load_remote_modeling(config_only, "/ckpt", False)


@pytest.mark.usefixtures("private_conversion_registry", "remote_checkpoint")
def test_a_prepare_that_raises_after_patching_still_records_it(monkeypatch):
    """Kimi-K3's prepare records its lasting patch where it makes it, so a step after it that raises
    still leaves the process refusing a load other than an expert-parallel one."""

    def fails(kmod):
        raise RuntimeError("no kernels to wrap")

    monkeypatch.setattr(kimi_k3, "_patch_kda_beta_sigmoid", fails)

    with pytest.raises(RuntimeError, match="no kernels to wrap"):
        _prepare(SimpleNamespace(text_config=SimpleNamespace(), auto_map=_AUTO_MAP))
    # Its backbone's too: the fused-expert converters apply to any kimi_linear load.
    assert {get_spec("kimi_k3").model_type, "kimi_linear"} <= moe._PATCHED_EVERY_LOAD


def test_the_patched_block_takes_what_else_the_remote_one_takes():
    """A revision of the code whose MoE block takes more than its config, a layer index as many
    DeepSeek-V3-style blocks do, builds through the patch as it does without it."""
    remote = remote_module("transformers_modules.stub_layer_idx.modeling_kimi_k3")
    own_init = remote.KimiSparseMoeBlock.__init__

    def init(self, config, layer_idx=None):
        own_init(self, config)
        self.layer_idx = layer_idx

    remote.KimiSparseMoeBlock.__init__ = init
    kimi_k3._patch_kimi_moe_block(remote)

    block = remote.KimiSparseMoeBlock(_config(), layer_idx=3)

    assert block.layer_idx == 3
    assert not isinstance(block.experts, nn.ModuleList)


@pytest.mark.usefixtures(
    "private_conversion_registry", "restore_loader_hooks", "torch_a2a_unregistered"
)
@pytest.mark.parametrize(
    ("dtype", "error", "match"),
    [
        (None, ValueError, "validation error"),
        (torch.float16, NotImplementedError, "decompress to bfloat16"),
    ],
    ids=["unparsable-scheme", "not-bf16"],
)
def test_prepare_lets_an_error_reading_the_quant_config_through(
    remote_checkpoint, dtype, error, match
):
    """compressed_tensors raises pydantic's ValidationError, a ValueError, for a quantization_config
    it cannot parse, here one with no config groups, and the experts decompress to bf16 only.
    Dropped after that, the config would load the experts newly initialized. The refusal comes
    before prepare changes anything, so a process that goes on after it is unchanged: the remote
    block, the config, the converter registry, the experts implementations and the loader hooks."""
    pytest.importorskip("compressed_tensors", minversion="0.16")
    scheme = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    config = SimpleNamespace(
        text_config=SimpleNamespace(quantization_config=scheme),
        quantization_config=scheme,
        auto_map=_AUTO_MAP,
        dtype=dtype,
    )
    before = copy.deepcopy(config)
    hooks = (mu.get_model_conversion_mapping, cml.spawn_materialize)

    assert match in kimi_k3.prepare_refusal(config, ckpt_path="/ckpt", trust_remote_code=True)
    with pytest.raises(error, match=match):
        _prepare(config)
    assert isinstance(remote_checkpoint.KimiSparseMoeBlock(_config()).experts, nn.ModuleList)
    assert config == before
    registered = cm.get_checkpoint_conversion_mapping("kimi_linear") or []
    assert not any("block_sparse_moe.experts.*.w1.weight" in c.source_patterns for c in registered)
    assert "torch_a2a" not in type(ALL_EXPERTS_FUNCTIONS)._global_mapping
    assert (mu.get_model_conversion_mapping, cml.spawn_materialize) == hooks


@pytest.mark.parametrize(
    ("installed", "why"),
    [
        (None, "needs the compressed-tensors package"),
        ("0.15.0", "compressed-tensors>=0.16"),
    ],
    ids=["missing", "older-than-0.16"],
)
def test_prepare_refusal_finds_a_compressed_tensors_the_decompressor_cannot_use(
    monkeypatch, installed, why
):
    """The plan decision asks before ``prepare`` runs: a packed checkpoint whose experts the
    installed compressed-tensors cannot decompress, missing or older than 0.16, is one ``prepare``
    refuses."""
    if installed is None:
        for name in ("compressed_tensors", "compressed_tensors.compressors.base"):
            monkeypatch.setitem(sys.modules, name, None)
    else:
        pytest.importorskip("compressed_tensors")
        monkeypatch.setattr(versions.importlib.metadata, "version", lambda name: installed)
    scheme = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    config = SimpleNamespace(
        text_config=SimpleNamespace(quantization_config=scheme),
        quantization_config=scheme,
        auto_map=_AUTO_MAP,
    )

    assert why in kimi_k3.prepare_refusal(config, ckpt_path="/ckpt", trust_remote_code=True)


@pytest.mark.usefixtures("restore_loader_hooks")
def test_prepare_refusal_finds_a_process_decompressing_another_checkpoint(monkeypatch):
    """The decompressor's hooks are process-wide, so a packed checkpoint compressed differently from
    one this process already decompresses needs a process of its own: ``prepare`` refuses it, and
    the plan decision asks before deciding."""

    def mapping(model, **kwargs):
        return []

    mapping._onfly_compression = (None, None, ("weight", "weight_scale"), "other-format")
    monkeypatch.setattr(mu, "get_model_conversion_mapping", mapping)
    packed = (None, None, ("weight_packed", "weight_scale"), "mxfp4-pack-quantized")
    monkeypatch.setattr(_onfly_decompress, "_read_compression", lambda cfg: packed)
    scheme = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    config = SimpleNamespace(
        text_config=SimpleNamespace(quantization_config=scheme),
        quantization_config=scheme,
        auto_map=_AUTO_MAP,
    )

    why = kimi_k3.prepare_refusal(config, ckpt_path="/ckpt", trust_remote_code=True)

    assert "needs a process of its own" in why


@pytest.mark.parametrize("level", ["quantization_config", "text_config", "llm_config"])
def test_a_quantization_config_counts_at_every_level_the_decompressor_reads(level):
    """Whether prepare installs the decompressor follows where the decompressor itself finds a
    quantization_config: at the top level, on text_config, or on llm_config."""
    scheme = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    if level == "quantization_config":
        config = SimpleNamespace(quantization_config=scheme)
    else:
        config = SimpleNamespace(**{level: SimpleNamespace(quantization_config=scheme)})

    assert kimi_k3._quantized(config, "/ckpt")


@pytest.mark.usefixtures("restore_loader_hooks")
def test_prepare_refusal_finds_a_config_naming_no_model_class(monkeypatch):
    """``prepare`` loads the checkpoint's code through the class its ``auto_map`` names. ``prepare``
    itself refuses a packed checkpoint naming none before it installs anything: the decompressor's
    hooks, the config's mark and scheme, and the code's staging stay as they were."""
    config = SimpleNamespace(text_config=SimpleNamespace())

    assert "auto_map" in kimi_k3.prepare_refusal(config, ckpt_path="/ckpt", trust_remote_code=True)
    config.auto_map = _AUTO_MAP
    assert kimi_k3.prepare_refusal(config, ckpt_path="/ckpt", trust_remote_code=True) is None

    monkeypatch.setattr(dmu, "get_cached_module_file", dmu.get_cached_module_file)
    _restore(monkeypatch, hf_generic, "OutputRecorder")
    packed = (None, None, ("weight_packed", "weight_scale"), "mxfp4-pack-quantized")
    monkeypatch.setattr(_onfly_decompress, "_read_compression", lambda cfg: packed)
    scheme = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    unnamed = SimpleNamespace(text_config=SimpleNamespace(quantization_config=scheme))

    def hooks():
        return mu.get_model_conversion_mapping, cml.spawn_materialize, dmu.get_cached_module_file

    before = hooks()

    with pytest.raises(RuntimeError, match="auto_map"):
        kimi_k3.prepare(unnamed, ckpt_path="/ckpt", trust_remote_code=True)

    assert hooks() == before
    assert not _onfly_decompress.is_marked(unnamed)
    assert unnamed.text_config.quantization_config == scheme


# The KDA kernels the checkpoint's code imports from fla-core, with fla-core 0.5.0's signatures.
_KDA_KERNELS = """

def chunk_kda(q, k, v, g, beta, scale=None, initial_state=None, **kwargs):
    return beta


def fused_recurrent_kda(q, k, v, g, beta, A_log=None, dt_bias=None, scale=None, **kwargs):
    return beta
"""


@pytest.mark.usefixtures(
    "private_conversion_registry", "restore_loader_hooks", "torch_a2a_unregistered"
)
def test_prepare_s_patches_stay_on_the_code_loaded_through_another_path(monkeypatch, tmp_path):
    """transformers loads another copy of the checkpoint's code for another path to the checkpoint,
    and executes a module again when the files it hashes change. The prepared config and the
    converters assume the patched block, so ``prepare`` keeps its patches on every such module, as
    the other Kimi adapters keep theirs: built through the other path, the code is patched too.
    Executed again in place, a module keeps its other globals but binds its classes and its KDA
    kernels anew, and each is patched again."""
    modules = tmp_path / "modules"
    modules.mkdir()
    monkeypatch.setattr(dmu, "HF_MODULES_CACHE", str(modules))
    monkeypatch.syspath_prepend(str(modules))
    monkeypatch.setattr(dmu, "get_cached_module_file", dmu.get_cached_module_file)
    _restore(monkeypatch, hf_generic, "OutputRecorder")
    for name in [n for n in sys.modules if n.startswith("transformers_modules.")]:
        monkeypatch.delitem(sys.modules, name)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    shutil.copy(kimi_k3_tiny_modeling.__file__, ckpt / "modeling_kimi_k3.py")
    with open(ckpt / "modeling_kimi_k3.py", "a") as modeling:
        modeling.write(_KDA_KERNELS)
    text = {"model_type": "kimi_linear", "num_experts": 4, "num_hidden_layers": 2}
    auto_map = {**_AUTO_MAP, "AutoConfig": "modeling_kimi_k3.KimiK3Config"}
    stored = {"model_type": "kimi_k3", "auto_map": auto_map, "text_config": text}
    (ckpt / "config.json").write_text(json.dumps(stored))
    (tmp_path / "same_ckpt").symlink_to(ckpt)
    loaded = set(sys.modules)
    try:
        config = transformers.AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
        kimi_k3.prepare(config, ckpt_path=str(ckpt), trust_remote_code=True)

        again = dmu.get_class_from_dynamic_module(
            _AUTO_MAP["AutoModelForCausalLM"], str(tmp_path / "same_ckpt")
        )

        assert ".same_ckpt." in again.__module__  # a copy of its own, under the other path
        assert sys.modules[again.__module__].KimiSparseMoeBlock._kimi_k3_ep_patched
        assert again.tie_weights._kimi_k3_kwargs_shim

        module = sys.modules[type(config).__module__]
        executed = module.__transformers_module_hash__
        with open(module.__file__, "a") as modeling:
            modeling.write("\n")  # a change to the copy transformers executes, which it hashes
        dmu.get_class_in_module(
            "KimiK3ForConditionalGeneration", os.path.relpath(module.__file__, modules)
        )

        assert module.__transformers_module_hash__ != executed  # executed again
        assert sys.modules[module.__name__] is module  # in place
        assert module.KimiSparseMoeBlock._kimi_k3_ep_patched
        assert module.chunk_kda._kimi_k3_beta_wrapped
        assert module.fused_recurrent_kda._kimi_k3_beta_wrapped
    finally:
        for name in set(sys.modules) - loaded:
            if name.startswith("transformers_modules."):
                del sys.modules[name]


@pytest.mark.usefixtures("private_conversion_registry", "restore_loader_hooks")
@pytest.mark.parametrize("level", ["top", "text", "llm"])
def test_a_config_that_lost_its_quantization_config_is_refused_by_the_checkpoints(
    monkeypatch, remote_checkpoint, tmp_path, level
):
    """prepare drops the config's quantization_config, and the decompressor clears its mark at the
    load, so a config prepared and loaded before says nothing of the compression; loaded again, its
    experts would load newly initialized. The checkpoint's own config.json says it, at either level,
    and the decompressor refuses the config before prepare patches anything."""
    monkeypatch.setattr(kimi_k3, "_checkpoint_quantized", _CHECKPOINT_QUANTIZED)
    scheme = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    stored = {
        "top": {"quantization_config": scheme},
        "text": {"text_config": {"quantization_config": scheme}},
        "llm": {"llm_config": {"quantization_config": scheme}},
    }[level]
    (tmp_path / "config.json").write_text(json.dumps(stored))
    # What the load returns as model.config: prepared, with its scheme dropped, and the mark cleared.
    text = SimpleNamespace(
        quantization_config=None,
        base_model_ep_plan=dict(kimi_k3.BASE_MODEL_EP_PLAN),
        _experts_implementation="torch_a2a",
    )
    config = SimpleNamespace(text_config=text, quantization_config=None, auto_map=_AUTO_MAP)

    with pytest.raises(ValueError, match="no compressed-tensors quantization_config"):
        kimi_k3.prepare(config, ckpt_path=str(tmp_path), trust_remote_code=True)
    assert isinstance(remote_checkpoint.KimiSparseMoeBlock(_config()).experts, nn.ModuleList)


def _built_by_its_own_code():
    """Kimi-K3 as its own code builds it, on the meta device: each MoE layer of its language model
    holds its 8 routed experts as per-expert modules, at
    ``language_model.model.layers.<i>.block_sparse_moe.experts``."""

    def layer():
        moe_block = nn.Module()
        moe_block.experts = nn.ModuleList(nn.Linear(2, 2, bias=False) for _ in range(8))
        return nn.ModuleDict({"block_sparse_moe": moe_block})

    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    model.language_model.model.layers = nn.ModuleList(layer() for _ in range(2))
    model.tie_weights = lambda: None
    return model


@pytest.mark.usefixtures(
    "private_conversion_registry", "restore_loader_hooks", "torch_a2a_unregistered"
)
@pytest.mark.parametrize(
    ("ranks", "dense", "outcome", "packed"),
    [
        (3, "fsdp", "fsdp2", False),
        (3, "replicate", "refused", False),
        (4, "replicate", "expert-parallel", False),
        (4, "replicate", "expert-parallel", True),
    ],
    ids=["fsdp2", "whole", "expert-parallel", "expert-parallel-packed"],
)
def test_only_an_expert_parallel_plan_patches_kimi_k3s_code(
    monkeypatch, remote_checkpoint, tmp_path, ranks, dense, outcome, packed
):
    """Deciding the plan builds Kimi-K3 as its own code builds it, importable but unpatched, and
    finds its 8 experts through the plan the spec states. Only an expert-parallel plan (4 ranks)
    then runs ``prepare``. FSDP2-sharded, or left whole on 3 ranks, which no EP degree of the 8
    experts divides (refused), the run keeps the remote MoE block, the converter registry, the
    experts implementations, the loader and the config as read. A packed checkpoint is planned
    expert-parallel too, before ``prepare`` installs the decompressor its spec names."""
    as_read = SimpleNamespace(
        model_type="kimi_k3", text_config=SimpleNamespace(num_experts=8), auto_map=_AUTO_MAP
    )
    installs = []
    if packed:
        scheme = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
        as_read.quantization_config = as_read.text_config.quantization_config = scheme
        monkeypatch.setattr(_onfly_decompress, "install_onfly_decompress", installs.append)
        # The decompressor takes the scheme: what it refuses is prepare_refusal's own test's.
        monkeypatch.setattr(_onfly_decompress, "_read_compression", lambda cfg: ("stand-in",))
    monkeypatch.setattr(dist, "size", lambda group=None: ranks)
    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", lambda *a, **k: copy.deepcopy(as_read)
    )
    monkeypatch.setattr(
        model_load_utils, "build_meta_causal_lm", lambda *a, **k: _built_by_its_own_code()
    )
    hooks = (mu.get_model_conversion_mapping, cml.spawn_materialize)

    if outcome == "refused":
        with pytest.raises(ValueError, match="can be expert-parallel, but the plan resolved"):
            model_load_utils.resolve_distribution_plan(
                str(tmp_path), dense=dense, trust_remote_code=True
            )
    else:
        plan, config = model_load_utils.resolve_distribution_plan(
            str(tmp_path), dense=dense, trust_remote_code=True
        )
        assert plan.is_expert_parallel == (outcome == "expert-parallel")
    expert_parallel = outcome == "expert-parallel"
    assert hasattr(hf_generic, "OutputRecorder")  # importable on every plan
    tie = vars(remote_checkpoint.KimiK3ForConditionalGeneration)["tie_weights"]
    assert getattr(tie, "_kimi_k3_kwargs_shim", False)  # and buildable on every plan
    assert ("kimi_k3" in moe._PATCHED_EVERY_LOAD) == expert_parallel
    fused = not isinstance(remote_checkpoint.KimiSparseMoeBlock(_config()).experts, nn.ModuleList)
    assert fused == expert_parallel
    registered = cm.get_checkpoint_conversion_mapping("kimi_linear") or []
    fusion = any("block_sparse_moe.experts.*.w1.weight" in c.source_patterns for c in registered)
    assert fusion == expert_parallel
    assert ("torch_a2a" in type(ALL_EXPERTS_FUNCTIONS)._global_mapping) == expert_parallel
    if expert_parallel:
        assert config.text_config.base_model_ep_plan == kimi_k3.BASE_MODEL_EP_PLAN
        assert config.text_config._experts_implementation == "torch_a2a"
    else:
        assert (mu.get_model_conversion_mapping, cml.spawn_materialize) == hooks
    if outcome == "fsdp2":
        assert vars(config.text_config) == {"num_experts": 8}
    assert len(installs) == packed


@pytest.mark.parametrize(
    "kwargs",
    [{"ckpt_path": None, "trust_remote_code": True}, {"ckpt_path": "/ckpt"}],
    ids=["no-checkpoint", "untrusted"],
)
def test_the_build_step_installs_nothing_when_there_is_nothing_to_build(monkeypatch, kwargs):
    """With no checkpoint, or code this load may not run, nothing of Kimi-K3's is imported or built,
    so the build step installs no import shim and no staging either: a plan decision that runs it
    leaves the process as it found it."""
    _restore(monkeypatch, hf_generic, "OutputRecorder")
    monkeypatch.delattr(hf_generic, "OutputRecorder", raising=False)
    staging = dmu.get_cached_module_file
    monkeypatch.setattr(dmu, "get_cached_module_file", staging)

    kimi_k3.make_buildable(SimpleNamespace(auto_map=_AUTO_MAP), **kwargs)

    assert dmu.get_cached_module_file is staging
    assert not hasattr(hf_generic, "OutputRecorder")


@pytest.mark.parametrize(
    ("dense", "fsdp2"), [("auto", False), ("fsdp", True)], ids=["whole", "fsdp2"]
)
def test_an_ep_degree_of_1_builds_kimi_k3s_own_code_to_decide(monkeypatch, tmp_path, dense, fsdp2):
    """With expert parallelism ruled out, deciding the plan still builds Kimi-K3's own code on the
    meta device, its ``tie_weights`` without the keyword arguments transformers' ``post_init``
    passes: the build step runs all the same, and no ``prepare``, so its MoE blocks keep their
    per-expert experts. The decision reaches its outcome: the 8 experts left whole on 4 ranks are
    refused, or the model is planned FSDP2-sharded."""
    _restore(monkeypatch, hf_generic, "OutputRecorder")
    monkeypatch.setattr(dmu, "get_cached_module_file", dmu.get_cached_module_file)
    monkeypatch.setattr(
        get_spec("kimi_k3").ep_spec, "prepare", lambda *a, **k: pytest.fail("ran prepare")
    )
    monkeypatch.setattr(dist, "size", lambda group=None: 4)
    built = []
    build = model_load_utils.build_meta_causal_lm
    monkeypatch.setattr(
        model_load_utils,
        "build_meta_causal_lm",
        lambda *args, **kwargs: built.append(build(*args, **kwargs)) or built[-1],
    )
    shutil.copy(kimi_k3_tiny_modeling.__file__, tmp_path / "modeling_kimi_k3.py")
    remote = "modeling_kimi_k3.KimiK3ForConditionalGeneration"
    auto_map = {"AutoConfig": "modeling_kimi_k3.KimiK3Config", "AutoModelForCausalLM": remote}
    text = {
        "model_type": "kimi_linear",
        "hidden_size": 16,
        "intermediate_size": 16,
        "routed_expert_hidden_size": 8,
        "moe_intermediate_size": 8,
        "num_experts": 8,
        "num_experts_per_token": 2,
        "num_hidden_layers": 2,
        "first_k_dense_replace": 1,
        "num_shared_experts": 1,
    }
    stored = {"model_type": "kimi_k3", "auto_map": auto_map, "text_config": text}
    (tmp_path / "config.json").write_text(json.dumps(stored))
    below_floor = Version(transformers.__version__) < Version(moe._ep_floor("kimi_k3"))

    def decide():
        return model_load_utils.resolve_distribution_plan(
            str(tmp_path), ep_size=1, dense=dense, trust_remote_code=True
        )

    loaded = set(sys.modules)
    try:
        if fsdp2:
            plan, _ = decide()
            assert (plan.ep_size, plan.dense) == (1, "fsdp")
        else:
            with pytest.raises(
                RuntimeError if below_floor else ValueError,
                match="can be expert-parallel, but the plan resolved",
            ):
                decide()
    finally:
        # The checkpoint's code stays imported otherwise, for later tests to find as Kimi-K3's.
        for name in set(sys.modules) - loaded:
            if name.startswith("transformers_modules."):
                del sys.modules[name]
    blocks = [m for m in built[0].modules() if type(m).__name__ == "KimiSparseMoeBlock"]
    assert blocks
    assert all(isinstance(block.experts, nn.ModuleList) for block in blocks)


@pytest.mark.usefixtures("private_conversion_registry", "restore_loader_hooks", "remote_checkpoint")
def test_prepare_leaves_the_loader_alone_for_bf16_experts(monkeypatch, tmp_path):
    """Without a compressed-tensors config, in the config or the checkpoint's, the experts are plain
    bf16: prepare completes and leaves transformers' conversion mapping unwrapped, with or without
    ``compressed_tensors`` installed."""
    monkeypatch.setattr(kimi_k3, "_checkpoint_quantized", _CHECKPOINT_QUANTIZED)
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {}}))
    stock = mu.get_model_conversion_mapping

    kimi_k3.prepare(
        SimpleNamespace(text_config=SimpleNamespace(), auto_map=_AUTO_MAP),
        ckpt_path=str(tmp_path),
        trust_remote_code=True,
    )

    assert mu.get_model_conversion_mapping is stock


def test_the_kimi_k3_spec_routes_expert_parallelism_through_this_adapter():
    """kimi_k3 is remote code, so its whole EP setup is this adapter's ``prepare``: another Kimi
    adapter's would load it without its own patches."""
    assert get_spec("kimi_k3").ep_spec.prepare is kimi_k3.prepare
