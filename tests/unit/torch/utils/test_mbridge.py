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

"""Shared construction and native checkpoint loading for both Bridge API shapes."""

import json
import shutil
import sys
from contextlib import nullcontext
from functools import cache, partial
from importlib import import_module, util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def _adapter():
    pytest.importorskip("megatron.bridge")
    return import_module("modelopt.torch.utils.plugins.mbridge")


@cache
def _indexer_linear_type():
    # Optional Core type: retain its identity across cases in the shared worker pool.
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    class IndexerLinear(ColumnParallelLinear):
        def __init__(self, *args, parallel_mode, **kwargs):
            assert parallel_mode == "duplicated"
            super().__init__(
                *args, tp_group=parallel_state.get_tensor_model_parallel_group(), **kwargs
            )

    return IndexerLinear


def _native_restore(directory, case, rank, size):
    from megatron.core import dist_checkpointing, parallel_state
    from megatron.core.dist_checkpointing.core import CheckpointingException
    from megatron.core.post_training.modelopt.checkpointing import save_sharded_modelopt_state
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from megatron.core.transformer.module import MegatronModule
    from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig

    import modelopt.torch.opt as mto
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.nn import QuantModuleRegistry

    adapter = _adapter()
    builder = not callable(getattr(adapter.AutoBridge, "to_megatron_provider", None))
    indexer_case = case.startswith("indexer-")
    ssa_case = case == "ssa-legacy"
    saved_layout = False if builder else None
    owns_groups = not parallel_state.model_parallel_is_initialized()
    if owns_groups:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
    # All tensors are on CPU; serializing extra state needs no CUDA driver barrier.
    cuda_barrier = patch.object(torch.cuda, "synchronize")
    cuda_barrier.start()

    class SparseAttentionCore(MegatronModule):
        def __init__(self, config):
            super().__init__(config)
            self.device = torch.device("cpu")
            self.dtype = config.params_dtype

        def forward(self, query, key, value):
            return query + key + value

    class Tiny(MegatronModule):
        def __init__(self, require_restored=False):
            config_class = MLATransformerConfig if indexer_case else TransformerConfig
            config = config_class(
                num_layers=1,
                hidden_size=256,
                num_attention_heads=1,
                use_cpu_initialization=True,
                params_dtype=torch.bfloat16,
                gradient_accumulation_fusion=False,
                dsa_indexer_n_heads=1,
                dsa_indexer_head_dim=64,
                dsa_indexer_topk=1,
            )
            super().__init__(config)
            self.require_restored = require_restored
            self.applied = []
            self.layouts = []
            self.linear = ColumnParallelLinear(
                256,
                2,
                config=config,
                init_method=torch.nn.init.normal_,
                bias=False,
                gather_output=False,
                tp_group=parallel_state.get_tensor_model_parallel_group(),
            )
            if ssa_case:
                self.sparse_core = SparseAttentionCore(config)
            if indexer_case:
                from megatron.core.process_groups_config import ProcessGroupCollection
                from megatron.core.transformer.experimental_attention_variant.csa import (
                    CSAIndexer,
                    CSAIndexerSubmodules,
                )

                self.indexer = CSAIndexer(
                    config=config,
                    submodules=CSAIndexerSubmodules(
                        linear_wq_b=_indexer_linear_type(),
                        linear_weights_proj=_indexer_linear_type(),
                        # Checkpoint-only test: no compressor/attention kernel is executed.
                        compressor=lambda **kwargs: torch.nn.Identity(),
                    ),
                    compress_ratio=4,
                    pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                        required_pgs=["tp", "cp"]
                    ),
                )
                if case == "indexer-legacy":
                    self.indexer_alias = torch.nn.Module()
                    self.indexer_alias.indexer = self.indexer

        def forward(self, inputs):
            return self.linear(inputs)[0]

        def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
            self.layouts.append((metadata or {}).get("singleton_local_shards"))
            if self.require_restored:
                assert (metadata or {}).get("singleton_local_shards") is saved_layout
            return super().sharded_state_dict(
                prefix=prefix, sharded_offsets=sharded_offsets, metadata=metadata
            )

        def load_state_dict(self, state_dict, strict=True, **kwargs):
            if self.require_restored:
                assert mto.ModeloptStateManager.is_converted(self)
                assert hasattr(self.linear, "weight_quantizer")
            self.applied.append(set(state_dict))
            return super().load_state_dict(state_dict, strict=strict, **kwargs)

    try:
        torch.manual_seed(1234)
        original = Tiny()
        mtq.quantize(
            original,
            {
                "quant_cfg": [
                    {"quantizer_name": "*", "enable": False},
                    {
                        "quantizer_name": "linear.weight_quantizer",
                        "cfg": {"num_bits": "iq2_xxs", "backend": "ggml"},
                        "enable": True,
                    },
                    {
                        "quantizer_name": "indexer.indexer_q_quantizer",
                        "cfg": {"num_bits": 8, "axis": None},
                        "enable": case == "indexer-active-state",
                    },
                    {
                        "quantizer_name": "*[qkv]_bmm_quantizer",
                        "cfg": {"num_bits": 8, "axis": None},
                        "enable": ssa_case,
                    },
                ],
                "algorithm": "max",
            },
            lambda module: (
                module(torch.ones(1, 256, dtype=torch.bfloat16)),
                module.indexer.indexer_q_quantizer(torch.ones(1, 64, dtype=torch.bfloat16))
                if case == "indexer-active-state"
                else None,
            ),
        )
        if indexer_case:
            from modelopt.torch.quantization.plugins.megatron_indexer import _QuantMegatronIndexer

            assert isinstance(original.indexer, _QuantMegatronIndexer)
            assert original.indexer.modelopt_extra_state_is_optional() is (
                case != "indexer-active-state"
            )
        expected = {
            name: value.detach().clone()
            for name, value in original.state_dict().items()
            if isinstance(value, torch.Tensor) and not name.endswith("_extra_state")
        }
        checkpoint = directory / "iter_0000500"
        if rank == 0:
            checkpoint.mkdir(parents=True)
        torch.distributed.barrier()
        metadata = {"singleton_local_shards": False} if builder else None
        saved = original.sharded_state_dict(metadata=metadata)
        if indexer_case:
            saved.pop("indexer._extra_state")
            if case == "indexer-legacy":
                assert original.indexer_alias.indexer is original.indexer
                saved.pop("indexer_alias.indexer._extra_state")
        if ssa_case:
            assert "sparse_core._extra_state" not in saved
        dist_checkpointing.save(
            {"model": saved, "iteration": 500},
            str(checkpoint),
            content_metadata=metadata,
        )
        save_sharded_modelopt_state([original], str(checkpoint))
        if rank == 0:
            (directory / "latest_checkpointed_iteration.txt").write_text("500\n")
            if case == "missing-state":
                shutil.rmtree(checkpoint / "modelopt_state")
            elif case == "stale-tracker":
                (directory / "latest_checkpointed_iteration.txt").write_text("600\n")
        torch.distributed.barrier()
        if ssa_case:
            from modelopt.torch.quantization.plugins.megatron import (
                _QuantSimplifiedSparseAttentionCore,
            )

            QuantModuleRegistry.register({SparseAttentionCore: "test_sparse_attention"})(
                _QuantSimplifiedSparseAttentionCore
            )
        fresh = Tiny(require_restored=True)
        initial = fresh.linear.weight.detach().clone()
        if case in ("missing-state", "stale-tracker"):
            with pytest.raises((RuntimeError, ValueError)):
                adapter.load_modelopt_megatron_checkpoint([fresh], str(directory))
            assert not fresh.applied
            assert not mto.ModeloptStateManager.is_converted(fresh)
            torch.testing.assert_close(fresh.linear.weight, initial, rtol=0, atol=0)
            return
        if case == "indexer-active-state":
            with pytest.raises((CheckpointingException, RuntimeError, ValueError)) as error:
                adapter.load_modelopt_megatron_checkpoint([fresh], str(directory))
            assert "indexer._extra_state" in str(error.value)
            assert not any("linear.weight" in keys for keys in fresh.applied)
            torch.testing.assert_close(fresh.linear.weight, initial, rtol=0, atol=0)
            return
        exact, language_only = adapter.resolve_modelopt_megatron_checkpoint([fresh], str(directory))
        assert exact == str(checkpoint.resolve()) and not language_only
        assert adapter.load_modelopt_megatron_checkpoint([fresh], exact) == [fresh]
        assert fresh.applied and all(layout is saved_layout for layout in fresh.layouts)
        assert fresh.linear.weight_quantizer.num_bits == "iq2_xxs"
        if ssa_case:
            core = fresh.sparse_core
            assert isinstance(core, _QuantSimplifiedSparseAttentionCore)
            assert all(
                not q.is_enabled and q.amax is None
                for q in (core.q_bmm_quantizer, core.k_bmm_quantizer, core.v_bmm_quantizer)
            )
            qkv = tuple(torch.full((1, 2), i, dtype=torch.bfloat16) for i in (1, 3, 6))
            torch.testing.assert_close(core(*qkv), original.sparse_core(*qkv), rtol=0, atol=0)
        # The separate pre-load planner must use the saved non-default Core layout too.
        adapter.read_megatron_checkpoint_layout([fresh], str(directory), ckpt_step=500)
        assert all(layout is saved_layout for layout in fresh.layouts)
        adapter.forget_megatron_checkpoint_layout([fresh])
        restored = fresh.state_dict()
        for name, value in expected.items():
            assert restored[name].dtype == value.dtype
            assert torch.equal(
                restored[name].reshape(-1).view(torch.uint8), value.reshape(-1).view(torch.uint8)
            )
    finally:
        if ssa_case and SparseAttentionCore in QuantModuleRegistry:
            QuantModuleRegistry.unregister(SparseAttentionCore)
        cuda_barrier.stop()
        if owns_groups:
            parallel_state.destroy_model_parallel()


@pytest.mark.parametrize(
    "case",
    [
        "restored",
        "missing-state",
        "stale-tracker",
        "indexer-legacy",
        "indexer-active-state",
        "ssa-legacy",
    ],
)
def test_native_checkpoint_restores_modes_before_tensors(request, tmp_path, case):
    adapter = _adapter()  # Optional dependency check precedes creation of the shared worker pool.
    if case.startswith("indexer-"):
        if callable(getattr(adapter.AutoBridge, "to_megatron_provider", None)):
            pytest.skip("Strict optional indexer planning uses the consolidated Core loader")
        pytest.importorskip("megatron.core.transformer.experimental_attention_variant.csa")
    if case == "ssa-legacy" and callable(getattr(adapter.AutoBridge, "to_megatron_provider", None)):
        pytest.skip("Strict optional SSA planning uses the consolidated Core loader")
    workers = request.getfixturevalue("cpu_dist_workers")
    workers.run(partial(_native_restore, tmp_path, case))


def test_consolidated_export_uses_real_builder_config_before_native_construction(tmp_path):
    adapter = _adapter()
    if callable(getattr(adapter.AutoBridge, "to_megatron_provider", None)):
        pytest.skip("The real builder integration needs consolidated Bridge")
    auto_bridge = adapter.AutoBridge
    from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_config import DeepSeekV4ModelConfig
    from megatron.core.transformer.moe.experts import SequentialMLP
    from megatron.core.transformer.spec_utils import ModuleSpec, get_submodules
    from megatron.training.models.base import ModelBuilder
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoConfig, PreTrainedTokenizerFast

    config = AutoConfig.for_model(
        "deepseek_v4",
        num_hidden_layers=1,
        num_nextn_predict_layers=0,
        architectures=["DeepseekV4ForCausalLM"],
        dtype="bfloat16",
        expert_dtype="fp4",
        rope_scaling={
            "rope_type": "yarn",
            "factor": 40.0,
            "original_max_position_embeddings": 65536,
        },
    )
    config.save_pretrained(tmp_path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]")),
        unk_token="[UNK]",
        eos_token="[UNK]",
    )
    tokenizer.save_pretrained(tmp_path)
    source_config = json.loads((tmp_path / "config.json").read_text())
    from megatron.core.transformer.module import MegatronModule
    from megatron.core.transformer.transformer_config import TransformerConfig

    tiny = MegatronModule(TransformerConfig(num_layers=1, hidden_size=2, num_attention_heads=1))

    def construct(bridge, native_config, *, load_weights, wrap_with_ddp):
        assert isinstance(native_config, DeepSeekV4ModelConfig)
        assert native_config.tensor_model_parallel_size == 1
        assert native_config.pipeline_model_parallel_size == 1
        assert native_config.expert_model_parallel_size == 1
        assert not native_config.transformer.perform_initialization
        assert not native_config.moe_grouped_gemm
        assert not load_weights and not wrap_with_ddp
        stack = native_config.hybrid_stack_spec(native_config)
        experts = get_submodules(stack.submodules.moe_layer.submodules.mlp).experts
        assert (
            experts.module if isinstance(experts, ModuleSpec) else getattr(experts, "func", experts)
        ) is SequentialMLP
        assert stack.submodules.attention_layer is not None
        assert stack.submodules.dsa_layer is not None and stack.submodules.csa_layer is not None
        return [tiny]

    with patch.object(auto_bridge, "get_model", autospec=True, side_effect=construct):
        bridge, native, models, unwrapped, loaded_tokenizer = adapter.load_mbridge_model_from_hf(
            hf_model_name_or_path=str(tmp_path),
            load_weights=False,
            moe_grouped_gemm=False,
            provider_overrides={
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "expert_model_parallel_size": 1,
            },
        )
        assert models == [tiny] and unwrapped is tiny
        assert issubclass(native.get_builder_cls(), ModelBuilder)
        assert loaded_tokenizer.get_vocab() == tokenizer.get_vocab()
        with pytest.raises(ValueError, match="no model override"):
            adapter.load_mbridge_model_from_hf(
                hf_model_name_or_path=str(tmp_path),
                load_weights=False,
                provider_overrides={"missing_native_field": 1},
            )
    assert json.loads((tmp_path / "config.json").read_text()) == source_config


@pytest.fixture(params=["standalone", "standalone-both", "consolidated"])
def bridge_api(request, monkeypatch, tmp_path):
    """Exercise the real adapter while isolating the two external Bridge APIs."""
    pytest.importorskip("transformers")
    import modelopt.torch.utils.distributed as distributed

    consolidated = request.param == "consolidated"

    def module(name, **members):
        value = ModuleType(name)
        value.__path__ = []
        value.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, value)
        return value

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Module()
            self.layer.experts = torch.nn.Module()
            self.layer.experts.local_experts = torch.nn.ModuleList(
                [torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)]
            )
            self.applied = False
            self.layout = None

        def sharded_state_dict(self, metadata=None):
            assert metadata["singleton_local_shards"] is False
            assert metadata["dp_cp_group"] is group
            return self.state_dict()

        def load_state_dict(self, state, strict=True):
            self.applied = True
            return super().load_state_dict(state, strict=strict)

    fresh = Tiny()
    config = SimpleNamespace(
        num_moe_experts=8,
        moe_grouped_gemm=True,
        virtual_pipeline_model_parallel_size=None,
        transformer=SimpleNamespace(perform_initialization=True),
        finalize=lambda: None,
        initialize_model_parallel=lambda seed: None,
        provide_distributed_model=lambda **kwargs: [fresh],
    )

    class ProviderBridge:
        @classmethod
        def from_hf_pretrained(cls, *args, **kwargs):
            return cls()

        def to_megatron_provider(self, load_weights=True):
            return config

    class BothBridge(ProviderBridge):
        def get_model_config(self):
            raise AssertionError("Standalone Bridge must retain the provider route")

        def get_model(self, *args, **kwargs):
            raise AssertionError("Standalone Bridge must retain the provider route")

    class BuilderBridge:
        @classmethod
        def from_hf_pretrained(cls, *args, **kwargs):
            return cls()

        def get_model_config(self):
            return config

        def get_model(self, model_config, *, load_weights, wrap_with_ddp):
            assert model_config is config and not wrap_with_ddp
            assert not config.transformer.perform_initialization
            return [fresh]

    checkpoint = tmp_path / "iter_0000500"
    checkpoint.mkdir()
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("500")
    keys = ["layer.experts.local_experts.0.weight", "layer.weight_quantizer._amax"]
    expected = {
        name: torch.full_like(value, index + 1)
        for index, (name, value) in enumerate(fresh.state_dict().items())
    }

    def resolve(path):
        path = Path(path)
        if (path / "latest_checkpointed_iteration.txt").is_file():
            path = (
                path / f"iter_{int((path / 'latest_checkpointed_iteration.txt').read_text()):07d}"
            )
        if not path.is_dir():
            raise ValueError("Checkpoint iteration is missing")
        return path

    def unexpected_restore(*args, **kwargs):
        pytest.fail("API-wiring cases must not reconstruct ModelOpt modes")

    def standalone_load(path, models):
        for model in models:
            model.load_state_dict(expected)

    def read_layout(models, *args, metadata=None, **kwargs):
        for model in models:
            model.layout_metadata = metadata
            model.layout = False

    group = object()
    checkpointing = SimpleNamespace(
        load_common_state_dict=lambda path: {},
        load_content_metadata=lambda **kwargs: {"singleton_local_shards": False},
        check_is_distributed_checkpoint=lambda path: Path(path).is_dir(),
        load=lambda state, path, **kwargs: dict.fromkeys(state, expected),
    )
    parallel = SimpleNamespace(
        is_initialized=lambda: True, get_data_parallel_group=lambda **kwargs: group
    )
    module(
        "megatron",
        core=module("megatron.core", dist_checkpointing=checkpointing, parallel_state=parallel),
    )
    module(
        "megatron.bridge",
        AutoBridge={
            "standalone": ProviderBridge,
            "standalone-both": BothBridge,
            "consolidated": BuilderBridge,
        }[request.param],
    )
    prefix = "megatron.bridge" if consolidated else "megatron.bridge.models"
    module(
        prefix + ".hf_pretrained.utils",
        is_safe_repo=lambda trust_remote_code, hf_path: trust_remote_code,
    )
    module("megatron.core.models.gpt", GPTModel=Tiny)
    module("megatron.core.models.hybrid.hybrid_model", HybridModel=Tiny)
    module("megatron.core.models.hybrid.hybrid_layer_specs", hybrid_stack_spec=object())
    module("megatron.core.transformer.module", MegatronModule=Tiny)
    module("megatron.core.transformer.spec_utils", ModuleSpec=type("ModuleSpec", (), {}))
    module("megatron.core.utils", unwrap_model=lambda value: value)
    module("megatron.core.dist_checkpointing.mapping", ShardedObject=type("ShardedObject", (), {}))
    module("megatron.core.dist_checkpointing.strategies.common", COMMON_STATE_FNAME="common.pt")
    module(
        "megatron.core.dist_checkpointing.validation",
        StrictHandling=SimpleNamespace(RAISE_UNEXPECTED="strict"),
    )
    if consolidated:
        module("megatron.bridge.conversion.checkpoint", resolve_checkpoint_path=resolve)
        module(
            "megatron.bridge.models.common.hybrid.hybrid_builder",
            get_default_hybrid_stack_spec=lambda: None,
            transformer_engine_hybrid_stack_spec=lambda: None,
        )
        module(
            "megatron.training.config.instantiate_utils",
            target_allowlist=SimpleNamespace(add_prefix=lambda name: None),
        )
    else:
        module("megatron.bridge.models.gpt_provider", GPTModelProvider=type(config))
        module(
            "megatron.bridge.models.hybrid.hybrid_provider",
            HybridModelProvider=type("HybridProvider", (), {}),
            transformer_engine_hybrid_stack_spec=lambda: None,
        )
        module(
            "megatron.bridge.training.checkpointing",
            _load_model_weights_from_checkpoint=standalone_load,
        )
        module(
            "megatron.bridge.training.post_training.checkpointing",
            _get_modelopt_checkpoint_path=lambda path: str(resolve(path)),
            has_modelopt_state=unexpected_restore,
            load_modelopt_state=unexpected_restore,
        )
        module(
            "megatron.bridge.training.utils.checkpoint_utils",
            get_checkpoint_name=lambda path, step: str(Path(path) / f"iter_{step:07d}"),
            is_checkpoint_iteration_directory=lambda path: Path(path).is_dir(),
        )
        module(
            "megatron.bridge.utils.instantiate_utils",
            register_allowed_target_prefix=lambda name: None,
        )
    module(
        "modelopt.torch.opt.plugins.mcore_dist_checkpointing",
        _converted_alike=lambda model: getattr(model, "converted", False),
        _forget_checkpoint_layout=lambda model: setattr(model, "layout", None),
        _read_checkpoint_layout=read_layout,
        _refuse_partly_restored=lambda *args, **kwargs: None,
        forget_megatron_checkpoint_layout=lambda model: None,
        restore_sharded_modelopt_state=unexpected_restore,
    )
    module(
        "modelopt.torch.utils.plugins.megatron_layer_specs",
        hybrid_stack_spec_grouped_mlp=lambda factory, config=None: factory(),
        hybrid_stack_spec_sequential_mlp=lambda factory, config=None: factory(),
        te_hybrid_stack_spec_sequential_mlp=lambda: None,
    )
    monkeypatch.setattr(
        distributed,
        "all_reduce",
        lambda name, action, combine=None: combine([action()]) if combine else action(),
    )
    monkeypatch.setattr(distributed, "fail_together", lambda *args: nullcontext())
    monkeypatch.setattr(
        "torch.distributed.checkpoint.FileSystemReader",
        lambda path: SimpleNamespace(
            read_metadata=lambda: SimpleNamespace(state_dict_metadata=dict.fromkeys(keys))
        ),
    )
    path = Path(__file__).parents[4] / "modelopt/torch/utils/plugins/mbridge.py"
    name = "modelopt.torch.utils.plugins.mbridge"
    spec = util.spec_from_file_location(name, path)
    adapter = util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, adapter)
    parent = import_module("modelopt.torch.utils.plugins")
    monkeypatch.setattr(parent, "mbridge", adapter, raising=False)
    spec.loader.exec_module(adapter)
    tokenizer = SimpleNamespace(pad_token=None, eos_token="</s>", padding_side="right")
    monkeypatch.setattr(adapter.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    return SimpleNamespace(
        adapter=adapter,
        fresh=fresh,
        expected=expected,
        checkpoint=checkpoint,
        root=tmp_path,
        keys=keys,
        config=config,
        consolidated=consolidated,
    )


def test_shared_builder_and_namespace_keep_the_requested_expert_layout(bridge_api):
    case = bridge_api
    adapter = case.adapter
    _, config, models, unwrapped, tokenizer = adapter.load_mbridge_model_from_hf(
        hf_model_name_or_path="reference",
        load_weights=False,
        moe_grouped_gemm=False,
    )
    assert config is case.config and models == [case.fresh] and unwrapped is case.fresh
    assert not config.moe_grouped_gemm
    assert tokenizer.pad_token == tokenizer.eos_token and tokenizer.padding_side == "left"
    expected = "megatron.bridge" if case.consolidated else "megatron.bridge.models"
    assert (
        adapter.bridge_module_name("conversion.modelopt_utils")
        == expected + ".conversion.modelopt_utils"
    )
    with pytest.raises(ValueError):
        adapter.load_mbridge_model_from_hf(
            hf_model_name_or_path="reference", provider_overrides={"missing_override": 1}
        )


@pytest.mark.parametrize("case", ["native-tensors", "expert-layout"])
def test_shared_native_load_uses_matching_api_or_refuses_expert_layout(bridge_api, case):
    fixture = bridge_api
    initial = {name: value.clone() for name, value in fixture.fresh.state_dict().items()}
    if case == "expert-layout":
        fixture.keys[:] = ["layer.experts.linear_fc1.weight0"]
        with pytest.raises(ValueError):
            fixture.adapter.load_modelopt_megatron_checkpoint([fixture.fresh], str(fixture.root))
        assert not fixture.fresh.applied
        for name, value in initial.items():
            torch.testing.assert_close(fixture.fresh.state_dict()[name], value, rtol=0, atol=0)
        return
    fixture.fresh.converted = True
    loaded = fixture.adapter.load_modelopt_megatron_checkpoint(
        [fixture.fresh], str(fixture.root), restore_modelopt_state=False
    )
    assert loaded == [fixture.fresh] and fixture.fresh.applied and fixture.fresh.layout is None
    for name, value in fixture.expected.items():
        torch.testing.assert_close(fixture.fresh.state_dict()[name], value, rtol=0, atol=0)


def test_shared_separate_layout_reader_preserves_saved_content_metadata(bridge_api):
    case = bridge_api
    before = {name: value.clone() for name, value in case.fresh.state_dict().items()}
    case.adapter.read_megatron_checkpoint_layout([case.fresh], str(case.root), ckpt_step=500)
    assert case.fresh.layout is False and not case.fresh.applied
    expected = {"singleton_local_shards": False} if case.consolidated else None
    assert case.fresh.layout_metadata == expected
    for name, value in before.items():
        torch.testing.assert_close(case.fresh.state_dict()[name], value, rtol=0, atol=0)


def test_shared_default_hybrid_factory_accepts_its_builder_call_shape(bridge_api):
    case = bridge_api
    adapter = case.adapter
    provider = SimpleNamespace() if case.consolidated else adapter.HybridModelProvider()
    provider.hybrid_stack_spec = adapter.transformer_engine_hybrid_stack_spec
    adapter.set_moe_expert_layout(provider, False)
    assert provider.moe_grouped_gemm is False
    if case.consolidated:
        assert provider.hybrid_stack_spec(provider) is None
    else:
        assert provider.hybrid_stack_spec() is None
