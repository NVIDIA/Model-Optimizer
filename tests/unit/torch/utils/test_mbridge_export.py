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

"""Native checkpoint restoration through the consolidated Bridge export adapter."""

import json
import shutil
import sys
from functools import partial
from importlib import import_module
from unittest.mock import patch

import pytest
import torch


def _adapter():
    bridge = pytest.importorskip("megatron.bridge.conversion.auto_bridge").AutoBridge
    if not callable(getattr(bridge, "get_model_config", None)):
        pytest.skip("Builder-backed Megatron-Bridge is not installed")
    return import_module("modelopt.torch.utils.plugins.mbridge_export")


def _native_restore(directory, case, rank, size):
    from megatron.core import dist_checkpointing, parallel_state
    from megatron.core.post_training.modelopt.checkpointing import save_sharded_modelopt_state
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from megatron.core.transformer.module import MegatronModule
    from megatron.core.transformer.transformer_config import TransformerConfig

    import modelopt.torch.opt as mto
    import modelopt.torch.quantization as mtq

    adapter = _adapter()
    owns_groups = not parallel_state.model_parallel_is_initialized()
    if owns_groups:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
    # All tensors are on CPU; serializing extra state needs no CUDA driver barrier.
    cuda_barrier = patch.object(torch.cuda, "synchronize")
    cuda_barrier.start()

    class Tiny(MegatronModule):
        def __init__(self, require_restored=False):
            config = TransformerConfig(
                num_layers=1,
                hidden_size=256,
                num_attention_heads=1,
                use_cpu_initialization=True,
                params_dtype=torch.bfloat16,
                gradient_accumulation_fusion=False,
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

        def forward(self, inputs):
            return self.linear(inputs)[0]

        def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
            self.layouts.append((metadata or {}).get("singleton_local_shards"))
            if self.require_restored:
                assert (metadata or {}).get("singleton_local_shards") is False
            return self.linear.sharded_state_dict(
                prefix=prefix + "linear.", sharded_offsets=sharded_offsets, metadata=metadata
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
                        "quantizer_name": "*weight_quantizer",
                        "cfg": {"num_bits": "iq2_xxs", "backend": "ggml"},
                        "enable": True,
                    },
                ],
                "algorithm": "max",
            },
            lambda module: module(torch.ones(1, 256, dtype=torch.bfloat16)),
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
        metadata = {"singleton_local_shards": False}
        dist_checkpointing.save(
            {"model": original.sharded_state_dict(metadata=metadata), "iteration": 500},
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
        fresh = Tiny(require_restored=True)
        initial = fresh.linear.weight.detach().clone()
        with patch.dict(sys.modules, {"modelopt.torch.utils.plugins.mbridge": None}):
            if case != "restored":
                with pytest.raises((RuntimeError, ValueError)):
                    adapter.load_modelopt_megatron_checkpoint([fresh], str(directory))
                assert not fresh.applied
                assert not mto.ModeloptStateManager.is_converted(fresh)
                torch.testing.assert_close(fresh.linear.weight, initial, rtol=0, atol=0)
                return
            exact, language_only = adapter.resolve_modelopt_megatron_checkpoint(
                [fresh], str(directory)
            )
            assert exact == str(checkpoint.resolve()) and not language_only
            assert adapter.load_modelopt_megatron_checkpoint([fresh], exact) == [fresh]
        assert fresh.applied and all(layout is False for layout in fresh.layouts)
        assert fresh.linear.weight_quantizer.num_bits == "iq2_xxs"
        restored = fresh.state_dict()
        for name, value in expected.items():
            assert restored[name].dtype == value.dtype
            assert torch.equal(
                restored[name].reshape(-1).view(torch.uint8), value.reshape(-1).view(torch.uint8)
            )
    finally:
        cuda_barrier.stop()
        if owns_groups:
            parallel_state.destroy_model_parallel()


@pytest.mark.parametrize("case", ["restored", "missing-state", "stale-tracker"])
def test_native_checkpoint_restores_modes_before_tensors(request, tmp_path, case):
    _adapter()  # Optional dependency check precedes creation of the shared worker pool.
    workers = request.getfixturevalue("cpu_dist_workers")
    workers.run(partial(_native_restore, tmp_path, case))


def test_consolidated_export_uses_real_builder_config_before_native_construction(tmp_path):
    adapter = _adapter()
    from megatron.bridge.conversion.auto_bridge import AutoBridge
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

    with patch.object(AutoBridge, "get_model", autospec=True, side_effect=construct):
        bridge, native, models, unwrapped, loaded_tokenizer = adapter.load_mbridge_model_from_hf(
            hf_model_name_or_path=str(tmp_path),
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
                hf_model_name_or_path=str(tmp_path), provider_overrides={"missing_native_field": 1}
            )
    assert json.loads((tmp_path / "config.json").read_text()) == source_config
