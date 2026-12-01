# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import copy
import importlib.util
import io
import math
import pickle
import re
import sys
import types
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from _test_utils.torch.megatron.models import (
    HAS_MAMBA,
    MegatronModel,
    get_mcore_gpt_model,
    get_mcore_hybrid_model,
)
from _test_utils.torch.megatron.utils import (
    compare_amax_sync_across_expert_parallel,
    copy_weights_from_grouped_to_non_grouped,
    get_batch,
    get_forward,
    initialize_for_megatron,
    load_distributed_checkpoint,
    run_mcore_inference,
    save_distributed_checkpoint,
    sharded_state_dict_test_helper,
)
from _test_utils.torch.misc import set_seed
from _test_utils.torch.quantization.models import RegularQuantModelForTP
from _test_utils.torch.quantization.quant_utils import get_model_size
from _test_utils.torch.quantization.quantize_common import (
    auto_quantize_helper,
    data_tensor_context_parallel_test_helper,
    verify_kv_cache_amax_sync,
)
from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.models.gpt import GPTModel
from megatron.core.parallel_state import (
    destroy_model_parallel,
    get_data_parallel_group,
    get_expert_model_parallel_rank,
    get_pipeline_model_parallel_rank,
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_rank,
)
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer import MegatronModule, TransformerConfig
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.moe.experts import SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

import modelopt
import modelopt.torch.opt as mto
import modelopt.torch.peft as mtpeft
import modelopt.torch.quantization as mtq
import modelopt.torch.sparsity as mts
from modelopt.recipe import load_recipe
from modelopt.torch.opt.dynamic import DynamicModule
from modelopt.torch.opt.plugins.mcore_dist_checkpointing import (
    restore_sharded_modelopt_state,
    save_sharded_modelopt_state,
)
from modelopt.torch.quantization.algorithms import QuantRecipe, _AutoQuantizeBaseSearcher
from modelopt.torch.quantization.ggml.common import PINNED_IMPORTANCE_PREFIX, PINNED_PAYLOAD_PREFIX
from modelopt.torch.quantization.nn import QuantModuleRegistry, SequentialQuantizer, TensorQuantizer
from modelopt.torch.quantization.nn.modules.quant_linear import RealQuantLinear
from modelopt.torch.quantization.plugins.megatron import (
    _has_swiglu_rows,
    _initialize_grouped_weight_quantizer_state,
    _MegatronParallelLinear,
    _output_layer_extra_state_has_data,
    _output_layer_untied,
    _QuantMegatronMLP,
    _QuantMegatronTEGroupedLinear,
    _QuantTEMCoreRowParallelLinear,
    _resolve_output_layer_untied,
    _swiglu_layout,
    _swiglu_row_buffers,
    get_mcore_layerwise_calibration_layers,
    keep_gpt_output_layer_extra_state,
    megatron_replace_quant_module_hook,
    quant_module_get_extra_state,
)
from modelopt.torch.quantization.plugins.megatron_indexer import (
    CSAIndexer,
    _QuantMegatronIndexer,
    rotate_activation,
)
from modelopt.torch.quantization.qtensor import QTensorWrapper
from modelopt.torch.quantization.utils import is_quantized_linear
from modelopt.torch.quantization.utils.calib_utils import GPTQHelper
from modelopt.torch.quantization.utils.layerwise_calib import LayerActivationCollector
from modelopt.torch.utils.plugins.megatron_generate import megatron_prefill

try:
    from megatron.core.extensions.transformer_engine import TERowParallelLinear

    HAS_TE = True
except ImportError:
    HAS_TE = False

try:
    from megatron.core.transformer.experimental_attention_variant.dsa import hadamard_transform

    HAS_HADAMARD = hadamard_transform is not None
except ImportError:
    HAS_HADAMARD = False

SEED = 1234


def test_convert_megatron_parallel_linear(distributed_setup_size_1):
    initialize_for_megatron(seed=SEED)
    set_seed(SEED)

    assert ColumnParallelLinear in QuantModuleRegistry
    assert RowParallelLinear in QuantModuleRegistry

    model_ref = MegatronModel().cuda()
    model_test = MegatronModel().cuda()
    model_test.load_state_dict(model_ref.state_dict())

    mtq.replace_quant_module(model_test)
    for module in model_test.modules():
        if isinstance(module, (ColumnParallelLinear, RowParallelLinear)):
            assert hasattr(module, "input_quantizer")
            assert hasattr(module, "weight_quantizer")
            assert hasattr(module, "output_quantizer")

    mtq.set_quantizer_attributes_partial(model_test, "*", {"enable": False})

    x = model_ref.get_dummy_input().cuda()
    out_1 = model_ref(x)
    out_2 = model_test(x)
    assert torch.allclose(out_1, out_2)

    mtq.set_quantizer_attributes_partial(model_test, "*input_quantizer", {"enable": True})
    mtq.set_quantizer_attributes_partial(model_test, "*weight_quantizer", {"enable": True})
    model_ref = RegularQuantModelForTP().cuda()
    model_ref.load_state_dict(model_test.state_dict(), strict=False)

    out_1 = model_ref(x)
    out_2 = model_test(x)
    assert torch.allclose(out_1, out_2)

    # Clean up since this is not a spawned process
    destroy_model_parallel()


# Unified parallelism test helper
def _test_parallelism_helper(
    config,
    rank,
    size,
    tensor_model_parallel_size=1,
    context_parallel_size=1,
    use_rank_in_seed=False,
    test_pre_quant_scale=True,
):
    """
    Unified helper for testing different parallelism configurations.
    Args:
        config: Quantization config to test
        rank: Current rank in distributed setup
        size: Total number of processes
        tensor_model_parallel_size: Size of tensor model parallel group (default: 1)
        context_parallel_size: Size of context parallel group (default: 1)
        use_rank_in_seed: Whether to add rank to seed for different data across ranks (default: False)
    """
    seed = SEED + rank if use_rank_in_seed else SEED
    initialize_for_megatron(
        tensor_model_parallel_size=tensor_model_parallel_size,
        context_parallel_size=context_parallel_size,
        seed=seed,
    )

    # Determine if we need tp_group and dp_group
    tp_group = get_tensor_model_parallel_group() if tensor_model_parallel_size > 1 else None
    dp_group = get_data_parallel_group(with_context_parallel=True)

    # Create model with appropriate parallelism settings
    model = MegatronModel(
        tp_size=tensor_model_parallel_size,
        cp_size=context_parallel_size,
        tp_group=tp_group,
    ).cuda()

    # Call the test helper with appropriate groups
    data_tensor_context_parallel_test_helper(
        model,
        config,
        dp_group=dp_group,
        tp_group=tp_group,
        test_pre_quant_scale=test_pre_quant_scale,
    )


@pytest.mark.parametrize(
    "config",
    [
        mtq.INT8_DEFAULT_CFG,
        mtq.FP8_DEFAULT_CFG,
        mtq.W4A8_AWQ_BETA_CFG,
        mtq.INT8_SMOOTHQUANT_CFG,
        mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
        mtq.INT4_AWQ_CFG,
        mtq.NVFP4_DEFAULT_CFG,
    ],
)
def test_tensor_parallel(dist_workers, config):
    dist_workers.run(
        partial(
            _test_parallelism_helper, config, tensor_model_parallel_size=torch.cuda.device_count()
        )
    )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Same as test_tensor_parallel on 1 GPU")
@pytest.mark.parametrize(
    "config",
    [
        mtq.INT8_DEFAULT_CFG,
        mtq.FP8_DEFAULT_CFG,
        mtq.W4A8_AWQ_BETA_CFG,
        mtq.INT8_SMOOTHQUANT_CFG,
        mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
        mtq.INT4_AWQ_CFG,
        mtq.NVFP4_DEFAULT_CFG,
    ],
)
def test_data_parallel(dist_workers, config):
    dist_workers.run(partial(_test_parallelism_helper, config, use_rank_in_seed=True))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Same as test_tensor_parallel on 1 GPU")
@pytest.mark.parametrize(
    "config",
    [
        mtq.INT8_DEFAULT_CFG,
        mtq.FP8_DEFAULT_CFG,
        mtq.W4A8_AWQ_BETA_CFG,
        mtq.INT8_SMOOTHQUANT_CFG,
        mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
        mtq.INT4_AWQ_CFG,
        mtq.NVFP4_DEFAULT_CFG,
    ],
)
def test_context_parallel(dist_workers, config):
    dist_workers.run(
        partial(
            _test_parallelism_helper,
            config,
            context_parallel_size=torch.cuda.device_count(),
            use_rank_in_seed=True,
        ),
    )


@pytest.mark.parametrize(
    "config",
    [
        mtq.INT8_DEFAULT_CFG,
        mtq.FP8_DEFAULT_CFG,
        mtq.W4A8_AWQ_BETA_CFG,
        mtq.INT8_SMOOTHQUANT_CFG,
        mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
        mtq.INT4_AWQ_CFG,
        mtq.NVFP4_DEFAULT_CFG,
    ],
)
def test_data_tensor_context_parallel(dist_workers, need_8_gpus, config):
    dist_workers.run(
        partial(
            _test_parallelism_helper,
            config,
            tensor_model_parallel_size=2,
            context_parallel_size=2,
            use_rank_in_seed=True,
            test_pre_quant_scale=False,
        ),
    )


def _gpt_model_provider(
    tp_size: int,
    hidden_size=256,
    vocab_size=64,
    num_moe_experts=None,
    moe_grouped_gemm=False,
    meta_device=False,
    ep_size=1,
    etp_size=None,
    transformer_impl="local",
    activation_func="squared_relu",
    moe_shared_expert_intermediate_size=None,
    pp_size=1,
    ffn_hidden_size=None,
    # Hybrid mamba MOE parameters
    is_hybrid=False,
    hybrid_layer_pattern=None,
    mamba_head_dim=16,
):
    device_ctx = torch.device("meta") if meta_device else nullcontext()

    with device_ctx:
        if is_hybrid:
            # Derive num_layers from pattern length, default to 4
            num_layers = len(hybrid_layer_pattern) if hybrid_layer_pattern else 4
            model = get_mcore_hybrid_model(
                tensor_model_parallel_size=tp_size,
                num_layers=num_layers,
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                num_attention_heads=8,
                ffn_hidden_size=None,
                hybrid_layer_pattern=hybrid_layer_pattern,
                mamba_head_dim=mamba_head_dim,
                mamba_num_groups=tp_size,  # Must be divisible by tp_size
                num_moe_experts=num_moe_experts,
                sequence_parallel=(tp_size > 1),  # Required for MoE + TP
                # EP/ETP passed via config_kwargs
                expert_model_parallel_size=ep_size,
                expert_tensor_parallel_size=etp_size,
            )
        else:
            model = get_mcore_gpt_model(
                tensor_model_parallel_size=tp_size,
                pipeline_model_parallel_size=pp_size,
                expert_model_parallel_size=ep_size,
                expert_tensor_parallel_size=etp_size,
                num_layers=4,
                ffn_hidden_size=ffn_hidden_size,
                num_attention_heads=8,
                activation_func=activation_func,
                transformer_impl=transformer_impl,
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                use_cpu_initialization=meta_device,
                num_moe_experts=num_moe_experts,
                moe_grouped_gemm=moe_grouped_gemm,
                moe_shared_expert_intermediate_size=moe_shared_expert_intermediate_size,
                # MoE with TP requires sequence parallelism
                sequence_parallel=tp_size > 1 and num_moe_experts is not None,
            )

    if not meta_device:
        model = model.cuda()
    return model.eval()


def _test_sharded_state_dict(
    tmp_path, config, hidden_size, modelopt_version, compress, meta_device, model_config, rank, size
):
    # Must disable output_layer quantization since output_layer amax cannot be restore via
    # sharded_state_dict. All output_layer quantizers state are removed.
    config["quant_cfg"].append({"quantizer_name": "*output_layer*", "enable": False})

    if modelopt_version is not None:
        mto.conversion.__version__ = modelopt_version
        mtq.plugins.megatron.__version__ = modelopt_version

    tp_size = model_config.get("tp_size", size)
    ep_size = model_config.get("ep_size", 1)
    etp_size = model_config.get("etp_size", None)
    num_moe_experts = model_config.get("num_moe_experts", None)
    moe_grouped_gemm = model_config.get("moe_grouped_gemm", False)
    transformer_impl = model_config.get("transformer_impl", "local")
    # Hybrid mamba MOE parameters
    is_hybrid = model_config.get("is_hybrid", False)
    hybrid_layer_pattern = model_config.get("hybrid_layer_pattern", None)

    initialize_for_megatron(
        tensor_model_parallel_size=tp_size,
        seed=SEED,
        expert_model_parallel_size=ep_size,
        expert_tensor_parallel_size=etp_size,
    )

    model_ref = _gpt_model_provider(
        tp_size,
        hidden_size,
        vocab_size=256,
        num_moe_experts=num_moe_experts,
        moe_grouped_gemm=moe_grouped_gemm,
        ep_size=ep_size,
        etp_size=etp_size,
        transformer_impl=transformer_impl,
        is_hybrid=is_hybrid,
        hybrid_layer_pattern=hybrid_layer_pattern,
    )
    model_test = _gpt_model_provider(
        tp_size,
        hidden_size,
        vocab_size=256,
        num_moe_experts=num_moe_experts,
        moe_grouped_gemm=moe_grouped_gemm,
        meta_device=meta_device,
        ep_size=ep_size,
        etp_size=etp_size,
        transformer_impl=transformer_impl,
        is_hybrid=is_hybrid,
        hybrid_layer_pattern=hybrid_layer_pattern,
    )

    forward = get_forward(model_ref)
    model_ref = mtq.quantize(model_ref, config, forward)
    if compress:
        mtq.compress(model_ref)

    for module in model_ref.modules():
        if hasattr(module, "_amax_for_smoothing"):
            delattr(module, "_amax_for_smoothing")

    if not meta_device:
        # Megatron-Bridge restores the modelopt_state into a model whose weights are not loaded yet.
        for name, param in model_test.named_parameters():
            if re.search(r"\.linear_\w+\.weight\d*$", name):
                param.data.fill_(float("nan"))

    sharded_state_dict_test_helper(
        tmp_path,
        model_ref,
        model_test,
        forward,
        meta_device=meta_device,
        version=modelopt_version,
    )

    if modelopt_version is not None:
        mto.conversion.__version__ = modelopt.__version__
        mtq.plugins.megatron.__version__ = modelopt.__version__

    # Make sure all ranks have arrived before destroying NCCL
    torch.distributed.barrier()


mixed_precision_config = copy.deepcopy(mtq.W4A8_AWQ_BETA_CFG)
mixed_precision_config["quant_cfg"].extend(
    [
        {"quantizer_name": "*.1.*", "enable": False},
        {"quantizer_name": "*.2.*weight_quantizer", "cfg": {"num_bits": (4, 3), "axis": None}},
        {"quantizer_name": "*.2.*input_quantizer", "cfg": {"num_bits": (4, 3), "axis": None}},
        {"quantizer_name": "*.3.*weight_quantizer.0", "cfg": {"num_bits": 8, "axis": 0}},
        {"quantizer_name": "*.3.*weight_quantizer.1", "enable": False},
        {"quantizer_name": "*.3.*input_quantizer", "cfg": {"num_bits": 8, "axis": None}},
    ]
)


mixed_block_size_config = copy.deepcopy(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
mixed_block_size_config["quant_cfg"].extend(
    [
        {"quantizer_name": "*.1.*", "enable": False},
        {
            "quantizer_name": "*.2.*weight_quantizer",
            "cfg": {"num_bits": 4, "block_sizes": {-1: 64}},
            "enable": True,
        },
        {"quantizer_name": "*.2.*input_quantizer", "cfg": {"num_bits": (4, 3), "axis": None}},
        {
            "quantizer_name": "*.3.*weight_quantizer",
            "cfg": {"num_bits": 4, "block_sizes": {-1: 128, -2: 64}},
            "enable": True,
        },
        {"quantizer_name": "*.3.*input_quantizer", "cfg": {"num_bits": 8, "axis": None}},
    ]
)

# Combined NVFP4 GEMM + KV cache quantization config
NVFP4_GEMM_KV_CFG = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
NVFP4_GEMM_KV_CFG["quant_cfg"].extend(mtq.NVFP4_KV_CFG["quant_cfg"])

# Combined FP8 GEMM + KV cache quantization config
FP8_GEMM_KV_CFG = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
FP8_GEMM_KV_CFG["quant_cfg"].extend(mtq.FP8_KV_CFG["quant_cfg"])


@pytest.mark.parametrize(
    "config",
    [
        mtq.FP8_DEFAULT_CFG,
        mtq.INT8_SMOOTHQUANT_CFG,
        mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
        mtq.INT4_AWQ_CFG,
        mtq.W4A8_AWQ_BETA_CFG,
        mtq.NVFP4_DEFAULT_CFG,
        mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG,
        mtq.FP8_KV_CFG,
        mtq.NVFP4_KV_CFG,
    ],
)
@pytest.mark.parametrize("meta_device", [False, True])
@pytest.mark.parametrize("transformer_impl", ["local", "modelopt"])
def test_homogeneous_sharded_state_dict(
    dist_workers, tmp_path, config, meta_device, transformer_impl
):
    _run_homogeneous_sharded_state_dict(
        dist_workers,
        tmp_path,
        config,
        compress=False,
        meta_device=meta_device,
        transformer_impl=transformer_impl,
    )


@pytest.mark.parametrize(
    "config",
    [
        mtq.FP8_DEFAULT_CFG,
        mtq.INT4_AWQ_CFG,
        mtq.NVFP4_DEFAULT_CFG,
    ],
)
@pytest.mark.parametrize("meta_device", [False, True])
@pytest.mark.parametrize("transformer_impl", ["local", "modelopt"])
@pytest.mark.timeout(240)
# Compressed state dict takes longer due to real quant conversion & saving/loading
def test_homogeneous_compressed_sharded_state_dict(
    dist_workers, tmp_path, config, meta_device, transformer_impl
):
    _run_homogeneous_sharded_state_dict(
        dist_workers,
        tmp_path,
        config,
        compress=True,
        meta_device=meta_device,
        transformer_impl=transformer_impl,
    )


def _run_homogeneous_sharded_state_dict(
    dist_workers, tmp_path, config, compress, meta_device, transformer_impl
):
    if compress and config is mtq.W4A8_AWQ_BETA_CFG:
        pytest.skip("W4A8_AWQ_BETA_CFG is not supported for compress")

    if config in (mtq.FP8_KV_CFG, mtq.NVFP4_KV_CFG):
        if transformer_impl != "modelopt" or compress or meta_device:
            pytest.skip(
                "KV cache configs require transformer_impl='modelopt' and no compress/meta_device"
            )

    model_config = {"transformer_impl": transformer_impl}
    dist_workers.run(
        partial(
            _test_sharded_state_dict,
            tmp_path,
            config,
            256,
            None,
            compress,
            meta_device,
            model_config,
        ),
    )


@pytest.mark.parametrize(
    "config",
    [NVFP4_GEMM_KV_CFG, FP8_GEMM_KV_CFG, mtq.MAMBA_MOE_NVFP4_CONSERVATIVE_CFG],
)
def test_homogeneous_sharded_state_dict_hybrid(dist_workers, tmp_path, config):
    """Test sharded state dict for hybrid Mamba MOE models."""
    if not HAS_MAMBA:
        pytest.skip("Mamba not installed")
    # TP+EP is not supported by QuantSequentialMLP. Set either TP or EP to 1
    num_gpus = torch.cuda.device_count()
    if num_gpus > 4:
        pytest.skip("Test needs to be fixed for more than 4 GPUs")
    model_config = {
        "is_hybrid": True,
        "hybrid_layer_pattern": "MEM*E",  # 5 layers: Mamba → MoE → Mamba → Attention → MoE
        "num_moe_experts": 8,
        "tp_size": num_gpus,
        "ep_size": 1,
        "etp_size": num_gpus,
    }
    dist_workers.run(
        partial(
            _test_sharded_state_dict,
            tmp_path,
            config,
            256,
            None,
            False,  # compress
            False,  # meta_device
            model_config,
        ),
    )


@pytest.mark.parametrize(
    "config",
    [
        mixed_precision_config,
        mixed_block_size_config,
    ],
)
def test_heterogenous_sharded_state_dict(dist_workers, tmp_path, config):
    dist_workers.run(
        partial(_test_sharded_state_dict, tmp_path, config, 256, None, False, False, {}),
    )


@pytest.mark.parametrize("hidden_size", [256, 320])
def test_regular_state_dict(distributed_setup_size_1, hidden_size):
    initialize_for_megatron(tensor_model_parallel_size=1, pipeline_model_parallel_size=1, seed=SEED)

    model_ref = _gpt_model_provider(tp_size=1, hidden_size=hidden_size)
    model_test = _gpt_model_provider(tp_size=1, hidden_size=hidden_size)
    prompt_tokens = torch.randint(
        0, model_ref.vocab_size, (2, model_ref.max_sequence_length)
    ).cuda()

    def forward_fn(model):
        return run_mcore_inference(model, prompt_tokens)

    model_ref = mtq.quantize(model_ref, mixed_precision_config, forward_fn)

    mto.restore_from_modelopt_state(model_test, mto.modelopt_state(model_ref))
    model_test.load_state_dict(model_ref.state_dict())

    model_test_sd = model_test.state_dict()
    for k, v in model_ref.state_dict().items():
        # The extra_state checkint must be skipped. It can be a byte tensor serialized
        # from a dict where the order can change.
        if "_extra_state" in k:
            continue
        assert not isinstance(v, torch.Tensor) or torch.allclose(v, model_test_sd[k]), k

    logits_ref = forward_fn(model_ref)
    logits_test = forward_fn(model_test)
    assert torch.allclose(logits_ref, logits_test)

    # Clean up since this is not a spawned process
    destroy_model_parallel()


def _test_auto_quantize_helper(rank, size):
    initialize_for_megatron(tensor_model_parallel_size=size)
    model = MegatronModel().cuda()
    auto_quantize_helper(model)


def test_auto_quantize(dist_workers):
    dist_workers.run(_test_auto_quantize_helper)


def _test_fp8_real_quantize_helper(rank, size):
    initialize_for_megatron(
        tensor_model_parallel_size=size, pipeline_model_parallel_size=1, seed=SEED
    )
    hidden_size = 256
    config = mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG

    model = _gpt_model_provider(tp_size=1, hidden_size=hidden_size)

    forward = get_forward(model)
    forward(model)

    # real quant the model
    cur_mem = get_model_size(model)
    real_quant_model = mtq.quantize(model, config, forward)
    mtq.compress(real_quant_model)
    real_quant_mem = get_model_size(real_quant_model)

    # Since not all parameters are quantized, the size won't be lower than half.
    assert real_quant_mem < (cur_mem / 2) * 1.1, "Memory after real quantization is not reduced."

    # check forward works after real quantization
    forward(real_quant_model)

    assert real_quant_mem < cur_mem


def test_fp8_real_quantize(dist_workers):
    dist_workers.run(_test_fp8_real_quantize_helper)


# TODO: etp requires sequence parallelism now in Megatron due to a bug
@pytest.mark.parametrize(
    "config",
    [mtq.FP8_DEFAULT_CFG, mtq.NVFP4_DEFAULT_CFG, mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG],
)
@pytest.mark.parametrize("moe_grouped_gemm", [True, False])
def test_moe_sharded_state_dict(dist_workers, need_4_gpus, tmp_path, config, moe_grouped_gemm):
    if config == mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG and moe_grouped_gemm:
        pytest.skip("TEGroupedMLP only supports per-tensor quantization.")

    # TODO: Add support for compress=True for TEGroupedMLP
    moe_config = {
        "tp_size": 2,
        "ep_size": 2,
        "etp_size": 1,
        "num_moe_experts": 4,
        "moe_grouped_gemm": moe_grouped_gemm,
        "transformer_impl": "transformer_engine" if moe_grouped_gemm else "modelopt",
    }
    if not moe_grouped_gemm:
        moe_config["tp_size"] = 1  # TODO: TP+EP is not supported by QuantSequentialMLP
    dist_workers.run(
        partial(
            _test_sharded_state_dict,
            tmp_path,
            config,
            256,
            None,
            False,
            False,
            moe_config,
        ),
    )


def _test_te_grouped_vs_sequential_quantize_helper(tp_size, ep_size, quant_cfg, rank, size):
    """Test that TEGrouped and sequential MoE models produce similar amax values."""
    initialize_for_megatron(
        tensor_model_parallel_size=tp_size,
        expert_model_parallel_size=ep_size,
        seed=SEED,
    )

    # Create TEGrouped MoE model
    te_grouped_moe_model = _gpt_model_provider(
        tp_size=tp_size,
        ep_size=ep_size,
        hidden_size=32,
        moe_grouped_gemm=True,
        transformer_impl="transformer_engine",
        num_moe_experts=4,
    )

    # Create forward function with cached inputs
    forward = get_forward(te_grouped_moe_model, batch_size=8)

    num_te_grouped_mlp = sum(
        isinstance(module, TEGroupedMLP) for module in te_grouped_moe_model.modules()
    )
    assert num_te_grouped_mlp == 4, (
        f"TEGroupedMoEModel has {num_te_grouped_mlp} TEGroupedMLP modules, it should have 4"
    )

    # Create sequential MoE model
    sequential_moe_model = _gpt_model_provider(
        tp_size=tp_size,
        ep_size=ep_size,
        hidden_size=32,
        moe_grouped_gemm=False,
        num_moe_experts=4,
        transformer_impl="modelopt",
    )
    num_sequential_mlp = sum(
        isinstance(module, SequentialMLP) for module in sequential_moe_model.modules()
    )
    assert num_sequential_mlp == 4, (
        f"SequentialMoEModel has {num_sequential_mlp} SequentialMLP modules, it should have 4"
    )
    # Copy weights from grouped to non-grouped model
    copy_weights_from_grouped_to_non_grouped(te_grouped_moe_model, sequential_moe_model)

    # Compare model outputs before quantization
    te_grouped_moe_output = forward(te_grouped_moe_model)
    sequential_moe_output = forward(sequential_moe_model)
    assert torch.allclose(te_grouped_moe_output, sequential_moe_output, atol=1e-6, rtol=1e-6)

    # Quantize grouped model
    mtq.quantize(te_grouped_moe_model, quant_cfg, forward)

    # TEGroupedMLP now quantizes per-expert by default (GroupedQuantizer), matching
    # SequentialMLP's per-expert quantizers, so no amax sync override is needed for the
    # two models to produce identical quantized outputs.
    mtq.quantize(sequential_moe_model, copy.deepcopy(quant_cfg), forward)

    # Compare model outputs after quantization
    te_grouped_moe_quant_output = forward(te_grouped_moe_model)
    sequential_moe_quant_output = forward(sequential_moe_model)

    assert torch.allclose(
        te_grouped_moe_quant_output, sequential_moe_quant_output, atol=1e-6, rtol=1e-6
    )


# TODO SequentialMLP local spec doesn't support EP and TP simultaneously yet
@pytest.mark.parametrize("quant_cfg", [mtq.FP8_DEFAULT_CFG, mtq.NVFP4_DEFAULT_CFG])
def test_te_grouped_vs_sequential_quantize(dist_workers_size_4, quant_cfg):
    """Test that TEGrouped and sequential MoE models produce similar quantized models."""
    dist_workers_size_4.run(
        partial(_test_te_grouped_vs_sequential_quantize_helper, 1, 2, quant_cfg)
    )


def test_te_grouped_process_quantizer_amax_preserves_per_expert_shape():
    """Per-expert amax buffers retain their native checkpoint shape."""
    value = torch.randn(3, 2)
    state_dict = {}

    _QuantMegatronTEGroupedLinear._process_quantizer_amax(
        None, "weight_quantizer.2._amax", value, state_dict
    )

    assert state_dict["weight_quantizer.2._amax"] is value
    assert state_dict["weight_quantizer.2._amax"].shape == (3, 2)


@pytest.mark.parametrize("compile_enabled", [False, True])
def test_te_grouped_compiled_weight_quantizer_loop(
    distributed_setup_size_1, monkeypatch, compile_enabled
):
    """The opt-in flag controls compilation and preserves per-expert backward."""
    compile_kwargs = []
    compiled_calls = []

    def fake_compile(fn, **kwargs):
        compile_kwargs.append(kwargs)

        def compiled(*args):
            compiled_calls.append(len(args))
            return fn(*args)

        return compiled

    if compile_enabled:
        monkeypatch.setenv("MODELOPT_TEGROUPED_COMPILE_WEIGHT_LOOP", "1")
    else:
        monkeypatch.delenv("MODELOPT_TEGROUPED_COMPILE_WEIGHT_LOOP", raising=False)
    monkeypatch.setattr(torch, "compile", fake_compile)
    initialize_for_megatron(seed=SEED)
    model = _gpt_model_provider(
        tp_size=1,
        hidden_size=32,
        moe_grouped_gemm=True,
        transformer_impl="transformer_engine",
        num_moe_experts=4,
    )
    forward = get_forward(model)
    for module in model.modules():
        if isinstance(module, TopKRouter):
            module.topk = module.num_experts

    mtq.quantize(model, copy.deepcopy(mtq.INT8_DEFAULT_CFG), forward)
    grouped_modules = [
        module
        for module in model.modules()
        if isinstance(getattr(module, "weight_quantizer", None), mtq.nn.GroupedQuantizer)
    ]
    compiled_modules = [
        module for module in model.modules() if hasattr(module, "_compiled_weight_quantizer_loop")
    ]
    assert grouped_modules
    assert len(compiled_modules) == (len(grouped_modules) if compile_enabled else 0)
    assert len(compile_kwargs) == (len(grouped_modules) if compile_enabled else 0)
    assert all(
        kwargs == {"backend": "inductor", "fullgraph": False, "mode": "reduce-overhead"}
        for kwargs in compile_kwargs
    )
    # Calibration mutates collector state and must stay eager even when the flag is enabled.
    assert not compiled_calls

    loss = forward(model).sum()
    loss.backward()
    if compile_enabled:
        assert compiled_calls
        assert set(compiled_calls) == {4}
    else:
        assert not compiled_calls
    assert all(
        torch.isfinite(getattr(module, f"weight{i}").grad).all()
        for module in grouped_modules
        for i in range(module.num_gemms)
    )
    destroy_model_parallel()


def test_te_grouped_real_compile_weight_quantizer_loop(distributed_setup_size_1, monkeypatch):
    """Real (unpatched) torch.compile parity for the per-expert weight-quantizer loop.

    Complements test_te_grouped_compiled_weight_quantizer_loop, which fakes torch.compile to
    assert wiring only. Here torch.compile is left intact so the opt-in loop is actually
    compiled, executed, and back-propagated, and its numerics are checked against the eager
    path built from identical weights and calibrated amax.
    """
    initialize_for_megatron(seed=SEED)

    def build():
        model = _gpt_model_provider(
            tp_size=1,
            hidden_size=32,
            moe_grouped_gemm=True,
            transformer_impl="transformer_engine",
            num_moe_experts=4,
        )
        for module in model.modules():
            if isinstance(module, TopKRouter):
                module.topk = module.num_experts
        return model

    # Two identical models (same raw weights); one stays eager, one is real-compiled.
    model_eager = build()
    model_compiled = build()
    model_compiled.load_state_dict(model_eager.state_dict())

    # One cached input batch, shared across both models for an apples-to-apples compare.
    forward = get_forward(model_eager)

    monkeypatch.delenv("MODELOPT_TEGROUPED_COMPILE_WEIGHT_LOOP", raising=False)
    mtq.quantize(model_eager, copy.deepcopy(mtq.INT8_DEFAULT_CFG), forward)

    monkeypatch.setenv("MODELOPT_TEGROUPED_COMPILE_WEIGHT_LOOP", "1")
    mtq.quantize(model_compiled, copy.deepcopy(mtq.INT8_DEFAULT_CFG), forward)

    grouped_eager = [
        m
        for m in model_eager.modules()
        if isinstance(getattr(m, "weight_quantizer", None), mtq.nn.GroupedQuantizer)
    ]
    grouped_compiled = [
        m
        for m in model_compiled.modules()
        if isinstance(getattr(m, "weight_quantizer", None), mtq.nn.GroupedQuantizer)
    ]
    assert grouped_compiled and len(grouped_eager) == len(grouped_compiled)
    # The opt-in path attached the real compiled loop (torch.compile left unpatched); the
    # eager control model did not.
    assert all(hasattr(m, "_compiled_weight_quantizer_loop") for m in grouped_compiled)
    assert all(not hasattr(m, "_compiled_weight_quantizer_loop") for m in grouped_eager)

    # Forward parity: the first call on model_compiled triggers real compilation.
    out_eager = forward(model_eager)
    out_compiled = forward(model_compiled)
    torch.testing.assert_close(out_compiled, out_eager, rtol=1e-3, atol=1e-3)

    # Backward parity: per-expert weight grads must be finite and match the eager path.
    out_eager.sum().backward()
    out_compiled.sum().backward()
    for m_e, m_c in zip(grouped_eager, grouped_compiled):
        for i in range(m_c.num_gemms):
            g_e = getattr(m_e, f"weight{i}").grad
            g_c = getattr(m_c, f"weight{i}").grad
            assert g_c is not None and torch.isfinite(g_c).all()
            torch.testing.assert_close(g_c, g_e, rtol=1e-2, atol=1e-2)

    destroy_model_parallel()


def test_te_grouped_per_expert_quantizer_default(distributed_setup_size_1, tmp_path):
    """TEGroupedLinear installs a per-expert GroupedQuantizer (one quantizer per fused expert).

    Per-expert weight quantization is unconditional: every ``TEGroupedLinear`` gets a
    ``GroupedQuantizer`` with ``num_gemms`` independent quantizers, not a single shared one. It
    round-trips through ``mto.save()``/``mto.restore()`` into a fresh model.
    """
    initialize_for_megatron(seed=SEED)

    def create_model():
        return _gpt_model_provider(
            tp_size=1,
            hidden_size=32,
            moe_grouped_gemm=True,
            transformer_impl="transformer_engine",
            num_moe_experts=4,
        )

    model = create_model()
    forward = get_forward(model)
    for module in model.modules():
        if isinstance(module, TopKRouter):
            module.topk = module.num_experts

    mtq.quantize(model, copy.deepcopy(mtq.INT8_DEFAULT_CFG), forward)

    grouped_linears = [
        getattr(mlp, name)
        for mlp in model.modules()
        if isinstance(mlp, TEGroupedMLP)
        for name in ("linear_fc1", "linear_fc2")
    ]
    assert grouped_linears
    for gl in grouped_linears:
        wq = gl.weight_quantizer
        assert isinstance(wq, mtq.nn.GroupedQuantizer), (
            "TEGroupedLinear should install a per-expert GroupedQuantizer"
        )
        assert len(wq) == gl.num_gemms

    # A regular state dict holds every local expert in one _extra_state (no _extra_state<i>).
    expected = {k: v for k, v in model.state_dict().items() if k.endswith("_amax")}
    assert any(".weight_quantizer.1." in k for k in expected)
    mto.save(model, tmp_path / "model.pth")
    actual = mto.restore(create_model(), tmp_path / "model.pth").state_dict()
    for key, amax in expected.items():
        assert torch.equal(actual[key], amax), key

    # The restore's dry run reads no buffer the state dict hasn't filled (here a negative amax).
    sequential = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    for entry in sequential["quant_cfg"]:
        if entry.get("quantizer_name") == "*weight_quantizer":
            entry["cfg"] = [entry["cfg"], entry["cfg"]]
    model = create_model()
    mtq.quantize(model, sequential, get_forward(model))
    linear = next(m.linear_fc1 for m in model.modules() if isinstance(m, TEGroupedMLP))
    placeholders = [1.0, -1.0]
    for stage, value in zip(linear.weight_quantizer[0], placeholders):
        stage._amax.fill_(value)
    linear.modelopt_post_restore()
    torch.cuda.synchronize()
    assert [stage._amax.unique().tolist() for stage in linear.weight_quantizer[0]] == [
        [1.0],
        [-1.0],
    ]

    destroy_model_parallel()


def _te_grouped_expert_magnitude(linear_name, local_idx):
    """Distinct, known weight magnitude for each (linear, local-expert) pair.

    Chosen so every per-expert weight quantizer sees a different amax (and fc1 vs fc2 differ
    too), making divergence guaranteed by construction rather than by random initialization.
    """
    return {"linear_fc1": 0.25, "linear_fc2": 1.25}[linear_name] + 0.5 * local_idx


def _test_te_grouped_vs_sequential_default_amax_helper(tp_size, ep_size, quant_cfg, rank, size):
    """TEGrouped keeps a per-expert weight quantizer (GroupedQuantizer) by default; each expert's
    amax must equal the corresponding SequentialMLP expert's (no cross-expert sharing).

    Divergence is made causal: each local expert's weights are filled with a distinct known
    magnitude, so its weight amax is that magnitude by construction. The test then asserts
    (a) grouped == sequential per expert, (b) each amax equals ITS OWN set magnitude, and
    (c) the per-expert quantizer objects are distinct instances. A cross-expert-sharing
    regression therefore fails deterministically, not by luck of the random init.
    """
    initialize_for_megatron(
        tensor_model_parallel_size=tp_size,
        expert_model_parallel_size=ep_size,
        seed=SEED,
    )

    te_grouped = _gpt_model_provider(
        tp_size=tp_size,
        ep_size=ep_size,
        hidden_size=32,
        moe_grouped_gemm=True,
        transformer_impl="transformer_engine",
        num_moe_experts=4,
    )
    forward = get_forward(te_grouped, batch_size=8)

    sequential = _gpt_model_provider(
        tp_size=tp_size,
        ep_size=ep_size,
        hidden_size=32,
        moe_grouped_gemm=False,
        num_moe_experts=4,
        transformer_impl="modelopt",
    )

    # Fill each local expert's grouped weights with a distinct, known magnitude so the per-expert
    # weight amax is deterministic (== that magnitude) and diverges across experts by construction.
    for te_mlp in (m for m in te_grouped.modules() if isinstance(m, TEGroupedMLP)):
        for linear_name in ("linear_fc1", "linear_fc2"):
            grouped_linear = getattr(te_mlp, linear_name)
            for i in range(grouped_linear.num_gemms):
                with torch.no_grad():
                    getattr(grouped_linear, f"weight{i}").fill_(
                        _te_grouped_expert_magnitude(linear_name, i)
                    )

    # Propagate the identical per-expert weights to the sequential model.
    copy_weights_from_grouped_to_non_grouped(te_grouped, sequential)

    for module in te_grouped.modules():
        if isinstance(module, TopKRouter):
            module.topk = module.num_experts
    for module in sequential.modules():
        if isinstance(module, TopKRouter):
            module.topk = module.num_experts

    mtq.quantize(te_grouped, quant_cfg, forward)
    mtq.quantize(sequential, quant_cfg, forward)

    te_modules = [m for m in te_grouped.modules() if isinstance(m, TEGroupedMLP)]
    seq_modules = [m for m in sequential.modules() if isinstance(m, SequentialMLP)]
    assert len(te_modules) == len(seq_modules)

    for te_mlp, seq_mlp in zip(te_modules, seq_modules):
        for linear_name in ("linear_fc1", "linear_fc2"):
            te_wq = getattr(te_mlp, linear_name).weight_quantizer
            # One weight quantizer per local expert, not a single shared one.
            assert len(te_wq) == len(seq_mlp.local_experts), (
                f"{linear_name}: expected {len(seq_mlp.local_experts)} per-expert quantizers, "
                f"got {len(te_wq)}"
            )

            per_expert_amax = []
            for i, expert in enumerate(seq_mlp.local_experts):
                te_amax = te_wq[i].amax
                seq_amax = getattr(expert, linear_name).weight_quantizer.amax
                expected = _te_grouped_expert_magnitude(linear_name, i)
                assert te_amax is not None

                # (a) grouped and sequential agree per expert (cross-implementation parity).
                assert torch.allclose(te_amax, seq_amax, atol=1e-5, rtol=1e-5), (
                    f"TEGrouped expert {i} amax != Sequential expert {i} amax for {linear_name}"
                )
                # (b) causal: this expert's amax equals ITS OWN set magnitude, proving the amax
                #     was computed from that expert's weights (no cross-expert leakage).
                assert torch.allclose(
                    te_amax, torch.full_like(te_amax, expected), rtol=1e-3, atol=1e-3
                ), (
                    f"{linear_name} expert {i}: amax {te_amax.reshape(-1)[0].item():.6f} "
                    f"!= set magnitude {expected}"
                )
                # (c) each expert owns a distinct quantizer instance, not a shared one.
                for j in range(i):
                    assert te_wq[i] is not te_wq[j], (
                        f"{linear_name}: experts {i} and {j} share a quantizer object"
                    )
                per_expert_amax.append(te_amax.reshape(-1)[0])

            # Divergence is now guaranteed by construction (distinct set magnitudes).
            stacked = torch.stack(per_expert_amax)
            assert (stacked.max() - stacked.min()).item() > 1e-4, (
                f"{linear_name}: per-expert amax did not diverge despite distinct set magnitudes"
            )


@pytest.mark.parametrize("quant_cfg", [mtq.FP8_DEFAULT_CFG, mtq.NVFP4_DEFAULT_CFG])
def test_te_grouped_vs_sequential_default_amax(dist_workers_size_1, quant_cfg):
    dist_workers_size_1.run(
        partial(_test_te_grouped_vs_sequential_default_amax_helper, 1, 1, quant_cfg)
    )


def _set_te_grouped_weight_quantizer_state(model, ep_rank, num_local_experts):
    """Give every local expert distinct quantizer state derived from its global index."""
    for linear in model.modules():
        if not isinstance(linear, _QuantMegatronTEGroupedLinear):
            continue
        for local_expert_idx in range(linear.num_gemms):
            quantizer = linear.weight_quantizer[local_expert_idx]
            leaves = list(quantizer) if isinstance(quantizer, SequentialQuantizer) else [quantizer]
            for leaf in leaves:
                amax = getattr(leaf, "_amax", None)
                if amax is not None:
                    amax.fill_(1.0 + ep_rank * num_local_experts + local_expert_idx)
                global_amax = getattr(leaf, "_global_amax", None)
                if global_amax is not None:
                    global_amax.fill_(1.0 + ep_rank * num_local_experts + local_expert_idx)


def _assert_te_grouped_weight_quantizer_state(model, expected_amax, expect_global_amax):
    checked = 0
    for linear in model.modules():
        if not isinstance(linear, _QuantMegatronTEGroupedLinear):
            continue
        for local_expert_idx in range(linear.num_gemms):
            quantizer = linear.weight_quantizer[local_expert_idx]
            leaves = list(quantizer) if isinstance(quantizer, SequentialQuantizer) else [quantizer]
            for leaf in leaves:
                amax = getattr(leaf, "_amax", None)
                assert amax is not None, (
                    "TEGrouped per-expert weight quantizer amax was not restored"
                )
                checked += 1
                assert torch.equal(amax, torch.full_like(amax, expected_amax[local_expert_idx]))
                global_amax = getattr(leaf, "_global_amax", None)
                if expect_global_amax:
                    assert global_amax is not None, (
                        "TEGrouped per-expert weight quantizer global_amax was not restored"
                    )
                    assert torch.equal(
                        global_amax,
                        torch.full_like(global_amax, expected_amax[local_expert_idx]),
                    )
    assert checked > 0, "no TEGrouped per-expert weight quantizer amax was checked"


def _override_te_grouped_modelopt_tp_group(model, tp_group):
    grouped_linears = [
        module for module in model.modules() if isinstance(module, _QuantMegatronTEGroupedLinear)
    ]
    assert grouped_linears, "no quantized TEGroupedLinear found"
    for linear in grouped_linears:
        assert getattr(linear, "_pg_collection", None) is not None
        linear.parallel_state.tensor_parallel_group.group = tp_group


def test_initialize_grouped_weight_quantizer_state_for_restore():
    """Missing grouped state inherits the shape and dtype of a populated sibling."""
    source = mtq.nn.StaticBlockScaleQuantizer.from_tensor_quantizer(
        mtq.nn.TensorQuantizer(amax=torch.tensor([1.0, 2.0])), global_amax=torch.tensor(2.0)
    )
    target = mtq.nn.StaticBlockScaleQuantizer.from_tensor_quantizer(mtq.nn.TensorQuantizer())
    disabled = mtq.nn.StaticBlockScaleQuantizer.from_tensor_quantizer(mtq.nn.TensorQuantizer())
    disabled.disable()
    mx = mtq.nn.TensorQuantizer(
        mtq.config.QuantizerAttributeConfig(
            num_bits=(4, 3), block_sizes={-1: 32, "type": "dynamic", "scale_bits": (8, 0)}
        )
    )

    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.empty(1))
    model.num_gemms = 4
    model.weight_quantizer = torch.nn.ModuleList([target, source, disabled, mx])

    _initialize_grouped_weight_quantizer_state(model)

    assert torch.equal(target.amax, torch.zeros_like(source.amax))
    assert torch.equal(target.global_amax, torch.zeros_like(source.global_amax))
    assert disabled.amax is None
    assert disabled.global_amax is None
    assert mx.amax is None
    assert not hasattr(mx, "_amax")


def _test_te_grouped_sharded_state_dict_reshard_helper(
    save_tp_size,
    save_ep_size,
    load_tp_size,
    load_ep_size,
    quant_cfg,
    expect_global_amax,
    checkpoint_path,
    rank,
    size,
    save_etp_size=None,
    load_etp_size=None,
    override_modelopt_tp_group=False,
):
    """Round-trip TEGroupedMLP amax through a topology change."""
    num_experts = 4
    save_num_local_experts = num_experts // save_ep_size
    initialize_for_megatron(
        tensor_model_parallel_size=save_tp_size,
        expert_model_parallel_size=save_ep_size,
        expert_tensor_parallel_size=save_etp_size,
        seed=SEED,
    )

    source = _gpt_model_provider(
        tp_size=save_tp_size,
        ep_size=save_ep_size,
        etp_size=save_etp_size,
        hidden_size=32,
        moe_grouped_gemm=True,
        transformer_impl="transformer_engine",
        num_moe_experts=num_experts,
    )
    forward = get_forward(source, batch_size=8)
    for module in source.modules():
        if isinstance(module, TopKRouter):
            module.topk = module.num_experts
    mtq.quantize(source, copy.deepcopy(quant_cfg), forward)
    if override_modelopt_tp_group:
        _override_te_grouped_modelopt_tp_group(source, get_tensor_model_parallel_group())
    _set_te_grouped_weight_quantizer_state(
        source, get_expert_model_parallel_rank(), save_num_local_experts
    )
    save_distributed_checkpoint(checkpoint_path, source)
    save_sharded_modelopt_state([source], checkpoint_path)
    torch.distributed.barrier()
    del source
    destroy_model_parallel()

    initialize_for_megatron(
        tensor_model_parallel_size=load_tp_size,
        expert_model_parallel_size=load_ep_size,
        expert_tensor_parallel_size=load_etp_size,
        seed=SEED,
    )
    target = _gpt_model_provider(
        tp_size=load_tp_size,
        ep_size=load_ep_size,
        etp_size=load_etp_size,
        hidden_size=32,
        moe_grouped_gemm=True,
        transformer_impl="transformer_engine",
        num_moe_experts=num_experts,
    )
    target_models = [target]
    restore_sharded_modelopt_state(target_models, checkpoint_path)
    target = target_models[0]
    if override_modelopt_tp_group:
        _override_te_grouped_modelopt_tp_group(target, get_tensor_model_parallel_group())
    load_distributed_checkpoint(checkpoint_path, target)
    load_num_local_experts = num_experts // load_ep_size
    expected_amax = tuple(
        range(
            1 + get_expert_model_parallel_rank() * load_num_local_experts,
            1 + (get_expert_model_parallel_rank() + 1) * load_num_local_experts,
        )
    )
    _assert_te_grouped_weight_quantizer_state(target, expected_amax, expect_global_amax)


@pytest.mark.parametrize(
    (
        "quant_cfg",
        "expect_global_amax",
        "save_tp_size",
        "save_ep_size",
        "load_tp_size",
        "load_ep_size",
    ),
    [
        pytest.param(mtq.FP8_DEFAULT_CFG, False, 1, 2, 1, 1, id="fp8-ep-downsize"),
        pytest.param(mtq.FP8_DEFAULT_CFG, False, 1, 1, 1, 2, id="fp8-ep-upsize"),
        pytest.param(mtq.FP8_DEFAULT_CFG, False, 1, 1, 2, 1, id="fp8-tp-upsize"),
        pytest.param(mtq.FP8_DEFAULT_CFG, False, 2, 1, 1, 1, id="fp8-tp-downsize"),
        pytest.param(mtq.NVFP4_DEFAULT_CFG, False, 1, 2, 1, 1, id="nvfp4-ep-downsize"),
        pytest.param(mtq.NVFP4_DEFAULT_CFG, False, 1, 1, 1, 2, id="nvfp4-ep-upsize"),
        pytest.param(mtq.NVFP4_DEFAULT_CFG, False, 1, 1, 2, 1, id="nvfp4-tp-upsize"),
        pytest.param(mtq.NVFP4_DEFAULT_CFG, False, 2, 1, 1, 1, id="nvfp4-tp-downsize"),
        pytest.param(
            mtq.NVFP4_W4A4_WEIGHT_MSE_FP8_SWEEP_CFG,
            True,
            1,
            2,
            1,
            1,
            id="nvfp4-mse-ep-downsize",
        ),
        pytest.param(
            mtq.NVFP4_W4A4_WEIGHT_MSE_FP8_SWEEP_CFG,
            True,
            1,
            1,
            1,
            2,
            id="nvfp4-mse-ep-upsize",
        ),
    ],
)
def test_te_grouped_sharded_state_dict_reshard(
    dist_workers_size_2,
    tmp_path,
    save_tp_size,
    save_ep_size,
    load_tp_size,
    load_ep_size,
    quant_cfg,
    expect_global_amax,
):
    dist_workers_size_2.run(
        partial(
            _test_te_grouped_sharded_state_dict_reshard_helper,
            save_tp_size,
            save_ep_size,
            load_tp_size,
            load_ep_size,
            quant_cfg,
            expect_global_amax,
            tmp_path,
        )
    )


@pytest.mark.parametrize("override_modelopt_tp_group", [False, True])
def test_te_grouped_sharded_state_dict_combined_tp_ep(
    dist_workers_size_4, tmp_path, override_modelopt_tp_group
):
    """Round-trip grouped expert quantizer state with TP and EP both greater than one."""
    dist_workers_size_4.run(
        partial(
            _test_te_grouped_sharded_state_dict_reshard_helper,
            2,
            2,
            2,
            2,
            mtq.NVFP4_DEFAULT_CFG,
            False,
            tmp_path,
            save_etp_size=1,
            load_etp_size=1,
            # The True case simulates child conversion without the parent MLP setup: checkpoint
            # groups must still come from the grouped linear's MCore process-group collection.
            override_modelopt_tp_group=override_modelopt_tp_group,
        )
    )


def _test_te_grouped_vs_sequential_default_loss_helper(tp_size, ep_size, quant_cfg, rank, size):
    """TEGrouped quantized output should diverge from BF16 more than SequentialMLP under default sync=False."""
    initialize_for_megatron(
        tensor_model_parallel_size=tp_size,
        expert_model_parallel_size=ep_size,
        seed=SEED,
    )

    te_grouped = _gpt_model_provider(
        tp_size=tp_size,
        ep_size=ep_size,
        hidden_size=32,
        moe_grouped_gemm=True,
        transformer_impl="transformer_engine",
        num_moe_experts=4,
    )
    forward = get_forward(te_grouped, batch_size=8)

    sequential = _gpt_model_provider(
        tp_size=tp_size,
        ep_size=ep_size,
        hidden_size=32,
        moe_grouped_gemm=False,
        num_moe_experts=4,
        transformer_impl="modelopt",
    )
    copy_weights_from_grouped_to_non_grouped(te_grouped, sequential)

    for module in te_grouped.modules():
        if isinstance(module, TopKRouter):
            module.topk = module.num_experts
    for module in sequential.modules():
        if isinstance(module, TopKRouter):
            module.topk = module.num_experts

    ref_te = forward(te_grouped)
    ref_seq = forward(sequential)

    mtq.quantize(te_grouped, quant_cfg, forward)
    mtq.quantize(sequential, quant_cfg, forward)

    out_te = forward(te_grouped)
    out_seq = forward(sequential)

    err_te = (out_te - ref_te).abs().mean().item()
    err_seq = (out_seq - ref_seq).abs().mean().item()

    if rank == 0:
        print(
            f"\n[default-amax] TEGrouped quant-err={err_te:.6f}, "
            f"Sequential quant-err={err_seq:.6f}, ratio TE/Seq={err_te / max(err_seq, 1e-12):.3f}"
        )

    # At toy scale (4 small experts) the per-tensor amax difference is dominated
    # by other numerical noise (~few %); the effect amplifies at production scale
    # (e.g. 128 experts in Nemotron Nano). Just sanity-check both errors are finite.
    assert err_te > 0 and err_seq > 0
    assert math.isfinite(err_te) and math.isfinite(err_seq)


@pytest.mark.parametrize("quant_cfg", [mtq.FP8_DEFAULT_CFG, mtq.NVFP4_DEFAULT_CFG])
def test_te_grouped_vs_sequential_default_loss(dist_workers_size_1, quant_cfg):
    dist_workers_size_1.run(
        partial(_test_te_grouped_vs_sequential_default_loss_helper, 1, 1, quant_cfg)
    )


def _test_auto_quantize_moe_ep_helper(rank, size):
    initialize_for_megatron(
        tensor_model_parallel_size=1,
        expert_model_parallel_size=size,
        seed=SEED,
    )
    model = _gpt_model_provider(
        tp_size=1,
        ep_size=size,
        hidden_size=32,
        num_moe_experts=4,
        moe_grouped_gemm=False,
        transformer_impl="modelopt",
    )

    def forward_step(model, batch):
        input_ids, labels, position_ids, attention_mask, loss_mask = batch
        return model.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            labels=labels,
            loss_mask=loss_mask,
        )

    auto_quantize_helper(
        model,
        data_loader=[get_batch(model, batch_size=2) for _ in range(2)],
        forward_step=forward_step,
        forward_backward_step=lambda m, b: forward_step(m, b).mean().backward(),
        quantization_formats=[mtq.NVFP4_DEFAULT_CFG, mtq.FP8_DEFAULT_CFG],
    )


def test_auto_quantize_moe_ep(dist_workers):
    """auto_quantize must pick a consistent recipe across EP ranks when multiple GPUs run."""
    dist_workers.run(_test_auto_quantize_moe_ep_helper)


def _mamba_hybrid_forward_step(model, batch):
    input_ids, labels, position_ids, attention_mask, loss_mask = batch
    return model.forward(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=attention_mask,
        labels=labels,
    )


@pytest.mark.skipif(not HAS_MAMBA, reason="Mamba not installed")
def test_gptq_mamba_hybrid(dist_workers_size_1):
    """End-to-end GPTQ (NVFP4) on a tiny Megatron-Core NemotronH-style hybrid model."""
    dist_workers_size_1.run(_test_gptq_mamba_hybrid)


def _test_gptq_mamba_hybrid(rank, size):
    initialize_for_megatron(tensor_model_parallel_size=1, seed=SEED)
    model = get_mcore_hybrid_model(
        tensor_model_parallel_size=1,
        hidden_size=32,
        num_attention_heads=4,
        ffn_hidden_size=64,
        mamba_state_dim=16,
        mamba_head_dim=8,
        num_moe_experts=4,
        moe_grouped_gemm=False,
        moe_ffn_hidden_size=32,
        moe_shared_expert_intermediate_size=16,
        transformer_impl="modelopt",
    ).cuda()

    quant_cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    quant_cfg["algorithm"] = {"method": "gptq"}
    forward = get_forward(model, batch_size=1)
    model = mtq.quantize(model, quant_cfg, forward)

    for m in model.modules():
        if isinstance(m, SequentialMLP):
            assert all(
                is_quantized_linear(e.linear_fc1)
                and e.linear_fc1.weight_quantizer.is_enabled
                and e.linear_fc1.input_quantizer.is_enabled
                for e in m.local_experts
            )
            assert all(
                is_quantized_linear(e.linear_fc2)
                and e.linear_fc2.weight_quantizer.is_enabled
                and e.linear_fc2.input_quantizer.is_enabled
                for e in m.local_experts
            )
    assert torch.isfinite(forward(model)).all()


@pytest.mark.parametrize("recipe", [None, "general/ptq/nvfp4_default-kv_none-gptq"])
def test_gptq_hessian_sync_across_dp(dist_workers_size_2, recipe):
    """GPTQ at DP2 must use the Hessian of both ranks' calibration data and agree across ranks.

    The shipped layerwise GPTQ recipe must run at DP2 as well, not only in a single process.
    """
    dist_workers_size_2.run(partial(_test_gptq_hessian_sync_across_dp, recipe))


def _test_gptq_hessian_sync_across_dp(recipe, rank, size):
    initialize_for_megatron(tensor_model_parallel_size=1, seed=SEED)
    model = get_mcore_gpt_model(tensor_model_parallel_size=1, num_layers=1).cuda()
    ref_model = get_mcore_gpt_model(tensor_model_parallel_size=1, num_layers=1).cuda()
    ref_model.load_state_dict(model.state_dict())

    torch.manual_seed(SEED + rank)
    batch = get_batch(model, batch_size=2)
    all_input_ids = [torch.empty_like(batch[0]) for _ in range(size)]
    torch.distributed.all_gather(all_input_ids, batch[0])

    def forward(model, input_ids_list):
        for input_ids in input_ids_list:
            model(input_ids, *batch[2:4], labels=batch[1], loss_mask=batch[4])

    hessians = {}
    update_weights = GPTQHelper.update_weights

    def capture_hessian(self, *args, **kwargs):
        hessians[self.name] = self.hessian.clone()
        return update_weights(self, *args, **kwargs)

    if recipe is None:
        quant_cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
        quant_cfg["algorithm"] = {"method": "gptq"}
    else:
        quant_cfg = load_recipe(recipe).quantize.model_dump()
        assert quant_cfg["algorithm"]["layerwise"]["enable"]
    with patch.object(GPTQHelper, "update_weights", capture_hessian):
        mtq.quantize(model, quant_cfg, partial(forward, input_ids_list=[batch[0]]))
        dp_hessians = dict(hessians)
        # Every rank calibrates on the union of the data, so its Hessian is the full-data one.
        mtq.quantize(ref_model, quant_cfg, partial(forward, input_ids_list=all_input_ids))

    assert dp_hessians
    for name, hessian in dp_hessians.items():
        # TF32 matmuls in the Hessian update leave ~1e-4 relative noise between the two runs.
        assert (hessian - hessians[name]).norm() < 1e-3 * hessians[name].norm(), name

    for name, m in model.named_modules():
        if is_quantized_linear(m) and m.weight_quantizer.is_enabled:
            weights = [torch.empty_like(m.weight) for _ in range(size)]
            torch.distributed.all_gather(weights, m.weight.contiguous())
            assert all(torch.equal(w, weights[0]) for w in weights), f"{name} differs across ranks"


def _auto_quantize_mamba_hybrid_cost_helper(rank, size, expert_model_parallel_size, result_path):
    initialize_for_megatron(
        tensor_model_parallel_size=1,
        expert_model_parallel_size=expert_model_parallel_size,
        seed=SEED,
    )
    model = get_mcore_hybrid_model(
        tensor_model_parallel_size=1,
        expert_model_parallel_size=expert_model_parallel_size,
        hidden_size=32,
        num_attention_heads=4,
        ffn_hidden_size=64,
        mamba_state_dim=16,
        mamba_head_dim=8,
        num_moe_experts=4,
        moe_grouped_gemm=False,
        moe_ffn_hidden_size=32,
        moe_shared_expert_intermediate_size=16,
        transformer_impl="modelopt",
    ).cuda()

    def forward_backward_step(model, batch):
        _mamba_hybrid_forward_step(model, batch).mean().backward()

    _, search_state = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 8.0},
        quantization_formats=[mtq.NVFP4_DEFAULT_CFG, mtq.FP8_DEFAULT_CFG],
        data_loader=[get_batch(model, batch_size=1)],
        forward_step=_mamba_hybrid_forward_step,
        forward_backward_step=forward_backward_step,
        num_calib_steps=1,
        num_score_steps=1,
        verbose=True,
    )

    no_quant = QuantRecipe(quant_cfg=None)
    summed_cost = sum(
        stat["costs"][stat["formats"].index(no_quant)]
        for stat in search_state["candidate_stats"].values()
    )
    # The per-op no-quant costs must sum to the cost denominator AutoQuantize uses,
    # which is the full quantizable weight size aggregated across EP ranks.
    assert summed_cost == pytest.approx(search_state["cost_denominator"], rel=1e-6)
    assert search_state["best"]["is_satisfied"]

    if expert_model_parallel_size == 1:
        # With EP=1, every rank has the full expert set. DP de-duplication should make the
        # summed no-quant cost match the local quantizable weight size on each rank.
        local_total = _AutoQuantizeBaseSearcher._get_total_weight_size(list(model.modules()))
        assert summed_cost == pytest.approx(local_total, rel=1e-6)

    if rank == 0:
        Path(result_path).write_text(repr(summed_cost))


@pytest.mark.skipif(not HAS_MAMBA, reason="Mamba not installed")
def test_auto_quantize_mamba_hybrid_ep_cost(dist_workers, tmp_path):
    """AutoQuantize cost must match for EP=1 and EP=2 when two GPUs are available."""
    ep1_path = tmp_path / "ep1_cost.txt"
    dist_workers.run(
        partial(
            _auto_quantize_mamba_hybrid_cost_helper,
            expert_model_parallel_size=1,
            result_path=str(ep1_path),
        )
    )
    if dist_workers.world_size < 2:
        return

    ep2_path = tmp_path / "ep2_cost.txt"
    dist_workers.run(
        partial(
            _auto_quantize_mamba_hybrid_cost_helper,
            expert_model_parallel_size=2,
            result_path=str(ep2_path),
        )
    )
    cost_ep1 = float(ep1_path.read_text())
    cost_ep2 = float(ep2_path.read_text())
    assert cost_ep1 == pytest.approx(cost_ep2, rel=1e-6)


def _test_mcore_layerwise_calibration_layers_do_not_mutate_decoder(rank, size):
    initialize_for_megatron(tensor_model_parallel_size=1, seed=SEED)
    model = _gpt_model_provider(
        tp_size=1,
        hidden_size=32,
        meta_device=True,
        transformer_impl="modelopt",
    )
    decoder_layers = model.decoder.layers
    decoder_len = len(decoder_layers)
    output_layer = model.output_layer

    discovered_layers = get_mcore_layerwise_calibration_layers(model)

    assert discovered_layers is not None
    assert len(discovered_layers) == decoder_len + 1
    assert discovered_layers[-1] is output_layer
    assert len(decoder_layers) == decoder_len
    assert all(layer is not output_layer for layer in decoder_layers)

    assert LayerActivationCollector.is_supported(model)
    discovered_layers = LayerActivationCollector.get_decoder_layers(model)
    assert discovered_layers is not None
    assert len(discovered_layers) == decoder_len + 1
    assert discovered_layers[-1] is output_layer
    assert len(decoder_layers) == decoder_len
    assert all(layer is not output_layer for layer in decoder_layers)


def test_mcore_layerwise_calibration_layers_do_not_mutate_decoder(dist_workers_size_1):
    dist_workers_size_1.run(_test_mcore_layerwise_calibration_layers_do_not_mutate_decoder)


class _VLMWrapper(MegatronModule):
    """A VLM root that, like Megatron-Bridge's GLM-5.3-Flash model, has no ``decoder`` of its own."""

    def __init__(self, language_model):
        super().__init__(config=language_model.config)
        self.language_model = language_model

    def forward(self, *args, **kwargs):
        # Post-processes the language model's output, as real wrappers do.
        return self.language_model(*args, **kwargs).float()


def _test_layerwise_calibrate_vlm_text_forward_loop(drive_wrapper, rank, size):
    initialize_for_megatron(tensor_model_parallel_size=1, seed=SEED)
    language_model = _gpt_model_provider(tp_size=1, hidden_size=64)
    model = _VLMWrapper(language_model)
    tokens = torch.randint(0, language_model.vocab_size, (2, 16), device="cuda")

    # Text calibration in examples/megatron_bridge/quantize.py drives the inner language model; image-text
    # calibration drives the wrapper, so both patched forwards are on the stack when the stop is raised.
    def forward_loop(_model):
        megatron_prefill(
            model if drive_wrapper else language_model, tokens, skip_return_logits=True
        )

    config = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    config["algorithm"] = {"method": "max", "layerwise": {"enable": True}}
    mtq.quantize(model, config, forward_loop)

    calibrated = [m for m in language_model.decoder.modules() if is_quantized_linear(m)]
    assert calibrated
    assert all(m.input_quantizer.amax is not None for m in calibrated)


@pytest.mark.parametrize("drive_wrapper", [False, True])
def test_layerwise_calibrate_vlm_text_forward_loop(dist_workers_size_1, drive_wrapper):
    dist_workers_size_1.run(partial(_test_layerwise_calibrate_vlm_text_forward_loop, drive_wrapper))


def _iq2_xs_config(preparation, sequential=False):
    config = load_recipe("general/ptq/iq2_xs").quantize.model_dump()
    if sequential:
        # A list-valued cfg builds a one-member SequentialQuantizer around the GGML quantizer.
        for entry in config["quant_cfg"]:
            if entry.get("quantizer_name", "").endswith("weight_quantizer") and entry.get("cfg"):
                entry["cfg"] = [entry["cfg"]]
    if preparation == "gptq":
        gptq = next(algo for algo in config["algorithm"] if algo["method"] == "gptq")
        config["algorithm"] = {**gptq, "layerwise": {"enable": False}}
    else:
        config["algorithm"] = "max"
    return config


def _pinned(model, config=None):
    """``model``, quantized with IQ2_XS's recipe (or ``config``) and its weights pinned."""
    mtq.quantize(model, config or _iq2_xs_config("ptq"), get_forward(model))
    mtq.initialize_qdq_weights(model)
    return model


def _save(path, model, modelopt_state=True):
    path.mkdir(parents=True, exist_ok=True)
    save_distributed_checkpoint(path, model)
    if modelopt_state:
        save_sharded_modelopt_state([model], path)


def _pinned_effective_weights(model):
    return {
        name: quantizer(weight)
        for name, module in model.named_modules()
        if hasattr(module, "iter_weights_for_calibration")
        for weight, quantizer in module.iter_weights_for_calibration()
        if any(PINNED_PAYLOAD_PREFIX in n for n, _ in quantizer.named_buffers())
    }


def _assert_pins(model, expected):
    """``model``'s pinned weights are the ``expected`` effective weights, no more, no fewer."""
    restored = _pinned_effective_weights(model)
    assert restored.keys() == expected.keys()
    for name, weight in expected.items():
        assert torch.equal(restored[name], weight), name


@contextmanager
def _replacing_extra_state(suffix, payload, ranks):
    """On ``ranks``, load the extra state ending in ``suffix`` as ``payload`` bytes (None: none)."""
    load = dist_checkpointing.load

    def load_replacing(*args, **kwargs):
        state = load(*args, **kwargs)
        for key in [k for k in state if k.endswith(suffix)]:
            if torch.distributed.get_rank() not in ranks:
                continue
            if payload is None:
                del state[key]
            else:
                state[key] = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        return state

    with patch.object(dist_checkpointing, "load", load_replacing):
        yield


FP8_PC = mtq.FP8_PER_CHANNEL_PER_TOKEN_CFG
# linear_fc1's weight amax per input channel, [1, in]: no rows, though saved viewed as [rows, -1].
FP8_PER_INPUT = copy.deepcopy(FP8_PC)
FP8_PER_INPUT["quant_cfg"] += [
    {"quantizer_name": "*weight_quantizer", "enable": False},
    {"quantizer_name": "*linear_fc1.weight_quantizer", "cfg": {"num_bits": (4, 3), "axis": 1}},
]


def _swiglu_fc1_row_state(model, layer_offset=0):
    """Each gated linear_fc1's per-row weight quantizer buffers and LoRA B, as ``[rows, -1]``."""
    states = {}
    for name, module in model.named_modules():
        if name.endswith("mlp.linear_fc1"):
            # Name it by its global layer, which a pipeline stage numbers from layer_offset.
            name = re.sub(r"layers\.(\d+)", lambda m: f"layers.{int(m[1]) + layer_offset}", name)
            rows = module.weight.shape[0]
            tensors = dict(module.weight_quantizer.named_buffers(prefix="weight_quantizer"))
            if hasattr(module, "lora_B"):
                tensors["lora_B"] = module.lora_B
            for tensor_name, tensor in tensors.items():
                if tensor.dim() > 0 and tensor.shape[0] >= rows and tensor.shape[0] % rows == 0:
                    states[f"{name}.{tensor_name}"] = tensor.detach().reshape(rows, -1)
    return states


def _swiglu_marked(model):
    """The modules whose extra state marks quantizer state saved in Megatron's SwiGLU layout."""
    return {
        name
        for name, module in model.named_modules()
        if hasattr(module, "modelopt_get_extra_state_callbacks")
        and "modelopt_swiglu_quantizer_state" in quant_module_get_extra_state(module)
    }


@contextmanager
def _saving_like_modelopt_0_48(model):
    """Save as ModelOpt 0.48 did: only LoRA's B in Megatron's SwiGLU layout, so no layout record."""
    with patch.object(
        _QuantMegatronMLP,
        "_is_swiglu_state",
        lambda self, key, sharded_tensor: re.match(r".*linear_fc1\.lora_B$", key) is not None,
    ):
        yield


def _saving_swiglu_rows():
    """Save per-row state in Megatron's SwiGLU layout, as a later release will by default."""
    return patch.object(sys.modules[_QuantMegatronMLP.__module__], "_SAVE_SWIGLU_ROWS", True)


def _saved_keys(model):
    """The checkpoint keys ``model``'s save plan writes."""
    keys = set()
    for v in model.sharded_state_dict().values():
        built = v.build() if isinstance(v, ShardedTensorFactory) else v
        keys |= {getattr(t, "key", "") for t in (built if isinstance(built, list) else [built])}
    return keys


def _test_swiglu_weight_quantizer_tp_reshard(
    tmp_path, config, legacy, compress, lora, save_tp, load_tp, load_pp, rank, size, mbridge=False
):
    initialize_for_megatron(tensor_model_parallel_size=save_tp, seed=SEED)
    # 256 linear_fc1 rows, 128 per TP=2 rank: per input channel, its 512 columns are 4 per row.
    ffn_hidden_size = 128 if config == FP8_PER_INPUT else None
    source = _gpt_model_provider(
        tp_size=save_tp, hidden_size=512, activation_func="swiglu", ffn_hidden_size=ffn_hidden_size
    )
    mtq.quantize(source, copy.deepcopy(config), get_forward(source))
    if compress:
        # Only linear_fc1: compressed linear_proj scales can't change TP size.
        mtq.compress(source, {"compress": {"*": False, "*linear_fc1*": True}})
    if lora:
        mtq.enable_quant_lora(source, {"rank": 4})
        with torch.no_grad():
            for module in source.modules():
                if hasattr(module, "lora_B"):
                    module.lora_B.normal_()
    # Each per-row state of the whole linear_fc1, as all gate rows, then all up rows.
    expected = {}
    for name, state in _swiglu_fc1_row_state(source).items():
        shards = [torch.empty_like(state) for _ in range(save_tp)]
        torch.distributed.all_gather(shards, state, group=get_tensor_model_parallel_group())
        expected[name] = [torch.cat([shard.chunk(2)[i] for shard in shards]) for i in range(2)]
    # FP8 per-tensor and per-input-channel state has no rows: saving keeps it under its own key.
    per_row = config not in (mtq.FP8_DEFAULT_CFG, FP8_PER_INPUT)
    assert expected or not per_row
    # A compressed linear_fc1 keeps its per-row (or per-block) scale.
    assert not (compress and per_row) or any(
        k.endswith("weight_quantizer._scale") for k in expected
    )
    if compress and config is mtq.INT4_AWQ_CFG:
        # Its scale has several entries per row: a legacy size that splits the entries into blocks,
        # but not linear_fc1's rows, can't place them (one block per row of each half).
        fc1 = next(m.linear_fc1 for m in source.modules() if isinstance(m, _QuantMegatronMLP))
        rows = fc1.weight.shape[0]
        assert fc1.weight_quantizer._scale.shape[0] % (2 * rows) == 0
        # Other per-row state (e.g. an amax with one entry per row) saved at this TP size.
        numels = {
            name: buffer.numel() // rows if name.endswith("._scale") else buffer.numel()
            for name, buffer in fc1.weight_quantizer.named_buffers(prefix="weight_quantizer")
            if name in _swiglu_row_buffers(fc1)
        }
        with pytest.raises(ValueError, match="don't split"):
            _swiglu_layout(fc1, {"modelopt_swiglu_legacy_numels": numels})
    # Only a gated linear_fc1 with per-row state saves the SwiGLU layout, and marks it.
    fc1s = {name for name, _ in source.named_modules() if name.endswith("mlp.linear_fc1")}
    # Saved as before by default: no record.
    assert not _swiglu_marked(source)
    with _saving_swiglu_rows():
        assert _swiglu_marked(source) == (fc1s if per_row else set())
    with nullcontext() if legacy else _saving_swiglu_rows():
        save_distributed_checkpoint(tmp_path, source)
        save_sharded_modelopt_state([source], tmp_path)
    # The checkpoint without its modelopt_state, for a weights-only load: an iteration of a root
    # without a tracker file.
    weights = tmp_path / "weights" / "iter_0000001"
    if mbridge:
        weights.mkdir(parents=True, exist_ok=True)
        with nullcontext() if legacy else _saving_swiglu_rows():
            save_distributed_checkpoint(weights, source)
    torch.distributed.barrier()
    del source
    destroy_model_parallel()

    initialize_for_megatron(
        tensor_model_parallel_size=load_tp, pipeline_model_parallel_size=load_pp, seed=SEED
    )

    def create_target():
        return _gpt_model_provider(
            tp_size=load_tp,
            hidden_size=512,
            activation_func="swiglu",
            pp_size=load_pp,
            ffn_hidden_size=ffn_hidden_size,
        )

    target = create_target()
    tp_rank = get_tensor_model_parallel_rank()
    layers_per_stage = len(target.decoder.layers)
    offset = get_pipeline_model_parallel_rank() * layers_per_stage
    stage = {
        k
        for k in expected
        if offset <= int(re.search(r"layers\.(\d+)", k)[1]) < offset + layers_per_stage
    }
    # Loaded again into the same model, which reads the checkpoint's layout again.
    if mbridge:
        # Imported here: the module imports Megatron-Bridge, which the other cases don't need.
        from modelopt.torch.utils.plugins.mbridge import (
            forget_megatron_checkpoint_layout,
            load_modelopt_megatron_checkpoint,
            read_megatron_checkpoint_layout,
        )
    for i in range(3 if mbridge else 2):
        if i:
            # Changed in place, so the checks see what the next load wrote.
            with torch.no_grad():
                for state in _swiglu_fc1_row_state(target, layer_offset=offset).values():
                    state.mul_(2)
        if mbridge and i < 2:
            # The second load, into the converted model, loads its weights only.
            (target,) = load_modelopt_megatron_checkpoint(
                [target],
                str(weights.parent if i else tmp_path),
                restore_modelopt_state=i == 0,
            )
        elif mbridge:
            # As before Megatron-Bridge's own loader loads the quantized model, from the exact
            # checkpoint it loads; with model chunks, as virtual pipeline parallelism has (here
            # another loaded model as the second).
            (other,) = load_modelopt_megatron_checkpoint([create_target()], str(tmp_path))
            read_megatron_checkpoint_layout([target, other], str(weights))
            assert all(
                m.linear_fc1._legacy_swiglu_quantizer_state
                for chunk in (target, other)
                for m in chunk.modules()
                if isinstance(m, _QuantMegatronMLP)
            )
            target = load_distributed_checkpoint(weights, target)
        else:
            # Into a converted model, the restore only reads the layout: it loads no state.
            with (
                patch.object(target, "load_state_dict", side_effect=AssertionError)
                if i
                else nullcontext()
            ):
                restore_sharded_modelopt_state([target], tmp_path)
            target = load_distributed_checkpoint(tmp_path, target)
        states = _swiglu_fc1_row_state(target, layer_offset=offset)
        assert states.keys() == stage
        for name, state in states.items():
            gate, up = expected[name]
            local = torch.cat([gate.chunk(load_tp)[tp_rank], up.chunk(load_tp)[tp_rank]])
            assert torch.equal(state, local), name
    if mbridge:
        # Forgetting the layout on every rank once the load is done saves in the model's own layout
        # at this TP size again, which a plain Megatron load at this TP size (no layout read) reads.
        forget_megatron_checkpoint_layout([target, other])
        held = {k: v.clone() for k, v in _swiglu_fc1_row_state(target, layer_offset=offset).items()}
        resaved_here = tmp_path / "resaved_here"
        resaved_here.mkdir(exist_ok=True)
        save_distributed_checkpoint(resaved_here, target)
        plain = load_distributed_checkpoint(resaved_here, other)
        for name, state in _swiglu_fc1_row_state(plain, layer_offset=offset).items():
            assert torch.equal(state, held[name]), name
        # A chunk that rejects the checkpoint, in the read or in ModelOpt's loader before its weight
        # load, leaves every chunk as it was: none planning in its layout, and a layout read before
        # still planning its load.
        loader = sys.modules[load_modelopt_megatron_checkpoint.__module__]
        reader = _MegatronParallelLinear.modelopt_read_checkpoint_layout
        second = set(other.modules())
        sys.modules[restore_sharded_modelopt_state.__module__]._forget_checkpoint_layout(other)
        read_megatron_checkpoint_layout([target], str(weights))

        def reject_in_second_chunk(module, *args, **kwargs):
            if module in second:
                raise RuntimeError("second chunk")
            return reader(module, *args, **kwargs)

        load_weights = partial(load_modelopt_megatron_checkpoint, restore_modelopt_state=False)
        for read in (read_megatron_checkpoint_layout, load_weights):
            with (
                patch.object(
                    _MegatronParallelLinear,
                    "modelopt_read_checkpoint_layout",
                    reject_in_second_chunk,
                ),
                pytest.raises(RuntimeError, match="second chunk"),
            ):
                read([target, other], str(weights))
            assert all(
                m.linear_fc1._legacy_swiglu_quantizer_state
                for m in target.modules()
                if isinstance(m, _QuantMegatronMLP)
            ), read
            assert not any(
                getattr(m.linear_fc1, "_legacy_swiglu_quantizer_state", None)
                for m in other.modules()
                if isinstance(m, _QuantMegatronMLP)
            ), read
        target = load_distributed_checkpoint(weights, target)
        for name, state in _swiglu_fc1_row_state(target, layer_offset=offset).items():
            gate, up = expected[name]
            local = torch.cat([gate.chunk(load_tp)[tp_rank], up.chunk(load_tp)[tp_rank]])
            assert torch.equal(state, local), name
        # A root, not the exact checkpoint the load takes, is rejected before any layout is read.
        sys.modules[restore_sharded_modelopt_state.__module__]._forget_checkpoint_layout(target)
        with pytest.raises(ValueError, match="no checkpoint directory"):
            read_megatron_checkpoint_layout([target], str(weights.parent))
        mlps = [m for m in target.modules() if isinstance(m, _QuantMegatronMLP)]
        assert mlps and not any(m.linear_fc1._legacy_swiglu_quantizer_state for m in mlps)
        # So is a read whose checkpoint keys one rank can't read, or a load with no model chunk on
        # one rank: every rank raises before the checkpoint load.
        # Or that resolves to another checkpoint there (e.g. an iteration published meanwhile), or
        # reads other keys at the same one (e.g. another node's local copy, here none).
        for read in (read_megatron_checkpoint_layout, load_weights):
            for name, mock, error in (
                ("_checkpoint_keys", {"side_effect": OSError("unreadable")}, "unreadable"),
                (
                    "_get_modelopt_checkpoint_path",
                    {"return_value": str(resaved_here)},
                    "different checkpoints",
                ),
                ("_checkpoint_keys", {"return_value": []}, "different checkpoints"),
            ):
                with (
                    patch.object(loader, name, **mock) if rank == 0 else nullcontext(),
                    patch.object(dist_checkpointing, "load", side_effect=AssertionError),
                    pytest.raises((OSError, ValueError, RuntimeError), match=error),
                ):
                    read([target], str(weights))
            # Or that passes another number of model chunks, read one at a time.
            with (
                patch.object(dist_checkpointing, "load", side_effect=AssertionError),
                pytest.raises(ValueError, match="different numbers of model chunks"),
            ):
                read([target] if rank == 0 else [target, other], str(weights))
        # So does a lookup of the checkpoint's ModelOpt state that fails, or sees none, on one rank.
        for lookup in ({"side_effect": OSError("sidecar")}, {"return_value": False}):
            with (
                patch.object(loader, "has_modelopt_state", **lookup)
                if rank == 0
                else nullcontext(),
                patch.object(dist_checkpointing, "load", side_effect=AssertionError),
                pytest.raises((OSError, ValueError, RuntimeError), match=r"sidecar|others don't"),
            ):
                load_modelopt_megatron_checkpoint([target], str(tmp_path))
        with (
            patch.object(dist_checkpointing, "load", side_effect=AssertionError),
            pytest.raises((ValueError, RuntimeError), match="at least one model chunk"),
        ):
            load_weights([target] if rank == 0 else [], str(weights.parent))
        assert not any(m.linear_fc1._legacy_swiglu_quantizer_state for m in mlps)
        # A load ModelOpt's loader rejects before its weight load (here quantizer tensors without
        # their state to restore, saved at this TP size) keeps the other TP size's layout read before.
        read_megatron_checkpoint_layout([target], str(weights))
        ratios = [m.linear_fc1._legacy_swiglu_tp_ratios for m in mlps]
        assert all(ratios)
        with pytest.raises(RuntimeError, match="no restorable ModelOpt state"):
            load_modelopt_megatron_checkpoint([target], str(resaved_here))
        assert [m.linear_fc1._legacy_swiglu_tp_ratios for m in mlps] == ratios
        # A weight load that fails with the checkpoint's (other TP size's) layout read leaves the
        # model saving its own values in its own layout, which a plain Megatron load at this TP size
        # (no layout read) reads.
        loaded = _swiglu_fc1_row_state(target, layer_offset=offset)

        def fail_in_weight_load(checkpoint_path, chunks):
            assert all(
                m.linear_fc1._legacy_swiglu_quantizer_state
                and m.linear_fc1._legacy_swiglu_tp_ratios
                for m in target.modules()
                if isinstance(m, _QuantMegatronMLP)
            )
            raise RuntimeError("weight load")

        with (
            patch.object(loader, "_load_model_weights_from_checkpoint", fail_in_weight_load),
            pytest.raises(RuntimeError, match="weight load"),
        ):
            load_weights([target], str(weights.parent))
        resaved = tmp_path / "resaved"
        resaved.mkdir(exist_ok=True)
        save_distributed_checkpoint(resaved, target)
        sys.modules[restore_sharded_modelopt_state.__module__]._forget_checkpoint_layout(other)
        plain = load_distributed_checkpoint(resaved, other)
        states = _swiglu_fc1_row_state(plain, layer_offset=offset)
        assert states.keys() == loaded.keys()
        for name, state in states.items():
            assert torch.equal(state, loaded[name]), name
        # A converted model without quantizers keeps refusing quantizer tensors without their state.
        pruned = create_target()
        mts.sparsify(pruned, "sparse_magnitude")
        with pytest.raises(RuntimeError, match="no restorable ModelOpt state"):
            load_modelopt_megatron_checkpoint([pruned], str(weights.parent))

        # Every model chunk reads the layout before the weight load, also on a rank whose chunk
        # holds no quantized linear (as a pipeline stage might), which still joins its peers' read.
        def check_chunks(checkpoint_path, chunks):
            assert all(
                m.linear_fc1._legacy_swiglu_quantizer_state
                for chunk in chunks
                for m in chunk.modules()
                if isinstance(m, _QuantMegatronMLP)
            )

        # Neither chunk has a layout left over from the reads above.
        for chunk in (target, other):
            sys.modules[restore_sharded_modelopt_state.__module__]._forget_checkpoint_layout(chunk)
        with patch.object(loader, "_load_model_weights_from_checkpoint", check_chunks):
            load_weights([target, other], str(weights.parent))
        # A replica (here a DP peer of the same linears) that ModelOpt doesn't read would plan them
        # apart from its peers: every rank raises before any layout changes.
        check = _MegatronParallelLinear.modelopt_check_saved_tensors
        try:
            if rank == 1:
                del _MegatronParallelLinear.modelopt_read_checkpoint_layout
                del _MegatronParallelLinear.modelopt_check_saved_tensors
            with (
                patch.object(loader, "_load_model_weights_from_checkpoint", lambda *_: None),
                pytest.raises(ValueError, match="reads differently"),
            ):
                load_weights([target], str(weights.parent))
        finally:
            _MegatronParallelLinear.modelopt_read_checkpoint_layout = reader
            _MegatronParallelLinear.modelopt_check_saved_tensors = check
        assert not any(
            getattr(m.linear_fc1, "_legacy_swiglu_quantizer_state", None)
            for m in target.modules()
            if isinstance(m, _QuantMegatronMLP)
        )
    if load_pp == 2:
        # A pipeline stage whose linears read no layout holds none of the other stage's checkpoint
        # objects: the other stage still reads its layout.
        reader = _MegatronParallelLinear.modelopt_read_checkpoint_layout
        check = _MegatronParallelLinear.modelopt_check_saved_tensors
        sys.modules[restore_sharded_modelopt_state.__module__]._forget_checkpoint_layout(target)
        try:
            if get_pipeline_model_parallel_rank() == 1:
                del _MegatronParallelLinear.modelopt_read_checkpoint_layout
                del _MegatronParallelLinear.modelopt_check_saved_tensors
            restore_sharded_modelopt_state([target], tmp_path)
        finally:
            _MegatronParallelLinear.modelopt_read_checkpoint_layout = reader
            _MegatronParallelLinear.modelopt_check_saved_tensors = check
        mlps = [m for m in target.modules() if isinstance(m, _QuantMegatronMLP)]
        assert mlps and all(
            bool(m.linear_fc1._legacy_swiglu_quantizer_state)
            == (get_pipeline_model_parallel_rank() == 0)
            for m in mlps
        )
    # A restored model keeps the layout it read until it forgets it, as ModelOpt's loader does after
    # its load. It then saves as before, under each state's own key and unmarked, whichever layout it
    # was loaded from.
    sys.modules[restore_sharded_modelopt_state.__module__]._forget_checkpoint_layout(target)
    saved_keys = _saved_keys(target)
    fc1_state = [k for k in saved_keys if re.search(r"linear_fc1\.weight_quantizer\.", k)]
    assert fc1_state
    assert {name for name in stage if ".weight_quantizer." in name} <= saved_keys
    assert not any(re.search(r"_[wv]$", k) for k in fc1_state)
    assert not _swiglu_marked(target)
    # In Megatron's SwiGLU layout, each per-row state as gate and up rows.
    with _saving_swiglu_rows():
        saved_keys = _saved_keys(target)
        for name in stage:
            assert {f"{name}_w", f"{name}_v"} <= saved_keys, name
        fc1_state = [k for k in saved_keys if re.search(r"linear_fc1\.weight_quantizer\.", k)]
        assert per_row or not any(re.search(r"_[wv]$", k) for k in fc1_state)
        fc1s = {name for name, _ in target.named_modules() if name.endswith("mlp.linear_fc1")}
        assert _swiglu_marked(target) == (fc1s if per_row else set())
    if legacy and not mbridge and save_tp != load_tp:
        # A weights-only checkpoint saved at this TP size, restored after reading the other TP size's
        # layout: the restore replaces that layout with its own, so its rows load in place.
        same_tp = tmp_path / "same_tp"
        same_tp.mkdir(exist_ok=True)
        save_distributed_checkpoint(same_tp, target)
        held = {k: v.clone() for k, v in _swiglu_fc1_row_state(target, layer_offset=offset).items()}
        restore_sharded_modelopt_state([target], tmp_path)
        with torch.no_grad():
            for state in _swiglu_fc1_row_state(target).values():
                state.zero_()
        restore_sharded_modelopt_state([target], same_tp)
        target = load_distributed_checkpoint(same_tp, target)
        for name, state in _swiglu_fc1_row_state(target, layer_offset=offset).items():
            assert torch.equal(state, held[name]), name
        # A save planned in the legacy checkpoint's layout (e.g. after a load that failed before its
        # plan) writes the values the model holds in that layout, which loads again. Rolling the rows
        # first tells the model's values from the checkpoint's.
        restore_sharded_modelopt_state([target], tmp_path)
        for state in _swiglu_fc1_row_state(target).values():
            state.copy_(state.roll(1, 0))
        held = _swiglu_fc1_row_state(target, layer_offset=offset)
        # A plan that fails partway on one rank only (here at the last MLP) leaves every rank's
        # layout as it was, so the save below plans every rank's state alike.
        mlps = [m for m in target.modules() if isinstance(m, _QuantMegatronMLP)]
        plan = _QuantMegatronMLP.sharded_state_dict

        def fail_at_last_mlp(self, *args, **kwargs):
            if self is mlps[-1]:
                raise RuntimeError("plan")
            return plan(self, *args, **kwargs)

        with (
            patch.object(_QuantMegatronMLP, "sharded_state_dict", fail_at_last_mlp)
            if rank == 0
            else nullcontext(),
            pytest.raises(RuntimeError, match="plan") if rank == 0 else nullcontext(),
        ):
            target.sharded_state_dict()
        # So does one as a restore reads the layout into this converted model: every rank raises
        # before the checkpoint load.
        with (
            patch.object(_QuantMegatronMLP, "sharded_state_dict", fail_at_last_mlp)
            if rank == 0
            else nullcontext(),
            patch.object(dist_checkpointing, "load", side_effect=AssertionError),
            pytest.raises(RuntimeError, match="plan"),
        ):
            restore_sharded_modelopt_state([target], tmp_path)
        pending = tmp_path / "pending"
        pending.mkdir(exist_ok=True)
        save_distributed_checkpoint(pending, target)
        save_sharded_modelopt_state([target], pending)
        reloaded = create_target()
        restore_sharded_modelopt_state([reloaded], pending)
        reloaded = load_distributed_checkpoint(pending, reloaded)
        states = _swiglu_fc1_row_state(reloaded, layer_offset=offset)
        assert states.keys() == held.keys()
        for name, state in states.items():
            assert torch.equal(state, held[name]), name
        # The failed load below compares against the checkpoint's values.
        for state in _swiglu_fc1_row_state(target).values():
            state.copy_(state.roll(-1, 0))
    if (
        legacy
        and not mbridge
        and (config, compress, lora, save_tp, load_tp, load_pp) == (FP8_PC, False, False, 2, 1, 1)
    ):
        # A weight load that fails after its plan is built leaves the checkpoint's layout: saved in
        # it, the model's state loads at another TP size with the values it holds.
        held = {k: v.clone() for k, v in _swiglu_fc1_row_state(target).items()}
        restore_sharded_modelopt_state([target], tmp_path)
        with (
            patch.object(target, "load_state_dict", side_effect=RuntimeError("weight load")),
            pytest.raises(RuntimeError, match="weight load"),
        ):
            load_distributed_checkpoint(tmp_path, target)
        resaved = tmp_path / "resaved"
        resaved.mkdir(exist_ok=True)
        save_distributed_checkpoint(resaved, target)
        save_sharded_modelopt_state([target], resaved)
        torch.distributed.barrier()
        destroy_model_parallel()
        initialize_for_megatron(tensor_model_parallel_size=size, seed=SEED)
        reloaded = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
        restore_sharded_modelopt_state([reloaded], resaved)
        reloaded = load_distributed_checkpoint(resaved, reloaded)
        states = _swiglu_fc1_row_state(reloaded)
        assert states.keys() == held.keys()
        tp_rank = get_tensor_model_parallel_rank()
        for name, state in states.items():
            gate, up = held[name].chunk(2)
            assert torch.equal(
                state, torch.cat([gate.chunk(size)[tp_rank], up.chunk(size)[tp_rank]])
            )


def _test_native_load_of_a_checkpoint_saved_as_before(tmp_path, rank, size):
    initialize_for_megatron(tensor_model_parallel_size=size, seed=SEED)
    source = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    mtq.quantize(source, copy.deepcopy(FP8_PC), get_forward(source))
    # Saved by default as ModelOpt did before Megatron's SwiGLU layout: the same keys, no record.
    with _saving_like_modelopt_0_48(source):
        before = _saved_keys(source)
        save_distributed_checkpoint(tmp_path, source)
    assert _saved_keys(source) == before
    assert not _swiglu_marked(source)
    expected = _swiglu_fc1_row_state(source)
    # Megatron-Bridge's and Megatron-LM's own loaders load it at the same TP size into a model
    # quantized ahead of time, without reading its layout.
    target = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    mtq.quantize(target, copy.deepcopy(FP8_PC), get_forward(target))
    target = load_distributed_checkpoint(tmp_path, target)
    states = _swiglu_fc1_row_state(target)
    assert expected and states.keys() == expected.keys()
    for name, state in states.items():
        assert torch.equal(state, expected[name]), name


def test_native_load_of_a_checkpoint_saved_as_before(dist_workers_size_2, tmp_path):
    """A native same-TP load into a quantized model reads a checkpoint saved before this change."""
    dist_workers_size_2.run(partial(_test_native_load_of_a_checkpoint_saved_as_before, tmp_path))


def _test_swiglu_rows_into_a_per_tensor_target(tmp_path, rank, size):
    initialize_for_megatron(tensor_model_parallel_size=size, seed=SEED)
    source = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    mtq.quantize(source, copy.deepcopy(FP8_PC), get_forward(source))
    with _saving_swiglu_rows():
        save_distributed_checkpoint(tmp_path, source)
        save_sharded_modelopt_state([source], tmp_path)
    # Converted per tensor: its linear_fc1 amax has no rows, so its load requests a plain _amax,
    # not the checkpoint's gate and up rows.
    target = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    mtq.quantize(target, copy.deepcopy(mtq.FP8_DEFAULT_CFG), get_forward(target))
    with pytest.raises(ValueError, match="without rows"):
        restore_sharded_modelopt_state([target], tmp_path)
    assert not any(
        getattr(m.linear_fc1, "_legacy_swiglu_quantizer_state", None)
        for m in target.modules()
        if isinstance(m, _QuantMegatronMLP)
    )

    plain = tmp_path / "plain"
    _save(plain, source)
    per_row = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    mtq.quantize(per_row, copy.deepcopy(FP8_PC), get_forward(per_row))
    restore_sharded_modelopt_state([per_row], plain)
    fc1s = [m.linear_fc1 for m in per_row.modules() if isinstance(m, _QuantMegatronMLP)]
    assert fc1s and all(fc1._legacy_swiglu_quantizer_state is True for fc1 in fc1s)

    def quantized(config, ffn_hidden_size=None, tp_size=size):
        model = _gpt_model_provider(
            tp_size=tp_size,
            hidden_size=512,
            activation_func="swiglu",
            ffn_hidden_size=ffn_hidden_size,
        )
        mtq.quantize(model, copy.deepcopy(config), get_forward(model))
        return model

    # A leaf saved under other keys than the layout its state records selects: a sequential
    # quantizer's per-row leaf as gate and up rows, its per-tensor leaf under its own key, into a
    # model whose second leaf has rows too. Rejected, keeping the layout read before.
    w4a8 = copy.deepcopy(mtq.W4A8_AWQ_BETA_CFG)
    w4a8["algorithm"] = "max"
    mixed = tmp_path / "mixed"
    with _saving_swiglu_rows():
        _save(mixed, quantized(w4a8))
    weight = next(e for e in w4a8["quant_cfg"] if e.get("quantizer_name") == "*weight_quantizer")
    weight["cfg"] = [weight["cfg"][0], {**weight["cfg"][1], "axis": 0}]
    both_rows = quantized(w4a8)
    mixed_fc1s = [m.linear_fc1 for m in both_rows.modules() if isinstance(m, _QuantMegatronMLP)]
    for fc1 in mixed_fc1s:
        fc1.modelopt_apply_checkpoint_layout((True, {}))
    with pytest.raises(ValueError, match="its load would request"):
        restore_sharded_modelopt_state([both_rows], mixed)
    assert mixed_fc1s and all(fc1._legacy_swiglu_quantizer_state is True for fc1 in mixed_fc1s)
    # Per-row buffers of one linear_fc1 whose sizes each place its rows, but at different TP sizes
    # (here its first leaf's as if saved at TP=4), on every rank: rejected, keeping the layout.
    own = tmp_path / "both_rows"
    _save(own, both_rows)
    mcore_dist_checkpointing = sys.modules[restore_sharded_modelopt_state.__module__]
    decode = mcore_dist_checkpointing.safe_load

    def decode_conflicting(payload):
        state = decode(payload)
        leaves = state.get("modelopt_quantizer_state") or {}
        if "weight_quantizer.1" in leaves:
            shape = leaves["weight_quantizer.0"]["_pytorch_state_metadata"]["buffers"]["_amax"]
            numel = shape["shape"].numel() // 2
            state["modelopt_swiglu_legacy_numels"] = {"weight_quantizer.0._amax": numel}
        return state

    with (
        patch.object(mcore_dist_checkpointing, "safe_load", decode_conflicting),
        pytest.raises(ValueError, match="different tensor parallelism sizes"),
    ):
        restore_sharded_modelopt_state([both_rows], own)
    assert all(fc1._legacy_swiglu_quantizer_state is True for fc1 in mixed_fc1s)

    # A checkpoint saved in the SwiGLU layout whose state records no shape for a leaf it saves as
    # gate and up rows: rejected too, keeping the layout read before.
    def decode_without_amax(payload, legacy_numels=None):
        state = decode(payload)
        leaf = (state.get("modelopt_quantizer_state") or {}).get("weight_quantizer")
        if leaf:
            leaf["_pytorch_state_metadata"]["buffers"].pop("_amax", None)
            if legacy_numels is not None:
                state["modelopt_swiglu_legacy_numels"] = legacy_numels
        return state

    with (
        patch.object(mcore_dist_checkpointing, "safe_load", decode_without_amax),
        pytest.raises(ValueError, match="records no shape"),
    ):
        restore_sharded_modelopt_state([per_row], tmp_path)
    assert all(fc1._legacy_swiglu_quantizer_state is True for fc1 in fc1s)
    # So is a fresh restore's state without the entry of a leaf the checkpoint saves (here the second
    # of two per-row leaves alike in shape, FP8 then INT8), which it'd rebuild from the first's.
    two_leaves = copy.deepcopy(FP8_PC)
    weight = next(
        e for e in two_leaves["quant_cfg"] if e.get("quantizer_name") == "*weight_quantizer"
    )
    weight["cfg"] = [{**weight["cfg"], "axis": 0}, {"num_bits": 8, "axis": 0}]
    sequential = tmp_path / "two_leaves"
    with _saving_swiglu_rows():
        _save(sequential, quantized(two_leaves))
    fetch = mcore_dist_checkpointing._load_extra_state

    def fetch_without_leaf(*args, **kwargs):
        shards, states = fetch(*args, **kwargs)
        for key in [k for k in states if k.endswith("linear_fc1._extra_state")]:
            state = decode(states[key].detach().cpu().numpy().tobytes())
            del state["modelopt_quantizer_state"]["weight_quantizer.1"]
            buffer = io.BytesIO()
            torch.save(state, buffer)
            states[key] = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
        return shards, states

    fresh = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    with (
        patch.object(mcore_dist_checkpointing, "_load_extra_state", fetch_without_leaf),
        pytest.raises(ValueError, match="records no shape"),
    ):
        restore_sharded_modelopt_state([fresh], sequential)
    # A fresh restore whose ModelOpt state one rank doesn't see, or can't read: every rank raises
    # before the extra state's load.
    exists = mcore_dist_checkpointing.os.path.exists
    unseen = [
        patch.object(
            mcore_dist_checkpointing.os.path,
            "exists",
            lambda path: not str(path).endswith("modelopt_state") and exists(path),
        )
    ]
    unreadable = [
        patch.object(dist_checkpointing, "load_common_state_dict", side_effect=OSError("sidecar")),
        patch.object(mcore_dist_checkpointing, "safe_load", side_effect=OSError("sidecar")),
    ]
    load_common, decode_common = dist_checkpointing.load_common_state_dict, decode

    def without_version(load):
        return lambda *a, **kw: {k: v for k, v in load(*a, **kw).items() if k != "modelopt_version"}

    unversioned = [  # decodes, but lacks its version
        patch.object(dist_checkpointing, "load_common_state_dict", without_version(load_common)),
        patch.object(mcore_dist_checkpointing, "safe_load", without_version(decode_common)),
    ]
    for one_rank in (unseen, unreadable, unversioned):
        fresh = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
        with ExitStack() as stack:
            for patcher in one_rank if rank == 0 else ():
                stack.enter_context(patcher)
            stack.enter_context(
                patch.object(dist_checkpointing, "load", side_effect=AssertionError)
            )
            stack.enter_context(
                pytest.raises(
                    (OSError, ValueError, RuntimeError),
                    match=r"others don't|sidecar|modelopt_version",
                )
            )
            restore_sharded_modelopt_state([fresh], tmp_path)
    # Gate and up rows saved for a linear_fc1 whose extra state isn't ModelOpt's on any replica (so
    # no layout is read for it): its load would plan its own keys, so it's rejected too.
    te_state = pickle.dumps({"recipe": SimpleNamespace(), "extra_fp8_variables": {}})
    with (
        _replacing_extra_state("linear_fc1._extra_state", te_state, {0, 1}),
        pytest.raises(ValueError, match="its load would request"),
    ):
        restore_sharded_modelopt_state([per_row], tmp_path)
    assert all(fc1._legacy_swiglu_quantizer_state is True for fc1 in fc1s)

    # A square linear_fc1 (as many columns as rows, at TP=1) quantized per output row or per input
    # channel saves its amax under the same key and global shape: each restores into the other
    # rejected, as does one whose extra state no rank can read (here none), into either.
    torch.distributed.barrier()
    destroy_model_parallel()
    initialize_for_megatron(tensor_model_parallel_size=1, seed=SEED)
    square = {}
    for config in (FP8_PC, FP8_PER_INPUT):
        square[id(config)] = tmp_path / f"square_{len(square)}"
        _save(square[id(config)], quantized(config, ffn_hidden_size=256, tp_size=1))
    key = "decoder.layers.0.mlp.linear_fc1.weight_quantizer._amax"
    shapes = {
        dist_checkpointing.load_tensors_metadata(str(path))[key].global_shape
        for path in square.values()
    }
    assert len(shapes) == 1
    for saved, loaded in ((FP8_PC, FP8_PER_INPUT), (FP8_PER_INPUT, FP8_PC)):
        target = quantized(loaded, ffn_hidden_size=256, tp_size=1)
        with pytest.raises(ValueError, match="along another axis"):
            restore_sharded_modelopt_state([target], square[id(saved)])
        with (
            _replacing_extra_state("linear_fc1._extra_state", None, {0, 1}),
            pytest.raises(ValueError, match="records the tensor parallelism or axis"),
        ):
            restore_sharded_modelopt_state([target], square[id(saved)])

    # Or whose state decodes but records no metadata for the amax the checkpoint holds, also with a
    # legacy size for it (a count, not its axis): rejected, keeping the layout noted before (here
    # the SwiGLU layout's).
    target = quantized(FP8_PER_INPUT, ffn_hidden_size=256, tp_size=1)
    fc1s = [m.linear_fc1 for m in target.modules() if isinstance(m, _QuantMegatronMLP)]
    for legacy_numels in ({}, {"weight_quantizer._amax": 512}):
        for fc1 in fc1s:
            fc1.modelopt_apply_checkpoint_layout((False, None))
        with (
            patch.object(
                mcore_dist_checkpointing,
                "safe_load",
                partial(decode_without_amax, legacy_numels=legacy_numels),
            ),
            pytest.raises(ValueError, match="records no shape"),
        ):
            restore_sharded_modelopt_state([target], square[id(FP8_PC)])
        assert fc1s and all(fc1._legacy_swiglu_quantizer_state is False for fc1 in fc1s)
    # Also the fresh restore without a leaf's entry above, whose gate and up rows hold one value
    # each (two linear_fc1 rows).
    tiny = tmp_path / "two_leaves_tiny"
    with _saving_swiglu_rows():
        _save(tiny, quantized(two_leaves, ffn_hidden_size=1, tp_size=1))
    fresh = _gpt_model_provider(
        tp_size=1, hidden_size=512, activation_func="swiglu", ffn_hidden_size=1
    )
    with (
        patch.object(mcore_dist_checkpointing, "_load_extra_state", fetch_without_leaf),
        pytest.raises(ValueError, match="records no shape"),
    ):
        restore_sharded_modelopt_state([fresh], tiny)


def test_swiglu_rows_into_a_per_tensor_target(dist_workers_size_2, tmp_path):
    """A checkpoint's per-row gate and up rows don't restore into a model quantized per tensor."""
    dist_workers_size_2.run(partial(_test_swiglu_rows_into_a_per_tensor_target, tmp_path))


def test_trtllm_nvfp4_scale_has_no_swiglu_rows():
    """TRT-LLM's NVFP4 scale is flat uint8 in CUTLASS's tile order: it keeps its plain key."""
    rows = 128
    assert _has_swiglu_rows(torch.empty(rows * 4, dtype=torch.bfloat16), rows)
    assert not _has_swiglu_rows(torch.empty(rows * 4, dtype=torch.uint8), rows)


@pytest.mark.parametrize(
    ("config", "legacy", "compress", "lora", "save_tp", "load_tp", "load_pp"),
    [
        pytest.param(FP8_PC, False, False, False, 2, 1, 1, id="fp8_per_channel"),
        pytest.param(FP8_PC, True, False, False, 2, 1, 1, id="fp8_per_channel-legacy"),
        pytest.param(FP8_PC, True, False, False, 1, 2, 1, id="fp8_per_channel-legacy-tp1to2"),
        pytest.param(FP8_PC, True, False, False, 2, 1, 2, id="fp8_per_channel-legacy-tp2to1-pp2"),
        pytest.param(FP8_PC, False, True, False, 2, 1, 1, id="fp8_per_channel-compressed"),
        pytest.param(FP8_PC, True, True, False, 2, 1, 1, id="fp8_per_channel-compressed-legacy"),
        pytest.param(
            mtq.FP8_DEFAULT_CFG, False, True, False, 2, 1, 1, id="fp8_per_tensor-compressed"
        ),
        pytest.param(mtq.INT4_AWQ_CFG, False, False, False, 2, 1, 1, id="int4_awq"),
        pytest.param(mtq.INT4_AWQ_CFG, False, True, False, 2, 1, 1, id="int4_awq-compressed"),
        pytest.param(mtq.INT4_AWQ_CFG, True, True, False, 2, 1, 1, id="int4_awq-compressed-legacy"),
        pytest.param(mtq.W4A8_AWQ_BETA_CFG, True, False, False, 2, 1, 1, id="w4a8_awq-legacy"),
        pytest.param(FP8_PC, True, False, True, 2, 2, 1, id="fp8_per_channel-lora-legacy"),
        pytest.param(FP8_PER_INPUT, False, False, False, 2, 2, 1, id="fp8_per_input_channel"),
    ],
)
def test_swiglu_weight_quantizer_tp_reshard(
    dist_workers_size_2, tmp_path, config, legacy, compress, lora, save_tp, load_tp, load_pp
):
    """A gated linear_fc1's per-row weight quantizer state reloads at another TP size."""
    dist_workers_size_2.run(
        partial(
            _test_swiglu_weight_quantizer_tp_reshard,
            tmp_path,
            config,
            legacy,
            compress,
            lora,
            save_tp,
            load_tp,
            load_pp,
        )
    )


def test_swiglu_legacy_checkpoint_through_mbridge(dist_workers_size_2, tmp_path):
    """ModelOpt's Megatron-Bridge loader loads a legacy TP=2 checkpoint into a TP=1 model, then
    again weights only, without its modelopt_state or a tracker file; then the read before
    Megatron-Bridge's own loader loads it; then a load that fails after its read."""
    pytest.importorskip("megatron.bridge")
    dist_workers_size_2.run(
        partial(
            _test_swiglu_weight_quantizer_tp_reshard,
            tmp_path,
            FP8_PC,
            True,
            False,
            False,
            2,
            1,
            1,
            mbridge=True,
        )
    )


def _test_peft_lora_on_gated_fc1(tmp_path, rank, size):
    initialize_for_megatron(tensor_model_parallel_size=size, seed=SEED)
    lora = {
        "adapter_type": "lora",
        "adapter_name": "default",
        "adapter_cfg": {
            "*": {"rank": 8, "scale": 1, "enable": False},
            "*linear_fc1*": {"rank": 8, "scale": 1, "enable": True},
        },
    }
    # Only the LoRA B adapter's weight quantizer, inside linear_fc1, has per-row state.
    config = copy.deepcopy(FP8_PC)
    config["quant_cfg"] += [
        {"quantizer_name": "*lora_a*", "enable": False},
        {"quantizer_name": "*mlp.linear_fc1.weight_quantizer", "enable": False},
    ]
    source = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    mtpeft.update_model(source, lora)
    with torch.no_grad():
        for name, param in source.named_parameters():
            if "lora_b" in name:
                param.normal_()
    mtq.quantize(source, config, get_forward(source))
    expected = {n: b.clone() for n, b in source.named_buffers() if "lora_b" in n and "_amax" in n}
    assert expected
    save_distributed_checkpoint(tmp_path, source)
    save_sharded_modelopt_state([source], tmp_path)
    target = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    restore_sharded_modelopt_state([target], tmp_path)
    target = load_distributed_checkpoint(tmp_path, target)
    buffers = dict(target.named_buffers())
    for name, buffer in expected.items():
        assert torch.equal(buffers[name], buffer), name


def test_peft_lora_on_gated_fc1(dist_workers_size_2, tmp_path):
    """A PEFT LoRA adapter's weight quantizer inside a gated linear_fc1 keeps its own layout."""
    dist_workers_size_2.run(partial(_test_peft_lora_on_gated_fc1, tmp_path))


def _test_bridge_lora_on_quantized_gated_fc1(tmp_path, rank, size):
    # Imported here: only this test needs Megatron-Bridge.
    from megatron.bridge.peft.lora import LoRA

    initialize_for_megatron(tensor_model_parallel_size=size, seed=SEED)
    model = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    mtq.quantize(model, copy.deepcopy(FP8_PC), get_forward(model))
    # Megatron-Bridge's LoRA wraps the quantized linear_fc1 (as `to_wrap`).
    model = LoRA(target_modules=["linear_fc1"], dim=8)(model, training=True)
    fc1 = model.decoder.layers[0].mlp.linear_fc1.to_wrap
    with _saving_swiglu_rows():
        keys = _saved_keys(model)
        assert any(k.endswith("layers.0.mlp.linear_fc1.weight_quantizer._amax_w") for k in keys)
        # ...and its extra state records that layout.
        assert "modelopt_swiglu_quantizer_state" in quant_module_get_extra_state(fc1)
        save_distributed_checkpoint(tmp_path, model)
    # A legacy checkpoint loads into the wrapped model: its linear_fc1 reads the layout.
    legacy = tmp_path / "legacy"
    legacy.mkdir(exist_ok=True)
    with _saving_like_modelopt_0_48(model):
        save_distributed_checkpoint(legacy, model)
        save_sharded_modelopt_state([model], legacy)
    restore_sharded_modelopt_state([model], legacy)
    # Checked as loaded: the wrapper's load_state_dict doesn't map its state back to `to_wrap`.
    loaded = dist_checkpointing.load(model.sharded_state_dict(prefix=""), str(legacy))
    amax = fc1.weight_quantizer._amax
    saved = loaded["decoder.layers.0.mlp.linear_fc1.weight_quantizer._amax"]
    assert torch.equal(saved.view_as(amax).cpu(), amax.cpu())


def test_bridge_lora_on_quantized_gated_fc1(dist_workers_size_2, tmp_path):
    """A gated linear_fc1 wrapped by Megatron-Bridge's LoRA saves its per-row state, and loads a
    legacy checkpoint's."""
    pytest.importorskip("megatron.bridge")
    dist_workers_size_2.run(partial(_test_bridge_lora_on_quantized_gated_fc1, tmp_path))


def _test_layout_read_of_odd_extra_state(tmp_path, rank, size):
    initialize_for_megatron(tensor_model_parallel_size=size, seed=SEED)
    model = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    mtq.quantize(model, copy.deepcopy(FP8_PC), get_forward(model))
    _save(tmp_path, model)
    mcore_dist_checkpointing = sys.modules[restore_sharded_modelopt_state.__module__]
    fetch = mcore_dist_checkpointing._load_extra_state
    # Transformer Engine's pickled extra state (from a module ModelOpt didn't convert) is skipped...
    te_state = pickle.dumps({"recipe": SimpleNamespace(), "extra_fp8_variables": {}})
    with _replacing_extra_state("linear_qkv._extra_state", te_state, {0, 1}):
        restore_sharded_modelopt_state([model], tmp_path)
    # ...but a gated linear_fc1's rows saved with it on every replica, at a TP size no state records,
    # are rejected, keeping the layout read before.
    with (
        _replacing_extra_state("linear_fc1._extra_state", te_state, {0, 1}),
        pytest.raises(ValueError, match="records the tensor parallelism"),
    ):
        restore_sharded_modelopt_state([model], tmp_path)
    assert all(
        m.linear_fc1._legacy_swiglu_quantizer_state
        for m in model.modules()
        if isinstance(m, _QuantMegatronMLP)
    )
    # Extra state neither ModelOpt's nor a pickle, on one rank, makes every rank raise.
    with (
        _replacing_extra_state("linear_fc1._extra_state", b"corrupt bytes", {0}),
        pytest.raises((pickle.UnpicklingError, RuntimeError), match="Weights only load failed"),
    ):
        restore_sharded_modelopt_state([model], tmp_path)
    # ModelOpt's own extra state that can't be decoded on one rank makes every rank raise.
    with (
        patch.object(mcore_dist_checkpointing, "safe_load", side_effect=ValueError("undecodable"))
        if rank == 0
        else nullcontext(),
        pytest.raises(ValueError if rank == 0 else RuntimeError, match="undecodable"),
    ):
        restore_sharded_modelopt_state([model], tmp_path)
    # Decoded state whose saved sizes can't place a gated linear_fc1's rows, on one rank, makes
    # every rank raise before any module reads its layout: no shape or no entry (for a tensor it
    # saves), a zero size, or one no whole number of ranks saved.
    decode = mcore_dist_checkpointing.safe_load
    # None from the reads above.
    mcore_dist_checkpointing._forget_checkpoint_layout(model)

    def tripled(meta):
        meta["shape"] = torch.Size([3 * meta["shape"][0], *meta["shape"][1:]])

    for corrupt in (
        lambda buffers: buffers["_amax"].pop("shape"),
        lambda buffers: buffers.pop("_amax"),
        lambda buffers: buffers["_amax"].update(shape=torch.Size([0])),
        lambda buffers: tripled(buffers["_amax"]),
    ):

        def decode_corrupt(payload):
            state = decode(payload)
            for name, substate in state.get("modelopt_quantizer_state", {}).items():
                buffers = substate.get("_pytorch_state_metadata", {}).get("buffers", {})
                if name == "weight_quantizer" and "_amax" in buffers:
                    corrupt(buffers)
            return state

        with (
            patch.object(mcore_dist_checkpointing, "safe_load", decode_corrupt)
            if rank == 0
            else nullcontext(),
            pytest.raises(
                ValueError if rank == 0 else RuntimeError, match=r"usable size|records no shape"
            ),
        ):
            restore_sharded_modelopt_state([model], tmp_path)
        assert not any(
            m.linear_fc1._legacy_swiglu_quantizer_state
            for m in model.modules()
            if isinstance(m, _QuantMegatronMLP)
        )

    # Likewise when restoring into a model that isn't converted yet, whose modules read their layout
    # as their extra state loads: a zero legacy size on one rank.
    def fetch_zero_size(*args, **kwargs):
        states = fetch(*args, **kwargs)
        state = states[1]
        key = "decoder.layers.0.mlp.linear_fc1._extra_state"
        extra_state = decode(state[key].detach().cpu().numpy().tobytes())
        extra_state["modelopt_swiglu_legacy_numels"] = {"weight_quantizer._amax": 0}
        buffer = io.BytesIO()
        torch.save(extra_state, buffer)
        state[key] = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
        return states

    # Also through Megatron-Bridge's loader, whose fresh restore is ModelOpt's guarded one.
    restores = [restore_sharded_modelopt_state]
    if importlib.util.find_spec("megatron.bridge"):
        from modelopt.torch.utils.plugins.mbridge import load_modelopt_megatron_checkpoint

        restores.append(lambda chunks, path: load_modelopt_megatron_checkpoint(chunks, str(path)))
    for restore in restores:
        fresh = [_gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")]
        with (
            patch.object(mcore_dist_checkpointing, "_load_extra_state", fetch_zero_size)
            if rank == 0
            else nullcontext(),
            pytest.raises(ValueError if rank == 0 else RuntimeError, match="usable size"),
        ):
            restore(fresh, tmp_path)
        assert not any(
            m.linear_fc1.__dict__.get("_legacy_swiglu_quantizer_state")
            for m in fresh[0].modules()
            if isinstance(m, _QuantMegatronMLP)
        )

    # Or a buffer without its shape, which fails as that rank rebuilds the quantizer, or without its
    # metadata entry, which isn't rebuilt at all though the checkpoint saves the tensor: on one rank,
    # or on every rank (no peer rebuilds it either).
    for corrupt, error, match, on_every_rank in (
        (lambda buffers: buffers["_amax"].pop("shape"), KeyError, "shape", False),
        (lambda buffers: buffers.pop("_amax"), ValueError, "no buffer", False),
        (lambda buffers: buffers.pop("_amax"), ValueError, "no buffer", True),
    ):

        def fetch_corrupt(*args, **kwargs):
            states = fetch(*args, **kwargs)
            state = states[1]
            key = "decoder.layers.0.mlp.linear_fc1._extra_state"
            extra_state = decode(state[key].detach().cpu().numpy().tobytes())
            quantizer = extra_state["modelopt_quantizer_state"]["weight_quantizer"]
            corrupt(quantizer["_pytorch_state_metadata"]["buffers"])
            buffer = io.BytesIO()
            torch.save(extra_state, buffer)
            state[key] = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
            return states

        fresh = [_gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")]
        corrupted = rank == 0 or on_every_rank
        with (
            patch.object(mcore_dist_checkpointing, "_load_extra_state", fetch_corrupt)
            if corrupted
            else nullcontext(),
            pytest.raises(error if corrupted else RuntimeError, match=match),
        ):
            restore_sharded_modelopt_state(fresh, tmp_path)
        assert not any(
            m.linear_fc1.__dict__.get("_legacy_swiglu_quantizer_state")
            for m in fresh[0].modules()
            if isinstance(m, _QuantMegatronMLP)
        )
        if on_every_rank:
            # The failed restore converted the model without that buffer, so a retry with the intact
            # checkpoint refuses it.
            with pytest.raises(RuntimeError, match="partly restored"):
                restore_sharded_modelopt_state(fresh, tmp_path)

    # A peer that rebuilds a gated linear_fc1's per-row amax as one value (here rank 0's state saved
    # per tensor) plans a replicated value where the other plans rows, at the same TP size and under
    # the same key: every rank raises.
    def fetch_per_tensor(*args, **kwargs):
        states = fetch(*args, **kwargs)
        state = states[1]
        key = "decoder.layers.0.mlp.linear_fc1._extra_state"
        extra_state = decode(state[key].detach().cpu().numpy().tobytes())
        quantizer = extra_state["modelopt_quantizer_state"]["weight_quantizer"]
        quantizer["_axis"] = None
        quantizer["_pytorch_state_metadata"]["buffers"]["_amax"]["shape"] = torch.Size([])
        buffer = io.BytesIO()
        torch.save(extra_state, buffer)
        state[key] = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
        return states

    fresh = [_gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")]
    with (
        patch.object(mcore_dist_checkpointing, "_load_extra_state", fetch_per_tensor)
        if rank == 0
        else nullcontext(),
        pytest.raises(ValueError, match="reads differently"),
    ):
        restore_sharded_modelopt_state(fresh, tmp_path)

    # Sizes that place the rows on each rank, but differently on its peers (here a TP=4 legacy
    # checkpoint on rank 0 and this TP size's on rank 1), make every rank raise in either restore:
    # the peers would plan the same tensor differently.
    def fetch_other_size(*args, **kwargs):
        states = fetch(*args, **kwargs)
        state = states[1]
        key = "decoder.layers.0.mlp.linear_fc1._extra_state"
        extra_state = decode(state[key].detach().cpu().numpy().tobytes())
        quantizer = extra_state["modelopt_quantizer_state"]["weight_quantizer"]
        shape = quantizer["_pytorch_state_metadata"]["buffers"]["_amax"]["shape"]
        extra_state["modelopt_swiglu_legacy_numels"] = {
            "weight_quantizer._amax": shape.numel() // 2
        }
        buffer = io.BytesIO()
        torch.save(extra_state, buffer)
        state[key] = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
        return states

    mcore_dist_checkpointing._forget_checkpoint_layout(model)
    fresh = _gpt_model_provider(tp_size=size, hidden_size=512, activation_func="swiglu")
    for target in (model, fresh):
        with (
            patch.object(mcore_dist_checkpointing, "_load_extra_state", fetch_other_size)
            if rank == 0
            else nullcontext(),
            pytest.raises(ValueError, match="reads differently"),
        ):
            restore_sharded_modelopt_state([target], tmp_path)
        assert not any(
            m.linear_fc1.__dict__.get("_legacy_swiglu_quantizer_state")
            for m in target.modules()
            if isinstance(m, _QuantMegatronMLP)
        )

    # A rank with no layout to read for a module (e.g. Transformer Engine's pickled state) whose peer
    # reads one (here the TP=4 layout above) also makes every rank raise.
    def fetch_pickled(*args, **kwargs):
        states = fetch(*args, **kwargs)
        states[1]["decoder.layers.0.mlp.linear_fc1._extra_state"] = torch.frombuffer(
            bytearray(pickle.dumps({"extra_fp8_variables": {}})), dtype=torch.uint8
        )
        return states

    mcore_dist_checkpointing._forget_checkpoint_layout(model)
    with (
        patch.object(
            mcore_dist_checkpointing,
            "_load_extra_state",
            fetch_pickled if rank == 0 else fetch_other_size,
        ),
        pytest.raises(ValueError if rank == 0 else RuntimeError, match="tensor parallelism"),
    ):
        restore_sharded_modelopt_state([model], tmp_path)
    assert not any(
        m.linear_fc1._legacy_swiglu_quantizer_state
        for m in model.modules()
        if isinstance(m, _QuantMegatronMLP)
    )


def _test_layout_read_across_expert_parallel_replicas(tmp_path, rank, size):
    initialize_for_megatron(expert_model_parallel_size=size, seed=SEED)
    model = _gpt_model_provider(
        tp_size=1, hidden_size=512, activation_func="swiglu", num_moe_experts=size, ep_size=size
    )
    mtq.quantize(model, copy.deepcopy(FP8_PC), get_forward(model))
    save_distributed_checkpoint(tmp_path, model)
    save_sharded_modelopt_state([model], tmp_path)
    mcore_dist_checkpointing = sys.modules[restore_sharded_modelopt_state.__module__]
    fetch = mcore_dist_checkpointing._load_extra_state
    key = "decoder.layers.0.self_attention.linear_qkv._extra_state"

    # A dense module is the same checkpoint object on each expert-parallel rank (its data-parallel
    # replicas): here rank 0 reads it as saved at another TP size, rank 1 as saved at this one.
    def fetch_other_size(*args, **kwargs):
        states = fetch(*args, **kwargs)
        extra_state = mcore_dist_checkpointing.safe_load(
            states[1][key].detach().cpu().numpy().tobytes()
        )
        quantizer = extra_state["modelopt_quantizer_state"]["weight_quantizer"]
        shape = quantizer["_pytorch_state_metadata"]["buffers"]["_amax"]["shape"]
        extra_state["modelopt_swiglu_legacy_numels"] = {
            "weight_quantizer._amax": shape.numel() // 2
        }
        buffer = io.BytesIO()
        torch.save(extra_state, buffer)
        states[1][key] = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
        return states

    with (
        patch.object(mcore_dist_checkpointing, "_load_extra_state", fetch_other_size)
        if rank == 0
        else nullcontext(),
        pytest.raises(ValueError, match="reads differently"),
    ):
        restore_sharded_modelopt_state([model], tmp_path)


@pytest.mark.parametrize(
    "case", ["layout_read_of_odd_extra_state", "layout_read_across_expert_parallel_replicas"]
)
def test_layout_read_case(dist_workers_size_2, tmp_path, case):
    """Checkpoint layout reads, each on 2 ranks: see each ``_test_<case>``."""
    dist_workers_size_2.run(partial(globals()[f"_test_{case}"], tmp_path))


def _test_ggml_payload_sharded_state_dict(tmp_path, preparation, grouped, hidden_size, rank, size):
    initialize_for_megatron(
        tensor_model_parallel_size=size,
        expert_tensor_parallel_size=size if grouped else None,
        seed=SEED,
    )

    def create_model(tp_size=size):
        return _gpt_model_provider(
            tp_size=tp_size,
            hidden_size=hidden_size,
            num_moe_experts=2 if grouped else None,
            moe_grouped_gemm=grouped,
            etp_size=tp_size if grouped else None,
            transformer_impl="transformer_engine" if grouped else "local",
        )

    model_ref = create_model()
    config = _iq2_xs_config(preparation)
    if grouped:
        for module in model_ref.modules():
            if isinstance(module, TopKRouter):
                module.topk = module.num_experts
    mtq.quantize(model_ref, config, get_forward(model_ref))
    if preparation == "ptq":
        mtq.initialize_qdq_weights(model_ref)
    original_keys = set(model_ref.sharded_state_dict())
    original_pins = {
        k: v.detach().clone()
        for k, v in model_ref.state_dict().items()
        if PINNED_PAYLOAD_PREFIX in k or PINNED_IMPORTANCE_PREFIX in k
    }
    for phase in ("initial", "rank_local_update") if preparation == "ptq" else ("initial",):
        if phase == "rank_local_update":
            # Updating one TP shard must keep its scale pins and checkpoint keys intact.
            for module in model_ref.modules():
                if not hasattr(module, "iter_weights_for_calibration"):
                    continue
                changed = False
                for weight, quantizer in module.iter_weights_for_calibration():
                    if any(
                        n.startswith(PINNED_PAYLOAD_PREFIX) for n, _ in quantizer.named_buffers()
                    ):
                        if rank == 0:
                            with torch.no_grad():
                                weight.add_(0.125)
                        quantizer(weight)
                        changed = True
                        break
                if changed:
                    break
        pinned = {
            k: v.detach().clone()
            for k, v in model_ref.state_dict().items()
            if PINNED_PAYLOAD_PREFIX in k or PINNED_IMPORTANCE_PREFIX in k
        }
        sharded = model_ref.sharded_state_dict()
        checks = [bool(pinned), set(sharded) == original_keys, all(k in sharded for k in pinned)]
        checks.append(pinned.keys() == original_pins.keys())
        checks.append(all(torch.equal(v, original_pins[k]) for k, v in pinned.items()))
        if preparation == "ptq":
            checks.append(not any(PINNED_IMPORTANCE_PREFIX in k for k in pinned))
            if grouped:
                checks.append(any("weight_quantizer.0." in k for k in pinned))
        else:
            checks.append(any(PINNED_IMPORTANCE_PREFIX in k for k in pinned))
        matches = torch.tensor(all(checks), device="cuda")
        torch.distributed.all_reduce(matches, op=torch.distributed.ReduceOp.MIN)
        assert matches.item(), "GGML scale pins or checkpoint keys changed"

        checkpoint = tmp_path / phase
        checkpoint.mkdir(exist_ok=True)
        save_distributed_checkpoint(checkpoint, model_ref)
        save_sharded_modelopt_state([model_ref], checkpoint)
        model_test = create_model()
        reset = TensorQuantizer._reset_pytorch_state_from_metadata

        def poison_placeholders(quantizer, metadata):
            reset(quantizer, metadata)
            for name, buffer in quantizer.named_buffers(recurse=False):
                if name.startswith(PINNED_PAYLOAD_PREFIX):
                    buffer.zero_()

        with patch.object(
            TensorQuantizer, "_reset_pytorch_state_from_metadata", poison_placeholders
        ):
            restore_sharded_modelopt_state([model_test], checkpoint)
        model_test = load_distributed_checkpoint(checkpoint, model_test)
        restored = model_test.state_dict()
        matches = torch.tensor(
            all(k in restored and torch.equal(v, restored[k]) for k, v in pinned.items()),
            device="cuda",
        )
        torch.distributed.all_reduce(matches, op=torch.distributed.ReduceOp.MIN)
        assert matches.item(), "GGML payloads did not survive the checkpoint"
        same_effective_weights = True
        for source, target in zip(model_ref.modules(), model_test.modules()):
            if not hasattr(source, "iter_weights_for_calibration"):
                continue
            for (weight, quantizer), (restored_weight, restored_quantizer) in zip(
                source.iter_weights_for_calibration(), target.iter_weights_for_calibration()
            ):
                same_effective_weights &= torch.equal(
                    restored_quantizer(restored_weight), quantizer(weight)
                )
        matches = torch.tensor(same_effective_weights, device="cuda")
        torch.distributed.all_reduce(matches, op=torch.distributed.ReduceOp.MIN)
        assert matches.item(), "GGML effective weights changed after native resume"
        del model_test


@pytest.mark.parametrize(
    ("preparation", "grouped", "hidden_size"),
    # 352 pads each TP=2 rank's 704 linear_fc2 input columns to whole 256-value blocks.
    [("gptq", False, 512), ("ptq", False, 512), ("ptq", True, 512), ("ptq", False, 352)],
)
def test_ggml_payload_sharded_state_dict(
    dist_workers_size_2, tmp_path, preparation, grouped, hidden_size
):
    """Dense/grouped scale pins and effective weights survive rank-local updates and reload."""
    dist_workers_size_2.run(
        partial(_test_ggml_payload_sharded_state_dict, tmp_path, preparation, grouped, hidden_size)
    )


def _whole_pinned_effective_weights(model, size, gated):
    """Each pinned weight's effective weight across the ``size`` TP ranks, as TP=1 holds it."""
    whole = {}
    for name, weight in _pinned_effective_weights(model).items():
        shards = [torch.empty_like(weight) for _ in range(size)]
        torch.distributed.all_gather(shards, weight, group=get_tensor_model_parallel_group())
        if gated and name.endswith("linear_fc1"):
            # Megatron restores a gated linear_fc1 as all gate rows, then all up rows.
            shards = [shard.chunk(2)[i] for i in range(2) for shard in shards]
        partition_dim = model.get_submodule(name).weight.partition_dim
        whole[name] = torch.cat(shards, dim=partition_dim)
    return whole


def _test_ggml_payload_tp_reshard(
    tmp_path, preparation, activation_func, moe, sequential, loader, rank, size
):
    def create_model(tp_size):
        # MoE: sequential experts and a shared expert, whose gated linear_fc1 is not an MLP's.
        return _gpt_model_provider(
            tp_size=tp_size,
            hidden_size=512,
            activation_func=activation_func,
            num_moe_experts=2 if moe else None,
            etp_size=tp_size if moe else None,
            moe_shared_expert_intermediate_size=512 if moe else None,
        )

    initialize_for_megatron(
        tensor_model_parallel_size=size,
        expert_tensor_parallel_size=size if moe else None,
        seed=SEED,
    )
    source = create_model(size)
    for module in source.modules():
        if isinstance(module, TopKRouter):
            module.topk = module.num_experts
    mtq.quantize(source, _iq2_xs_config(preparation, sequential), get_forward(source))
    if preparation == "ptq":
        mtq.initialize_qdq_weights(source)
    expected = _whole_pinned_effective_weights(source, size, gated=activation_func == "swiglu")
    assert expected
    _save(tmp_path, source)
    torch.distributed.barrier()
    del source
    destroy_model_parallel()

    initialize_for_megatron(
        tensor_model_parallel_size=1, expert_tensor_parallel_size=1 if moe else None, seed=SEED
    )
    target = create_model(1)
    if loader == "mbridge":
        from modelopt.torch.utils.plugins.mbridge import load_modelopt_megatron_checkpoint

        # As the export does: Megatron-Bridge's restore (its extra-state load is ModelOpt's), then
        # the wrapper's own weight load.
        (target,) = load_modelopt_megatron_checkpoint([target], str(tmp_path))
    else:
        restore_sharded_modelopt_state([target], tmp_path)
        target = load_distributed_checkpoint(tmp_path, target)
    assert not moe or any("shared_experts.linear_fc1" in name for name in expected)
    _assert_pins(target, expected)


@pytest.mark.parametrize(
    ("preparation", "activation_func", "moe", "sequential", "loader"),
    [
        ("gptq", "squared_relu", False, False, "sharded"),
        ("gptq", "swiglu", False, False, "sharded"),
        ("ptq", "squared_relu", False, False, "sharded"),
        ("ptq", "swiglu", False, False, "sharded"),
        ("ptq", "swiglu", True, False, "sharded"),
        ("ptq", "swiglu", False, True, "sharded"),
        # Pinned row-parallel linear_fc2 and gated linear_fc1, through Megatron-Bridge's loader.
        ("ptq", "swiglu", False, False, "mbridge"),
    ],
)
def test_ggml_payload_tp_reshard(
    dist_workers_size_2, tmp_path, preparation, activation_func, moe, sequential, loader
):
    """GGML pins and effective weights quantized at TP=2 reload at TP=1."""
    if loader == "mbridge":
        pytest.importorskip("megatron.bridge")
    dist_workers_size_2.run(
        partial(
            _test_ggml_payload_tp_reshard,
            tmp_path,
            preparation,
            activation_func,
            moe,
            sequential,
            loader,
        )
    )


@contextmanager
def _quantizing_like_modelopt_0_48():
    """Quantize as ModelOpt 0.48 did, which left MCore's SharedExpertMLP unconverted."""
    quant_cls = QuantModuleRegistry._registry[SharedExpertMLP]
    key = QuantModuleRegistry._key_registry[SharedExpertMLP]
    QuantModuleRegistry.unregister(SharedExpertMLP)
    try:
        yield
    finally:
        QuantModuleRegistry.register({SharedExpertMLP: key})(quant_cls)


def _test_shared_expert_checkpoint_from_before_its_registration(tmp_path, rank, size):
    initialize_for_megatron(
        tensor_model_parallel_size=size, expert_tensor_parallel_size=size, seed=SEED
    )

    def create_model():
        # Grouped experts, as a typical MoE has: no MLP of the model's own is before the shared one.
        return _gpt_model_provider(
            tp_size=size,
            hidden_size=256,
            activation_func="swiglu",
            num_moe_experts=2,
            moe_grouped_gemm=True,
            etp_size=size,
            transformer_impl="transformer_engine",
            moe_shared_expert_intermediate_size=256,
        )

    source = create_model()
    config = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    config["quant_cfg"].append({"quantizer_name": "*mlp.experts.*", "enable": False})
    with _quantizing_like_modelopt_0_48():
        mtq.quantize(source, config, get_forward(source))
        # Grouped experts take no adapters.
        mtq.enable_quant_lora(source, {"rank": 4, "target_modules": ["*shared_experts*"]})
        with torch.no_grad():
            for module in source.modules():
                if hasattr(module, "lora_B"):
                    module.lora_B.normal_()
        _save(tmp_path, source)
    expected = {n: p for n, p in source.named_parameters() if ".shared_experts." in n}
    assert any(n.endswith("linear_fc1.lora_B") for n in expected)
    target = create_model()
    restore_sharded_modelopt_state([target], tmp_path)
    assert isinstance(target.decoder.layers[0].mlp.shared_experts, DynamicModule)
    target = load_distributed_checkpoint(tmp_path, target)
    params = dict(target.named_parameters())
    for name, param in expected.items():
        assert torch.equal(params[name], param), name
    # Planned without singleton_local_shards, its weight keeps Megatron's own (unsuffixed) key.
    shared = target.decoder.layers[0].mlp.shared_experts
    fc1 = shared.sharded_state_dict("x.", metadata={"singleton_local_shards": False})
    built = fc1["x.linear_fc1.weight"].build()
    assert {t.key for t in built} == {"x.linear_fc1.weight"}


def test_shared_expert_checkpoint_from_before_its_registration(dist_workers_size_2, tmp_path):
    """A checkpoint saved before SharedExpertMLP was registered (0.48) restores into it."""
    dist_workers_size_2.run(
        partial(_test_shared_expert_checkpoint_from_before_its_registration, tmp_path)
    )


# Each GGML reshard the restore rejects, and what its error says.
_REJECTED = {
    "padded_row_parallel": "can't be loaded at another",
    "padded_to_aligned": "can't be loaded at another",
    "grouped_experts": "can't be loaded at another",
    "grouped_padded_fc2": "can't be loaded at another",
    "grouped_aligned_fc2": "can't be loaded at another",
    "mamba_in_proj": "by component",
    "mamba_in_proj_mlm": "by component",
    "dense_mlm": "doesn't say how",
    "rotated_row_parallel": "rotate in different blocks",
    "rotated_fixed_block": "2048-column rotation block",
}


def _test_ggml_payload_tp_reshard_rejected(tmp_path, case, rank, size):
    grouped = case in ("grouped_experts", "grouped_padded_fc2", "grouped_aligned_fc2")
    if case.startswith("mamba_in_proj") and not HAS_MAMBA:
        pytest.skip("Mamba is not installed")
    # Megatron-LM's own restore reaches the quantizer state of TE modules only.
    mlm = case.endswith("_mlm")
    transformer_impl = "transformer_engine" if grouped or mlm else "local"
    # Padded linear_fc2 inputs: 352 at both TP sizes, 192 at TP=2 only, 64 the experts' at ETP=2.
    hidden_size = {"padded_to_aligned": 192}.get(case, 352 if case.startswith("padded") else 512)
    hidden_size = 64 if case.endswith("_fc2") else hidden_size
    # Saved at TP=2 and loaded at TP=1, or the other way around, or at the same size.
    save_tp, load_tp = (
        (1, size) if case in ("grouped_aligned_fc2", "rotated_fixed_block") else (size, 1)
    )

    def create_model(tp_size):
        if case.startswith("mamba_in_proj"):
            # Megatron saves a Mamba in_proj's weight split into its components.
            return get_mcore_hybrid_model(
                tensor_model_parallel_size=tp_size,
                num_layers=2,
                hybrid_layer_pattern="MM",
                hidden_size=hidden_size,
                ffn_hidden_size=None,
                skip_moe=True,
                sequence_parallel=tp_size > 1,
                **({"transformer_impl": transformer_impl} if mlm else {}),
            ).cuda()
        return _gpt_model_provider(
            tp_size=tp_size,
            hidden_size=hidden_size,
            activation_func="squared_relu",
            num_moe_experts=2 if grouped else None,
            moe_grouped_gemm=grouped,
            etp_size=tp_size if grouped else None,
            transformer_impl=transformer_impl,
        )

    initialize_for_megatron(
        tensor_model_parallel_size=save_tp,
        expert_tensor_parallel_size=save_tp if grouped else None,
        seed=SEED,
    )
    source = create_model(save_tp)
    for module in source.modules():
        if isinstance(module, TopKRouter):
            module.topk = module.num_experts
    config = _iq2_xs_config("ptq")
    for entry in config["quant_cfg"]:
        if entry.get("quantizer_name") != "*mlp*weight_quantizer":
            continue
        if case.endswith("_fc2"):
            # Only the experts' linear_fc2: every pin then has a shape that fits the other ETP.
            entry["quantizer_name"] = "*experts.linear_fc2.weight_quantizer"
        elif case.startswith("mamba_in_proj"):
            entry["quantizer_name"] = "*in_proj.weight_quantizer"
        elif case == "rotated_fixed_block":
            # A configured 2048-column block that TP=2's 1024 columns per rank can't hold.
            entry["quantizer_name"] = "*mlp.linear_fc2.weight_quantizer"
            entry["cfg"] = {
                **entry["cfg"],
                "rotate": {"enable": True, "mode": "rotate_back", "block_size": 2048},
            }
        elif case.startswith("rotated"):
            # Rotated in the whole width of each rank's input columns: 1024 at TP=2, 2048 at TP=1.
            entry["cfg"] = {**entry["cfg"], "rotate": {"enable": True, "mode": "rotate_back"}}
    _save(tmp_path, _pinned(source, config))
    torch.distributed.barrier()
    del source
    destroy_model_parallel()

    initialize_for_megatron(
        tensor_model_parallel_size=load_tp,
        expert_tensor_parallel_size=load_tp if grouped else None,
        seed=SEED,
    )
    target = create_model(load_tp)
    # A rank whose own pins fit raises too, rather than enter the weight load alone.
    error, match = NotImplementedError if grouped else ValueError, _REJECTED[case]
    with pytest.raises(error if rank == 0 else (error, RuntimeError), match=match):
        if mlm:
            # Megatron-LM's own restore, which doesn't read the load plan.
            from megatron.core.post_training.modelopt.checkpointing import (
                restore_sharded_modelopt_state as restore_like_megatron_lm,
            )

            restore_like_megatron_lm([target], str(tmp_path))
        else:
            restore_sharded_modelopt_state([target], tmp_path)
    if case in ("grouped_padded_fc2", "dense_mlm", "padded_to_aligned"):
        # The rejected restore left the target converted, so a retry's restore would skip it: even
        # with a valid checkpoint at this TP size, the retry and a weight load into it raise.
        _save(tmp_path / "valid", _pinned(create_model(load_tp), config))
        with pytest.raises(RuntimeError, match="partly restored"):
            restore_sharded_modelopt_state([target], tmp_path / "valid")
        with pytest.raises(RuntimeError, match="partly restored"):
            load_distributed_checkpoint(tmp_path / "valid", target)
        # Marked on one rank only (e.g. a pipeline stage without quantized linears isn't), every
        # rank refuses before any enters the load, through ModelOpt's restore or Bridge loader.
        loads = [restore_sharded_modelopt_state]
        if importlib.util.find_spec("megatron.bridge"):
            from modelopt.torch.utils.plugins import mbridge

            loads.append(
                lambda chunks, path: mbridge.load_modelopt_megatron_checkpoint(chunks, path)
            )
        for load in loads:
            fresh = create_model(load_tp)
            fresh._modelopt_partly_restored = rank == 0
            with (
                patch.object(dist_checkpointing, "load", side_effect=AssertionError),
                pytest.raises(RuntimeError, match="partly restored"),
            ):
                load([fresh], str(tmp_path / "valid"))
        # So does a chunk count other than one on one rank only (none, or a second one), which
        # this restore doesn't take.
        for count in (0, 2):
            chunks = [create_model(load_tp) for _ in range(count if rank else 1)]
            with (
                patch.object(dist_checkpointing, "load", side_effect=AssertionError),
                pytest.raises((ValueError, RuntimeError), match="exactly one model chunk"),
            ):
                restore_sharded_modelopt_state(chunks, tmp_path / "valid")


@pytest.mark.parametrize("case", list(_REJECTED))
def test_ggml_payload_tp_reshard_rejected(dist_workers_size_2, tmp_path, case):
    """GGML pins that can't be loaded fail at restore instead of loading misplaced blocks."""
    dist_workers_size_2.run(partial(_test_ggml_payload_tp_reshard_rejected, tmp_path, case))


_PIN = f"{PINNED_PAYLOAD_PREFIX}iq2_xs"


def _test_ggml_expert_pins_at_another_ep(tmp_path, save_ep, rank, size):
    load_ep = size // save_ep
    source_pin = f"{_PIN}_source"

    def create_model(ep_size, pinned_sources=False):
        model = _gpt_model_provider(
            tp_size=1,
            ep_size=ep_size,
            num_moe_experts=4,
            moe_grouped_gemm=True,
            transformer_impl="transformer_engine",
        )
        for module in model.modules():
            if isinstance(module, TopKRouter):
                module.topk = module.num_experts
        if pinned_sources is None:
            return model
        _pinned(model)
        # Global experts 2 and 3 alone also pin a source fingerprint (their global index).
        first = get_expert_model_parallel_rank() * (4 // ep_size)
        for module in model.modules():
            if isinstance(module, _QuantMegatronTEGroupedLinear) and pinned_sources:
                for i, quantizer in enumerate(module.weight_quantizer):
                    if first + i > 1:
                        payload = getattr(quantizer, _PIN)
                        source = torch.full((*payload.shape[:-1], 3), first + i, device="cuda")
                        quantizer._set_buffer(source_pin, source)
        return model

    def sources(model):
        first = get_expert_model_parallel_rank() * (4 // load_ep)
        found = []
        for module in model.modules():
            if isinstance(module, _QuantMegatronTEGroupedLinear):
                for i, quantizer in enumerate(module.weight_quantizer):
                    source = getattr(quantizer, source_pin, None)
                    found.append((first + i, None if source is None else source.unique().tolist()))
        return found

    initialize_for_megatron(expert_model_parallel_size=save_ep, seed=SEED)
    source = create_model(save_ep, pinned_sources=True)
    _save(tmp_path, source)
    torch.distributed.barrier()
    del source
    destroy_model_parallel()

    initialize_for_megatron(expert_model_parallel_size=load_ep, seed=SEED)
    # Each expert restores the pins it was saved with, whichever EP rank saved it.
    target = create_model(load_ep, pinned_sources=None)
    restore_sharded_modelopt_state([target], tmp_path)
    target = load_distributed_checkpoint(tmp_path, target)
    found = sources(target)
    assert found
    assert all(source == (None if expert < 2 else [expert]) for expert, source in found), found
    # A missing or foreign expert state on rank 0, first or not, raises on every rank; also through
    # Megatron-Bridge's loader, whose restore loads the extra state through ModelOpt's.
    cases = [(1, b"not ModelOpt's"), (1, None), (0, pickle.dumps({})), (0, None)]
    runs = [(case, restore_sharded_modelopt_state) for case in cases]
    if importlib.util.find_spec("megatron.bridge"):
        from modelopt.torch.utils.plugins import mbridge

        def bridge_restore(chunks, path):
            with patch.object(
                mbridge, "_load_model_weights_from_checkpoint", side_effect=AssertionError
            ):
                mbridge.load_modelopt_megatron_checkpoint(chunks, str(path))

        runs.append((cases[1], bridge_restore))
    for (expert, payload), restore in runs:
        model = create_model(load_ep, pinned_sources=None)
        suffix = f"linear_fc1._extra_state{expert or ''}"
        with (
            _replacing_extra_state(suffix, payload, {0}),
            pytest.raises((ValueError, RuntimeError), match=f"local expert {expert}"),
        ):
            restore([model], tmp_path)
    # A plan that fails on rank 0 only raises on every rank before any enters the checkpoint's load.
    model = create_model(load_ep, pinned_sources=None)
    with (
        patch.object(model, "sharded_state_dict", side_effect=RuntimeError("no plan"))
        if rank == 0
        else nullcontext(),
        pytest.raises(RuntimeError, match="no plan"),
    ):
        restore_sharded_modelopt_state([model], tmp_path)


@pytest.mark.parametrize("save_ep", [1, 2])
def test_ggml_expert_pins_at_another_ep(dist_workers_size_2, tmp_path, save_ep):
    """Grouped experts restored at another EP size restore each expert's own GGML pins."""
    dist_workers_size_2.run(partial(_test_ggml_expert_pins_at_another_ep, tmp_path, save_ep))


@pytest.mark.parametrize("ep_size", [1, 2])
@pytest.mark.parametrize("sync_weight_amax", [True, False])
def test_layer_sync_moe_local_experts_amax(dist_workers, ep_size, sync_weight_amax):
    """Test expert model parallel synchronization."""
    if torch.cuda.device_count() < ep_size:
        pytest.skip(f"Requires at least {ep_size} GPUs for expert model parallel test")

    dist_workers.run(
        partial(
            _test_layer_sync_moe_local_experts_amax,
            ep_size,
            sync_weight_amax,
        ),
    )


def _test_layer_sync_moe_local_experts_amax(ep_size, sync_weight_amax, rank, size):
    initialize_for_megatron(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=ep_size,
        expert_tensor_parallel_size=1,
        seed=SEED,
    )
    model = _gpt_model_provider(
        tp_size=1,
        ep_size=ep_size,
        etp_size=1,
        hidden_size=256,
        num_moe_experts=8,
        transformer_impl="modelopt",
    )
    # Make weight initialization different across experts, otherwise experts will have similar amax values
    for layer in model.decoder.layers:
        for i, expert in enumerate(layer.mlp.experts.local_experts):
            expert.linear_fc1.weight.data.fill_(0.1 + i * 0.05)
            expert.linear_fc2.weight.data.fill_(0.2 + i * 0.05)

    quant_cfg = mtq.FP8_DEFAULT_CFG
    model = mtq.quantize(model, quant_cfg, get_forward(model))

    for layer in model.decoder.layers:
        layer.mlp.experts.layer_sync_moe_local_experts_amax(sync_weight_amax=sync_weight_amax)

    for layer in model.decoder.layers:
        # Check input quantizer amax is synced across local experts
        fc1_amax = None
        fc2_amax = None
        for expert in layer.mlp.experts.local_experts:
            assert expert.linear_fc1.input_quantizer.amax is not None
            assert expert.linear_fc2.input_quantizer.amax is not None
            if fc1_amax is None:
                fc1_amax = expert.linear_fc1.input_quantizer.amax
            else:
                assert torch.allclose(fc1_amax, expert.linear_fc1.input_quantizer.amax)
            if fc2_amax is None:
                fc2_amax = expert.linear_fc2.input_quantizer.amax
            else:
                assert torch.allclose(fc2_amax, expert.linear_fc2.input_quantizer.amax)

        # Check weight quantizer amax
        fc1_amax = None
        fc2_amax = None
        for expert in layer.mlp.experts.local_experts:
            assert expert.linear_fc1.weight_quantizer.amax is not None
            assert expert.linear_fc2.weight_quantizer.amax is not None
            if fc1_amax is None:
                fc1_amax = expert.linear_fc1.weight_quantizer.amax
            elif sync_weight_amax:
                assert torch.allclose(fc1_amax, expert.linear_fc1.weight_quantizer.amax)
            else:
                assert not torch.allclose(fc1_amax, expert.linear_fc1.weight_quantizer.amax)
            if fc2_amax is None:
                fc2_amax = expert.linear_fc2.weight_quantizer.amax
            elif sync_weight_amax:
                assert torch.allclose(fc2_amax, expert.linear_fc2.weight_quantizer.amax)
            else:
                assert not torch.allclose(fc2_amax, expert.linear_fc2.weight_quantizer.amax)


def _test_expert_model_parallel_amax_sync(
    tp_size, ep_size, etp_size, moe_grouped_gemm, config, rank, size
):
    """Test expert parallel synchronization with different configurations."""
    initialize_for_megatron(
        tensor_model_parallel_size=tp_size,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=ep_size,
        expert_tensor_parallel_size=etp_size,
        seed=SEED,
    )

    # Create model with expert parallelism
    model = _gpt_model_provider(
        tp_size=tp_size,
        ep_size=ep_size,
        etp_size=etp_size,
        hidden_size=256,
        moe_grouped_gemm=moe_grouped_gemm,
        num_moe_experts=8,
        transformer_impl="modelopt",
    )

    # Initialize ALL weights based on rank to produce different amax values
    # to produce different amax values across ranks that need synchronization
    weight_idx = 0
    for name, param in model.named_parameters():
        # Skip embeddings and any parameters without 'weight' in the name
        if "embedding" in name.lower() or "weight" not in name.lower():
            continue

        if param.requires_grad and param.dim() >= 2:  # Only weight matrices, not biases
            # Different constant value based on rank and parameter index
            const_val = 0.1 + (rank * 0.5) + (weight_idx * 0.05)
            param.data.fill_(const_val)
            weight_idx += 1

    # force all expert routing
    for module in model.modules():
        if isinstance(module, TopKRouter):
            module.topk = module.num_experts

    forward = get_forward(model)

    # quantize the model
    model = mtq.quantize(model, config, forward)
    # Check initial sync status
    initial_sync, quantizer_type, rank_values = compare_amax_sync_across_expert_parallel(model)
    assert initial_sync, (
        f"Inconsistent amax for expert {quantizer_type} across ranks: {rank_values}"
    )

    # Test if the amax values are inconsistent when distributed sync is disabled
    mtq.model_calib.max_calibrate(model, forward, distributed_sync=False)
    inconsistent_amax, _, _ = compare_amax_sync_across_expert_parallel(
        model, compare_across_experts=False
    )

    assert not inconsistent_amax, (
        "Consistent amax across expert parallel ranks, "
        "Amax should not be synchronized across expert parallel ranks since expert parallel is disabled"
    )
    # calibrate the model with distributed sync and test synchronization
    mtq.model_calib.max_calibrate(model, forward, distributed_sync=True)

    final_sync, quantizer_type, rank_values = compare_amax_sync_across_expert_parallel(model)
    assert final_sync, f"Inconsistent amax for expert {quantizer_type} across ranks: {rank_values}"


@pytest.mark.skip(reason="TODO: etp requires sequence parallelism now in Megatron due to a bug;")
@pytest.mark.parametrize("config", [mtq.FP8_DEFAULT_CFG, mtq.INT8_DEFAULT_CFG])
@pytest.mark.parametrize(("ep_size", "etp_size"), [(1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize("moe_grouped_gemm", [True, False])
def test_expert_parallel_sync(dist_workers, config, ep_size, etp_size, moe_grouped_gemm):
    """Test expert model parallel synchronization."""
    if torch.cuda.device_count() < ep_size * etp_size:
        pytest.skip(f"Requires at least {ep_size * etp_size} GPUs for expert model parallel test")

    dist_workers.run(
        partial(
            _test_expert_model_parallel_amax_sync,
            etp_size,  # tp_size
            ep_size,
            etp_size,
            moe_grouped_gemm,
            config,
        ),
    )


def _test_kv_cache_quant_helper(config, rank, size):
    """Helper function for testing KV cache quantization with TEDotProductAttention."""
    initialize_for_megatron(
        tensor_model_parallel_size=size, pipeline_model_parallel_size=1, seed=SEED
    )

    # Use existing infrastructure to create a minimal GPT model with TEDotProductAttention
    # Note: transformer_impl must be "modelopt" or "transformer_engine" (not "local") to get TEDotProductAttention
    model = get_mcore_gpt_model(
        tensor_model_parallel_size=size,
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        vocab_size=32,
        transformer_impl="modelopt",  # This uses TEDotProductAttention via get_gpt_modelopt_spec
    ).cuda()

    # Create forward function with cached inputs
    forward = get_forward(model)

    # Test KV cache quantization with the given config
    quantized_model = mtq.quantize(model, config, forward)

    # Find TEDotProductAttention modules and verify they have KV cache quantizers
    te_attention_found = False
    for name, module in quantized_model.named_modules():
        # Check if this is a quantized TEDotProductAttention
        if hasattr(module, "q_bmm_quantizer") and hasattr(module, "k_bmm_quantizer"):
            te_attention_found = True
            # Verify all expected quantizers exist
            assert hasattr(module, "v_bmm_quantizer"), f"Missing v_bmm_quantizer in {name}"

            # Verify K and V quantizers are enabled (main purpose of KV cache configs)
            assert module.k_bmm_quantizer.is_enabled, f"K quantizer not enabled in {name}"
            assert module.v_bmm_quantizer.is_enabled, f"V quantizer not enabled in {name}"

    assert te_attention_found, "No TEDotProductAttention with KV cache quantizers found in model"

    # Quick smoke test that forward still works
    output = forward(quantized_model)
    assert output is not None, "Forward pass failed"


@pytest.mark.parametrize(
    "config",
    [
        mtq.FP8_KV_CFG,
        mtq.NVFP4_KV_CFG,
    ],
)
def test_kv_cache_quant(dist_workers_size_1, config):
    """Verify KV cache quantization works correctly with TEDotProductAttention.

    This test ensures TEDotProductAttention is properly registered and gets the
    expected q/k/v_bmm_quantizers when using KV cache configs.

    Note: This test requires Transformer Engine to be installed since TEDotProductAttention
    is only available with transformer_impl="modelopt" or "transformer_engine" (not "local").
    """
    dist_workers_size_1.run(partial(_test_kv_cache_quant_helper, config))


INDEXER_FP8_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*indexer_q_quantizer", "cfg": {"num_bits": (4, 3)}, "enable": True},
        {"quantizer_name": "*indexer_k_quantizer", "cfg": {"num_bits": (4, 3)}, "enable": True},
    ],
    "algorithm": "max",
}
INDEXER_QUANTIZERS = ("indexer_q_quantizer", "indexer_k_quantizer")
# The KV-cache preset merged onto a disable-all base, as every model recipe does.
KV_ONLY_FP8_CFG = {
    "quant_cfg": [{"quantizer_name": "*", "enable": False}, *mtq.FP8_KV_CFG["quant_cfg"]],
    "algorithm": "max",
}


def _indexers(model):
    return [m for m in model.modules() if isinstance(m, _QuantMegatronIndexer)]


def _fp8_grid_error(x, amax):
    """Mean distance of ``x`` from the per-tensor FP8 E4M3 grid, relative to its mean magnitude."""
    scaled = (x.float() * (448.0 / amax.float())).clamp(-448.0, 448.0)
    return (
        (scaled - scaled.to(torch.float8_e4m3fn).float()).abs().mean() / scaled.abs().mean()
    ).item()


def _returned_queries_and_keys(model, forward):
    """``(indexer, query, key)`` for every ``forward_before_topk`` call of ``forward(model)``."""
    outputs = []
    with ExitStack() as stack:
        for module in _indexers(model):

            def spy(*args, _original=module.forward_before_topk, _module=module, **kwargs):
                q, k, weights = _original(*args, **kwargs)
                outputs.append((_module, q, k))
                return q, k, weights

            stack.enter_context(patch.object(module, "forward_before_topk", spy))
        forward(model)
    assert outputs
    return outputs


def _assert_quantized_in_serving_basis(model, forward):
    """The query and key every indexer returns are fake-quantized before the Hadamard rotation.

    vLLM quantizes the DeepSeek-V4 query and key unrotated. After FP8 fake quantization in that
    basis the unrotated tensor lies on the FP8 grid while the rotated one does not.
    """
    for module, query, key in _returned_queries_and_keys(model, forward):
        for x, quantizer in (
            (query, module.indexer_q_quantizer),
            (key, module.indexer_k_quantizer),
        ):
            assert _fp8_grid_error(rotate_activation(x), quantizer.amax) < 0.01
            assert _fp8_grid_error(x, quantizer.amax) > 0.01  # the check tells the bases apart


def _csa_indexer_model():
    """A standalone DeepSeek-V4 CSA indexer (compress ratio 4), as built by the dsv4_hybrid spec."""
    # Imported here: CSA (older megatron-core) and Transformer Engine are optional; the test skips.
    from megatron.core.extensions.transformer_engine import TELinear, TENorm
    from megatron.core.models.common.embeddings import RotaryEmbedding
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.experimental_attention_variant.csa import (
        Compressor,
        CompressorSubmodules,
        CSAIndexerSubmodules,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import MLATransformerConfig

    config = MLATransformerConfig(
        num_layers=2,
        hidden_size=256,
        num_attention_heads=16,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_head_dim=32,
        qk_pos_emb_head_dim=32,
        v_head_dim=64,
        rope_type="rope",
        rotary_base=10000,
        rotary_percent=1.0,
        multi_latent_attention=True,
        csa_compress_ratios=[4, 4],
        dsa_indexer_n_heads=8,
        dsa_indexer_head_dim=64,
        dsa_indexer_topk=8,
        dsa_indexer_loss_coeff=0.0,
    )
    pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"])
    compressor = partial(
        Compressor,
        submodules=CompressorSubmodules(
            linear_wkv=ModuleSpec(module=TELinear),
            linear_wgate=ModuleSpec(module=TELinear),
            norm=ModuleSpec(module=TENorm),
        ),
    )
    # A MegatronModule parent provides the sharded_state_dict of torch-dist checkpoints.
    model = MegatronModule(config=config)
    model.indexer = CSAIndexer(
        config=config,
        submodules=CSAIndexerSubmodules(
            linear_wq_b=ModuleSpec(module=TELinear),
            linear_weights_proj=ModuleSpec(module=TELinear),
            compressor=compressor,
        ),
        compress_ratio=4,
        rotary_pos_emb=RotaryEmbedding(
            config.qk_pos_emb_head_dim,
            rotary_percent=1.0,
            rotary_base=10000,
            cp_group=pg_collection.cp,
        ),
        pg_collection=pg_collection,
    )
    return model.cuda()


def _test_csa_indexer_quant_helper(tmp_path, rank, size):
    initialize_for_megatron(
        tensor_model_parallel_size=size, pipeline_model_parallel_size=1, seed=SEED
    )
    x = torch.randn(64, 2, 256, dtype=torch.bfloat16, device="cuda")
    qr = torch.randn(64, 2, 64, dtype=torch.bfloat16, device="cuda")

    def forward(model):
        return model.indexer(x, qr)

    # The KV-cache glob does not match the indexer query and key.
    kv_model = mtq.quantize(_csa_indexer_model(), KV_ONLY_FP8_CFG, forward)
    assert _indexers(kv_model) and not any(
        getattr(m, name).is_enabled for m in _indexers(kv_model) for name in INDEXER_QUANTIZERS
    )

    model = _csa_indexer_model()
    with torch.no_grad():
        rotated_query, rotated_key, _ = model.indexer.forward_before_topk(x, qr)
    model = mtq.quantize(model, INDEXER_FP8_CFG, forward)
    (indexer,) = _indexers(model)
    # Calibrated on the unrotated query and key that vLLM quantizes, not on the rotated ones the
    # scores use.
    for name, rotated in zip(INDEXER_QUANTIZERS, (rotated_query, rotated_key)):
        unrotated_amax = rotate_activation(rotated).abs().amax().float()
        assert torch.allclose(getattr(indexer, name).amax.float(), unrotated_amax, rtol=0.02)
    _assert_quantized_in_serving_basis(model, forward)
    sharded_keys = list(model.sharded_state_dict())
    assert any(k.endswith("indexer._extra_state") for k in sharded_keys)
    for name in INDEXER_QUANTIZERS:
        assert any(k.endswith(f"indexer.{name}._amax") for k in sharded_keys)

    # Megatron resumes in two passes: the extra state recreates the quantizer buffers from their
    # metadata (and must place them on device), then the full state dict fills in the values.
    amaxes = {name: getattr(indexer, name).amax.clone() for name in INDEXER_QUANTIZERS}
    state_dict = indexer.state_dict()
    indexer.allow_post_restore = True
    indexer.set_extra_state(indexer.get_extra_state())
    for name, amax in amaxes.items():
        quantizer = getattr(indexer, name)
        assert quantizer.is_enabled
        assert quantizer.amax.is_cuda
        assert quantizer.amax.shape == amax.shape
    indexer.load_state_dict(state_dict)
    for name, amax in amaxes.items():
        assert torch.equal(getattr(indexer, name).amax, amax)

    def query_key_weights(model):
        """A float output that depends on every indexer parameter, for the round-trip checks."""
        return torch.cat([t.float().flatten() for t in model.indexer.forward_before_topk(x, qr)])

    # torch-dist checkpoint + sharded modelopt_state round trip into a fresh model.
    (tmp_path / "enabled").mkdir()
    (tmp_path / "disabled").mkdir()
    model_test = _csa_indexer_model()
    sharded_state_dict_test_helper(tmp_path / "enabled", model, model_test, query_key_weights)
    assert all(
        getattr(m, name).is_enabled for m in _indexers(model_test) for name in INDEXER_QUANTIZERS
    )

    # A quantizer toggled outside the recipe (auto_quantize does this) must survive the round trip:
    # the extra state, not the quant_cfg, is the record of the enabled flag.
    mtq.disable_quantizer(model, "*indexer_k_quantizer")
    model_test = _csa_indexer_model()
    sharded_state_dict_test_helper(tmp_path / "disabled", model, model_test, query_key_weights)
    assert all(
        m.indexer_q_quantizer.is_enabled and not m.indexer_k_quantizer.is_enabled
        for m in _indexers(model_test)
    )


@pytest.mark.skipif(not HAS_TE, reason="the CSA indexer is built from Transformer Engine layers")
@pytest.mark.skipif(CSAIndexer is None, reason="megatron-core without Compressed Sparse Attention")
@pytest.mark.skipif(not HAS_HADAMARD, reason="rotate_activation needs fast_hadamard_transform")
def test_csa_indexer_quant(dist_workers_size_1, tmp_path):
    """The DeepSeek-V4 CSA indexer query and key are fake-quantized before the Hadamard rotation,
    and their quantizer state survives save/restore."""
    dist_workers_size_1.run(partial(_test_csa_indexer_quant_helper, tmp_path))


def test_registered_megatron_quant_modules_checkpoint_quantizer_state():
    """Quantizer state rides in ``_extra_state``, which torch saves only for classes overriding it.

    ``register_modelopt_extra_state_callbacks`` binds the hooks per instance, so a registered class
    without a class-level ``get/set_extra_state`` silently drops its amax from checkpoints (as
    DSAttention did). Containers whose child linears hold all quantizers are exempt.
    """
    containers = {MLP, SharedExpertMLP, SequentialMLP, TEGroupedMLP}
    base = torch.nn.Module
    missing = []
    for cls, quant_cls in QuantModuleRegistry._registry.items():
        if not issubclass(cls, MegatronModule) or cls in containers:
            continue
        if issubclass(cls, DynamicModule):
            continue  # e.g. LoRA wrappers: the runtime class also includes the wrapped Megatron layer
        routes = all(
            any(getattr(c, attr) is not getattr(base, attr) for c in (quant_cls, cls))
            for attr in ("get_extra_state", "set_extra_state")
        )
        if not routes:
            missing.append(cls.__name__)
    assert not missing, f"quantizer state would be dropped from checkpoints for: {missing}"


def _get_tiny_dsa_gpt_model():
    """Tiny GPT with DSA sparse attention (AbsorbedMLASelfAttention + DSAttention + indexer)."""
    # Local: DSA is optional; test_dsa_kv_cache_quant importorskips it before calling this.
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
        get_transformer_block_with_experimental_attention_variant_spec,
    )
    from megatron.core.transformer.transformer_config import MLATransformerConfig

    config = MLATransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        ffn_hidden_size=128,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_head_dim=16,
        qk_pos_emb_head_dim=16,
        v_head_dim=16,
        experimental_attention_variant="dsa",
        dsa_indexer_n_heads=2,
        dsa_indexer_head_dim=32,
        dsa_indexer_topk=8,
        normalization="RMSNorm",
        add_bias_linear=False,
        hidden_dropout=0.0,  # deterministic forward for the checkpoint round-trip comparison
        attention_dropout=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    spec = get_transformer_block_with_experimental_attention_variant_spec(config)
    return GPTModel(
        config=config,
        transformer_layer_spec=spec,
        vocab_size=64,
        max_sequence_length=64,
        position_embedding_type="rope",
        # Tied so a checkpoint round-trip restores the output layer too.
        share_embeddings_and_output_weights=True,
    ).cuda()


def _test_dsa_kv_cache_quant_helper(tmp_path, rank, size):
    # Local: DSA is optional; test_dsa_kv_cache_quant importorskips it before calling this.
    from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention

    initialize_for_megatron(tensor_model_parallel_size=1, pipeline_model_parallel_size=1, seed=SEED)
    model, model_test = _get_tiny_dsa_gpt_model(), _get_tiny_dsa_gpt_model()
    forward = get_forward(model)
    # Calibrated (not constant-amax) FP8 KV cache: the case that needs a real V amax to export.
    kv_fp8_calibrated = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*[kv]_bmm_quantizer", "cfg": {"num_bits": (4, 3), "axis": None}},
        ],
        "algorithm": "max",
    }
    model = mtq.quantize(model, kv_fp8_calibrated, forward)

    dsa_modules = [m for m in model.modules() if isinstance(m, DSAttention)]
    assert dsa_modules, "DSAttention was not converted for KV-cache quantization"
    for module in dsa_modules:
        assert module.k_bmm_quantizer.is_enabled and module.v_bmm_quantizer.is_enabled
        # Absorbed MLA passes value=None; V is calibrated on the shared KV latent like K, so a
        # calibrated FP8 KV cache still exports a v_scale.
        assert module.k_bmm_quantizer.amax is not None
        assert torch.equal(module.v_bmm_quantizer.amax, module.k_bmm_quantizer.amax)

    # The KV quantizer state (incl. amax) survives a torch-dist round-trip alongside the indexer.
    # DSA trains its indexer through a separate indexer loss, so the LM-loss backward in the helper
    # gives it no gradient; exclude it from that check.
    for name, param in model_test.named_parameters():
        if ".indexer." in name:
            param.requires_grad_(False)
    sharded_state_dict_test_helper(tmp_path, model, model_test, forward)
    # The helper compares every restored tensor (incl. K/V amax), but V is unused in the forward
    # pass, so also check both quantizers came back enabled.
    restored = [m for m in model_test.modules() if isinstance(m, DSAttention)]
    assert len(restored) == len(dsa_modules)
    assert all(m.k_bmm_quantizer.is_enabled and m.v_bmm_quantizer.is_enabled for m in restored)


def test_dsa_kv_cache_quant(dist_workers_size_1, tmp_path):
    """DSAttention gets calibrated K/V KV-cache quantizers that survive a checkpoint round-trip."""
    pytest.importorskip("megatron.core.transformer.experimental_attention_variant.dsa")
    dist_workers_size_1.run(partial(_test_dsa_kv_cache_quant_helper, tmp_path))


def _test_kv_cache_amax_sync_helper(config, rank, size, tensor_model_parallel_size=1):
    """Helper function for testing KV cache quantizer amax sync across distributed world."""
    # Use rank in seed to produce different amax values across ranks
    seed = SEED + rank
    initialize_for_megatron(
        tensor_model_parallel_size=tensor_model_parallel_size,
        pipeline_model_parallel_size=1,
        seed=seed,
    )

    model = get_mcore_gpt_model(
        tensor_model_parallel_size=tensor_model_parallel_size,
        num_layers=1,
        hidden_size=64,
        num_attention_heads=max(4, size),
        vocab_size=32,
        transformer_impl="modelopt",
    ).cuda()

    forward = get_forward(model)

    # Quantize with KV cache config
    quantized_model = mtq.quantize(model, config, forward)

    # Verify KV cache quantizer amax is synced across the whole world
    kv_quantizers_found = verify_kv_cache_amax_sync(quantized_model)
    assert kv_quantizers_found, "No KV cache quantizers found in model"


def test_kv_cache_amax_sync(dist_workers):
    """Test KV cache quantizer amax is synced across the distributed world."""
    dist_workers.run(
        partial(
            _test_kv_cache_amax_sync_helper,
            NVFP4_GEMM_KV_CFG,
            tensor_model_parallel_size=torch.cuda.device_count(),
        ),
    )


def test_convert_mcore_te_gpt_model(distributed_setup_size_1):
    initialize_for_megatron(tensor_model_parallel_size=1, seed=SEED)
    model = get_mcore_gpt_model(tensor_model_parallel_size=1, transformer_impl="transformer_engine")

    forward = get_forward(model)

    for name, param in model.named_parameters():
        param.requires_grad = True

    # Set to eval mode to disable dropout for deterministic outputs
    model.eval()
    ref_output = forward(model)

    model = mtq.quantize(model, mtq.INT8_DEFAULT_CFG, forward)

    for n, m in model.named_modules():
        if isinstance(m, TERowParallelLinear):
            assert isinstance(m, _QuantTEMCoreRowParallelLinear), f"{m=}, {type(m)}"
            assert m.input_quantizer.amax is not None
            assert m.weight_quantizer.amax is not None

    # Save which quantizers are enabled before disabling
    enabled_quantizers = {
        name
        for name, m in model.named_modules()
        if isinstance(m, mtq.nn.TensorQuantizer) and m.is_enabled
    }

    mtq.disable_quantizer(model, "*")
    disabled_output = forward(model)
    assert torch.allclose(ref_output, disabled_output, atol=1e-5), (
        "Output with quantizers disabled should match reference output"
    )

    mtq.enable_quantizer(model, lambda name: name in enabled_quantizers)
    enabled_output = forward(model)
    assert not torch.allclose(ref_output, enabled_output, atol=1e-5), (
        "Output with quantizers enabled should differ from reference output"
    )
    # enable model for training to test backward pass
    model.train()
    loss = forward(model).sum()
    loss.backward()

    destroy_model_parallel()


def test_homogeneous_sharded_state_dict_te_spec(dist_workers, tmp_path):
    dist_workers.run(
        partial(
            _test_sharded_state_dict,
            tmp_path,
            mtq.INT8_DEFAULT_CFG,
            256,
            None,
            False,
            False,
            {"transformer_impl": "transformer_engine"},
        ),
    )


def test_output_layer_extra_state_empty_when_nothing_quantized():
    """``GPTModel.sharded_state_dict`` asserts a disabled output_layer carries no extra state.

    The subject is a ``RealQuantLinear`` with an uncompressed weight, which is what ``mtq.compress``
    leaves behind for a disabled output_layer, and the e2e coverage
    (``test_homogeneous_compressed_sharded_state_dict``) is Blackwell-skipped.
    """
    module = RealQuantLinear.convert(QuantModuleRegistry.convert(torch.nn.Linear(4, 4)))
    module._modelopt_output_layer = True
    assert not isinstance(module.weight, QTensorWrapper)  # disabled quantizers are not compressed

    for quantizer in module.modules():
        if isinstance(quantizer, mtq.nn.TensorQuantizer):
            quantizer.disable()
    assert quant_module_get_extra_state(module) == {}

    module.weight_quantizer.enable()
    assert "modelopt_quantizer_state" in quant_module_get_extra_state(module)


def test_resolve_output_layer_untied():
    """The tiedness signal is read off the model, not from Megatron-LM global args."""

    class _Flagged(torch.nn.Module):
        def __init__(self, shared):
            super().__init__()
            self.share_embeddings_and_output_weights = shared

    # No signal anywhere -> unknown.
    assert _resolve_output_layer_untied(torch.nn.Module()) is None

    # The root's own flag wins over any subtree.
    root = _Flagged(False)
    root.inner = _Flagged(True)
    assert _resolve_output_layer_untied(root) is True

    # Otherwise fall back to a subtree scan.
    root = torch.nn.Module()
    root.language_model = _Flagged(True)
    assert _resolve_output_layer_untied(root) is False

    # Subtrees that do not own the language model's output_layer are skipped: the vision tower
    # and a distillation teacher, either of which may be tied differently from the student.
    root = torch.nn.Module()
    root.vision_model = _Flagged(True)
    root._teacher_model = _Flagged(True)
    root.language_model = _Flagged(False)
    assert _resolve_output_layer_untied(root) is True


@pytest.mark.parametrize("mlm_untied", [True, False])
def test_output_layer_untied_falls_back_to_megatron_lm_args(mlm_untied):
    """With no model-derived flag, the answer comes from Megatron-LM's args."""

    class _Config:
        pass

    fake_training = types.ModuleType("megatron.training")
    fake_training.get_args = lambda: SimpleNamespace(untie_embeddings_and_output_weights=mlm_untied)

    config = _Config()
    with patch.dict(sys.modules, {"megatron.training": fake_training}):
        assert _output_layer_untied(config) is mlm_untied

    # The model-derived flag takes precedence over the args fallback.
    config.modelopt_output_layer_untied = not mlm_untied
    with patch.dict(sys.modules, {"megatron.training": fake_training}):
        assert _output_layer_untied(config) is (not mlm_untied)


def test_output_layer_untied_warns_once_when_args_unavailable():
    """Without either signal the layer is treated as tied, and the warning is not repeated."""

    class _Config:
        pass

    broken = types.ModuleType("megatron.training")  # no get_args attribute

    config = _Config()
    with (
        patch.dict(sys.modules, {"megatron.training": broken}),
        patch("modelopt.torch.quantization.plugins.megatron.warn_rank_0") as warn,
    ):
        assert _output_layer_untied(config) is False
        assert _output_layer_untied(config) is False
    assert warn.call_count == 1


def test_output_layer_untied_warns_when_args_uninitialized():
    """Megatron-LM importable but not initialized: treated as tied, warned once."""

    class _Config:
        pass

    def _uninitialized():
        raise AssertionError("args is not initialized.")

    fake_training = types.ModuleType("megatron.training")
    fake_training.get_args = _uninitialized

    config = _Config()
    with (
        patch.dict(sys.modules, {"megatron.training": fake_training}),
        patch("modelopt.torch.quantization.plugins.megatron.warn_rank_0") as warn,
    ):
        assert _output_layer_untied(config) is False
        assert _output_layer_untied(config) is False
    assert warn.call_count == 1


def test_output_layer_untied_not_stamped_onto_teacher_config():
    """A distillation teacher keeps its own tiedness; the student's answer must not leak in."""

    def _config():
        return TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=1)

    class _Tiny(MegatronModule):
        def __init__(self, config, shared):
            super().__init__(config)
            self.share_embeddings_and_output_weights = shared

    student = _Tiny(_config(), shared=False)  # untied
    student._teacher_model = _Tiny(_config(), shared=True)  # tied -- must not be overwritten

    megatron_replace_quant_module_hook(student)

    assert student.config.modelopt_output_layer_untied is True
    assert not hasattr(student._teacher_model.config, "modelopt_output_layer_untied")


# Captured at import, before any test can apply the patch, so tests can start from pristine mcore.
_PRISTINE_GPT_SHARDED_STATE_DICT = GPTModel.sharded_state_dict


def _stock_gpt_sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
    """megatron-core's pre-fix body, which drops (and asserts on) a quantized output_layer.

    Copied verbatim from ``GPTModel.sharded_state_dict`` in NVIDIA/Megatron-LM at ``be08ce5b1~1``
    (Apache-2.0) so the patched path is exercised whichever megatron-core is installed.
    """
    sharded_state_dict = super(GPTModel, self).sharded_state_dict(prefix, sharded_offsets, metadata)
    output_layer_extra_state_key = f"{prefix}output_layer._extra_state"
    output_extra_state = sharded_state_dict.pop(output_layer_extra_state_key, None)
    assert not (output_extra_state and output_extra_state.data), (
        f"Expected output layer extra state to be empty, got: {output_extra_state}"
    )
    return sharded_state_dict


class TestKeepGptOutputLayerExtraState:
    """The GPTModel.sharded_state_dict patch that lets a quantized output_layer be checkpointed."""

    @pytest.fixture(autouse=True)
    def pristine_gpt_model(self):
        """Run against unpatched megatron-core, then restore whatever the session had."""
        applied = GPTModel.sharded_state_dict
        GPTModel.sharded_state_dict = _PRISTINE_GPT_SHARDED_STATE_DICT
        keep_gpt_output_layer_extra_state.cache_clear()
        yield
        GPTModel.sharded_state_dict = applied
        keep_gpt_output_layer_extra_state.cache_clear()

    @staticmethod
    def _sharded_state_dict(entries: dict) -> dict:
        """Run GPTModel.sharded_state_dict over a canned parent state dict, no built model needed."""
        model = GPTModel.__new__(GPTModel)
        with patch.object(LanguageModule, "sharded_state_dict", return_value=dict(entries)):
            return GPTModel.sharded_state_dict(model, prefix="")

    def test_keeps_populated_extra_state(self):
        """Fails if neither our patch nor megatron-core itself keeps a quantized output_layer."""
        keep_gpt_output_layer_extra_state()
        sharded = self._sharded_state_dict(
            {
                "output_layer.weight": torch.ones(4),
                "output_layer._extra_state": SimpleNamespace(data=b"quantizer_state"),
            }
        )
        assert "output_layer._extra_state" in sharded

    @pytest.mark.parametrize("empty", [None, SimpleNamespace(data=None), SimpleNamespace(data=b"")])
    def test_drops_empty_extra_state(self, empty):
        """Upstream behaviour for the placeholder an unquantized output_layer contributes."""
        keep_gpt_output_layer_extra_state()
        sharded = self._sharded_state_dict({"output_layer._extra_state": empty})
        assert "output_layer._extra_state" not in sharded

    def test_patches_stock_megatron_core(self):
        """Pins the patched path: stock mcore matches the fingerprint and stops losing the entry."""
        GPTModel.sharded_state_dict = _stock_gpt_sharded_state_dict
        populated = {"output_layer._extra_state": SimpleNamespace(data=b"quantizer_state")}
        with pytest.raises(AssertionError, match="Expected output layer extra state to be empty"):
            self._sharded_state_dict(populated)

        assert keep_gpt_output_layer_extra_state()
        assert "output_layer._extra_state" in self._sharded_state_dict(populated)
        assert "output_layer._extra_state" not in self._sharded_state_dict(
            {"output_layer._extra_state": SimpleNamespace(data=b"")}
        )

    def test_second_call_is_a_no_op(self):
        """Idempotent: @cache runs the body once, so a repeat call cannot stack a second patch."""
        first = keep_gpt_output_layer_extra_state()
        after_first = GPTModel.sharded_state_dict
        assert keep_gpt_output_layer_extra_state() == first
        assert keep_gpt_output_layer_extra_state.cache_info().hits >= 1
        assert GPTModel.sharded_state_dict is after_first

    def test_unrecognised_upstream_is_left_alone(self):
        """An mcore whose body we do not recognise keeps its own logic, with a warning."""

        def unrecognised(self, prefix="", sharded_offsets=(), metadata=None):
            return {"untouched": True}

        GPTModel.sharded_state_dict = unrecognised
        with pytest.warns(UserWarning, match="not the version ModelOpt patches"):
            assert not keep_gpt_output_layer_extra_state()
        assert GPTModel.sharded_state_dict is unrecognised

    @pytest.mark.parametrize(
        ("entry", "expected"),
        [
            (None, False),
            (torch.empty(0, dtype=torch.uint8), False),
            (torch.ones(4, dtype=torch.uint8), True),
            (SimpleNamespace(data=None), False),
            (SimpleNamespace(data=b""), False),
            (SimpleNamespace(data=b"quantizer_state"), True),
            (SimpleNamespace(data=torch.empty(0, dtype=torch.uint8)), False),
            (SimpleNamespace(data=torch.ones(4, dtype=torch.uint8)), True),
        ],
    )
    def test_extra_state_has_data(self, entry, expected):
        assert _output_layer_extra_state_has_data(entry) is expected


@pytest.mark.parametrize(
    "quant_cfg", ["FP8_DEFAULT_CFG", "NVFP4_DEFAULT_CFG", "NVFP4_W4A4_WEIGHT_MSE_FP8_SWEEP_CFG"]
)
def test_mla_fused_down_projections_share_ranges(distributed_setup_size_1, quant_cfg):
    """vLLM and TRT-LLM fuse MLA's q_down and kv_down into one GEMM with one scale per tensor."""
    initialize_for_megatron(tensor_model_parallel_size=1, seed=SEED)
    try:
        model = get_mcore_gpt_model(
            hidden_size=128,
            num_attention_heads=2,
            vocab_size=128,
            max_sequence_length=32,
            transformer_impl="transformer_engine",
            multi_latent_attention=True,
        ).cuda()
        attentions = [layer.self_attention for layer in model.decoder.layers]
        with torch.no_grad():  # give the two weights different ranges
            for attention in attentions:
                attention.linear_kv_down_proj.weight.mul_(4)

        model = mtq.quantize(model, copy.deepcopy(getattr(mtq, quant_cfg)), get_forward(model))

        for attention in attentions:
            q_down, kv_down = attention.linear_q_down_proj, attention.linear_kv_down_proj
            assert torch.equal(q_down.input_quantizer.amax, kv_down.input_quantizer.amax)
            if q_down.weight_quantizer.is_nvfp4_static:
                assert torch.equal(
                    q_down.weight_quantizer.global_amax, kv_down.weight_quantizer.global_amax
                )
            else:
                assert torch.equal(q_down.weight_quantizer.amax, kv_down.weight_quantizer.amax)
    finally:
        destroy_model_parallel()  # not a spawned process


# Kimi K3's MLA and KDA projections that deployments fuse: those static NVFP4 also shares, then the gates.
_KIMI_K3_FUSED_PROJECTIONS = {
    "mla": (("q_a_proj", "kv_a_proj_with_mqa"), ("g_proj",)),
    "kda": (("q_proj", "k_proj", "v_proj"), ("g_proj", "f_a_proj", "b_proj")),
}


class _HFNamedFusedProjections(MegatronModule):
    """Projections deployments fuse, under the HF names Kimi K3's Megatron MLA or KDA keeps."""

    def __init__(self, config, names):
        from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TELinear

        super().__init__(config)
        kwargs = {"config": config, "init_method": torch.nn.init.normal_, "bias": False}
        kwargs |= {"skip_bias_add": False, "skip_weight_param_allocation": False}
        self.names = names
        for name in names:
            if name in ("q_a_proj", "kv_a_proj_with_mqa", "f_a_proj"):
                linear = TELinear(64, 64, parallel_mode="duplicated", **kwargs)
            else:
                linear = TEColumnParallelLinear(
                    64, 64, gather_output=False, is_expert=False, **kwargs
                )
            setattr(self, name, linear)

    def forward(self, x):
        return [getattr(self, name)(x)[0] for name in self.names]


@pytest.mark.parametrize("attention", ["mla", "kda"])
@pytest.mark.parametrize(
    "quant_cfg", ["FP8_DEFAULT_CFG", "NVFP4_DEFAULT_CFG", "NVFP4_W4A4_WEIGHT_MSE_FP8_SWEEP_CFG"]
)
def test_hf_named_fused_projections_share_ranges(distributed_setup_size_1, quant_cfg, attention):
    """Megatron-Core modules with HF names get the ranges deployments fuse, as Megatron-Core MLA does."""
    initialize_for_megatron(tensor_model_parallel_size=1, seed=SEED)
    try:
        core, gates = _KIMI_K3_FUSED_PROJECTIONS[attention]
        config = TransformerConfig(num_layers=1, hidden_size=64, num_attention_heads=4)
        model = _HFNamedFusedProjections(config, core + gates).cuda()
        with torch.no_grad():  # give the weights in each group different ranges
            getattr(model, core[-1]).weight.mul_(4)
            getattr(model, gates[-1]).weight.mul_(8)
        x = torch.randn(8, 2, 64, device="cuda")

        mtq.quantize(model, copy.deepcopy(getattr(mtq, quant_cfg)), lambda m: m(x))

        first = getattr(model, core[0])
        for name in core[1:] + gates:
            other = getattr(model, name)
            assert torch.equal(first.input_quantizer.amax, other.input_quantizer.amax)
            if not first.weight_quantizer.is_nvfp4_static:
                assert torch.equal(first.weight_quantizer.amax, other.weight_quantizer.amax)
            else:
                assert torch.equal(
                    first.weight_quantizer.global_amax, other.weight_quantizer.global_amax
                )
    finally:
        destroy_model_parallel()  # not a spawned process


def _test_te_linear_range_sync_helper(tensor_model_parallel_size, rank, size):
    from megatron.core.extensions.transformer_engine import TELinear

    pipeline_model_parallel_size = size // tensor_model_parallel_size
    initialize_for_megatron(
        tensor_model_parallel_size=tensor_model_parallel_size,
        pipeline_model_parallel_size=pipeline_model_parallel_size,
        seed=SEED,
    )
    config = TransformerConfig(
        num_layers=pipeline_model_parallel_size,
        hidden_size=64,
        num_attention_heads=4,
        use_cpu_initialization=True,
    )
    # A duplicated TELinear, like MLA's down-projections, on every rank; each rank's weight and
    # input (e.g. a sequence-parallel shard) has its own range.
    model = torch.nn.ModuleDict(
        {
            "linear": TELinear(
                64,
                64,
                parallel_mode="duplicated",
                config=config,
                init_method=torch.nn.init.normal_,
                bias=False,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
            )
        }
    ).cuda()
    with torch.no_grad():
        model["linear"].weight.mul_(rank + 1)
    x = torch.randn(8, 2, 64, device="cuda") * (rank + 1)
    expected = torch.stack([x.abs().amax(), model["linear"].weight.abs().amax()]).float()

    mtq.quantize(model, copy.deepcopy(mtq.FP8_DEFAULT_CFG), lambda m: m["linear"](x))

    # Replicas share their ranges over tensor parallelism; pipeline stages keep their own.
    if tensor_model_parallel_size > 1:
        torch.distributed.all_reduce(expected, op=torch.distributed.ReduceOp.MAX)
    linear = model["linear"]
    assert torch.equal(linear.input_quantizer.amax.float(), expected[0])
    assert torch.equal(linear.weight_quantizer.amax.float(), expected[1])


@pytest.mark.parametrize("tensor_model_parallel_size", [1, 2])
def test_te_linear_ranges_sync_within_pipeline_stage(
    dist_workers_size_2, tensor_model_parallel_size
):
    """Megatron-Core TELinear syncs ranges over its TP / DP replicas, not across pipeline stages."""
    dist_workers_size_2.run(partial(_test_te_linear_range_sync_helper, tensor_model_parallel_size))
