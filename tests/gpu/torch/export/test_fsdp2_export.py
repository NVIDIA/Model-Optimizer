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
import json
import time
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from _test_utils.torch.distributed.utils import bounded_collectives
from _test_utils.torch.export.utils import SmallQKVModel, ToyModel
from _test_utils.torch.misc import minimum_sm
from _test_utils.torch.quantization.tied_modules import (
    make_tied_linear_pair,
    wrap_in_parent_with_tied_keys,
)
from _test_utils.torch.transformers_models import get_tiny_llama
from safetensors.torch import load_file
from torch.distributed.fsdp import FSDPModule, fully_shard

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.export.hf_export_handlers import _export_quant_linear
from modelopt.torch.export.layer_utils import is_quantlinear
from modelopt.torch.export.model_utils import TiedWeightMap
from modelopt.torch.export.registry import ExportModuleRegistry
from modelopt.torch.export.unified_export_hf import (
    _export_quantized_weight,
    _export_transformers_checkpoint,
    export_hf_checkpoint,
    requantize_resmooth_fused_llm_layers,
)
from modelopt.torch.export.unified_export_hf_streaming import _export_fsdp2_checkpoint_streaming
from modelopt.torch.quantization.nn import QuantLinearConvBase
from modelopt.torch.quantization.utils import (
    core_utils,
    enable_weight_access_and_writeback,
    fsdp2_aware_weight_update,
    module_name_maps,
    patch_fsdp_mp_dtypes,
)
from modelopt.torch.utils.distributed import DistributionPlan, set_distribution_plan


def _update_weight_test(rank, size):
    """Test fsdp2 weight update context for weight update -> only value changed"""
    with patch_fsdp_mp_dtypes():
        # Define and shard model
        model = ToyModel(dims=[4, 4], bias=False).to("cuda")

        assert not torch.equal(
            model.linears.weight.data,
            torch.zeros(4, 4).to(model.linears.weight.device).to(model.linears.weight.dtype),
        )

        fully_shard(model.linears)
        fully_shard(model)

        torch.distributed.barrier()

        for name, module in model.named_modules():
            if "linears" in name:
                with fsdp2_aware_weight_update(model, module):
                    module.weight.data = torch.zeros_like(module.weight.data)

        torch.distributed.barrier()
        model.linears.unshard()

        # Check if weights are as expected after unshard
        for param in model.parameters():
            assert torch.allclose(
                torch.zeros(4, 4).to(param.data.device).to(param.data.dtype), param.data
            )

        # Check if forward pass is as expected
        model.linears.reshard()
        output = model(torch.randn(4, 4).to(model.linears.weight.device))
        assert torch.allclose(torch.zeros(4, 4).to(output.device).to(output.dtype), output)


def _update_weight_error_propagates_test(rank, size):
    """A setup error must propagate unchanged and leave the FSDP param group intact."""
    with patch_fsdp_mp_dtypes():
        model = ToyModel(dims=[4, 4], bias=False).to("cuda")
        fully_shard(model.linears)
        fully_shard(model)

        torch.distributed.barrier()

        class _SentinelError(RuntimeError):
            pass

        def _raise(*args, **kwargs):
            raise _SentinelError

        param_group = fully_shard.state(model.linears)._fsdp_param_group
        fsdp_params = list(param_group.fsdp_params)

        # The unshard failure stands in for an OOM.
        for target, attr in [(model.linears, "unshard"), (core_utils, "create_fsdp_param_mapping")]:
            with (
                patch.object(target, attr, _raise),
                pytest.raises(_SentinelError),
                fsdp2_aware_weight_update(model, model.linears),
            ):
                pass
            assert param_group.fsdp_params == fsdp_params


def _compress_weight_test(rank, size):
    """Test fsdp2 weight update context for weight compression -> only value,shape and dtype changed"""
    with patch_fsdp_mp_dtypes():
        # Define and shard model
        model = ToyModel(dims=[6, 6], bias=False).to("cuda")

        assert not torch.equal(
            model.linears.weight.data,
            torch.zeros(6, 6).to(model.linears.weight.device).to(model.linears.weight.dtype),
        )

        fully_shard(model.linears)
        fully_shard(model)
        torch.distributed.barrier()

        for name, module in model.named_modules():
            if "linears" in name:
                with fsdp2_aware_weight_update(model, module):
                    module.weight.data = (
                        torch.zeros(2, 2).to(torch.float8_e4m3fn).to(module.weight.data.device)
                    )

        torch.distributed.barrier()
        model.linears.unshard()
        # Check if weights are as expected after unshard
        for param in model.parameters():
            assert param.data.dtype == torch.float8_e4m3fn


def _compare_parameters_and_buffers(model1, model2):
    params1 = dict(model1.named_parameters())
    params2 = dict(model2.named_parameters())
    assert len(params1) == len(params2)
    for name, param in params1.items():
        assert torch.allclose(param.to(torch.bfloat16), params2[name].to(torch.bfloat16)), (
            f"Parameters {name} are not close, {param} != {params2[name]}"
        )
    buffers1 = dict(model1.named_buffers())
    buffers2 = dict(model2.named_buffers())
    assert len(buffers1) == len(buffers2)
    for name, buffer in buffers1.items():
        assert torch.allclose(buffer.to(torch.bfloat16), buffers2[name].to(torch.bfloat16)), (
            f"Buffers {name} are not close, {buffer} != {buffers2[name]}"
        )


def _fuse_layers(rank, size, quant_config, bias):
    with patch_fsdp_mp_dtypes():
        # Initialize model
        model = SmallQKVModel(dim=32, bias=bias).to("cuda")
        non_fsdp_model = SmallQKVModel(dim=32, bias=bias).to("cuda")
        non_fsdp_model.load_state_dict(copy.deepcopy(model.state_dict()))
        model.eval()
        non_fsdp_model.eval()

        _compare_parameters_and_buffers(model, non_fsdp_model)

        # Create calibration data ONCE
        calib_data = torch.randn(1, 32, device="cuda")

        def calib_fn(x):
            return x(calib_data)

        # AWQ calibration of a model sharded over several ranks is refused: there, shard after it.
        awq_on_ranks = size > 1 and "awq" in str(quant_config.get("algorithm"))
        if not awq_on_ranks:
            fully_shard(model)
            torch.distributed.barrier()

        mtq.quantize(model, quant_config, calib_fn)
        mtq.quantize(non_fsdp_model, quant_config, calib_fn)
        if awq_on_ranks:
            fully_shard(model)

        torch.distributed.barrier()

        model.apply_embed = True
        non_fsdp_model.apply_embed = True

        requantize_resmooth_fused_llm_layers(model)
        requantize_resmooth_fused_llm_layers(non_fsdp_model)

        torch.distributed.barrier()

        # Unshard model
        model.unshard()

        _compare_parameters_and_buffers(model, non_fsdp_model)


def _export_quantized_weight_test(rank, size, quant_config, bias):
    with patch_fsdp_mp_dtypes():
        # Initialize model
        model = SmallQKVModel(dim=128, bias=bias).to("cuda")
        non_fsdp_model = SmallQKVModel(dim=128, bias=bias).to("cuda")
        non_fsdp_model.load_state_dict(copy.deepcopy(model.state_dict()))
        model.eval()
        non_fsdp_model.eval()
        _compare_parameters_and_buffers(model, non_fsdp_model)

        # Create calibration data ONCE
        calib_data = torch.randn(1, 128, device="cuda")

        def calib_fn(x):
            return x(calib_data)

        # AWQ calibration of a model sharded over several ranks is refused: there, shard after it.
        awq_on_ranks = size > 1 and "awq" in str(quant_config.get("algorithm"))
        if not awq_on_ranks:
            fully_shard(model)
            torch.distributed.barrier()

        mtq.quantize(model, quant_config, calib_fn)
        mtq.quantize(non_fsdp_model, quant_config, calib_fn)
        if awq_on_ranks:
            fully_shard(model)

        torch.distributed.barrier()

        model.apply_embed = True
        non_fsdp_model.apply_embed = True

        requantize_resmooth_fused_llm_layers(model)
        requantize_resmooth_fused_llm_layers(non_fsdp_model)

        torch.distributed.barrier()

        for name, sub_module in model.named_modules():
            if is_quantlinear(sub_module):
                with fsdp2_aware_weight_update(model, sub_module):
                    _export_quantized_weight(sub_module, torch.float16)

        for name, sub_module in non_fsdp_model.named_modules():
            if is_quantlinear(sub_module):
                with fsdp2_aware_weight_update(non_fsdp_model, sub_module):
                    _export_quantized_weight(sub_module, torch.float16)

        torch.distributed.barrier()
        # Unshard model
        model.unshard()

        _compare_parameters_and_buffers(model, non_fsdp_model)


def _tied_map_survives_fsdp2_test(rank, size):
    """TiedWeightMap (from HF's name-based all_tied_weights_keys) survives fully_shard.

    ``fully_shard`` splits the shared ``nn.Parameter`` into distinct per-module shards, but the HF
    map is a plain name dict on the model, unaffected by sharding, so TiedWeightMap still resolves
    the tie both before and after -- no pre-shard capture needed.
    """
    with patch_fsdp_mp_dtypes():
        enc, dec = make_tied_linear_pair(in_features=32, out_features=32)
        model = wrap_in_parent_with_tied_keys(enc, dec, decoder_canonical=True).to("cuda")

        # Pre-shard: the HF map resolves the tie.
        assert TiedWeightMap(model).alias_to_canonical == {"encoder.weight": "decoder.weight"}

        fully_shard(model.encoder)
        fully_shard(model.decoder)
        fully_shard(model)
        torch.distributed.barrier()

        # Post-shard: the HF name-based map is untouched -> TiedWeightMap still resolves the tie.
        tied_map = TiedWeightMap(model)
        assert tied_map.alias_to_canonical == {"encoder.weight": "decoder.weight"}
        assert tied_map.group_key("encoder.weight") == "decoder.weight"
        assert tied_map.group_key("decoder.weight") == "decoder.weight"


def test_fsdp2_tied_map_survives_shard(dist_workers):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs >=2 GPUs to shard a tied weight into distinct params")
    dist_workers.run(_tied_map_survives_fsdp2_test)


@minimum_sm(90)
def test_fsdp2_weight_compress_context_for_export(dist_workers):
    dist_workers.run(_compress_weight_test)


def test_fsdp2_weight_update_context_for_export(dist_workers):
    dist_workers.run(_update_weight_test)


def test_fsdp2_weight_update_context_error_propagates(dist_workers):
    dist_workers.run(_update_weight_error_propagates_test)


@pytest.mark.parametrize(
    "quant_config",
    [
        mtq.INT8_DEFAULT_CFG,
        mtq.INT4_AWQ_CFG,
        mtq.FP8_DEFAULT_CFG,
        mtq.NVFP4_DEFAULT_CFG,
        mtq.NVFP4_AWQ_LITE_CFG,
        mtq.W4A8_AWQ_BETA_CFG,
        # mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG, #TODO: Fix unit test for this case
        mtq.W4A8_MXFP4_FP8_CFG,
        # NVFP4_MLP_ONLY_CFG is omitted: SmallQKVModel has no MLP, so that config matched
        # nothing and the parametrization exercised an unquantized model. NVFP4_OMLP_ONLY_CFG
        # covers the same scoped-recipe shape here because it also selects `o_proj`.
        mtq.NVFP4_OMLP_ONLY_CFG,
    ],
)
@pytest.mark.parametrize("bias", [True, False])
def test_fsdp2_weight_update_context_for_fuse_layers(dist_workers, quant_config, bias):
    dist_workers.run(partial(_fuse_layers, quant_config=quant_config, bias=bias))


@pytest.mark.parametrize(
    "quant_config",
    [
        mtq.INT8_DEFAULT_CFG,
        mtq.INT4_AWQ_CFG,
        mtq.FP8_DEFAULT_CFG,
        mtq.NVFP4_DEFAULT_CFG,
        mtq.NVFP4_AWQ_LITE_CFG,
        mtq.W4A8_AWQ_BETA_CFG,
        # mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG, #TODO: Fix unit test for this case
        mtq.W4A8_MXFP4_FP8_CFG,
        # NVFP4_MLP_ONLY_CFG is omitted: SmallQKVModel has no MLP, so that config matched
        # nothing and the parametrization exercised an unquantized model. NVFP4_OMLP_ONLY_CFG
        # covers the same scoped-recipe shape here because it also selects `o_proj`.
        mtq.NVFP4_OMLP_ONLY_CFG,
    ],
)
@pytest.mark.parametrize("bias", [True, False])
def test_fsdp2_weight_update_context_for_export_quantized_weight(dist_workers, quant_config, bias):
    dist_workers.run(partial(_export_quantized_weight_test, quant_config=quant_config, bias=bias))


def _gathered_pack_matches_reference_test(rank, size, quant_config):
    """Packing a gathered weight must give the same checkpoint as a single-process export.

    This is the check that catches format-specific breakage, so it runs over every quantization
    format. dim=256 keeps the model wider than a 128-wide quantization block, otherwise blockwise
    configs collapse to one block and prove nothing.
    """
    with patch_fsdp_mp_dtypes():
        model = SmallQKVModel(dim=256).to("cuda").eval()
        reference = SmallQKVModel(dim=256).to("cuda").eval()
        reference.load_state_dict(copy.deepcopy(model.state_dict()))

        calib_data = torch.randn(1, 256, device="cuda")

        def calib_fn(m):
            return m(calib_data)

        fully_shard(model)
        torch.distributed.barrier()

        mtq.quantize(model, quant_config, calib_fn)
        mtq.quantize(reference, quant_config, calib_fn)
        torch.distributed.barrier()

        ref_names = module_name_maps(reference)
        expected = {}
        # reference: pack the whole weight, exactly as a single-process export would
        for sub_module in reference.modules():
            if is_quantlinear(sub_module):
                _export_quantized_weight(sub_module, torch.float16)
                base = ref_names.module_to_name[id(sub_module)]
                for key, tensor in sub_module.state_dict().items():
                    expected[f"{base}.{key}"] = tensor.detach().cpu()

        names = module_name_maps(model)
        packed = {}
        # under test: gather the layer to plain full weights, pack it, and copy the result out
        # inside the window -- on exit the weights revert to sharded and the packed ones are
        # dropped, which is exactly what the export path relies on.
        for sub_module in list(model.modules()):
            if is_quantlinear(sub_module):
                base = names.module_to_name[id(sub_module)]
                with enable_weight_access_and_writeback(sub_module, model, names, writeback=True):
                    _export_quantized_weight(sub_module, torch.float16)
                    for key, tensor in sub_module.state_dict().items():
                        packed[f"{base}.{key}"] = tensor.detach().cpu()

        torch.distributed.barrier()
        assert set(packed) == set(expected), (
            f"key mismatch: only gathered {sorted(set(packed) - set(expected))}, "
            f"only reference {sorted(set(expected) - set(packed))}"
        )
        for name, tensor in packed.items():
            assert tensor.shape == expected[name].shape, (
                f"{name}: gathered {tuple(tensor.shape)} vs reference {tuple(expected[name].shape)}"
            )
            assert torch.allclose(tensor.to(torch.float32), expected[name].to(torch.float32)), (
                f"{name} differs between gathered and whole-weight packing"
            )


@pytest.mark.parametrize(
    "quant_config",
    [
        mtq.NVFP4_DEFAULT_CFG,  # per-block amax, dynamic
        mtq.FP8_DEFAULT_CFG,  # per-tensor amax
        mtq.INT8_DEFAULT_CFG,  # per-channel amax
        mtq.FP8_PER_CHANNEL_PER_TOKEN_CFG,  # per-channel amax, per-token activations
        mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,  # per-block amax, static scale grid
    ],
    ids=["nvfp4", "fp8", "int8", "fp8_pc_pt", "int4_blockwise"],
)
def test_fsdp2_gathered_pack_matches_reference(dist_workers, quant_config):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs >=2 GPUs for the weight to actually be sharded")
    dist_workers.run(partial(_gathered_pack_matches_reference_test, quant_config=quant_config))


def _streaming_export_matches_reference_test(rank, size, export_dir, quant_config):
    """The merged multi-rank checkpoint must equal a single-process export of the same model.

    The only test that drives ``_export_fsdp2_checkpoint_streaming`` at world > 1, so it is what
    covers the two things the design turns on and a world=1 run cannot reach: the round-robin
    ownership split (no unit skipped, none claimed twice -- ``seen_keys`` is rank-local and cannot
    notice either) and rank 0 merging every rank's part manifest into one index.
    """
    with patch_fsdp_mp_dtypes():
        mto.enable_huggingface_checkpointing()
        # get_tiny_llama seeds itself, so every rank builds bit-identical weights and the
        # unsharded reference is the same model rather than merely a similar one.
        model = get_tiny_llama(num_hidden_layers=4).to("cuda").eval()
        reference = get_tiny_llama(num_hidden_layers=4).to("cuda").eval()

        torch.manual_seed(0)
        calib = [torch.randint(0, 32, (1, 8), device="cuda") for _ in range(4)]

        def calib_fn(m):
            for batch in calib:
                m(batch)

        # Shard per layer as well as at the root: that is what makes the layer units and the
        # leftover root unit land in different FSDP param groups, as they do in a real run.
        # FP8 measures nested linear units; NVFP4 keeps flat layer units, so both layouts run.
        measure = quant_config == mtq.FP8_DEFAULT_CFG
        for layer in model.model.layers:
            if measure:
                # Actual Llama linears, not expert modules: nested native export control.
                for name in ("gate_proj", "up_proj", "down_proj"):
                    fully_shard(getattr(layer.mlp, name))
            fully_shard(layer)
        fully_shard(model)
        torch.distributed.barrier()

        # Identical calibration input on every rank, so FSDP2's amax reduction lands on the value
        # the unsharded reference computes by itself.
        mtq.quantize(model, quant_config, calib_fn)
        mtq.quantize(reference, quant_config, calib_fn)
        torch.distributed.barrier()
        if measure:
            for index, layer in enumerate(model.model.layers):
                for name in ("gate_proj", "up_proj", "down_proj"):
                    module = getattr(layer.mlp, name)
                    detail = f"model.layers.{index}.mlp.{name}: {type(module).__name__}"
                    assert isinstance(module, FSDPModule), detail
                    assert fully_shard.state(module)._fsdp_param_group is not None, detail
                    assert isinstance(module, torch.nn.Linear) and isinstance(
                        module, QuantLinearConvBase
                    ), detail
                    for quantizer in (module.input_quantizer, module.weight_quantizer):
                        assert quantizer.is_enabled and quantizer.is_fp8, detail
                        assert quantizer.amax is not None, detail
                        assert (
                            torch.isfinite(quantizer.amax).all() and (quantizer.amax > 0).any()
                        ), detail
                    assert ExportModuleRegistry.match(module) is _export_quant_linear, detail

        from modelopt.torch.export import unified_export_hf_streaming as streaming

        windows = []
        access = streaming.enable_weight_access_and_writeback
        layer_ids = {id(layer): index for index, layer in enumerate(model.model.layers)}

        @contextmanager
        def measured_access(module, *args, **kwargs):
            assert kwargs.get("writeback", True) is True
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with access(module, *args, **kwargs):
                yield
            torch.cuda.synchronize()
            if id(module) in layer_ids:
                windows.append(
                    {
                        "layer": layer_ids[id(module)],
                        "writeback": True,
                        "baseline_bytes": baseline,
                        "peak_bytes": torch.cuda.max_memory_allocated(),
                        "incremental_peak_bytes": torch.cuda.max_memory_allocated() - baseline,
                        "seconds": time.perf_counter() - started,
                    }
                )

        with (
            patch.object(streaming, "enable_weight_access_and_writeback", measured_access)
            if measure
            else nullcontext()
        ):
            _export_fsdp2_checkpoint_streaming(model, torch.bfloat16, export_dir=export_dir)
        if measure:
            assert len(windows) == len(model.model.layers)
            for layer in model.model.layers:
                for name in ("gate_proj", "up_proj", "down_proj"):
                    module = getattr(layer.mlp, name)
                    assert fully_shard.state(module)._fsdp_param_group.is_sharded
                    assert isinstance(
                        module._parameters["weight"], torch.distributed.tensor.DTensor
                    )
            Path(export_dir, f"cuda-fsdp-export-{rank}.json").write_text(
                json.dumps(
                    {
                        "measurement": "native_fsdp_fp8_export",
                        "torch": torch.__version__,
                        "transformers": version("transformers"),
                        "cuda": torch.version.cuda,
                        "device": torch.cuda.get_device_name(rank),
                        "rank": rank,
                        "world": size,
                        "nested_units": "Llama gate/up/down linears",
                        "false_windows": 0,
                        "windows": windows,
                        "lifecycle": "resharded",
                        "actual_writer": True,
                    },
                    sort_keys=True,
                )
            )
        # Rank 0 writes the index only after gathering the other ranks' manifests, so everyone
        # must arrive before the checks below read the directory.
        torch.distributed.barrier()
        if rank != 0:
            return

        export_dir = Path(export_dir)
        assert not list(export_dir.glob("__shard_part*")), "part files left behind after the merge"
        index = json.loads((export_dir / "model.safetensors.index.json").read_text())
        weight_map = index["weight_map"]
        assert len(set(weight_map.values())) >= 2, (
            "every key landed in one shard file, so the ranks did not each write their own share"
        )

        merged: dict[str, torch.Tensor] = {}
        for fname in set(weight_map.values()):
            merged.update(load_file(str(export_dir / fname)))
        assert set(merged) == set(weight_map), "the index and the shard contents disagree"

        ref, _ = _export_transformers_checkpoint(reference, torch.bfloat16)
        assert set(merged) == set(ref), (
            f"only merged {sorted(set(merged) - set(ref))}, "
            f"only reference {sorted(set(ref) - set(merged))}"
        )
        for key, tensor in ref.items():
            assert torch.equal(merged[key].float(), tensor.cpu().float()), key


@pytest.mark.parametrize(
    "quant_config",
    [mtq.NVFP4_DEFAULT_CFG, mtq.FP8_DEFAULT_CFG],
    ids=["nvfp4", "fp8"],
)
@pytest.mark.timeout(240)
def test_fsdp2_streaming_export_matches_reference(dist_workers, tmp_path, quant_config, capsys):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs >=2 GPUs to actually split ownership across ranks")
    timeout = dist_workers.job_timeout
    try:
        dist_workers.job_timeout = 180
        dist_workers.run(
            partial(
                _streaming_export_matches_reference_test,
                export_dir=str(tmp_path),
                quant_config=quant_config,
            )
        )
    finally:
        dist_workers.job_timeout = timeout
    if quant_config == mtq.FP8_DEFAULT_CFG:
        # Keep passing measurements visible in ordinary hosted pytest capture mode.
        with capsys.disabled():
            for rank in range(torch.cuda.device_count()):
                print(Path(tmp_path, f"cuda-fsdp-export-{rank}.json").read_text(), flush=True)


def _one_rank_has_suspended_fsdp_offload_job(rank, size, tmp_dir, direct, writer, wrapped):
    # Accelerate is optional; this worker is only launched after the guarded parent test.
    from accelerate import cpu_offload

    from modelopt.torch.export import export_hf_vllm_fq_checkpoint

    model = get_tiny_llama(dtype=torch.float32).cuda().eval()
    if wrapped:
        fully_shard(model.model.layers[0])
    set_distribution_plan(model, DistributionPlan(size, dense="fsdp"))
    if not direct or rank == 0:
        cpu_offload(
            model.model.layers[1],
            execution_device=torch.device("cuda", torch.cuda.current_device()),
        )
    with ExitStack() as stack:
        if rank == 0:
            stack.enter_context(
                enable_weight_access_and_writeback(
                    model.model.layers[1].mlp.down_proj, model, writeback=False
                )
            )
        parameters = tuple(model.parameters())
        refused = False
        with bounded_collectives(5):
            try:
                if writer == "vllm":
                    export_hf_vllm_fq_checkpoint(model, export_dir=tmp_dir)
                elif direct:
                    _export_transformers_checkpoint(model, dtype=torch.float32)
                else:
                    export_hf_checkpoint(model, export_dir=tmp_dir)
            except NotImplementedError as error:
                refused = "weight-access window" in str(error)
        assert refused
        assert all(
            actual is original
            for actual, original in zip(model.parameters(), parameters, strict=True)
        )
        assert not tmp_dir.exists()
    # Closing a window restores the offload flag; public dispatch must still agree across ranks.
    parameters = tuple(model.parameters())
    refused = False
    with bounded_collectives(5):
        try:
            if writer == "vllm":
                export_hf_vllm_fq_checkpoint(model, export_dir=tmp_dir)
            else:
                export_hf_checkpoint(model, export_dir=tmp_dir)
        except NotImplementedError:
            refused = True
    assert refused
    assert all(
        actual is original for actual, original in zip(model.parameters(), parameters, strict=True)
    )
    assert not tmp_dir.exists()


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("writer", ["hf", "vllm"])
@pytest.mark.parametrize("direct", [False, True])
def test_fsdp_export_refuses_one_ranks_suspended_offload_before_mutation(
    need_2_gpus, dist_workers, tmp_path, direct, writer, wrapped, monkeypatch
):
    pytest.importorskip("accelerate")
    pytest.importorskip("transformers")
    monkeypatch.setattr(dist_workers, "job_timeout", 45)
    monkeypatch.setattr(dist_workers, "failure_grace", 2)
    dist_workers.run(
        _one_rank_has_suspended_fsdp_offload_job,
        tmp_dir=tmp_path / "export",
        direct=direct,
        writer=writer,
        wrapped=wrapped,
    )
