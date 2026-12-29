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

import json
import os
from copy import deepcopy

import pytest
import torch
from _test_utils.torch.quantization.quantize_common import get_awq_config
from _test_utils.torch.transformers_models import (
    get_tiny_llama,
    tf_modelopt_state_and_output_tester,
)
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, Gemma3ForCausalLM, Gemma3TextConfig

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import modelopt.torch.speculative as mtsp
from modelopt.torch.export.plugins.hf_spec_export import EagleExporter
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import (
    TensorQuantizer,
    register_quant_backend,
    unregister_quant_backend,
)
from modelopt.torch.speculative.config import EAGLE3_DEFAULT_CFG
from modelopt.torch.speculative.plugins.hf_eagle import HFEagleModel


@pytest.mark.parametrize("eagle_config", [EAGLE3_DEFAULT_CFG])
@pytest.mark.parametrize("mix_mode", [None, "sparse_replace", "uniform_layer_sample"])
def test_eagle_model_convert_save_and_restore(tmp_path, eagle_config, mix_mode):
    model_ref = get_tiny_llama(num_hidden_layers=8)

    config = deepcopy(eagle_config["config"])
    config["eagle_architecture_config"].update(
        {
            "draft_vocab_size": model_ref.config.vocab_size,
            "hidden_size": model_ref.config.hidden_size,
            # Shrink the eagle module so convert + save/restore serialization stay cheap.
            "intermediate_size": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "head_dim": 2,
        }
    )
    # torch.compile(max-autotune) is a GPU optimization; on CPU it only adds compile time.
    config["eagle_use_torch_compile"] = False
    config["eagle_mix_hidden_states"] = mix_mode is not None
    if mix_mode is not None:
        config["eagle_mix_hidden_states_mode"] = mix_mode

    mtsp.convert(model_ref, mode=[("eagle", config)])
    assert isinstance(model_ref, mtsp.plugins.HFEagleModel)

    model_ref.save_pretrained(tmp_path / "modelopt_model")
    assert os.path.exists(tmp_path / "modelopt_model/modelopt_state.pth")

    model_test = AutoModelForCausalLM.from_pretrained(tmp_path / "modelopt_model")
    assert isinstance(model_test, mtsp.plugins.HFEagleModel)
    tf_modelopt_state_and_output_tester(model_ref, model_test)


@pytest.mark.parametrize("eagle_config", [EAGLE3_DEFAULT_CFG])
@pytest.mark.parametrize("eagle_ttt_steps", [1, 2])
@pytest.mark.parametrize(
    "eagle_mix_hidden_states_mode", ["sparse_replace", "uniform_layer_sample", "unknown"]
)
def test_eagle_mix_hidden_states_backward(
    eagle_config, eagle_ttt_steps, eagle_mix_hidden_states_mode
):
    """Regression test for GitHub issue #1088.

    Verifies that the EAGLE training forward+backward pass does not crash with
    ``eagle_mix_hidden_states=True`` due to an in-place tensor modification
    breaking autograd.
    """
    model = get_tiny_llama(num_hidden_layers=8)

    config = deepcopy(eagle_config["config"])
    config["eagle_architecture_config"].update(
        {
            "draft_vocab_size": model.config.vocab_size,
            "hidden_size": model.config.hidden_size,
        }
    )
    config["eagle_mix_hidden_states"] = True
    config["eagle_mix_hidden_states_mode"] = (
        "sparse_replace"
        if eagle_mix_hidden_states_mode == "unknown"
        else eagle_mix_hidden_states_mode
    )
    config["eagle_ttt_steps"] = eagle_ttt_steps
    config["eagle_use_torch_compile"] = False

    mtsp.convert(model, mode=[("eagle", config)])
    model.train()

    input_ids = torch.randint(0, model.config.vocab_size, (2, 16))
    labels = input_ids.clone()

    if eagle_mix_hidden_states_mode == "unknown":
        # Module attributes can be reassigned after the config has been validated.
        model.eagle_mix_hidden_states_mode = "unknown"
        with pytest.raises(ValueError):
            model(input_ids=input_ids, labels=labels)
        return

    outputs = model(input_ids=input_ids, labels=labels)
    assert outputs.loss is not None
    outputs.loss.backward()

    eagle_grads = [p.grad for p in model.eagle_module.parameters() if p.grad is not None]
    assert len(eagle_grads) > 0, "Expected gradients to flow to eagle_module"


@pytest.mark.parametrize("shape", [(2, 7, 4), (7, 2, 4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_candidates", [1, 4])
def test_eagle_uniform_layer_sample_matches_stacked_history(shape, dtype, num_candidates):
    """Sampling preserves the original outputs, gradients, and RNG consumption in both layouts."""
    hidden_states_history = [
        torch.randn(shape, dtype=dtype, requires_grad=True) for _ in range(num_candidates)
    ]
    rng_state = torch.get_rng_state()
    stacked = torch.stack(hidden_states_history)
    selected_candidates = torch.randint(num_candidates, (1, *shape[:2], 1))
    expected = stacked.gather(0, selected_candidates.expand(1, *shape)).squeeze(0)
    expected_rng_state = torch.get_rng_state()

    torch.set_rng_state(rng_state)
    mixed = HFEagleModel._sample_uniform_hidden_state_history(hidden_states_history)
    assert torch.equal(torch.get_rng_state(), expected_rng_state)
    torch.testing.assert_close(mixed, expected, rtol=0, atol=0)

    grad = torch.randn_like(mixed)
    expected_grads = torch.autograd.grad(expected, hidden_states_history, grad)
    actual_grads = torch.autograd.grad(mixed, hidden_states_history, grad)
    for actual, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


BASE_HIDDEN = 32  # get_tiny_llama's hidden_size
BASE_VOCAB = 32  # get_tiny_llama's vocab_size


def _tiny_gemma3():
    config = Gemma3TextConfig(
        hidden_size=BASE_HIDDEN,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=8,
        vocab_size=BASE_VOCAB,
        pad_token_id=0,
    )
    return Gemma3ForCausalLM(config)


def _eagle_with_width(width, model=None, **arch_config):
    """A tiny model (default: Llama) as EAGLE-3, with the draft at ``width`` (None: unset)."""
    model = get_tiny_llama(num_hidden_layers=8) if model is None else model
    config = deepcopy(EAGLE3_DEFAULT_CFG["config"])
    config["eagle_architecture_config"].update(
        intermediate_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8
    )
    if width is not None:
        config["eagle_architecture_config"].update(hidden_size=width, has_lm_head=True)
    config["eagle_architecture_config"].update(arch_config)
    config["eagle_use_torch_compile"] = False
    mtsp.convert(model, mode=[("eagle", config)])
    return model


class TestEagleDraftWidth:
    """An EAGLE-3 draft may run at a width other than the target's."""

    def test_equal_width_is_unchanged(self, tmp_path):
        model = _eagle_with_width(BASE_HIDDEN)
        assert isinstance(model.eagle_module.input_adapter, torch.nn.Identity)
        assert mto.modelopt_state(model)["modelopt_state_dict"][-1][1]["metadata"] == {}
        model.get_exporter().export(tmp_path)
        with open(tmp_path / "config.json") as f:
            assert "target_hidden_size" not in json.load(f)

    def test_export_folds_the_adapter_into_the_embedding(self, tmp_path):
        width = BASE_HIDDEN // 2
        model = _eagle_with_width(width)
        adapter = model.eagle_module.input_adapter.weight
        model.get_exporter().export(tmp_path)
        with open(tmp_path / "config.json") as f:
            cfg = json.load(f)
        assert (cfg["hidden_size"], cfg["target_hidden_size"]) == (width, BASE_HIDDEN)
        sd = load_file(str(tmp_path / "model.safetensors"))
        assert "input_adapter.weight" not in sd
        assert sd["fc.weight"].shape == (width, 3 * BASE_HIDDEN)
        embedding = model.get_input_embeddings().weight
        expected = (embedding.float() @ adapter.float().T).to(embedding.dtype)
        assert torch.equal(sd["embed_tokens.weight"], expected.cpu())
        # A large vocabulary is folded in chunks of rows.
        chunked = EagleExporter._fold_input_adapter(
            model.get_input_embeddings(), model.eagle_module.input_adapter, chunk_rows=3
        )
        assert torch.equal(chunked, expected)

    def test_export_folds_the_scaled_embedding(self, tmp_path):
        # Gemma 3 multiplies the embedding by sqrt(hidden_size) in the module's forward.
        model = _eagle_with_width(BASE_HIDDEN // 2, model=_tiny_gemma3())
        table = model.get_input_embeddings()(torch.arange(BASE_VOCAB))
        assert not torch.allclose(table, model.get_input_embeddings().weight)
        adapter = model.eagle_module.input_adapter.weight
        expected = (table.float() @ adapter.float().T).to(table.dtype)
        model.get_exporter().export(tmp_path)
        sd = load_file(str(tmp_path / "model.safetensors"))
        assert torch.equal(sd["embed_tokens.weight"], expected.cpu())

    def test_quantized_export_folds_the_unquantized_adapter(self, tmp_path):
        # The adapter in another format than the rest would make the config mixed-precision.
        quant_cfg = deepcopy(mtq.FP8_DEFAULT_CFG)
        quant_cfg["quant_cfg"] += [
            {
                "quantizer_name": "*input_adapter.weight_quantizer",
                "cfg": {"num_bits": 8, "axis": 0},
            },
            {"quantizer_name": "*input_adapter.input_quantizer", "enable": False},
        ]
        model = _eagle_with_width(BASE_HIDDEN // 2).float()
        embedding = model.get_input_embeddings().weight
        adapter = model.eagle_module.input_adapter.weight
        expected = (embedding @ adapter.T).to(torch.float16)
        mtq.quantize(model, quant_cfg, forward_loop=None)
        model.get_exporter().export(tmp_path, dtype=torch.float16)
        sd = load_file(str(tmp_path / "model.safetensors"))
        assert not any(key.startswith("input_adapter.") for key in sd)
        assert torch.equal(sd["embed_tokens.weight"], expected.cpu())
        for name in ("config.json", "hf_quant_config.json"):
            with open(tmp_path / name) as f:
                assert "input_adapter" not in f.read(), name
        with open(tmp_path / "hf_quant_config.json") as f:
            quantization = json.load(f)["quantization"]
        assert quantization["quant_algo"] == "FP8"
        # The metadata names the shipped draft's modules, not the training model's or verifier's.
        assert sorted(quantization["exclude_modules"]) == ["embed_tokens", "lm_head"]

    def test_verifier_only_quantization_exports_a_dense_draft(self, tmp_path):
        quant_cfg = deepcopy(mtq.FP8_DEFAULT_CFG)
        quant_cfg["quant_cfg"].append({"quantizer_name": "*eagle_module*", "enable": False})
        model = _eagle_with_width(BASE_HIDDEN // 2)
        mtq.quantize(model, quant_cfg, forward_loop=None)
        # Left by an earlier export of a quantized draft to the same directory.
        (tmp_path / "hf_quant_config.json").write_text("{}")
        model.get_exporter().export(tmp_path)
        assert not (tmp_path / "hf_quant_config.json").exists()
        with open(tmp_path / "config.json") as f:
            assert "quantization_config" not in json.load(f)
        sd = load_file(str(tmp_path / "model.safetensors"))
        assert not any(key.endswith("_scale") for key in sd)

    def test_quant_config_follows_a_custom_backends_converter(self, tmp_path):
        def convert(model):
            # A converter may turn a quantizer into a built-in one or disable it.
            for name, module in model.named_modules():
                if isinstance(module, TensorQuantizer) and module.backend == "toy_eagle":
                    module.backend = None
                    if ".fc." in name:
                        module.disable()

        quant_cfg = deepcopy(mtq.FP8_DEFAULT_CFG)
        for entry in quant_cfg["quant_cfg"]:
            if entry["quantizer_name"] in ("*weight_quantizer", "*input_quantizer"):
                entry["cfg"]["backend"] = "toy_eagle"
        register_quant_backend("toy_eagle", lambda inputs, q: inputs, export_converter=convert)
        try:
            model = _eagle_with_width(BASE_HIDDEN // 2)
            mtq.quantize(model, quant_cfg, forward_loop=None)
            model.get_exporter().export(tmp_path)
        finally:
            unregister_quant_backend("toy_eagle")
        with open(tmp_path / "hf_quant_config.json") as f:
            quantization = json.load(f)["quantization"]
        assert quantization["quant_algo"] == "FP8"
        assert quantization["exclude_modules"] == ["embed_tokens", "fc", "lm_head"]
        assert "fc.weight_scale" not in load_file(str(tmp_path / "model.safetensors"))

    def test_a_converter_that_replaces_quantizers_leaves_the_adapter_out(self, tmp_path):
        def convert(model):
            # Replaces disabled quantizers too, with enabled ones.
            for module in model.modules():
                quantizer = getattr(module, "weight_quantizer", None)
                if isinstance(quantizer, TensorQuantizer) and quantizer.backend == "toy_eagle":
                    module.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=8))
                    module.weight_quantizer.amax = module.weight.detach().abs().amax().float()

        # The verifier and the adapter use the backend; the rest of the draft is dense.
        toy = {"num_bits": 8, "axis": None, "backend": "toy_eagle"}
        quant_cfg = {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {"quantizer_name": "model.layers.*weight_quantizer", "cfg": toy},
                {"quantizer_name": "*input_adapter.weight_quantizer", "cfg": toy},
            ]
        }
        register_quant_backend("toy_eagle", lambda inputs, q: inputs, export_converter=convert)
        try:
            model = _eagle_with_width(BASE_HIDDEN // 2)
            mtq.quantize(model, quant_cfg, forward_loop=None)
            adapter = model.eagle_module.input_adapter
            weight = adapter.weight.detach().clone()
            model.get_exporter().export(tmp_path)
        finally:
            unregister_quant_backend("toy_eagle")
        with open(tmp_path / "config.json") as f:
            assert "quantization_config" not in json.load(f)
        # Neither converted nor packed.
        assert model.eagle_module.input_adapter is adapter
        assert adapter.weight_quantizer.backend == "toy_eagle"
        assert torch.equal(adapter.weight, weight)

    def test_export_rejects_a_compressed_adapter(self, tmp_path):
        model = _eagle_with_width(BASE_HIDDEN // 2)
        mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop=None)
        mtq.compress(model)
        with pytest.raises(ValueError, match="compressed"):
            model.get_exporter().export(tmp_path)

    def test_adapter_trains_with_a_compressed_vocabulary(self):
        model = _eagle_with_width(
            BASE_HIDDEN // 2, has_lm_head=False, draft_vocab_size=BASE_VOCAB // 2
        )
        model.train()
        input_ids = torch.randint(0, BASE_VOCAB, (2, 16))
        model(input_ids=input_ids, labels=input_ids).loss.backward()
        grad = model.eagle_module.input_adapter.weight.grad
        assert grad is not None and grad.abs().sum() > 0

    @pytest.mark.parametrize("method", ["smoothquant", "svdquant"])
    def test_calibrated_export_folds_the_dense_adapter(self, tmp_path, method):
        # SmoothQuant moves a per-channel scale from the adapter's weight to its input; SVDQuant
        # also moves a low-rank part of the weight to a separate branch.
        if method == "smoothquant":
            quant_cfg = mtq.INT8_SMOOTHQUANT_CFG
        else:
            quant_cfg = get_awq_config(block_size=8)
            quant_cfg["algorithm"] = {"method": "svdquant", "lowrank": 8}
            # Only the adapter: the export doesn't write SVDQuant's low-rank factors of other layers.
            for entry in quant_cfg["quant_cfg"]:
                if entry["quantizer_name"] in ("*weight_quantizer", "*input_quantizer"):
                    entry["quantizer_name"] = "*input_adapter." + entry["quantizer_name"][1:]
        model = _eagle_with_width(BASE_HIDDEN // 2)
        embedding = model.get_input_embeddings().weight
        adapter = model.eagle_module.input_adapter.weight
        expected = (embedding.float() @ adapter.float().T).to(embedding.dtype)
        input_ids = torch.randint(0, model.config.vocab_size, (2, 16))
        model.train()
        mtq.quantize(
            model, quant_cfg, forward_loop=lambda m: m(input_ids=input_ids, labels=input_ids)
        )
        quantizers = model.eagle_module.input_adapter
        assert quantizers.input_quantizer.pre_quant_scale is not None
        if method == "svdquant":
            assert quantizers.weight_quantizer.svdquant_lora_a is not None
            assert not model.eagle_module.fc.weight_quantizer.is_enabled
        model.get_exporter().export(tmp_path)
        sd = load_file(str(tmp_path / "model.safetensors"))
        # What calibration moved is stored rounded, so allow rounding error; a fold that drops
        # it is off by far more.
        error = (sd["embed_tokens.weight"].float() - expected.float().cpu()).norm()
        assert error / expected.float().norm() < 1e-2

    @pytest.mark.parametrize(
        ("width", "arch_config"),
        [
            (BASE_HIDDEN // 2, {"has_lm_head": False}),
            (-1, {}),
            (16.5, {}),
            (float(BASE_HIDDEN), {}),
            (0, {}),
            (True, {}),
            (False, {}),
        ],
    )
    def test_rejects_an_unsupported_width(self, width, arch_config):
        model = get_tiny_llama(num_hidden_layers=8)
        config = deepcopy(EAGLE3_DEFAULT_CFG["config"])
        config["eagle_architecture_config"].update(hidden_size=width, has_lm_head=True)
        config["eagle_architecture_config"].update(arch_config)
        with pytest.raises(ValueError, match=r"differs from the base|must be a positive integer"):
            mtsp.convert(model, mode=[("eagle", config)])
        # Rejected before conversion, so the model is unchanged.
        assert not hasattr(model, "eagle_module")
        assert all(p.requires_grad for p in model.parameters())

    def test_save_and_restore(self, tmp_path):
        mto.enable_huggingface_checkpointing()
        model_ref = _eagle_with_width(BASE_HIDDEN // 2)
        model_ref.save_pretrained(tmp_path / "modelopt_model")
        model_test = AutoModelForCausalLM.from_pretrained(tmp_path / "modelopt_model")
        ref_sd = model_ref.eagle_module.state_dict()
        test_sd = model_test.eagle_module.state_dict()
        assert "input_adapter.weight" in test_sd
        for name, tensor in ref_sd.items():
            assert torch.equal(tensor, test_sd[name]), name
        tf_modelopt_state_and_output_tester(model_ref, model_test)

    def test_restore_ignores_a_stale_width_in_older_checkpoints(self, tmp_path):
        # Before this change, hidden_size was ignored and the draft ran at the base width.
        mto.enable_huggingface_checkpointing()
        model_ref = _eagle_with_width(None)
        model_ref.save_pretrained(tmp_path)
        state_path = tmp_path / "modelopt_state.pth"
        state = mto.load_modelopt_state(state_path, weights_only=True)
        mode_state = state["modelopt_state_dict"][-1][1]
        assert mode_state["metadata"] == {}
        mode_state["config"]["eagle_architecture_config"]["hidden_size"] = BASE_HIDDEN // 2
        torch.save(state, state_path)
        model_test = AutoModelForCausalLM.from_pretrained(tmp_path)
        assert model_test.eagle_config.hidden_size == BASE_HIDDEN
        assert isinstance(model_test.eagle_module.input_adapter, torch.nn.Identity)
        test_sd = model_test.eagle_module.state_dict()
        for name, tensor in model_ref.eagle_module.state_dict().items():
            assert torch.equal(tensor, test_sd[name]), name
