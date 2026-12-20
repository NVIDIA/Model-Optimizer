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

"""An MTP head that the model's forward skips is calibrated, and only while calibrating."""

import copy
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

import modelopt.torch.quantization as mtq
from modelopt.torch.models import hf
from modelopt.torch.models.mtp_calibration import install_mtp_calibration_forward
from modelopt.torch.quantization.utils.calib_utils import GPTQHelper

VOCAB, HIDDEN, NUM_EXPERTS = 32, 16, 2


class _MTPHead(nn.Module):
    def __init__(self, experts=None):
        super().__init__()
        self.eh_proj = nn.Linear(2 * HIDDEN, HIDDEN)
        self.experts = experts  # fused MoE experts; every token goes to all of them

    def forward(self, input_ids, hidden_states, embed_tokens, attention_mask=None):
        if attention_mask is not None:  # padded positions contribute nothing
            hidden_states = hidden_states * attention_mask[..., None]
        next_ids = F.pad(input_ids[:, 1:], (0, 1))
        out = self.eh_proj(torch.cat([embed_tokens(next_ids), hidden_states], dim=-1))
        if self.experts is None:
            return out
        tokens = out.flatten(0, 1)
        index = torch.arange(NUM_EXPERTS).expand(len(tokens), NUM_EXPERTS)
        return self.experts(tokens, index, torch.full(index.shape, 1 / NUM_EXPERTS))


class _Decoder(nn.Module):
    def __init__(self, experts=None):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layer = nn.Linear(HIDDEN, HIDDEN)
        self.mtp = _MTPHead(experts)
        self.mtp_calls = 0

    def get_mtp_hidden_states(self, input_ids, hidden_states, attention_mask=None):
        self.mtp_calls += 1
        return self.mtp(input_ids, hidden_states, self.embed_tokens, attention_mask)

    def forward(self, inputs_embeds, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.layer(inputs_embeds))


class _Model(nn.Module):
    """A multimodal-style wrapper: the decoder gets embeddings only, and the MTP head runs on request."""

    def __init__(self, experts=None):
        super().__init__()
        self.model = _Decoder(experts)
        self.lm_head = nn.Linear(HIDDEN, VOCAB)

    def forward(self, input_ids, attention_mask=None, run_mtp=False):
        out = self.model(self.model.embed_tokens(input_ids), attention_mask=attention_mask)
        if run_mtp:
            self.model.get_mtp_hidden_states(input_ids, out.last_hidden_state, attention_mask)
        return self.lm_head(out.last_hidden_state)


class _TokenDecoder(_Decoder):
    def forward(self, input_ids, attention_mask=None):
        return super().forward(self.embed_tokens(input_ids), attention_mask)


class _TokenModel(_Model):
    """A text-only wrapper: the decoder gets the token ids."""

    def __init__(self):
        super().__init__()
        self.model = _TokenDecoder()

    def forward(self, input_ids, attention_mask=None):
        return self.lm_head(self.model(input_ids, attention_mask).last_hidden_state)


def _mtp_int8_cfg():
    cfg = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    # the default exclusions disable every '*mtp.*' quantizer; a recipe that quantizes the head re-enables it
    cfg["quant_cfg"].append({"quantizer_name": "*mtp.*", "enable": True})
    return cfg


def _calibrate(prepare=True, forward_loop=None, on_model=None, model_cls=_Model):
    torch.manual_seed(0)
    model = model_cls()
    if prepare:
        hf.prepare_model_for_calibration(model)
        hf.prepare_model_for_calibration(model)  # idempotent: still one MTP forward per batch
    if on_model is not None:
        on_model(model)
    if forward_loop is None:
        data = [torch.randint(0, VOCAB, (2, 8)) for _ in range(2)]

        def forward_loop(m):
            for ids in data:
                m(ids)

    return mtq.quantize(model, _mtp_int8_cfg(), forward_loop)


@pytest.mark.parametrize("prepare", [True, False])
def test_skipped_mtp_head_is_calibrated(prepare):
    model = _calibrate(prepare)
    assert (model.model.mtp.eh_proj.input_quantizer.amax is not None) == prepare
    assert model.model.mtp_calls == (2 if prepare else 0)  # one per calibration batch

    model(torch.randint(0, VOCAB, (2, 8)))  # outside calibration the head stays skipped
    assert model.model.mtp_calls == (2 if prepare else 0)


@pytest.mark.parametrize("as_kwargs", [False, True])
def test_mtp_head_gets_the_token_ids_and_mask_of_the_model_call(as_kwargs):
    ids = torch.randint(0, VOCAB, (2, 8))
    mask = torch.ones_like(ids)
    mask[0, -3:] = 0  # a padded row
    seen = []

    def watch_head(model):
        model.model.mtp.register_forward_pre_hook(lambda _m, args: seen.append(args))

    def forward_loop(model):
        model(input_ids=ids, attention_mask=mask) if as_kwargs else model(ids, mask)

    _calibrate(forward_loop=forward_loop, on_model=watch_head)
    assert len(seen) == 1
    seen_ids, _, _, seen_mask = seen[0]
    assert torch.equal(seen_ids, ids)
    assert seen_mask is not None
    assert torch.equal(seen_mask, mask)


@pytest.mark.parametrize("through_the_head", [True, False])
def test_a_call_that_runs_the_head_itself_runs_it_once(through_the_head):
    def run_a_child_of_the_head(model):
        decoder = model.model

        def get_mtp_hidden_states(input_ids, hidden_states, attention_mask=None):
            decoder.mtp_calls += 1
            next_ids = F.pad(input_ids[:, 1:], (0, 1))
            inputs = torch.cat([decoder.embed_tokens(next_ids), hidden_states], dim=-1)
            return decoder.mtp.eh_proj(inputs)  # the head's own forward never runs

        decoder.get_mtp_hidden_states = get_mtp_hidden_states

    data = [torch.randint(0, VOCAB, (2, 8)) for _ in range(2)]
    model = _calibrate(
        forward_loop=lambda m: [m(ids, run_mtp=True) for ids in data],
        on_model=None if through_the_head else run_a_child_of_the_head,
    )
    assert model.model.mtp.eh_proj.input_quantizer.amax is not None
    assert model.model.mtp_calls == 2  # one per calibration batch, the call's own


def test_a_child_that_the_head_shares_with_the_decoder_does_not_count_as_a_head_run():
    def tie_embeddings(model):
        # the head registers the decoder's embedding, which runs in every model call, as a child of its own
        model.model.mtp.embed_tokens = model.model.embed_tokens
        hf.prepare_model_for_calibration(model)

    model = _calibrate(prepare=False, on_model=tie_embeddings)
    assert model.model.mtp.eh_proj.input_quantizer.amax is not None
    assert model.model.mtp_calls == 2  # one per calibration batch


def test_nested_model_calls_keep_their_own_inputs():
    outer, inner = torch.randint(0, VOCAB, (2, 8)), torch.randint(0, VOCAB, (2, 8))
    seen = []

    def nest_a_call(model):
        model.model.mtp.register_forward_pre_hook(lambda _m, args: seen.append(args[0]))

        def call_the_model_again(_layer, _args, _output):
            if not nested:
                nested.append(True)
                model(inner)  # a second call while the first is still in its decoder

        nested = []
        model.model.layer.register_forward_hook(call_the_model_again)

    _calibrate(forward_loop=lambda m: m(outer), on_model=nest_a_call)
    assert [ids.data_ptr() for ids in seen] == [inner.data_ptr(), outer.data_ptr()]


def test_a_failed_calibration_leaves_the_head_skipped():
    ids = torch.randint(0, VOCAB, (2, 8))

    def failing_forward_loop(model):
        model(ids)
        raise RuntimeError("calibration data ran out")

    torch.manual_seed(0)
    model = _Model()
    hf.prepare_model_for_calibration(model)
    with pytest.raises(RuntimeError, match="calibration data ran out"):
        mtq.quantize(model, _mtp_int8_cfg(), failing_forward_loop)
    assert model.model.mtp_calls == 1
    # the failure may leave the head's quantizers collecting; an ordinary forward still skips the head
    model(ids)
    assert model.model.mtp_calls == 1


def test_another_models_calibration_leaves_the_head_skipped():
    ids = torch.randint(0, VOCAB, (2, 8))

    def failing_forward_loop(model):
        model(ids)
        raise RuntimeError("calibration data ran out")

    torch.manual_seed(0)
    failed = _Model()
    hf.prepare_model_for_calibration(failed)
    with pytest.raises(RuntimeError, match="calibration data ran out"):
        mtq.quantize(failed, _mtp_int8_cfg(), failing_forward_loop)
    failed.model.mtp.eh_proj.input_quantizer.enable_calib()  # collecting, whether or not the failure left it so
    assert failed.model.mtp_calls == 1

    def forward_loop(model):
        model(ids)
        failed(ids)  # an ordinary forward of another model while this one calibrates

    model = _calibrate(forward_loop=forward_loop)
    assert model.model.mtp_calls == 1
    assert failed.model.mtp_calls == 1


def test_a_calibration_of_the_heads_quantizers_alone_runs_the_head():
    """As KV-cache AutoQuantize calibrates a candidate: through a stand-in that holds only its quantizers."""
    ids = torch.randint(0, VOCAB, (2, 8))
    model = _calibrate(forward_loop=lambda m: None)  # quantized, with no calibration data
    quantizer = model.model.mtp.eh_proj.input_quantizer
    assert quantizer.amax is None
    assert model.model.mtp_calls == 0

    stand_in = nn.Module()
    stand_in.quantizers = nn.ModuleList([quantizer])
    mtq.calibrate(stand_in, algorithm="max", forward_loop=lambda _: model(ids))
    assert quantizer.amax is not None
    assert model.model.mtp_calls == 1


@pytest.mark.parametrize("model_cls", [_Model, _TokenModel])
@pytest.mark.parametrize("decoder_first", [True, False])
def test_a_decoder_installed_on_twice_runs_the_head_once_per_model_call(model_cls, decoder_first):
    """Installing on the decoder does not keep its wrapper from getting hooks, nor the reverse."""

    def install_on_both(model):
        for root in (model.model, model) if decoder_first else (model, model.model):
            assert install_mtp_calibration_forward(root)

    model = _calibrate(prepare=False, on_model=install_on_both, model_cls=model_cls)
    assert model.model.mtp.eh_proj.input_quantizer.amax is not None
    assert model.model.mtp_calls == 2  # one per calibration batch


def test_models_without_mtp_head_are_left_alone():
    model = nn.Sequential(nn.Linear(HIDDEN, HIDDEN))
    assert not install_mtp_calibration_forward(model)
    assert not model._forward_pre_hooks
    # a stand-in that is not a module at all, as some callers pass
    hf.prepare_model_for_calibration(SimpleNamespace(device=torch.device("cpu")))


def _weight_search(method, quantizer_name, monkeypatch, experts=None):
    """Run ``method`` with only ``quantizer_name`` on; return the model and how much MTP input it collected."""
    torch.manual_seed(0)
    model = _Model(experts)
    hf.prepare_model_for_calibration(model)
    gptq_batches = Counter()
    accumulate = GPTQHelper.accumulate

    def counting_accumulate(helper, inputs):
        gptq_batches[helper.name] += 1
        accumulate(helper, inputs)

    monkeypatch.setattr(GPTQHelper, "accumulate", counting_accumulate)
    cfg = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": quantizer_name, "cfg": {"num_bits": 8, "axis": 0}},
        ],
        # debug keeps the AWQ and local-Hessian statistics on the model
        "algorithm": {"method": method} if method == "gptq" else {"method": method, "debug": True},
    }
    data = [torch.randint(0, VOCAB, (2, 8)) for _ in range(2)]
    mtq.quantize(model, cfg, lambda m: [m(ids) for ids in data])
    if method == "gptq":
        collected = [n for name, n in gptq_batches.items() if ".mtp." in name]
    elif method == "local_hessian":
        collected = [acc.num_samples for acc in model._local_hessian_accumulators.values()]
    else:  # the search pass has only AWQ's patched forward to ask for the head
        awq_lite = model.model.mtp.eh_proj.awq_lite
        collected = [awq_lite.num_cache_steps, awq_lite.num_search_steps]
    return model, collected


def _assert_collected_only_while_calibrating(model, collected):
    assert collected
    assert all(n > 0 for n in collected)
    calls = model.model.mtp_calls
    model(torch.randint(0, VOCAB, (2, 8)))
    assert model.model.mtp_calls == calls


@pytest.mark.parametrize("method", ["awq_lite", "gptq", "local_hessian"])
def test_weight_searches_get_mtp_inputs_with_input_quantizers_off(method, monkeypatch):
    """With every activation quantizer off, only the weight search's input collector asks for the head."""
    model, collected = _weight_search(method, "*mtp.eh_proj.weight_quantizer", monkeypatch)
    _assert_collected_only_while_calibrating(model, collected)


@pytest.mark.parametrize("method", ["gptq", "local_hessian"])
def test_fused_expert_searches_get_mtp_inputs(method, monkeypatch):
    """Fused experts' collectors hook their (disabled) input quantizers instead of the experts module."""
    pytest.importorskip("modelopt.torch.quantization.plugins.huggingface")
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    config = Qwen3MoeConfig(
        hidden_size=HIDDEN,
        moe_intermediate_size=2 * HIDDEN,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=NUM_EXPERTS,
    )
    torch.manual_seed(0)
    experts = Qwen3MoeExperts(config)
    nn.init.normal_(experts.gate_up_proj, std=0.2)
    nn.init.normal_(experts.down_proj, std=0.2)
    model, collected = _weight_search(
        method, "*mtp.experts*weight_quantizer*", monkeypatch, experts
    )
    _assert_collected_only_while_calibrating(model, collected)


def test_installing_on_the_decoder_alone_calibrates_the_head():
    """The decoder is then both the module called and the one whose output the head reads."""

    def install_on_the_decoder(model):
        assert install_mtp_calibration_forward(model.model)

    model = _calibrate(
        prepare=False,
        forward_loop=lambda m: m.model(torch.randint(0, VOCAB, (2, 8))),
        on_model=install_on_the_decoder,
        model_cls=_TokenModel,
    )
    assert model.model.mtp_calls == 1
    assert model.model.mtp.eh_proj.input_quantizer.amax is not None


def _fsdp2_mtp_calibration_job(rank, size, prepare_first, reshard_after_forward, in_forward_rank):
    torch.manual_seed(0)
    model = _Model()
    if prepare_first:
        hf.prepare_model_for_calibration(model)
    # as fsdp2_wrap does: the head is a group of its own, and the root holds the embeddings the head reads
    mesh = init_device_mesh("cpu", (size,))
    fully_shard(model.model.mtp, mesh=mesh)
    fully_shard(model, mesh=mesh, reshard_after_forward=reshard_after_forward)
    if not prepare_first:
        hf.prepare_model_for_calibration(model)
    data = [torch.randint(0, VOCAB, (2, 8)) for _ in range(2)]
    # one rank's forward may run the head itself while the other ranks leave it to the hook
    run_mtp = rank == in_forward_rank

    def forward_loop(m):
        for ids in data:
            m(ids, run_mtp=run_mtp)

    model = mtq.quantize(model, _mtp_int8_cfg(), forward_loop)
    assert model.model.mtp_calls == 2
    assert model.model.mtp.eh_proj.input_quantizer.amax is not None
    # the head's run left the root as FSDP2 keeps it after a forward, and the next call runs as usual
    assert isinstance(model.model.embed_tokens.weight, DTensor) is reshard_after_forward
    model(data[0])
    assert model.model.mtp_calls == 2


@pytest.mark.parametrize("in_forward_rank", [None, 0])
@pytest.mark.parametrize("reshard_after_forward", [True, False])
@pytest.mark.parametrize("prepare_first", [True, False])
def test_mtp_head_is_calibrated_on_an_fsdp2_model(
    cpu_dist_workers, prepare_first, reshard_after_forward, in_forward_rank
):
    """The head runs before FSDP2 shards the root's parameters again, so it reads the embeddings as the call
    left them and changes no shard state, also when only one rank's forward ran the head itself."""
    cpu_dist_workers.run(
        _fsdp2_mtp_calibration_job, prepare_first, reshard_after_forward, in_forward_rank
    )
