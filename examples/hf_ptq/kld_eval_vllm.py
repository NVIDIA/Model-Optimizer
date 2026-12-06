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

"""Conditional top-k KL between a base checkpoint and its quantized checkpoint, both run in vLLM.

It scores a unified checkpoint that ``hf_ptq.py`` exported against the checkpoint it was
quantized from, with the prompts, ``--kld_*`` options and score of ``kld_eval.py``::

    python kld_eval_vllm.py --base_ckpt_path <base> --quantized_ckpt_path <export>
    # ... Conditional top-k KL: <score> nats

The base checkpoint writes greedy continuations, then reads each prompt and continuation back
without generating and keeps its top-k log-probabilities at evenly spaced positions. The
quantized checkpoint reads the same tokens and returns its log-probabilities of those top-k
tokens, with the kernels and KV cache vLLM serves it with. Each checkpoint runs in its own
process, so the first frees its GPUs before the second loads.
"""

import argparse
import importlib.metadata
import json
import multiprocessing
import os
import traceback
import warnings

import kld_eval
import numpy as np
import torch
from packaging.version import Version
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from transformers.utils import cached_file

# 0.32 is the first release that scores caller-chosen token ids per prompt row.
MIN_VLLM_VERSION = Version("0.32")


class KVScales:
    """vLLM worker extension that reads back the KV-cache scales the attention layers use."""

    def kv_scales(self):
        model = self.model_runner.get_model()
        return [
            (float(m._k_scale_float), float(m._v_scale_float))
            for m in model.modules()
            if hasattr(m, "_k_scale_float")
        ]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base_ckpt_path", required=True, help="Unquantized checkpoint.")
    parser.add_argument(
        "--quantized_ckpt_path",
        required=True,
        help="Unified checkpoint that hf_ptq.py exported from the base checkpoint.",
    )
    kld_eval.add_options(parser.add_argument_group("KLD evaluation"))
    vllm = parser.add_argument_group("vLLM")
    vllm.add_argument(
        "--tensor_parallel_size", type=int, default=1, help="GPUs each checkpoint runs on."
    )
    vllm.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Run the checkpoints' own model and tokenizer code.",
    )
    args = parser.parse_args(argv)
    kld_eval.check_options(args, parser)
    if args.tensor_parallel_size < 1:
        parser.error("--tensor_parallel_size must be positive.")
    return args


def main(args):
    try:
        version = Version(importlib.metadata.version("vllm"))
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version is None or version.release < MIN_VLLM_VERSION.release:
        raise RuntimeError(
            f"kld_eval_vllm.py needs vLLM {MIN_VLLM_VERSION} or later, not {version}."
        )

    prompts, max_model_len = load_prompts(args)
    eos = eos_token_ids(args.base_ckpt_path, args.trust_remote_code)
    reference = list(_in_process(_reference, args, prompts, eos, max_model_len))
    requests = [
        (p + c, len(p) - 1, positions, ids) for p, (c, positions, ids, _) in zip(prompts, reference)
    ]
    # Each prompt's scores become its KL as they arrive, so they are never all held at once.
    total = sum(
        kld_eval.conditional_kl(torch.from_numpy(log_p), torch.from_numpy(log_q)).item()
        for (_, _, _, log_p), log_q in zip(
            reference, _in_process(_score, args, requests, max_model_len), strict=True
        )
    )
    print(f"Conditional top-k KL: {kld_eval.check_finite(total / len(prompts)):.6f} nats")


def load_prompts(args):
    """The base checkpoint's prompts, and the context vLLM needs for them.

    Refuses a quantized checkpoint whose tokenizer would read the prompts differently.
    """
    paths = [args.base_ckpt_path, args.quantized_ckpt_path]
    limits = [
        kld_eval.max_context(
            AutoConfig.from_pretrained(p, trust_remote_code=args.trust_remote_code)
        )
        for p in paths
    ]
    limit = min((n for n in limits if n), default=None)
    # A scoring pass reads prompt and continuation, then generates one token: keep it a position.
    room = None if limit is None else limit - 1
    tokenized = []
    for path in paths:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=args.trust_remote_code)
        prompts = kld_eval.load_prompts(
            tokenizer, args.kld_dataset, args.kld_num_examples, args.kld_max_new_tokens, room
        )
        tokenized.append((tokenizer.get_vocab(), prompts))
    if tokenized[0] != tokenized[1]:
        raise ValueError(
            "The quantized checkpoint's tokenizer differs from the base checkpoint's: "
            "another vocabulary, or other prompt token ids."
        )
    prompts = tokenized[0][1]
    return prompts, max(map(len, prompts)) + args.kld_max_new_tokens + 1


def eos_token_ids(path, trust_remote_code):
    """The tokens that end a continuation: the EOS ids of the checkpoint's generation config."""
    try:
        config = GenerationConfig.from_pretrained(path)
    except OSError:  # no generation_config.json; transformers derives one from config.json
        model_config = AutoConfig.from_pretrained(path, trust_remote_code=trust_remote_code)
        config = GenerationConfig.from_model_config(model_config)
    eos = config.eos_token_id
    return [] if eos is None else [eos] if isinstance(eos, int) else list(eos)


def declared_kv_cache(path):
    """The KV-cache quantization a checkpoint declares, such as ``FP8``, or None.

    Read where vLLM reads it: config.json's ``quantization_config``, then hf_quant_config.json.
    """
    with open(cached_file(path, "config.json")) as f:
        quantization = json.load(f).get("quantization_config") or {}
    scheme = quantization.get("kv_cache_scheme") or quantization.get("kv_cache_quant_algo")
    if isinstance(scheme, dict):
        kind, bits = scheme.get("type"), scheme.get("num_bits")
        return "FP8" if (kind, bits) == ("float", 8) else f"{kind}{bits}"
    if scheme or quantization:
        return scheme or None
    hf_quant_config = cached_file(
        path, "hf_quant_config.json", _raise_exceptions_for_missing_entries=False
    )
    if hf_quant_config is None:
        return None
    with open(hf_quant_config) as f:
        return json.load(f).get("quantization", {}).get("kv_cache_quant_algo")


def top_k_rows(prompt_logprobs, rows, k):
    """Token ids and log-probabilities of the top ``k`` tokens at prompt rows ``rows``.

    ``prompt_logprobs`` is vLLM's ``FlatLogprobs``: each row holds the prompt token, then the
    top-k tokens in rank order.
    """
    ids = np.empty((len(rows), k), np.int32)
    values = np.empty((len(rows), k), np.float32)
    for i, row in enumerate(rows):
        start, end = prompt_logprobs.start_indices[row] + 1, prompt_logprobs.end_indices[row]
        if end - start != k:
            raise RuntimeError(
                f"vLLM returned {end - start} log-probabilities at row {row}, not {k}."
            )
        ids[i] = prompt_logprobs.token_ids[start:end]
        values[i] = prompt_logprobs.logprobs[start:end]
    return ids, values


def token_id_rows(length, positions, ids):
    """``prompt_logprob_token_ids`` for a continuation: ``ids`` at ``positions``, -1 elsewhere."""
    rows = np.full((length, ids.shape[1]), -1, np.int32)
    rows[positions] = ids
    return rows


def _reference(args, prompts, eos, max_model_len):
    """Base checkpoint: continuations, positions, top-k ids and renormalized log-probabilities."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    llm = _load(args, args.base_ckpt_path, max_model_len)
    # Plain greedy that stops only at the generation config's EOS ids, as transformers does;
    # vLLM would otherwise also stop at the tokenizer's EOS.
    greedy = SamplingParams(
        temperature=0.0,
        max_tokens=args.kld_max_new_tokens,
        ignore_eos=True,
        stop_token_ids=eos,
        detokenize=False,
    )
    continuations = []
    for out in llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], greedy):
        completion = out.outputs[0]
        tokens = list(completion.token_ids)
        # The continuation keeps its EOS token, which is scored like any other.
        if completion.finish_reason == "stop" and tokens[-1] not in eos:
            raise RuntimeError(f"vLLM stopped on {completion.stop_reason!r}, not an EOS token.")
        continuations.append(tokens)

    k = _top_k(args, llm)
    top_k = SamplingParams(max_tokens=1, prompt_logprobs=k, flat_logprobs=True, detokenize=False)
    sequences = [p + c for p, c in zip(prompts, continuations)]
    outputs = _generate(llm, sequences, lambda i: top_k, _has_prompt_logprobs)
    for prompt, continuation, out in zip(prompts, continuations, outputs):
        positions = kld_eval.spaced_positions(len(continuation), args.kld_score_tokens)
        # Prompt row j predicts token j, so continuation token p is row len(prompt) + p.
        ids, values = top_k_rows(out.prompt_logprobs, [len(prompt) + p for p in positions], k)
        log_p = torch.log_softmax(torch.from_numpy(values), dim=-1).numpy()
        yield continuation, positions, ids, log_p


def _score(args, requests, max_model_len):
    """Quantized checkpoint: its log-probabilities of the reference's top-k ids."""
    from vllm import SamplingParams

    llm = _load(
        args, args.quantized_ckpt_path, max_model_len, worker_extension_cls="kld_eval_vllm.KVScales"
    )
    _report_kv_cache(llm, args.quantized_ckpt_path)

    def params(i):
        tokens, start, positions, ids = requests[i]
        # Row r of a prompt that starts at row len(prompt) - 1 predicts continuation token r.
        return SamplingParams(
            max_tokens=1,
            prompt_logprob_token_ids=token_id_rows(len(tokens) - 1 - start, positions, ids),
            prompt_logprob_start=start,
            detokenize=False,
        )

    sequences = [tokens for tokens, *_ in requests]
    outputs = _generate(llm, sequences, params, _has_token_id_logprobs)
    for (_, _, positions, _), out in zip(requests, outputs):
        yield np.asarray(out.prompt_token_id_logprobs, np.float32)[positions]


def _load(args, path, max_model_len, **kwargs):
    # prompt_logprob_token_ids needs the V2 model runner, which older releases do not default to.
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
    from vllm import LLM

    return LLM(
        model=path,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=args.trust_remote_code,
        max_model_len=max_model_len,
        max_logprobs=args.kld_top_k,
        max_num_seqs=args.kld_generation_batch_size,
        seed=args.kld_seed,
        # Some releases default to all of the GPU, but the KV-cache sizing does not count the
        # token ids and log-probabilities a scoring pass holds for each scheduled request.
        gpu_memory_utilization=0.9,
        **kwargs,
    )


def _top_k(args, llm):
    return min(args.kld_top_k, llm.llm_engine.vllm_config.model_config.get_vocab_size())


def _generate(llm, sequences, params, complete):
    """Scoring passes over ``sequences``, a batch at a time to bound the host memory they take.

    ``params(i)`` builds the sampling parameters of sequence ``i``, so only a batch's exist at once.
    """
    from vllm.inputs import TokensPrompt

    batch = llm.llm_engine.vllm_config.scheduler_config.max_num_seqs
    for start in range(0, len(sequences), batch):
        prompts = [TokensPrompt(prompt_token_ids=s) for s in sequences[start : start + batch]]
        batch_params = [params(start + i) for i in range(len(prompts))]
        outputs = llm.generate(prompts, batch_params)
        for i, out in enumerate(outputs):
            if not complete(out):
                # vLLM drops the prompt log-probabilities of a request it preempted; rerun it alone.
                (out,) = llm.generate([prompts[i]], batch_params[i])
                if not complete(out):
                    raise RuntimeError(
                        f"vLLM returned no prompt log-probabilities for {start + i}."
                    )
            yield out
        # Release this batch before the next one is built, so two never exist at once.
        del prompts, batch_params, outputs, out


def _has_prompt_logprobs(out):
    return out.prompt_logprobs is not None and len(out.prompt_logprobs) == len(out.prompt_token_ids)


def _has_token_id_logprobs(out):
    return getattr(out, "prompt_token_id_logprobs", None) is not None


def _report_kv_cache(llm, path):
    declared = declared_kv_cache(path)
    config = llm.llm_engine.vllm_config
    used = config.cache_config.cache_dtype
    if used == "auto":  # the model's own dtype
        used = str(config.model_config.dtype).removeprefix("torch.")
    unquantized = used in ("bfloat16", "float16", "float32")
    if not unquantized:
        # Reported, not judged: unit scales are often intended, since the exporter raises FP8
        # scales below 1.0 to 1.0 and the *_cast formats use a constant range.
        scales = [s for worker in llm.collective_rpc("kv_scales") for pair in worker for s in pair]
        if scales:
            used += f" with K/V scales from {min(scales):g} to {max(scales):g}"
    print(
        f"KV cache: the quantized checkpoint declares {declared or 'no quantization'}; vLLM uses {used}."
    )
    if declared is not None and unquantized:
        warnings.warn(
            f"vLLM does not apply the checkpoint's {declared} KV-cache quantization, "
            "so the score leaves it out."
        )


def _in_process(target, *args):
    """Run the generator ``target(*args)`` in a fresh process and yield what it yields.

    vLLM frees GPU memory reliably only when its process exits. Items come back one at a time,
    so no single message carries the whole reference.
    """
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_run, args=(send, target, args))
    process.start()
    send.close()
    try:
        while True:
            kind, value = receive.recv()
            if kind == "done":
                return
            if kind == "error":
                raise RuntimeError(f"{target.__name__} failed:\n{value}")
            yield value
    except EOFError:
        process.join()  # for its exit code
        raise RuntimeError(
            f"{target.__name__} exited with code {process.exitcode} before finishing."
        ) from None
    except BaseException:
        # Also when the caller stops reading or is interrupted: a child left sending would block.
        process.kill()
        raise
    finally:
        try:
            # After its last item the child only tears down; do not wait on that indefinitely.
            process.join(timeout=60)
        finally:
            if process.is_alive():
                process.kill()
                process.join()


def _run(send, target, args):
    try:
        for item in target(*args):
            send.send(("item", item))
        send.send(("done", None))
    except BaseException:
        send.send(("error", traceback.format_exc()))
    finally:
        send.close()


if __name__ == "__main__":
    main(parse_args())
