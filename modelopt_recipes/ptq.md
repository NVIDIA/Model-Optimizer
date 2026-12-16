# PTQ Recipes & Schemes

This doc walks through the **PTQ quantization schemes** in two parts: the
model-agnostic recipes under [`general/ptq/`](general/ptq/) (the recommended
starting point for any model), and then the
[model-specific recipes](#model-specific-recipes) — per-`model_type` folders
under `model_type/` plus the checkpoint-mirror `models/<org>/<checkpoint>/`
tier — comparing each to its general baseline and explaining why it deviates.

---

## General recipes

The general recipes are model-agnostic. Each file name combines a
**formats + scope** (what gets quantized, and to what format) with a
**KV-cache mode**, optionally with an **algorithm** (calibration variant):

```text
<formats-scope>-<kv-mode>[-<algorithm>].yaml
            nvfp4_experts_only - kv_fp8_cast
```

Pick one model-body scheme + one KV-cache scheme; the shipped files are the
supported combinations.

---

### The shipped recipes

<details>
<summary>All 44 <code>general/ptq/</code> recipes (click to expand)</summary>

| Recipe | Model body | KV cache | Calibration |
|--------|-----------|----------|-------------|
| `fp8_default-kv_fp8` | FP8 W8A8, all linears | FP8 (calibrated) | max |
| `fp8_default-kv_fp8_cast` | FP8 W8A8, all linears | FP8 (constant amax) | max |
| `nvfp4_default-kv_fp8` | NVFP4 W4A4, all linears | FP8 (calibrated) | max |
| `nvfp4_default-kv_fp8_cast` | NVFP4 W4A4, all linears | FP8 (constant amax) | max |
| `nvfp4_act_headroom-kv_fp8_cast` | NVFP4 W4A4, all linears | FP8 (constant amax) | nvfp4_act_headroom |
| `nvfp4_default-kv_nvfp4_cast` | NVFP4 W4A4, all linears | NVFP4 (constant amax) | max |
| `nvfp4_default-kv_none-local_hessian` | NVFP4 W4A4 (static W), all linears | none | local Hessian + FP8 sweep |
| `nvfp4_default-kv_none-gptq` | NVFP4 W4A4 (static W), all linears | none | GPTQ (layerwise) |
| `nvfp4_mlp_only-kv_fp8` | NVFP4 W4A4, MLP + MoE experts | FP8 (calibrated) | max |
| `nvfp4_mlp_only-novit-kv_fp8` | NVFP4 W4A4, MLP + MoE experts (VL vision tower excluded) | FP8 (calibrated) | max |
| `nvfp4_mlp_only-kv_fp8_cast` | NVFP4 W4A4, MLP + MoE experts | FP8 (constant amax) | max |
| `nvfp4_mlp_only_mse-kv_fp8_cast` | NVFP4 W4A4, MLP + MoE experts | FP8 (constant amax) | MSE + FP8 sweep |
| `nvfp4_experts_only-kv_fp8` | NVFP4 W4A4, MoE experts only | FP8 (calibrated) | max |
| `nvfp4_experts_only-kv_fp8_cast` | NVFP4 W4A4, MoE experts only | FP8 (constant amax) | max |
| `nvfp4_experts_only-kv_fp8_layerwise` | NVFP4 W4A4, MoE experts only | FP8 (calibrated) | max, layerwise |
| `nvfp4_experts_only-kv_fp8_layerwise_offload` | NVFP4 W4A4, MoE experts only | FP8 (calibrated) | max, layerwise (non-mutating, for disk offload) |
| `nvfp4_experts_only-kv_fp8_layerwise_export` | NVFP4 W4A4, MoE experts only | FP8 (calibrated) | max, layerwise (exports each layer as it is calibrated) |
| `nvfp4_experts_only_mse-kv_fp8_cast` | NVFP4 W4A4, MoE experts only | FP8 (constant amax) | MSE + FP8 sweep |
| `nvfp4_experts_only_input_scale1-kv_fp8_cast` | NVFP4 W4A4, MoE experts only, expert `input_scale` pinned to 1.0 | FP8 (constant amax) | max (weights); expert activations uncalibrated |
| `nvfp4_omlp_only-kv_fp8` | NVFP4 W4A4, o_proj + MLP/MoE | FP8 (calibrated) | max |
| `nvfp4_omlp_only-kv_fp8_cast` | NVFP4 W4A4, o_proj + MLP/MoE | FP8 (constant amax) | max |
| `nvfp4_weight_only-kv_fp16` | NVFP4 W4A16, weights only | none (BF16/FP16) | max |
| `nvfp4_weight_only-kv_fp8_cast` | NVFP4 W4A16, weights only | FP8 (constant amax) | max |
| `int4_blockwise_weight_only` | INT4 W4A16, block 128, weights only | none | max |
| `nvfp4_mlp_weight_only` | NVFP4 W4A16 (block 32), MLP + MoE weights only | none | max |
| `mxfp4_mlp_weight_only` | MXFP4 W4A16, MLP + MoE weights only | none | none (no calibration) |
| `iq1_s` | IQ1_S W1A16, MLP + MoE weights only | none | GPTQ (layerwise), then imatrix for weights GPTQ left |
| `iq1_s_experts_only` | IQ1_S W1A16, MoE routed experts only | none | imatrix |
| `iq1_m` | IQ1_M W1A16 (1.75 bpw), MLP + MoE weights only | none | GPTQ (layerwise), then imatrix for weights GPTQ left |
| `iq1_m_experts_only` | IQ1_M W1A16 (1.75 bpw), MoE routed experts only | none | imatrix |
| `iq2_xxs` | IQ2_XXS W2A16 (2.06 bpw), MLP + MoE weights only | none | GPTQ (layerwise), then imatrix for weights GPTQ left |
| `iq2_xxs_experts_only` | IQ2_XXS W2A16 (2.06 bpw), MoE routed experts only | none | local Hessian |
| `iq2_xs` | IQ2_XS W2A16 (2.31 bpw), MLP + MoE weights only | none | GPTQ (layerwise), then imatrix for weights GPTQ left |
| `iq2_xs_experts_only` | IQ2_XS W2A16 (2.31 bpw), MoE routed experts only | none | local Hessian |
| `iq2_s` | IQ2_S W2A16 (2.56 bpw), MLP + MoE weights only | none | GPTQ (layerwise), then imatrix for weights GPTQ left |
| `iq2_s_experts_only` | IQ2_S W2A16 (2.56 bpw), MoE routed experts only | none | local Hessian |
| `q8_0` | Q8_0 W8A16 (8.5 bpw), eligible linears | none | none (no calibration) |
| `prq1_experts_only` | PRQ1 W1A16 (1.06 bpw), MoE routed experts only | none | none (no calibration) |
| `prq2_experts_only` | PRQ2 W2A16 (2.06 bpw), MoE routed experts only | none | none (no calibration) |
| `prq3_experts_only` | PRQ3 W3A16 (3.06 bpw), MoE routed experts only | none | none (no calibration) |
| `gdn_prefill_fp8_dynamic` | Experimental GDN prefill per-row FP8 operand QDQ at eight real GEMMs | none | none (dynamic scales; training emulation only) |
| `gdn_prefill_nvfp4_dynamic` | Experimental GDN prefill NVFP4 operand QDQ with chunk/head-local global scales | none | none (dynamic scales; training emulation only) |
| `linear_attention_state_nvfp4_dynamic` | GDN/KDA state NVFP4, request/head-local global scale and block16 E4M3 scales; weights unchanged | none | none (dynamic scales; requires vLLM and a prefix/decode phase context) |
| `linear_attention_state_nvfp4_dynamic_kimi_k3` | Kimi-K3 and Kimi-Linear KDA state NVFP4 with the Triton Kimi profile | none | none (dynamic scales) |

</details>

The public linear-attention profiles require `vllm==0.30.0` and `fla-core==0.5.2`
(the latter supplies the prefix backward). Install these in the training environment:

```bash
pip install vllm==0.30.0 fla-core==0.5.2
```

The NVFP4 linear-attention recipe selects `precision="vllm"`
and working-state readout. It applies fake QDQ with floating-point state storage.
For GDN, select `gdn_prefill_backend="triton"` and
`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=1` for packed decode.
This profile covers pure, single-token, non-speculative decode. Mixed prefill/decode
batches can select different native kernels, so arbitrary continuous batching is
not numerically qualified by these tests.
Training models each sequence's prefix as one prefill invocation. For matching serving
numerics, disable chunked prefill or set `max_num_batched_tokens` at least as large as the
longest prompt. A smaller serving chunk inserts state-QDQ at each scheduler boundary, which
this training path does not model.

For KDA, `precision="vllm"` selects the standalone FLA/Triton API, without a
model-level serving parity claim; conversion emits a diagnostic for this choice. Use the
`linear_attention_state_nvfp4_dynamic_kimi_k3` recipe for Kimi-K3 and
Kimi-Linear on vLLM 0.30, which share model kernels (`precision="vllm_kimi_k3"`). Set vLLM's `additional_config` to
`{"kda_prefill_backend": "triton", "kda_decode_backend": "triton"}`. The profile
requires raw projections, Q/K normalization, unbounded softplus gates, and the
Kimi-K3 package dependencies (`gate_lower_bound=None` in the serving HF config).
It never falls back to prepared-only arithmetic.
The adapters use the fixed vLLM 0.30.0 value-first cache layout. Native-forward
comparisons and independent recurrence checks validate it in GPU tests.

The public profiles do not support vLLM 0.20 or arbitrary development builds.
Check forward values and the next cache state independently on the selected vLLM 0.30.0
backend before qualifying a new quantization format.

Megatron state QAT requires native `_compute_gates` and either
`forward_pre_attn_and_core_attn` or `_forward_compute` for raw gates and packed
padding; Megatron-Core 0.19.2 lacks these hooks and is
rejected before an active QAT forward. Loading checkpoints and running the original
module with state quantizers disabled outside a phase remain supported.

State QAT training requires explicit per-sequence prefix lengths. Megatron selective
GDN recompute captures each microbatch's phase and packed metadata, allowing backward
after its context exits. Full-layer recompute and CP remain unsupported while state
QAT is active; disabled quantizers outside a phase retain the original module path.
Framework training, evaluation and generation loops must establish this context;
automatic Bridge and evaluation-helper integration is a separate change. Dynamic
state quantizers need no calibration. `examples/megatron_bridge/quantize.py` rejects
linear-attention recipes that require calibration before loading a model. To combine
calibrated projection quantization with state QDQ, provide `mtq.quantize` with a
calibration loop inside `linear_attention_training_phase`; a full-prefill phase
calibrates projections but does not measure decode state-QDQ quality.
To compare state QDQ, convert both models
with the same serving policy, disable the baseline's state quantizers, and use
identical prefix and valid-token lengths:

```python
for model in (baseline, candidate):
    mtq.quantize(model, state_recipe)
mtq.disable_quantizer(baseline, "*state_quantizer")
for model in (baseline, candidate):
    with linear_attention_training_phase(
        model, prefill_lengths, sequence_lengths=valid_lengths
    ):
        logits = model(tokens, position_ids, attention_mask)
    # Score only valid continuation tokens, identically for both models.
```

`sequence_lengths` excludes right padding in dense rows or padded THD segments.
The recurrent suffix ends at that valid length; padding produces zero attention
outputs and does not update the cache. Omit valid lengths only when all storage
tokens are real. For Megatron THD input, omitted lengths are derived from the
unpadded `packed_seq_params.cu_seqlens_q`. If only padded boundaries are available,
pass `sequence_lengths` explicitly, even when every storage token is real.
Full-prefill scoring alone does not exercise decode state QDQ.

The selected precision profile is saved in ModelOpt/Megatron checkpoints.
HF export currently does not carry this serving contract, and neither checkpoint
format configures or validates a remote vLLM process. Apply the backend and gate
settings above to the actual server; a matching trainer environment variable is no proof.
Server configuration and mixed-batch dispatch enforcement belong to the vLLM plugin.
The tests qualify the selected native kernels, not arbitrary server dispatch.

Packed boundaries must match the layer's actual (including padding) boundaries.
Validation reads their values rather than trusting tensor versions, so it can synchronize
CUDA metadata. Prefix backward still runs a separate FLA recurrence as an adjoint;
this implementation is not an optimized fused training kernel.

The NVFP4 state recipe uses E2M1 values, block16 E4M3 scales, and one dynamic
global scale per sequence and head. It retains floating state storage and an
identity STE; it does not configure a vLLM server or enable packed NVFP4 cache storage.

---

### Model-body schemes

The body scheme is the main lever: it trades accuracy against memory/throughput
by choosing **which parts of the model drop to low precision** and **whether
activations are quantized too** (W4A4/W8A8 vs weight-only W4A16).

#### Full-model schemes (quantize everything)

- **`fp8_default`** — **per-tensor** FP8 E4M3 **W8A8** on every linear (attention
  q/k/v/o + MLP/MoE) — one scale per weight/activation tensor. The safest
  aggressive option: FP8 has a wide dynamic range, so accuracy loss is usually
  negligible. Needs Hopper+ for FP8 kernels. Good default when the target
  hardware is FP8-class and you want the broadest speedup.
- **`nvfp4_default`** — NVFP4 (E2M1, block-16, FP8 block scales) **W4A4** on every
  linear. The most aggressive scheme — 4-bit weights *and* activations everywhere
  — for maximum memory/throughput on Blackwell+. Highest risk of accuracy loss;
  if it regresses, fall back to one of the scoped schemes below rather than
  abandoning NVFP4.

#### Scoped schemes (quantize part of the model)

- **`nvfp4_experts_only`** — NVFP4 W4A4 on **MoE routed experts only**
  (`*.experts.*`, `*block_sparse_moe*`). Dense layers, shared experts, and
  attention stay BF16. **The most recommended NVFP4 recipe for MoE models**: it's
  the narrowest, most accuracy-preserving NVFP4 scope, so it recovers the most
  accuracy — while still compressing well, because the routed experts are usually
  the largest share of the model's total weights.
- **`nvfp4_mlp_only`** — NVFP4 W4A4 on **all MLP/FFN compute**: dense MLP layers,
  MoE routed experts, and `block_sparse_moe` blocks. Attention stays BF16.
  **Recommended for dense models**: most FLOPs/params live in the MLP, so this
  captures most of the win while leaving the sensitive attention path untouched
  for accuracy.
- **`nvfp4_omlp_only`** — NVFP4 W4A4 on **MLP/MoE plus the attention output
  projection** (`o_proj`), but *not* q/k/v. A middle ground between `mlp_only`
  and `default`: adds the o_proj GEMM (often safe) without quantizing the more
  sensitive q/k/v projections.

> **Scope vs. compression.** These schemes keep the accuracy-sensitive attention
> path (or the whole dense path) at the model's original precision — BF16 for most
> checkpoints — and quantize only the FFN/expert weights, which dominate params and
> compute. That's good for accuracy, but the left-out layers stay uncompressed. How
> much that matters is **model-dependent**: on MoE models the routed experts are the
> vast majority of the weights, so leaving attention in BF16 costs almost nothing on
> disk; on some dense models the attention projections are large enough that they
> noticeably bound the checkpoint size. *If* the attention weights are large and you
> want to compress them, we recommend adding an **FP8** rule for the attention
> projections (keep NVFP4 on the MLP/experts) rather than leaving them BF16 — FP8
> keeps that sensitive path at a safer precision than NVFP4 while still halving those
> weights vs. BF16.

#### Weight-only schemes (activations stay BF16)

Quantize weights only; activations run in BF16. This shrinks the model
(memory-bound decode win) with much lower accuracy risk than W4A4. Most of these
**need no calibration forward pass**; the IQ recipes are the exception, since they
calibrate with GPTQ.

These are usually recommended for **low-concurrency deployments** — edge and
on-device/client use cases — where the workload is memory-bandwidth-bound and
shrinking the weights is the main win. For **high-concurrency data-center
serving**, prefer a scheme that also quantizes activations (the W4A4/W8A8 body
schemes above): at large batch sizes the GEMMs become compute-bound, so low-bit
activations and tensor-core math are what deliver the throughput.

- **`nvfp4_weight_only`** — NVFP4 weights, BF16 activations. Memory savings of
  4-bit weights without the activation-quantization risk.
- **`int4_blockwise_weight_only`** — INT4 weights, block size 128, BF16
  activations. Classic W4A16 weight compression; works without NVFP4-class
  hardware.
- **`nvfp4_mlp_weight_only`** — NVFP4 (block size 32) weights on MLP/MoE layers
  only, BF16 activations.
- **`mxfp4_mlp_weight_only`** — MXFP4 weights on MLP/MoE layers only, BF16
  activations. Needs no calibration forward pass; the QAT starting point for the
  GPT-OSS family (see `examples/gpt-oss`).
- **`iq1_s` / `iq1_m` / `iq2_xxs` / `iq2_xs` / `iq2_s`** — GGML-compatible IQ weights
  on the MLP/MoE layers, with BF16 activations; attention, `lm_head`, MoE routers,
  `conv1d` and the vision branch stay in BF16. The formats trade size against
  accuracy in order: 1.56, 1.75, 2.06, 2.31 and 2.56 bits per weight. Weights are
  calibrated with layerwise GPTQ (`block_size: 256`, `perc_damp: 0.3`), so calibration
  data is required. GPTQ covers fused-MoE experts too, one Hessian per expert over the tokens
  routed to it; imatrix follows it for any weight GPTQ leaves. Quantized weights must have a
  final dimension divisible by 256.
  Unified HF export writes the packed GGML blocks; Megatron export additionally
  requires tensor and pipeline parallel sizes of 1, and does not support
  fused-MoE experts.
- **`iq1_s_experts_only` / `iq1_m_experts_only` / `iq2_xxs_experts_only` /
  `iq2_xs_experts_only` / `iq2_s_experts_only`** — the same IQ formats on the MoE routed
  experts only (`*.experts.*`, `*block_sparse_moe*`), in one calibration pass; shared experts,
  dense layers and attention stay in BF16. The IQ1 recipes calibrate with imatrix, which scored
  higher at IQ1. The IQ2 recipes calibrate with `local_hessian`, which holds every expert weight's
  Hessian blocks, `in_features` KiB each, on the GPU at once until encoding: 72 GiB over four GPUs
  on GLM-5.3-Flash, more on larger MoEs, beyond what `hf_ptq.py`'s automatic batch size reserves.
  If that does not fit, override the algorithm with `{method: imatrix}`.
- **`q8_0`** — GGML-compatible weight-only quantization on eligible linear layers,
  with BF16 activations; `lm_head`, MoE routers, `conv1d` and the vision branch stay
  in BF16. Q8_0 uses 8.5 bits per weight and requires no calibration data. Quantized
  weights must have a final dimension divisible by 32. Unified HF and Megatron
  export write packed GGML blocks; Megatron requires tensor and pipeline parallel
  sizes of 1 and does not support fused-MoE experts.
- **`prq1_experts_only` / `prq2_experts_only` / `prq3_experts_only`** — PRQ weight-only
  quantization on the MoE routed experts only (`*.experts.*`, `*block_sparse_moe*`); shared
  experts, dense layers and attention stay in BF16. Each vector of 16, 8 or 4 weights is a
  12- or 16-bit seed whose LCG expansion is a vector of E2M1 values, with a signed E4M3 scale
  per 128-weight block. The seed search needs no calibration data. Use
  `--vllm_fakequant_export` to evaluate in vLLM; packed checkpoint export is not supported yet.

---

### KV-cache schemes

The `kv_*` suffix controls how the attention KV cache is quantized — independent
of the body scheme. Quantizing the KV cache reduces memory at long context.

- **`kv_fp8_cast`** — FP8 KV with a **constant amax** (cast mode): skips KV
  calibration entirely. Cheaper to produce and the safe default for KV. For most
  models it is **as accurate as the calibrated `kv_fp8`** below, so prefer it
  unless you have a specific reason to calibrate KV scales. Hopper+.
- **`kv_nvfp4_cast`** — NVFP4 KV cache with constant amax. More aggressive KV
  compression (4-bit); combines with any body scheme. Blackwell+.
- **`kv_fp8`** — FP8 E4M3 KV cache with **calibrated** per-tensor amax. The KV
  scales are measured during the calibration pass. Hopper+.

- **`kv_fp16`** — the KV cache is **not** quantized; it stays at the model's
  activation dtype (BF16/FP16). Combine with any body scheme when the deployment
  stack does not consume an FP8 KV cache, or when long-context memory is not the
  binding constraint. Some published checkpoints ship this way, so a body scheme
  gains a `-kv_fp16` variant when one of them needs it.

> **`kv_fp8_cast` vs `kv_fp8`:** both produce an FP8 KV cache. `_cast` uses a
> fixed scale and skips the KV calibration step (faster, no extra data
> dependence); plain `kv_fp8` calibrates the scale from data. The cast version
> usually matches calibrated accuracy, so start with `kv_fp8_cast`.

---

### Calibration variants

How the quantization scales are searched. The default (no suffix) is `max`.

- **`max`** (default) — amax/max calibration. Fast, one calibration pass; the
  baseline choice.
- **`mse`** (e.g. `nvfp4_mlp_only_mse`, `nvfp4_experts_only_mse`) — MSE search
  for **static** NVFP4 weight scales, with an FP8-scale sweep over the e4m3 scale
  values. The MSE search applies to the weights; activations are still max
  (amax) calibrated as in the default recipes. Costs more calibration time but
  recovers accuracy NVFP4 W4A4 can lose under plain max. Reach for it when a
  `max` recipe regresses.
- **`nvfp4_act_headroom`** (`nvfp4_act_headroom-kv_fp8_cast`) — leaves headroom
  on the NVFP4 **activation** global scale. Plain `max` anchors that scale to the
  largest per-block amax seen during calibration, so any larger activation at
  inference saturates. This variant instead sets `amax = max(rho * anchor, upper)`
  from the per-block amaxes at `anchor_percentile` (default 1) and
  `upper_percentile` (default 99.99), with headroom factor `rho` (default 16384):
  calibrated blocks sit low in the FP8 block-scale range, leaving the rest for
  unseen outliers. Costs one calibration pass and exports a standard NVFP4
  checkpoint; coverage matches `nvfp4_default-kv_fp8_cast`, and the nested
  `weight_scale_algorithm` still accepts `mse` / `local_hessian`. Affects NVFP4
  **input** quantizers only — a no-op for FP8 and weight-only recipes.

  Reach for it when a W4A4 recipe regresses and the **activations**, not the
  weights, are to blame: an A16 ablation of the same scope clears it while `mse`
  does not; the symptom is behavioral (verbose or runaway generations, hitting
  the generation cap) rather than a flat score drop; inference contexts run
  longer than the calibration set; or a few rare blocks dominate the activation
  error. MoE experts-only scopes are the common case — one observer covers every
  expert in a layer, and `down_proj` inputs clip first. On a GLM-5.3-Flash
  experts-only W4A4 study (SciCode, temperature 1.0) it cut the median
  generation-length regression from +38% to +19% and the mean from +19% to +4%
  with no capped generations: the best strict-W4A4 result there, but still short
  of the p50/p75 gate. A strong first lever, not a guaranteed fix — and sweep
  `rho`, since headroom above the calibrated range costs resolution inside it.

- **`local_hessian`** (`nvfp4_default-kv_none-local_hessian`) — searches static
  NVFP4 weight scales by minimizing output reconstruction error using a local
  Hessian approximation, with an FP8-scale sweep. It can recover accuracy when
  plain max calibration regresses, but currently supports only single-rank
  calibration.
- **`input_scale1`** (`nvfp4_experts_only_input_scale1-kv_fp8_cast`) — pins the
  expert **activation** per-tensor amax to a constant `2688.0`
  (= E2M1_MAX × E4M3_MAX = 6 × 448) via `constant_amax`, so the exported NVFP4
  `input_scale` is exactly **1.0** and those quantizers skip activation
  calibration entirely (no forward statistics collected). Weights are still
  max-calibrated (computed directly from the weight tensors, no data needed),
  and the per-block E4M3 activation scales remain dynamic. Because nothing in
  the recipe needs a calibration forward pass — expert activations are pinned,
  weight amax comes from the weights, and the KV cast uses a constant amax —
  it **may work out of the box for very large LLMs** (hundreds of billions of
  parameters and up), where running calibration PTQ is difficult on a
  resource-limited setup. Also reach for it when the deployment stack expects
  a unit expert `input_scale` (e.g. NVFP4 expert kernels that assume
  `input_scale == 1.0`) or to take expert activation calibration out of the
  picture.
- **`gptq`** (`nvfp4_default-kv_none-gptq`) — GPTQ layerwise calibration of the
  weight scales. Resume checkpointing is opt-in (set `layerwise.checkpoint_dir`;
  it raises on multi-process jobs, so single-process runs only). GPTQ is best established for
  **INT4 weight-only** quantization; its effectiveness on **NVFP4** weight
  quantization varies model by model — it tends to help most when the other
  recipes show a larger accuracy loss. Applying GPTQ to **MoE** models is still
  an open research topic and needs extra recipe tuning.
- **`layerwise`** (`nvfp4_experts_only-kv_fp8_layerwise`) — max calibration done
  one decoder layer at a time to **lower peak memory**; same numerics as the
  non-layerwise variant.
- **`layerwise export`** (`nvfp4_experts_only-kv_fp8_layerwise_export`) — the same
  calibration, additionally writing each decoder layer to the export checkpoint as
  soon as it is calibrated. A run interrupted part-way **resumes without redoing
  finished layers**, and no separate export pass is needed. Same numerics again.

These can also be **stacked** when a single method isn't enough — e.g. `mse` +
`gptq` combines an MSE-searched weight scale with GPTQ's layerwise update.

---

### Choosing a general recipe

1. **Match the format to your hardware/target.** FP8 (`fp8_default`) on Hopper+;
   NVFP4 (`nvfp4_*`) on Blackwell+; weight-only (`*_weight_only`) when you want
   compression with minimal risk or lack NVFP4-class kernels.
2. **Start from the most accurate scope, then quantize more toward your
   memory/performance target.** For **low-concurrency** deployments (edge,
   on-device/client), start from a **weight-only** recipe (`nvfp4_weight_only` /
   `int4_blockwise_weight_only`) — shrinking weights is the main win there. For
   higher-concurrency serving, begin with the narrowest activation-quantized
   scope — `nvfp4_experts_only` for MoE, `nvfp4_mlp_only` for dense — then widen
   (`mlp_only` → `omlp_only` → `default`) only as far as your memory/throughput
   target requires, checking accuracy as you go.
3. **Recover accuracy via calibration before backing off the scope.** If a
   wider-scope recipe regresses, switch its `max` to the `mse` variant before
   retreating to a narrower scope. If `mse` doesn't clear it but an A16 ablation
   does, the **activations** are the problem: try `nvfp4_act_headroom` next.
4. **Pick KV by deployment.** `kv_fp8_cast` is the safe default (usually as
   accurate as calibrated `kv_fp8`); use `kv_nvfp4_cast` for maximum KV
   compression.

> **Beyond PTQ:** these recipes' `quantize` sections are also reused as the
> quantization config for QAT/QAD training flows. Dedicated scale-learning
> (LSQ / Dual-LSQ) QAD recipes live separately under [`general/qad/`](general/qad/).

---

## Model-specific recipes

The general recipes above are **model-agnostic**: they select layers by wildcard
(`*mlp*`, `*self_attn*`, `*[kv]_bmm_quantizer`) and lean on the shared
`default_disabled_quantizers` exclusions, so the same file works on any
architecture whose module names follow the usual conventions. A recipe only
earns a **body** under `model_type/<model_type>/` or
`models/<org>/<checkpoint>/` when a model has to **deviate** from
that baseline. The deviations come in four kinds:

> ℹ️ `model_type/` was previously named `huggingface/`; old
> `huggingface/<model_type>/...` `--recipe` paths still resolve for backward
> compatibility, but use `model_type/` going forward.

| Kind | What changes vs. the general recipe | Examples |
|------|-------------------------------------|----------|
| **Architecture-aware `quant_cfg`** | Per-sub-module format choices a single wildcard scheme can't express | `minimax_m3_vl`, `qwen3_vl`, `qwen3_5`, `qwen3_5_moe`, `qwen3_6_moe`, `vit`, `nemotron_llama` |
| **Algorithm override** | Same numerics & scope, but the *calibration algorithm* is tweaked because the default breaks or regresses | `gemma`, `gemma4`, `mpt` |
| **Extra exclusions** | Adds disabled-quantizer patterns so non-language branches stay full precision | `nemotron_vl`, `diffusion_gemma` |
| **Checkpoint mirror** | A mixed-precision map reproducing one published checkpoint exactly | `models/nvidia/NVIDIA-Nemotron-3-*`, `models/mistralai/Mistral-Medium-3.5-128B` |

The numerics and standard exclusions are still inherited from `configs/`
wherever possible — the model folder captures *only* the delta. Each `<task>/`
folder may carry a `README.md` spelling out that delta.

> **Not every `models/<org>/<checkpoint>/` folder holds a deviation.** When a
> general (or `model_type/<model_type>`) recipe already produces a released
> checkpoint's scheme, the folder holds a thin **alias** that imports that recipe
> wholesale and overrides only `metadata` — no duplicated `quant_cfg` — so the
> recipe is reachable from the checkpoint's own hub path. [Checkpoint
> mirrors](#checkpoint-mirrors--modelsorgcheckpoint) covers the folders that
> genuinely deviate and aliases the ones that don't; see
> [`models/README.md`](models/README.md) for the alias format and when to write one.

### Architecture-aware `quant_cfg` — `minimax_m3_vl`, `qwen3_vl`, `qwen3_5`, `qwen3_5_moe`, `qwen3_6_moe`, `vit`, `nemotron_llama`

**`minimax_m3_vl/ptq/mxfp8_nvfp4_experts`** applies MXFP8 to the language-model
linear layers and MSE-calibrated NVFP4 to routed experts, with expert
`input_scale` fixed to 1.0. The vision branch, routers, `lm_head`, and KV cache
remain unquantized.

**`qwen3_vl/ptq`** and **`qwen3_5/ptq`** provide FP8 recipes for the `visual` branch of
validated Qwen3-VL and dense Qwen3.5 checkpoints. `fp8_vision-kv_none` enables FP8 only on the
primary and any deepstack vision-merger `nn.Linear` weights and inputs. Vision blocks remain in
high precision because vLLM's FP8 GEMM flattens their 3D attention inputs.
`fp8_vision_lm-kv_fp8_cast` combines that visual configuration with the standard W8A8 FP8 model
and FP8 KV-cache-cast units. Both keep patch embedding and vision-attention BMM operands in high
precision. The shared visual snippet lives under `qwen3_vl`; thin wrappers remain discoverable
under each exact Hugging Face `model_type`.

`model_type/qwen3_5/ptq/w4a16_nvfp4-fp8_attn-kv_fp8_cast` (and its MoE twin,
which shares the same `quant_cfg` snippet) is a **mixed scheme no single general
body covers**: NVFP4 **W4A16** on MLP / expert projection weights and `lm_head`,
**FP8** on self-attention *and* the large linear-attention projections
(`in_proj_qkv`, `in_proj_z`, `out_proj`), plus FP8 KV cast. It also disables
architecture-specific submodules that aren't in the reference recipe
(`linear_attn.in_proj_a/b`, `conv1d`, and any `visual`/`mtp` siblings).

*Why special:* these are hybrid **linear-attention + softmax-attention** models.
A general scheme would apply one format per wildcard class; this architecture
needs FP8 for the big linear-attention projections but NVFP4 for MLP weights, and
needs the linear-attention conv/gate submodules left alone. The dense and MoE
families share the identical wildcard rules, so one snippet drives both.

On Qwen3.5 / Qwen3.6 this W4A16 recipe **usually does not regress accuracy**
versus the official checkpoint, and it is designed for **best performance in
low-concurrency use cases** (weight-only on the MLP keeps the memory-bound decode
path fast without quantizing activations). Both the dense and MoE folders also
ship an MSE twin, **`w4a16_nvfp4_mse-fp8_attn-kv_fp8_cast`** — the identical
layout with the NVFP4 weight scales chosen by an MSE FP8-scale sweep instead of
max calibration (the [`mse` variant](#calibration-variants) applied to this
architecture-specific scheme) — for when the max-calibrated recipe regresses.

**`vit/ptq/fp8`** covers ViT image classifiers (the FP8 + Torch-TRT example):
FP8 W8A8 on every linear, like `fp8_default`, but it additionally enables the
**attention BMM quantizers** — q/k/v BMM plus the softmax-P quantizer — in FP8
and disables the output quantizers. *Why special:* the general LLM recipes never
quantize the attention BMM inputs; for ViT the whole attention block runs in FP8
so Torch-TRT can compile it end-to-end.

**`nemotron_llama/ptq/{nvfp4,fp8}_output_quant_proj`** covers the Llama-Nemotron
embedding/reranking encoders (e.g. `llama-nemotron-embed-1b-v2`): same numerics
as the general `nvfp4`/`fp8` presets, plus **output quantizers on the projection
Linears** (`*_proj.output_quantizer`) so TensorRT engines carry inter-layer
activations in the low-precision format instead of FP16 — roughly half the
engine activation memory on these models. The sequence-classification `score`
head stays unquantized, like `lm_head`. In the NVFP4 recipe, its `[1, hidden]`
weight cannot be packed by the NVFP4 exporter. *Why special:* the
general recipes never enable output quantizers, and the pattern must stay scoped
to GEMM outputs — a `DynamicQuantize` on non-GEMM outputs (embedding lookup,
pooling) fails to compile in TensorRT.

A lighter case: **`models/stepfun-ai/Step-3.5-Flash/ptq/nvfp4-mlp-only`** is close to
`general/ptq/nvfp4_mlp_only` (NVFP4 on MoE/MLP weights+inputs, FP8 KV) but pinned
to one released checkpoint and carrying instance-specific disables
(`share_expert`, `moe.gate`, the conv1d branches).

**`step3p7/ptq/{nvfp4_experts_only-kv_fp8_cast,nvfp4_mlp_only-kv_fp8}`** are the
Step-3.7 equivalents, and the reason they exist is **module naming**: Step calls
the MoE block `moe` and the dense sibling `share_expert`, so the general
recipes' `*.experts.*`, `*block_sparse_moe*` and `*mlp*` patterns match nothing
on the routed experts — the general recipe would quantize *nothing* and export a
checkpoint with `quant_algo: null`. These select `*moe*` instead and disable the
router (`moe.gate`) and `share_expert` on top. Use them, not the general
recipes, for Step-3.7 checkpoints; Step-3.5 has its own recipe above.

- **`qwen3_6_moe/ptq/w4a4_nvfp4-fp8_attn-kv_fp8_cast_mcore`** is the **Megatron-Core** W4A4
  counterpart of `qwen3_5_moe`'s W4A16 recipe, used as the QAD student in the
  [Qwen3.6-35B-A3B tutorial](../examples/megatron_bridge/tutorials/Qwen3.6-35B-A3B/README.md).
  MoE routed + shared experts and `lm_head` → NVFP4 W4A4 (block 16); softmax attention and the
  GatedDeltaNet `in_proj`/`out_proj` → FP8 W8A8; KV cache → FP8 cast; MTP block, routers, `conv1d`,
  the vision tower and embeddings stay BF16. W4A4 rather than W4A16 because a BF16 activation keeps
  vLLM on the Marlin dequant fallback, which measured *slower* than BF16. The `_mcore` suffix is
  load-bearing: selectors are Megatron-Core leaf names (`mlp.experts.linear_fc1`,
  `self_attention.linear_qkv`), so under `hf_ptq.py` nothing matches and `mtq.quantize` raises.

### Algorithm overrides — `gemma`, `gemma4`, `mpt`

These quantize the **same layers** as the general recipes; only the
`quantize.algorithm` block differs, to work around model-specific numerics:

- **`gemma/ptq/w4a8_awq-kv_fp8_cast`** (INT4 block weights + FP8 inputs + FP8 KV
  cast), its multimodal sibling **`gemma4/ptq/w4a8_awq-kv_fp8_cast`** (the
  Gemma 4 `gemma4` model type, whose vision branch stays BF16 via the standard
  exclusions), and **`mpt/ptq/w4a8_awq-kv_fp8_cast`** use `awq_lite` with
  `alpha_step: 1` instead of the default AWQ search. The default search
  overflows the TRT-LLM kernels on these models; the coarser sweep avoids it
  without measurably hurting accuracy.
- **`gemma/ptq/int8_sq-kv_fp8_cast`** (INT8 per-channel weights + INT8 inputs +
  FP8 KV cast) sets SmoothQuant `alpha: 0.5` instead of the default `1.0` —
  Gemma 7B regresses at `1.0`, and `0.5` recovers it.

*Why special:* identical scope/numerics to a general scheme, but a general
recipe's default algorithm would overflow or regress here.

### Extra exclusions — `nemotron_vl`, `diffusion_gemma`

Each of these is **numerically identical** to a general recipe. What makes them
special is a model-local `disabled_quantizers.yaml` unit that *extends* the
standard exclusions so a model-specific branch stays in full precision:

- **`nemotron_vl`** (vision-language, incl. Nemotron-Parse) — general
  `nvfp4_default-kv_fp8_cast` numerics, adding `*vision*`, `*image*`, `*radio*`,
  `*visual*`, `*encoder*`, `*model_encoder*` so only the language decoder is
  quantized.
- **`diffusion_gemma`** (block-diffusion encoder-decoder text LLM on a Gemma4
  MoE backbone) — general `nvfp4_experts_only-kv_fp8_cast` numerics, adding
  `*self_conditioning*`: the self-conditioning network is text-only and never
  exercised by standard PTQ calibration data, so its quantizers collect no amax
  and export crashes; the exclusion keeps it in BF16.

*Why special:* a general recipe would happily quantize the vision/audio
encoders (or the never-calibrated self-conditioning branch), regressing those
modalities or crashing export. The extra patterns keep them in full precision;
everything else matches the general recipe.

### Checkpoint mirrors — `models/<org>/<checkpoint>`

The `models/` tier reproduces a **single published (or planned)
checkpoint's** quant config verbatim:

- **`models/moonshotai/Kimi-K3/ptq/nvfp4_experts-fp8_pb_attention`** mirrors
  `nvidia/Kimi-K3-NVFP4`: the source MXFP4 routed experts are cast to NVFP4,
  with activation `input_scale=1.0`, while KDA and MLA projection weights use
  128x128 block FP8. Attention activations are dynamic; shared and latent
  experts, routers, convolutions, norms, the vision tower, `lm_head`, and KV
  cache remain BF16. Because the 2.8T source uses packed MXFP4 expert tensors,
  the calibration-free streaming converter in `examples/kimi/` applies this
  recipe shard by shard, casting the experts without loading the model. For
  calibrated PTQ instead, `hf_ptq.py` loads Kimi-K3 expert-parallel under
  `torchrun`, each rank decompressing its own experts to bf16; its prerequisites
  are in the Kimi K3 section of `examples/hf_ptq/README.md`.
- **`models/moonshotai/Kimi-K3.1-Pro/ptq/nvfp4_experts-mxfp8_shared-mxfp8_kda`**
  mirrors `nvidia/Kimi-K3.1-Pro-NVFP4`: the source MXFP4 routed experts are cast
  to NVFP4 with activation `input_scale=1.0`, and the KDA attention projections
  and shared experts use MXFP8 (W8A8, dynamic activations). The MLA attention
  layers, latent experts, routers, the DSA indexer, the vision tower, `lm_head`,
  and KV cache remain BF16. Like Kimi-K3, it is applied with the
  calibration-free streaming converter in `examples/kimi/`.
- **`models/deepseek-ai/DeepSeek-V4-Pro-0813/ptq/nvfp4_experts_only`** mirrors
  `nvidia/DeepSeek-V4-Pro-0813-NVFP4`: the source MXFP4 routed experts are cast to
  NVFP4 (weights and activations, block 16), while shared experts, attention,
  router gates, `lm_head` and the MTP/DSpark speculative-decoding block stay in
  their source format. Because the 1.65T source ships its experts packed as MXFP4
  in DeepSeek's native layout, calibration runs through
  `examples/deepseek/deepseek_v4/ptq.py` and the cast through
  `quantize_to_nvfp4.py --cast_mxfp4_to_nvfp4`, rather than the in-memory
  `hf_ptq.py` flow.
- **`models/mistralai/Mistral-Medium-3.5-128B/ptq/nvfp4-max-calib`** mirrors
  `nvidia/Mistral-Medium-3.5-128B-NVFP4`: decoder MLP layers 4–86 use NVFP4
  W4A4, edge MLP layers 0–3 and 87 use FP8 W8A8, and all attention projections
  and the KV cache use FP8. It uses max calibration.
- **`models/MiniMaxAI/MiniMax-M2.7/ptq/nvfp4_experts_only-kv_fp8_cast`** reproduces
  `nvidia/MiniMax-M2.7-NVFP4` with max-calibrated NVFP4 W4A4 experts (block size
  16) and FP8 KV-cache cast mode, supporting both `block_sparse_moe.experts` and
  `mlp.experts` layouts, including fused experts. Attention projections, router,
  and LM head are excluded from additional quantization: the source checkpoint
  stores attention weights in FP8, router weights in FP32, and LM-head weights in BF16.
- **`models/Qwen/Qwen3.8-27B/ptq/nvfp4_w4a4_mlp_fp8_attn_local_hessian`**
  reproduces NVFP4 W4A4 mixed precision quantization recipe used for `nvidia/Qwen3.8-27B-NVFP4`:
  MLP projections and `lm_head` use NVFP4 W4A4, self-attention and
  linear-attention projections use FP8 W8A8. Static NVFP4 weight
  scales are calibrated with local-Hessian algorithm.
- **`models/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/ptq/nvfp4-mse`** mirrors
  `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` exactly — a hybrid
  **Mamba-MoE** with a hand-mapped, **per-component** precision scheme:
  - MoE routed experts → NVFP4 W4A4, `group_size 16`, **static** weight scales
  - shared experts and Mamba `in/out_proj` → FP8 per-tensor
  - KV cache → FP8
  - attention q/k/v, MTP head, `lm_head`, latent-MoE, Mamba conv1d → **BF16**

  `nvfp4-mse.yaml` uses MSE calibration with an FP8-scale sweep (matches the
  release); `nvfp4-max-calib.yaml` is the identical layer map under plain `max`
  calibration, kept for comparison.
- **`models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/ptq/nvfp4-4o6`** follows the same Super-style
  component map (routed experts NVFP4 W4A4 block-16; shared experts + Mamba
  `in/out_proj` + KV cache FP8; everything else BF16), but the routed-expert
  weights use **Four-over-Six (4/6)** NVFP4: an MSE search picks each weight's
  amax multiplier from `[1.0, 1.5]` (M=6 vs. M=4). Activations stay dynamic
  NVFP4 (not MSE-calibrated).
- **`models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/ptq/w4a16_nvfp4_4o6`** applies
  Four-over-Six NVFP4 W4A16 to routed experts, shared experts, and the language
  model head; Mamba `in/out_proj` weights and inputs plus the KV cache use FP8,
  while attention remains BF16.
- **`models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/ptq/nvfp4-mse`** is the PTQ
  stage for **NVIDIA Nemotron 3.5 Super VL**, keyed to the BF16 source checkpoint it runs on. It
  reproduces the released **precision assignment**, not the released weights —
  `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` adds quantization-aware distillation
  after this stage. The model is a hybrid Mamba-MoE NemotronH omni checkpoint:
  - MoE routed + shared experts → NVFP4 W4A4, `group_size 16`, **static** weight scales
    (`nvfp4_static`) with dynamic NVFP4 activations (`nvfp4`)
  - attention q/k/v/out, Mamba `in/out_proj`, `lm_head` → FP8
  - MTP block-1 routed + shared experts → identical treatment to the main experts; the MTP rules
    are inert on checkpoints without an MTP tail
  - latent MoE, embeddings, router and the vision tower → **BF16**
  - KV cache → FP8, **asymmetric**: the language-model backbone casts at a fixed FP8 range
    (`use_constant_amax`, as in `configs/ptq/units/kv_fp8_cast`, so no `k_scale`/`v_scale` is
    exported) while MTP attention stays data-calibrated and keeps its pair

  Calibration is weight-MSE with an FP8-scale sweep, which is why the weight quantizers are
  `static`. Use `--calib_with_images` on VL checkpoints: the vision tower must see image batches
  even though it stays BF16.

  Rules list both Hugging Face and Megatron-Core spellings where they differ (attention
  `linear_qkv`/`linear_proj`, `output_layer`, the MTP `mtp_model_layer.layers`), so the same
  recipe applies under `examples/megatron_bridge/quantize.py`; there, static NVFP4 weights need
  `--tp_size 1`.
- **`models/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/ptq/nvfp4_w4a16`** mirrors the GGUF **Q4_K_M** bit
  allocation of the Nemotron-H hybrid, mapped onto NVFP4/FP8 **per layer**:
  Q4_K/Q5_0 linears → NVFP4 W4A4 (attention q/k/v/o kept uniform so export can
  fuse them), the Q6_K MLP `down_proj` layers → FP8 W8A8, embeddings → NVFP4
  W4A16, `lm_head` → FP8 W8A16, and the F32 tensors (conv1d, norms) → BF16.
- **`models/Qwen/Qwen3.8-2.4T-A95B/ptq/nvfp4_experts_mse-fp8_self_attn-fp8_linear_attn-kv_fp8_cast`**
  mirrors `nvidia/Qwen3.8-2.4T-A95B-NVFP4`: a `qwen3_5_moe_text` MoE with **hybrid
  attention** — gated-delta (linear-attention) layers interleaved with
  full-attention layers. Routed experts → NVFP4 (MSE-searched static weight
  scales, dynamic input scales); **both** self-attention and the full gated-delta
  linear-attention path (`conv1d`, `in_proj_qkv/z/a/b`, `out_proj`) → FP8 W8A8; KV
  cache → FP8 cast; everything else, including the MTP block, stays BF16. The
  gated-delta norms stay BF16, but the `conv1d` is FP8 like the projections:
  `nn.Conv1d` is a registered quant module, so the recipe's broad `*linear_attn*`
  wildcards reach `linear_attn.conv1d` too — matching the published checkpoint,
  whose `hf_quant_config.json` lists `linear_attn.conv1d` as FP8 on every gated-delta
  layer (the full-attention layers have no `conv1d`). The
  source is the plain-BF16 `Qwen/Qwen3.8-2.4T-A95B` (no `quantization_config`), so
  the scales are calibrated directly against BF16 weights. The block-FP8
  `Qwen/Qwen3.8-2.4T-A95B-FP8` is a separate release, not the validated source.
- **`models/zai-org/GLM-5.3-Flash-BF16/ptq/nvfp4_experts_dense_mlp-kv_fp8_cast`** is
  the NVFP4 config for `zai-org/GLM-5.3-Flash-BF16`, a `glm5_next` VLM MoE with
  **hybrid attention** — KDA (linear-attention) layers interleaved with NoPE
  sparse-MLA layers. Routed experts **and** the dense MLP → NVFP4 W4A4; KV cache
  → FP8 cast; everything else stays BF16 (shared experts, router gate, both
  attention families, the vision tower, embeddings and `lm_head`).
  `mlp_layer_types` marks only layers 0-2 `dense`, so the dense-MLP scope adds
  just 9 modules (`mlp.gate_proj` / `up_proj` / `down_proj`) on top of the routed
  experts. The vision tower reuses those same leaf names, so a single `*visual*`
  disable is appended **last** to keep `model.visual.*` in BF16. It pins
  `layerwise.enable=false`, which this VLM requires because its decoder layers
  nest under `model.language_model.layers`. The MTP layer is not built by the HF
  class at `num_hidden_layers: 45`, so it is neither quantized nor exported.
  (For plain experts-only NVFP4 on this model, use the general
  `general/ptq/nvfp4_experts_only-kv_fp8_cast` — the model-specific delta here is
  the dense-MLP scope plus the vision-tower exclusion.)

*Why special:* unlike any general recipe, each is pinned to one checkpoint and
captures a model-specific deviation a portable general recipe can't express. Most
**mix FP8 and NVFP4 across different component types — or individual layers** —
and hardcode the precise published layout (for Super, matched on both HF and
Megatron-Core module names) rather than a portable wildcard scheme. GLM-5.3-Flash
is the exception: its deviation is a model-specific *scope* — a wildcard scheme
plus a load-bearing vision-tower exclusion and the VLM-required
`layerwise.enable=false` — rather than a per-component precision map.

### Checkpoint aliases — `models/<org>/<checkpoint>`

Some published checkpoints use a scheme a portable recipe already produces, so their
entry is a thin **alias** that imports that recipe wholesale and overrides only
`metadata` (see [`models/README.md`](models/README.md) for the format). Other
model-specific entries also pin calibration settings, as noted below:

- **`models/deepseek-ai/DeepSeek-V4-Flash-0731/ptq/iq2_xxs_experts_only-gptq`**
  applies IQ2_XXS to routed-expert weights with layerwise GPTQ: 256-column blocks,
  damping 0.3, and importance weighting. Shared experts, attention and MTP are not
  selected. With Megatron-Bridge, use `--no_moe_grouped_gemm` for per-expert linears
  and `--output_qdq_weight` to prepare an uncompressed QAD student.
- **`models/moonshotai/Kimi-K2.6/ptq/nvfp4_experts_only_mse-kv_fp8_cast`** aliases the general
  `general/ptq/nvfp4_experts_only_mse-kv_fp8_cast` — expert-only NVFP4 with MSE-swept static
  weight scales and dynamic inputs, plus an FP8 KV cache in cast mode — as published in
  `nvidia/Kimi-K2.6-NVFP4`.
- **`models/Qwen/Qwen3.5-397B-A17B/ptq/nvfp4_experts_mse-fp8_rest-kv_fp8`** aliases the
  `qwen3_5_moe` architecture recipe
  `model_type/qwen3_5_moe/ptq/nvfp4_experts_mse-fp8_rest-kv_fp8` — NVFP4 (MSE static weights)
  on the routed experts, ModelOpt-default FP8 elsewhere, and an FP8 KV cache — as published in
  `nvidia/Qwen3.5-397B-A17B-NVFP4-V2`.
- **`models/moonshotai/Kimi-K2.7-Code/ptq/nvfp4_experts_only_input_scale1-kv_fp8_cast`**
  aliases `general/ptq/nvfp4_experts_only_input_scale1-kv_fp8_cast` — expert-only NVFP4 with
  the expert `input_scale` pinned to 1.0 (no activation calibration) and an FP8 KV cache in
  cast mode — as published in `nvidia/Kimi-K2.7-Code-NVFP4`.
- **`models/google/gemma-4-26B-A4B-it/ptq/nvfp4_experts_only-kv_fp8_cast`** and
  **`models/google/diffusiongemma-26B-A4B-it/ptq/...`** alias
  `general/ptq/nvfp4_experts_only-kv_fp8_cast` — expert-only NVFP4 with max calibration and an
  FP8 KV cache in cast mode — as published in `nvidia/Gemma-4-26B-A4B-NVFP4` and
  `nvidia/diffusiongemma-26B-A4B-it-NVFP4`.
- **`models/zai-org/GLM-5.2/ptq/nvfp4_experts_only_input_scale1-kv_fp8_cast`** aliases
  `general/ptq/nvfp4_experts_only_input_scale1-kv_fp8_cast` — expert-only NVFP4 with the
  expert `input_scale` pinned to 1.0 and an FP8 KV cache in cast mode — as published in
  `nvidia/GLM-5.2-NVFP4`.
- **`models/zai-org/GLM-5.1/ptq/nvfp4_experts_only-kv_fp8_cast`** aliases
  `general/ptq/nvfp4_experts_only-kv_fp8_cast` — expert-only NVFP4 with calibrated
  activation scales and an FP8 KV cache in cast mode — as published in
  `nvidia/GLM-5.1-NVFP4`. Unlike GLM-5.2, this release's exported expert `input_scale`
  tensors are calibrated rather than pinned to 1.0.
- **`models/MiniMaxAI/MiniMax-M2.5/ptq/nvfp4_experts_only-kv_fp8_cast`** aliases
  `general/ptq/nvfp4_experts_only-kv_fp8_cast` — expert-only NVFP4 with an FP8 KV cache in
  cast mode — as published in `nvidia/MiniMax-M2.5-NVFP4`.
- **`models/deepseek-ai/DeepSeek-V3.1/ptq/nvfp4_omlp_only-kv_fp8_cast`**,
  **`models/deepseek-ai/DeepSeek-V3.2/ptq/...`**,
  **`models/Qwen/Qwen3-235B-A22B-Instruct-2507/ptq/...`** and
  **`models/Qwen/Qwen3-235B-A22B-Thinking-2507/ptq/...`** all alias
  `general/ptq/nvfp4_omlp_only-kv_fp8_cast` — NVFP4 on the attention `o_proj` and the
  MLP/MoE layers, FP8 KV cache in cast mode — as published in the matching
  `nvidia/<model>-NVFP4` releases.
- **`models/Qwen/Qwen3.6-27B/ptq/w4a16_nvfp4_mse-fp8_attn-kv_fp8_cast`** aliases the
  `qwen3_5` architecture recipe — W4A16 NVFP4 with MSE weight scales, FP8 attention and an
  FP8 KV cache in cast mode — as published in `nvidia/Qwen3.6-27B-NVFP4`. The release also
  carries `input_scale` parameters on its W4A16 layers from a separate calibration pass;
  the recipe reproduces the evaluated W4A16 scheme, not those extra scales.
- **`models/MiniMaxAI/MiniMax-M3/ptq/mxfp8_nvfp4_experts`** aliases the `minimax_m3_vl`
  architecture recipe — MXFP8 language-model linears with MSE-calibrated NVFP4 routed
  experts at `input_scale` 1.0 — as published in `nvidia/MiniMax-M3-NVFP4`.

---

For the full catalog and how to pick a starting recipe for a given model, see
[`README.md`](README.md).
