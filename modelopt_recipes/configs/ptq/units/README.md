# PTQ Config Units

Reusable building blocks for composing PTQ quantization configurations.
Each file defines one or more `quant_cfg` entries that can be imported
into recipes or presets via `$import`.

Every reusable snippet imported via an `imports` section must declare a
`# modelopt-schema: ...` preamble. Unit snippets use either
`QuantizerCfgEntry` for one entry or `QuantizerCfgListConfig` for a list
of entries; the loader uses that schema to validate the snippet and to
choose append vs splice semantics for list imports.

Units are **not** standalone configs — they don't have `algorithm` or
`metadata`. They are meant to be composed into complete configs by
recipes (under `general/` or `models/`) or presets (under `presets/`).

| File | Description |
|------|-------------|
| `base_disable_all.yaml` | Deny-all entry: disables all quantizers as the first step |
| `default_disabled_quantizers.yaml` | Standard exclusions (LM head, routers, BatchNorm, etc.) |
| `kv_fp8.yaml` | FP8 E4M3 KV cache quantizer entry; supported on Hopper+ GPUs |
| `kv_fp8_affine.yaml` | FP8 E4M3 affine KV cache quantizer entries; supported on Hopper+ GPUs |
| `kv_fp8_cast.yaml` | FP8 E4M3 KV cache with constant amax (skips KV calibration); supported on Hopper+ GPUs |
| `kv_nvfp4.yaml` | NVFP4 KV cache quantizer entry, read as FP8 (`nvfp4_fp8_upcast`); supported on Blackwell+ GPUs |
| `kv_nvfp4_affine.yaml` | NVFP4 affine KV cache quantizer entries; supported on Blackwell+ GPUs |
| `kv_nvfp4_cast.yaml` | NVFP4 KV cache read as FP8 (`nvfp4_fp8_upcast`), with constant amax (skips KV calibration); supported on Blackwell+ GPUs |
| `kv_nvfp4_rotate.yaml` | NVFP4 rotated KV cache quantizer entries, read as FP8 (`nvfp4_fp8_upcast`); supported on Blackwell+ GPUs |
| `q_fp8_cast.yaml` | Opt-in FP8 E4M3 query cast with scale 1 (constant amax), for engines that run FP8 attention over a quantized KV cache; import after a KV unit |
| `kv_nvfp4_mla.yaml` | Fake quantization of the vLLM MLA KV cache: NVFP4 latent read as BF16 (`*kv_c_bmm_quantizer`, plain NVFP4, global scale fixed to 1) and FP8 RoPE key (`*k_pe_bmm_quantizer`, scale 1); compute capability 8.9+ GPUs |
| `mamba_moe_disabled_quantizers.yaml` | Shared Mamba-MoE quantizer exclusions |
| `w8a8_fp8_fp8.yaml` | FP8 weight + activation quantizer entries (W8A8); supported on Hopper+ GPUs |
| `w4a4_nvfp4_nvfp4.yaml` | NVFP4 weight + activation quantizer entries (W4A4); supported on Blackwell+ GPUs |
| `block_sparse_moe_nvfp4.yaml` | NVFP4 W4A4 on `*block_sparse_moe*` weight/input quantizers |
| `experts_nvfp4.yaml` | NVFP4 W4A4 on `*.experts.*` weight/input quantizers |
| `mixer_mlp_nvfp4.yaml` | NVFP4 W4A4 on dense `*.mixer.{up,down}_proj` weight/input quantizers |
| `attention_qkv_fp8.yaml` | FP8 E4M3 on attention q/k/v bmm and softmax quantizers |
| `gdn_state_fp8_dynamic.yaml` | FP8 E4M3 dynamic fake quantization of the GatedDeltaNet recurrent state (per sequence, head and 64-column tile) at serving cache boundaries; requires an explicit serving execution policy |
| `gdn_prefill_fp8_dynamic.yaml` | Dynamic per-row FP8 operands at the eight real GDN prefill GEMMs; experimental training emulation |
| `gdn_prefill_nvfp4_dynamic.yaml` | Dynamic NVFP4 operands at the eight real GDN prefill GEMMs, isolated per chunk/head; experimental training emulation |
| `linear_attention_state_nvfp4_dynamic.yaml` | Dynamic NVFP4 GDN/KDA state QDQ with request- and head-local global scales and block16 E4M3 block scales; the [complete training recipe](../../../general/ptq/linear_attention_state_nvfp4_dynamic.yaml) uses working-state readout |
| `indexer_k_nvfp4.yaml` | NVFP4 fake quantization of the sparse-attention indexer key cache (`*indexer_k_quantizer`), global scale fixed to 1; Blackwell+ GPUs |
| `indexer_q_nvfp4.yaml` | NVFP4 fake quantization of the sparse-attention indexer query (`*indexer_q_quantizer`), global scale fixed to 1; Blackwell+ GPUs |
| `moe_dispatch_nvfp4.yaml` | NVFP4 fake quantization of the MoE expert-parallel dispatch (`*dispatch_quantizer`, vLLM); Blackwell+ GPUs |
| `moe_combine_nvfp4.yaml` | NVFP4 fake quantization of the MoE expert-parallel combine (`*combine_quantizer`, vLLM); Blackwell+ GPUs |

NVFP4 KV units follow how vLLM reads the cache: the MLA latent (`kv_nvfp4_mla`) is read as BF16,
so it uses plain NVFP4; the other NVFP4 KV units are read as FP8, so they use `nvfp4_fp8_upcast`.

`q_fp8_cast` is opt-in because the query cast depends on the engine and attention kernel. Kernels
that run FP8 attention cast the query to FP8 with scale 1: in vLLM, FA3 on Hopper, FlashInfer
TRT-LLM-gen on Blackwell, Triton and dense FlashMLA; in SGLang, FA3 and TRT-LLM MHA on Blackwell;
in TRT-LLM, the NVFP4 KV cache path. Kernels that dequantize K/V instead keep a BF16 query, for
example FlashInfer XQA decode on Hopper and the sparse FlashMLA NVFP4 MLA cache (`kv_nvfp4_mla`).

## Linear-attention NVFP4 state

`linear_attention_state_nvfp4_dynamic.yaml` enables NVFP4 E2M1 state QDQ with
16-value blocks, E4M3 block scales, a request- and head-local dynamic global scale,
and identity backward.
Use it with the serving phase policy in a state-QAT recipe. This is fake QDQ:
state storage remains floating point, and vLLM engine support is separate.
