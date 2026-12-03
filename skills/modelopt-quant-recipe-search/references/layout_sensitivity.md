# Layout sensitivity: measured NVFP4/FP8 maps

PTQ results from four models, each cell Δ accuracy vs the baseline in pp / mean reasoning length vs the baseline,
paired per question. Standard repeats: GPQA-D x16, SciCode x8, IFBench x5, AA-LCR x16. **Bold** cells fail a gate
(Δ < -1 pp beyond noise, or length over +10%, +20% on AA-LCR). Use these maps as priors, not rules.

## Cross-model pattern

- **Routed experts and dense MLP tolerate NVFP4 W4A4** on all four models.
- **Groups every token passes through are length-sensitive in NVFP4:** attention, linear attention (GDN) and shared
  experts. They cost 10-50% length, usually before accuracy moves.
- **Global-layer o_proj drives long-context length.** Per layer, global attention is about 3x as sensitive as
  sliding-window attention or GDN.
- **Dynamic block FP8 (128x128 weights, per-token-group activations) on those groups is nearly free.** Static
  per-tensor FP8 and RTN NVFP4 on attention added length; GPTQ fixed NVFP4 QKV and lm_head.

## Gemma-4-31B-IT (dense, sliding-window and global attention; baseline BF16)

| Layout | Size | AA-LCR | SciCode | GPQA | IFBench |
| --- | --- | --- | --- | --- | --- |
| MLP NVFP4 | 32.6 GB | +0.4 / 0.93 | -0.5 / 1.04 | -0.9 / 0.99 | -0.7 / 1.05 |
| + sliding-window attention | 23.1 GB | -0.9 / 1.02 | -1.7 / 1.05 | -1.4 / 1.04 | -1.3 / **1.15** |
| + global q/k | 21.7 GB | -1.3 / 1.07 | -0.5 / 1.06 | -1.8 / 1.03 | -1.0 / **1.15** |
| + global o_proj (all linears NVFP4) | 20.5 GB | -0.3 / **1.50** | +0.1 / 1.08 | -1.7 / 1.05 | -1.2 / **1.20** |
| MLP NVFP4, all attention block FP8 | 24.2 GB | -0.8 / 1.15 | -1.8 / 1.07 | -0.4 / 0.99 | -1.0 / 1.04 |

The last row passes every gate without QAD. QAD did not beat any Gemma PTQ.

## Qwen3.5-122B-A10B (MoE with GDN; baseline BF16)

| Layout | Size | AA-LCR | SciCode | GPQA | IFBench |
| --- | --- | --- | --- | --- | --- |
| Routed experts NVFP4 | 83.5 GB | -0.1 / 1.02 | +0.7 / 1.03 | -0.9 / 1.01 | -1.1 / 1.04 |
| + shared experts | 82.8 GB | -2.0 / 1.15 | +0.3 / **1.21** | -1.2 / 1.01 | -2.3 / 1.12 |
| + GDN projections | 78.3 GB | **-3.8 / 1.26** | -0.7 / **1.42** | -0.5 / 1.07 | -3.1 / **1.17** |
| + full attention (all linears NVFP4) | 76.9 GB | -3.8 / 1.22 | +0.8 / **1.52** | -2.2 / 1.08 | **-3.5 / 1.18** |
| Experts NVFP4, GDN and attention block FP8 | 78.7 GB | -1.7 / 1.04 | -0.9 / **1.25** | -1.1 / 1.02 | **-4.5 / 1.13** |

- Routed experts only passes as PTQ.
- All-token QAD recovered the shared-experts layout to within noise of BF16, and the all-NVFP4 layout's SciCode
  length to 0.98x.

## MiMo-V2.6-Flash (309B MoE; baseline: original MXFP4 experts, FP8 QKV, BF16 o_proj and lm_head)

| Group change | Result |
| --- | --- |
| Experts NVFP4 + QKV NVFP4 W4A4, RTN | **GPQA 1.16, IFBench 1.10, SciCode 1.14** (accuracy fine) |
| Same with GPTQ QKV (+ smoothing for A4) | 1.03-1.06, passes |
| + o_proj NVFP4 W4A4, any layer count | **AA-LCR 1.27-1.43, SciCode 1.16-1.24** after every QAD tried; grows with layer count |
| + o_proj static per-tensor FP8 | **SciCode 1.15** at PTQ, 1.13 after QAD |
| + o_proj dynamic block FP8, + lm_head NVFP4 GPTQ | 0.99-1.07, passes all six benchmarks at PTQ |
| + o_proj MXFP8 | **AA-LCR -1.9 pp** |

NVFP4 experts store one FP8 scale per 16 values against MXFP4's E8M0 per 32, so the NVFP4 checkpoint is 3-5% larger
than the original.

## Qwen3.8-27B (dense, hybrid GDN and attention; baseline BF16)

MLP NVFP4 + FP8 attention is the published layout. QAD recovered NVFP4 on the middle GDN layers but not on full
attention.

## Serving notes (vLLM v0.31.0, GB300)

- **Dynamic block FP8 o_proj** is about 1-2% slower than BF16. It runs a separate activation-cast kernel, because vLLM
  fuses output quantization into attention only for static per-tensor FP8 or NVFP4, and only on some backends.
- **Static per-tensor FP8** reaches BF16 speed only with `VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel`.
  The default FlashInfer path was up to 13% slower from per-call host overhead.
