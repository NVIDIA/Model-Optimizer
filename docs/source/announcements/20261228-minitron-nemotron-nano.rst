:orphan:

Minitron Pruning + Distillation Results for Nemotron Nano 2 and Nemotron 3 Nano
################################################################################

:Author: Model Optimizer Team
:Date: December 28, 2026
:Tags: pruning, minitron, distillation, megatron-bridge, nemotron

Two earlier Model Optimizer tutorials pruned Nemotron models with Minitron and recovered their
accuracy with Megatron-Bridge knowledge distillation: **Nemotron-Nano-9B-v2** (dense
Mamba-Transformer, 9B → 7B) and **Nemotron-3-Nano-30B-A3B** (MoE Mamba-Transformer, 31.6B/A3.6B →
22B/A3.0B). This page keeps their results and main findings.

Both tutorials are deprecated in Model Optimizer 0.50 and will be removed in 0.51. The maintained
prune + distill recipe is the
`Nemotron-3.5-Lightning-30B-A3B tutorial <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/megatron_bridge/tutorials/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16>`__.
It applies the same 31.6B/A3.6B → 22.3B/A3.0B compression and 100B-token two-phase schedule as
Nemotron-3-Nano, and reaches a similar recovery (about 97% of the teacher on the benchmarks both
report). The full tutorials stay available in the 0.50.0 release:
`Nemotron-3-Nano-30B-A3B <https://github.com/NVIDIA/Model-Optimizer/tree/0.50.0/examples/megatron_bridge/tutorials/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16>`__
and
`Nemotron-Nano-9B-v2 <https://github.com/NVIDIA/Model-Optimizer/tree/0.50.0/examples/pruning/minitron/NVIDIA-Nemotron-Nano-9B-v2>`__.

Results were produced with ModelOpt 0.45.0 on ``nvcr.io/nvidia/nemo:26.04`` (Nemotron-3-Nano) and
ModelOpt 0.44.0 on ``nvcr.io/nvidia/nemo:26.02`` (Nemotron-Nano-9B-v2). Each tutorial evaluated all
of its models, including the official ones, with one NeMo Evaluator setup, so compare numbers only
within a table.

Nemotron-3-Nano-30B-A3B: 31.6B/A3.6B → 22B/A3.0B
************************************************

Pruning narrowed the search to at most 30% of each width and 15% of the layers. Distillation used
a 30% pretraining + 70% post-training blend (math 27, code 20, science 13, instruction following
5, tool calling 5) for 80B tokens at 8K, then 20B tokens at 32K.

.. image:: assets/minitron-nemotron-3-nano-learning-curves.png
   :alt: Benchmark recovery of the pruned Nemotron-3-Nano student during distillation.

.. list-table:: Values are mean ± std across repeats.
   :header-rows: 1
   :widths: 30 8 10 10 10 10 10 8 10 8

   * - Model
     - MMLU-Pro
     - GPQA Diamond
     - GPQA (tools)
     - LiveCodeBench v6
     - AIME 2025
     - AIME 2025 (tools)
     - IFBench
     - SciCode (Subtask)
     - Average
   * - Pruned, no distillation
     - 47.8
     - 33.5 ± 2.3
     - 34.2 ± 3.0
     - 26.7 ± 1.3
     - 15.1 ± 3.8
     - 17.8 ± 5.5
     - 39.9
     - 13.1 ± 1.8
     - 28.5
   * - Distilled, 80B tokens @ 8K
     - 76.7
     - 68.7 ± 3.1
     - 68.2 ± 1.8
     - 63.9 ± 0.9
     - 81.6 ± 6.0
     - 93.4 ± 4.6
     - 69.0
     - 28.5 ± 2.7
     - 68.8
   * - **Distilled, + 20B tokens @ 32K (BF16)**
     - **76.7**
     - **68.9 ± 2.5**
     - **71.4 ± 2.1**
     - **65.1 ± 1.0**
     - **86.4 ± 3.7**
     - **97.2 ± 3.3**
     - **69.2**
     - **28.8 ± 1.7**
     - **70.5**
   * - Distilled + FP8 PTQ
     - 75.9
     - 71.1 ± 1.4
     - 70.4 ± 1.1
     - 64.8 ± 0.9
     - 87.0 ± 4.2
     - 95.1 ± 4.8
     - 68.2
     - 28.7 ± 2.5
     - 70.2
   * - Official Nemotron-3-Nano-30B-A3B-BF16
     - 78.2
     - 70.3 ± 1.7
     - 74.2 ± 1.9
     - 68.9 ± 0.9
     - 86.8 ± 4.4
     - 97.7 ± 3.3
     - 69.2
     - 31.8 ± 1.2
     - 72.1

vLLM throughput on one H100 (input 32,768 tokens, output 1,024):

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Checkpoint
     - Weight memory
     - Output tokens/s
     - Speedup
   * - Nemotron-3-Nano-30B-A3B-BF16 (official)
     - 58.9 GiB
     - 598
     - 1.0×
   * - Nemotron-3-Nano-30B-A3B-FP8 (official)
     - 31.4 GiB
     - 1,323
     - 2.2×
   * - Pruned 22B/A3.0B, BF16
     - 41.5 GiB
     - 1,190
     - 2.0×
   * - Pruned 22B/A3.0B, FP8
     - 22.8 GiB
     - 1,576
     - 2.6×

Findings:

* **Pruning search.** Good candidates kept at least 48 layers and a Mamba state of at least 3,072
  (heads and head dimension shrunk together, 56×56 or 64×64). Keeping the original hidden size of
  2,688 while pruning everything else was consistently bad; 2,304–2,560 worked. MoE dimensions
  mattered little once those were set.
* **The pruning proxy score separated the top two candidates.** After 2.5B and 20B tokens of
  distillation, the best candidate by pruned-model MMLU beat the second best on most benchmarks
  (AIME 79.8 vs 54.0 at 20B tokens). When top candidates score within 2–3% of each other, a short
  distillation of each is the safer way to choose.
* **Tool-calling data helped GPQA.** Adding a 5% tool-calling share raised GPQA Diamond (no tools
  at eval time) at every checkpoint, by 0.6–2.7 points, and left the other benchmarks about flat.
* **A short 32K phase is high leverage.** 200 iterations at 32K after the 8K phase raised AIME 2025
  by 6.3 points, GPQA by 2.1 and LiveCodeBench by 1.2. Longer 32K training added little.

Nemotron-Nano-9B-v2: 9B → 7B
****************************

Distillation used a 30% pretraining + 70% post-training blend (math 30, code 20, science 15,
instruction following 5) at 8K for up to 80B tokens.

.. image:: assets/minitron-nemotron-nano-9b-v2-learning-curves.png
   :alt: Benchmark recovery of the pruned Nemotron-Nano-9B-v2 student during distillation.

.. list-table::
   :header-rows: 1
   :widths: 28 8 8 9 10 9 8 8 8 8

   * - Model
     - MMLU
     - MMLU-Pro
     - GPQA Diamond
     - LiveCodeBench v6
     - AIME 2025
     - Math 500
     - IFEval
     - SciCode (Subtask)
     - Average
   * - Pruned 7B, no distillation
     - 67.8
     - 11.9
     - 17.7
     - 1.4
     - 0.4
     - 6.0
     - 41.8
     - 0.1
     - 18.4
   * - Distilled, 2.5B tokens
     - 70.7
     - 68.4
     - 52.7
     - 57.0
     - 60.7
     - 93.7
     - 63.2
     - 12.2
     - 59.8
   * - **Distilled, 80B tokens**
     - **72.2**
     - **73.0**
     - **56.9**
     - **62.6**
     - **72.6**
     - **95.8**
     - **66.2**
     - **21.3**
     - **65.1**
   * - Nemotron-Nano-9B-v2 (official)
     - 74.7
     - 74.9
     - 56.1
     - 64.4
     - 73.7
     - 95.9
     - 65.8
     - 23.1
     - 66.1
   * - Nemotron-Nano-12B-v2 (official)
     - 78.5
     - 77.9
     - 58.2
     - 66.6
     - 74.4
     - 96.9
     - 67.9
     - 29.0
     - 68.7

vLLM throughput on one H100: the pruned 7B ran at 1.21× the official 9B in BF16 (963 vs 794 output
tokens/s) and at 1.44× with FP8 (1,147 tokens/s).

Findings:

* **Most accuracy returns within 2.5B tokens.** Math 500, IFEval, MMLU and SciCode were close to
  their final values by 2.5–20B tokens; AIME, MMLU-Pro and GPQA kept improving to 80B.
* **The 7B student is closer to the 9B than the 9B is to the 12B.** Both steps remove about 25%
  of the parameters. The distilled 7B trails the 9B by 1.0 points on average and beats it on GPQA
  and IFEval; the official 9B trails the 12B by 2.6.
* **Science data needs enough unique tokens.** Small MCQ and RQA sets repeated about 14 times over
  training made GPQA unstable. Taking science mostly from the larger Post-Training-v1 STEM split
  fixed it.
* **60–80B tokens was the best stopping point** for this blend; SciCode and AIME degraded at
  100B.
