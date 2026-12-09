:orphan:

DeepSeek-V4-Flash at 2 Bits per Routed Expert Weight: IQ2_XXS PTQ Recipes and QAD
#################################################################################

:Author: Model Optimizer Team
:Date: December 9, 2026
:Tags: quantization, ggml, iq2, gptq, qad, megatron-bridge

This post introduces the IQ2_XXS post-training quantization (PTQ) recipe and
quantization-aware distillation (QAD) results for DeepSeek-V4-Flash-0731. Applying
IQ2_XXS to the main routed experts reduces checkpoint tensor storage by
**45.4%, from 166.88 GB to 91.13 GB**, while all other tensors retain their source
formats. The packed PTQ checkpoint can run on a single
`128 GB NVIDIA DGX Spark <https://www.nvidia.com/en-us/products/workstations/dgx-spark/>`__
using the tested vLLM ``0.32.0rc1.dev59+g6849ca696`` build with b12x ``1.5.1`` and
compatibility patches.

.. image:: assets/deepseek-v4-flash-iq2-checkpoint-storage.png
   :alt: Reference checkpoint tensor storage on the same scale with a dashed line at 128 GB: official MXFP4 totals 166.88 GB with 147.17 GB of routed experts; packed IQ2_XXS totals 91.13 GB with 71.42 GB of routed experts
   :width: 100%

**Figure 1. Official MXFP4 and packed IQ2_XXS tensor storage, with a dashed 128 GB
reference line.** Green shows routed experts; blue and grey show the unchanged
19.71 GB of other tensors, including the three auxiliary MTP/DSpark blocks.

Recipe comparison
*****************

We compare three IQ2_XXS recipes against the official MXFP4 checkpoint:

* **IQ2_XXS (PTQ):** direct quantization of routed-expert weights, without GPTQ,
  calibration, or training.
* **GPTQ (PTQ):** GPTQ with Nemotron Cascade 2 calibration data, followed by
  QDQ student initialization.
* **GPTQ + QAD, step 500:** the same GPTQ student after 500 full-rank QAD updates
  to routed-expert weights, using the frozen official model as teacher.

All IQ2_XXS results use fake-quantized HF exports.

.. image:: assets/deepseek-v4-flash-iq2-recovery-highlights.png
   :alt: Mean accuracy recovery: direct IQ2_XXS PTQ 78.36 percent, GPTQ PTQ 90.45 percent, GPTQ plus QAD at step 500 91.47 percent, and official MXFP4 100 percent
   :width: 100%

**Figure 2. Mean accuracy recovery:** GPTQ adds **12.09 percentage points** over
direct PTQ; 500 QAD steps add another **1.02 points**.

.. image:: assets/deepseek-v4-flash-iq2-recipe-comparison.png
   :alt: Score differences from official MXFP4 for direct IQ2_XXS PTQ, GPTQ PTQ, and GPTQ plus QAD at step 500 across five accuracy benchmarks and their mean
   :width: 100%

**Figure 3. Benchmark score differences from official MXFP4 (percentage points).**

Scores are percentages; ± denotes the reported standard error across repeats.

.. list-table::
   :header-rows: 1
   :widths: 32 17 17 17 17

   * - Benchmark
     - Official MXFP4
     - IQ2_XXS (PTQ)
     - GPTQ (PTQ)
     - GPTQ + QAD, step 500
   * - GPQA
     - 90.28 ± 0.27
     - 84.09 ± 0.84
     - 88.64 ± 0.38
     - 87.25 ± 0.23
   * - SciCode (subtasks)
     - 50.20 ± 0.46
     - 41.38 ± 0.60
     - 47.42 ± 0.66
     - 48.41 ± 0.76
   * - HLE
     - 37.03
     - 20.95
     - 31.00
     - 33.04
   * - AA-LCR
     - 72.50 ± 0.61
     - 69.06 ± 0.70
     - 73.56 ± 0.72
     - 72.69 ± 0.55
   * - AA-Omniscience accuracy
     - 45.35 ± 0.43
     - 29.20†
     - 33.73 ± 0.43
     - 33.90 ± 0.50
   * - AA-Omniscience non-hallucination
     - 4.03 ± 0.25
     - 2.54†
     - 3.62 ± 0.21
     - 4.01 ± 0.18
   * - **Mean accuracy recovery**
     - **100.00%**
     - **78.36%†**
     - **90.45%**
     - **91.47%**
   * - **Mean verbosity change**
     - **0.00%**
     - **+69.95%‡**
     - **+3.69%**
     - **+2.25%**

Means use five equally weighted benchmarks relative to official MXFP4 unless
noted; AA-Omniscience is counted once, and verbosity includes reasoning tokens.

† PTQ's AA-Omniscience evaluation missed 13 of 6,000 responses due to timeouts.
Reported scores give those missing responses zero credit.

‡ PTQ verbosity averages four benchmarks; AA-Omniscience token lengths are
unavailable.

Reproducing the workflow
************************

The steps follow the `Qwen3.6-35B-A3B tutorial <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/megatron_bridge/tutorials/Qwen3.6-35B-A3B>`__:
PTQ with ``examples/megatron_bridge/quantize.py``, QAD with ``distill.py``, export
with ``export_quantized_megatron_to_hf.py``, and evaluation with NeMo Evaluator.
Only the differences for DeepSeek-V4-Flash-0731 are listed here. Cluster-specific
``torchrun`` rendezvous options are omitted below.

1. Prepare the inputs
=====================

Use `Nemotron-Cascade-2-SFT-Data`_ and the `dataset preparation guide`_ to prepare
calibration text and assistant-masked training data. Calibration JSONL should
contain ``{"text": "<conversation rendered for DeepSeek>"}`` records; QAD chat
JSONL should contain ``{"messages": [...]}`` records. Select dataset subsets
explicitly during preparation. The CLI does not accept a Cascade 2 subset flag.

.. code-block:: bash

   export OUTPUT_ROOT=/output/dsv4-iq2
   export CALIB_TEXT_JSONL=/data/cascade2-calibration-text.jsonl
   export TRAIN_CHAT_JSONL=/data/cascade2-train.jsonl
   export VALID_CHAT_JSONL=/data/cascade2-validation.jsonl

2. Quantize routed experts and save QDQ weights
===============================================

Use the bundled :download:`routed-expert IQ2_XXS GPTQ recipe <../../../modelopt_recipes/models/deepseek-ai/DeepSeek-V4-Flash-0731/ptq/iq2_xxs_experts_only-gptq.yaml>`.
Run on two nodes with four GPUs each:

.. code-block:: bash

   torchrun --nnodes 2 --nproc_per_node 4 \
     examples/megatron_bridge/quantize.py \
     --hf_model_name_or_path "<deepseek-v4-flash>" --trust_remote_code \
     --recipe modelopt_recipes/models/deepseek-ai/DeepSeek-V4-Flash-0731/ptq/iq2_xxs_experts_only-gptq.yaml \
     --tp_size 1 --pp_size 1 --cp_size 1 --ep_size 8 \
     --no_moe_grouped_gemm --dsa_kernel_backend cudnn \
     --calib_dataset_name "$CALIB_TEXT_JSONL" \
     --calib_num_samples 256 --calib_batch_size 1 --seq_length 32768 \
     --output_qdq_weight --skip_generate \
     --export_megatron_path "$OUTPUT_ROOT/ptq-qdq"

* ``--no_moe_grouped_gemm`` selects per-expert linears. Save the student
  uncompressed and without adapters.
* ``--output_qdq_weight`` initializes QDQ weights while preserving the GPTQ
  payloads, fixed super-block scales, and FP32 importance.

The native checkpoint also saves the original GPTQ codes and local-scale indices, along
with super-block scales and FP32 importance. During QAD, the codes and local-scale
indices can change, while the super-block scales and importance stay fixed.

.. image:: assets/deepseek-v4-flash-iq2-qad-initialization.png
   :alt: Assistant-token KL over the first ten steps: unrounded GPTQ weights spike to 0.46189 at step three, while QDQ-initialized GPTQ weights remain near 0.04 to 0.05
   :width: 100%

**Figure 4. Example of GPTQ initialization comparison.**

Without ``--output_qdq_weight``, QAD updates GPTQ's unrounded weights, so early
steps can cross IQ2 code boundaries and cause a loss bump. QDQ initialization
starts from decoded IQ2 values, reducing this initial mismatch.

See the public `QDQ preparation documentation`_.

3. Run routed-expert QAD
========================

.. admonition:: QAD hyperparameters and optimizer configuration
   :class: dropdown

   .. list-table::
      :header-rows: 1
      :widths: 45 55

      * - Setting
        - Measured value
      * - Hardware
        - 32 nodes × 4 GPUs (128 GPUs)
      * - Optimizer updates
        - 500
      * - Trainable weights
        - Routed-expert projections, full rank
      * - Teacher
        - Frozen
      * - Micro-batch / global batch
        - 2 / 256 samples
      * - Sequence length
        - 32,768 tokens
      * - TP / PP / CP / EP
        - 1 / 1 / 4 / 64
      * - Distillation loss
        - Top-4096 logit KL; assistant tokens
      * - Optimizer
        - Adam; precision-aware optimizer disabled
      * - Adam betas
        - (0.9, 0.95)
      * - Adam epsilon
        - ``1e-8``
      * - Weight decay
        - 0.033, constant
      * - Gradient clipping
        - 1.0
      * - Peak / minimum learning rate
        - ``1e-5`` / ``5e-6``
      * - Warmup
        - 10 steps
      * - LR schedule
        - Cosine; decay horizon 500 updates
      * - Seed
        - 1234

   Some optimizer settings are not exposed as CLI flags. Add these assignments
   after ``distributed_fused_adam_with_cosine_annealing(...)`` in ``distill.py``:

   .. code-block:: python

      optimizer_config.optimizer = "adam"
      optimizer_config.use_precision_aware_optimizer = False
      optimizer_config.adam_beta1 = 0.9
      optimizer_config.adam_beta2 = 0.95
      optimizer_config.adam_eps = 1e-8
      optimizer_config.weight_decay = 0.033
      optimizer_config.clip_grad = 1.0
      scheduler_config.lr_decay_style = "cosine"
      scheduler_config.lr_decay_iters = args.train_iters
      scheduler_config.start_weight_decay = 0.033
      scheduler_config.end_weight_decay = 0.033
      scheduler_config.weight_decay_incr_style = "constant"

Apply the optimizer configuration above, then run on 32 nodes with four GPUs each:

.. code-block:: bash

   torchrun --nnodes 32 --nproc_per_node 4 \
     examples/megatron_bridge/distill.py \
     --student_hf_path "<deepseek-v4-flash>" --teacher_hf_path "<deepseek-v4-flash>" \
     --student_megatron_path "$OUTPUT_ROOT/ptq-qdq" --trust_remote_code \
     --tp_size 1 --pp_size 1 --cp_size 4 --ep_size 64 \
     --no_moe_grouped_gemm --dsa_kernel_backend cudnn --freeze_mtp \
     --trainable_params \
       '*.local_experts.*.linear_fc1.weight' \
       '*.local_experts.*.linear_fc2.weight' \
     --sft --sft_hf_dataset "$TRAIN_CHAT_JSONL" \
     --sft_hf_validation "$VALID_CHAT_JSONL" --sft_loss_mode assistant \
     --sft_in_batch_packing --moe_aux_loss_coeff 0 \
     --seq_length 32768 --mbs 2 --gbs 256 --seed 1234 \
     --train_iters 500 --kd_loss_alpha 1 --logit_kl_top_k 4096 \
     --lr 1e-5 --min_lr 5e-6 --lr_warmup_iters 10 \
     --recompute_granularity full --recompute_method uniform --recompute_num_layers 1 \
     --eval_interval 50 --eval_iters 1 --save_interval 100 --no_async_save \
     --output_dir "$OUTPUT_ROOT/qad"

Each trainable pattern must match every local model chunk. Retain the saved
tensor-parallel layout for GGML state. On resume, restore the trained weights,
FP32 optimizer masters, optimizer state, RNG, and counters from the native QAD
checkpoint; do not recreate the student from its PTQ export.

4. Export for deployment
========================

We verified the step-500 packed IQ2_XXS HF export against the evaluated checkpoint,
excluding MTP/DSpark blocks.

Packed export uses stock Megatron-Bridge's ``AutoBridge.save_hf_pretrained_modelopt()``
with ModelOpt's `GGML metadata fix PR #3805`_. After completing the
`Megatron-Bridge prerequisites`_, install the revision below for both export steps.
The PTQ recipe is bundled with this announcement, not this exporter-only revision.
Install the revision after completing the PTQ and QAD steps above.

.. code-block:: bash

   git fetch https://github.com/NVIDIA/Model-Optimizer.git \
     9953b98a72ee29a88090870ec33460963af1f36f
   git switch --detach FETCH_HEAD
   python -m pip install --no-deps -e .

Validation reused the earlier full-size stock Bridge export and checked codec and
metadata equivalence for this fix; the public revision was not rerun on GPUs.

Use a matching floating-point HF reference for the model layout and retained tensor
dtypes. Restore the step-500 native checkpoint, including its saved ModelOpt
quantization state, and export to a new directory:

.. code-block:: bash

   torchrun --nnodes 2 --nproc_per_node 4 \
     examples/megatron_bridge/export_quantized_megatron_to_hf.py \
     --hf_model_name_or_path "<deepseek-v4-flash-floating-point-hf-reference>" \
     --trust_remote_code \
     --megatron_path "$OUTPUT_ROOT/qad/checkpoints/iter_0000500" \
     --tp_size 1 --pp_size 1 --ep_size 8 --no_moe_grouped_gemm \
     --exclude_mtp \
     --export_unified_hf_path "$OUTPUT_ROOT/qad-step500-packed-iq2"

Export refreshes IQ2 codes using the checkpoint's saved super-block scales and
importance, preserving non-expert dtypes.

* ``--exclude_mtp`` omits MTP/DSpark blocks.

The HF config includes per-layer ModelOpt IQ2 descriptors for a compatible
vLLM/b12x runtime. **DGX Spark serving, accuracy, and performance have not been
validated for this step-500 packed checkpoint.**

5. Export for evaluation
========================

``--vllm_fakequant_export`` folds IQ2 values into floating-point weights for
evaluation, preserving non-expert tensor dtypes. Use the same exporter revision,
floating-point HF reference, and native checkpoint:

.. code-block:: bash

   torchrun --nnodes 2 --nproc_per_node 4 \
     examples/megatron_bridge/export_quantized_megatron_to_hf.py \
     --hf_model_name_or_path "<deepseek-v4-flash-floating-point-hf-reference>" \
     --trust_remote_code \
     --megatron_path "$OUTPUT_ROOT/qad/checkpoints/iter_0000500" \
     --tp_size 1 --pp_size 1 --ep_size 8 --no_moe_grouped_gemm \
     --exclude_mtp --vllm_fakequant_export \
     --export_unified_hf_path "$OUTPUT_ROOT/qad-step500-fakequant"

A fake-quantized HF export carries quantized weight values in floating-point
tensors for evaluation. Follow the `fake-quantized evaluation instructions`_ for
serving.

Evaluation settings: FP8 KV cache, temperature 1.0, and top-p 1.0. Repeats:
eight for GPQA/SciCode, sixteen for AA-LCR, one for HLE, and ten for
AA-Omniscience on the official/GPTQ/QAD checkpoints. Non-hallucination is 100%
minus the reported hallucination rate.

References
**********

* `QAT and QAD guide <https://nvidia.github.io/Model-Optimizer/guides/quantization_aware_training_and_distillation.html>`__
* `Nemotron-Cascade-2-SFT-Data`_
* `QDQ preparation documentation`_ and `full-rank routed-expert QAD <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/megatron_bridge#full-rank-routed-expert-qad>`__
* `Megatron checkpoint export CLI <https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/megatron_bridge/export_quantized_megatron_to_hf.py>`__
* `GGML metadata fix PR #3805`_
* :download:`Measured checkpoint scores and output lengths <assets/deepseek-v4-flash-iq2-qad-production-results.csv>`
* `GLM-5.3-Flash IQ2 PTQ and QAD case study <20261028-glm53-flash-iq2.html>`__

.. _Megatron-Bridge examples: https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/megatron_bridge
.. _Megatron-Bridge prerequisites: https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/megatron_bridge#pre-requisites
.. _GGML metadata fix PR #3805: https://github.com/NVIDIA/Model-Optimizer/pull/3805
.. _dataset preparation guide: https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/dataset/MEGATRON_DATA_PREP.md#chat-jsonl-blends-for-assistant-only-loss
.. _Nemotron-Cascade-2-SFT-Data: https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data
.. _QDQ preparation documentation: https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/megatron_bridge#qdq-weights-from-ptq
.. _GGML implementation: https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/quantization/ggml/common.py
.. _fake-quantized evaluation instructions: https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/megatron_bridge#evaluating-a-qad-checkpoint-in-vllm-with-fake-quantization
