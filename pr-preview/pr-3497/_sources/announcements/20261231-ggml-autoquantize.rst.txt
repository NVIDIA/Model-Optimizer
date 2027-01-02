:orphan:

Sub-4-Bit AutoQuantize with GGML Formats: Matching a QAD Release Without Training
#################################################################################

:Author: Model Optimizer Team
:Date: December 31, 2026
:Tags: autoquantize, quantization, ggml, iq2, mixed-precision, gptq

GGML, the tensor library behind llama.cpp, has IQ formats for very low bit widths; the ones used
here, IQ1_M to IQ2_S, store a weight in 1.75 to 2.56 bits. In an MoE the experts hold most of the
bytes, so that is where these formats save the most. A uniform assignment gives every expert the
same format, but some layers need more bits than others. AutoQuantize, ModelOpt's mixed-precision
search, picks a format per layer under a size budget, but below 4 bits its default search did no
better than uniform IQ2. We changed how it scores and calibrates candidates, and published the
result as two AutoQuantize recipes that run with one ``hf_ptq.py`` command.

On `NVIDIA Nemotron 3.5 Bolt 74B-A9B
<https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16>`__, post-training quantization
(PTQ) with the recipe's settings matched the `24GB release
<https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB>`__ at the same size in our
experiments. That release was trained with Quantization-Aware Distillation (QAD); the recipe needs
no training. The Bolt experiments ran the recipe's settings through a script on an earlier ModelOpt,
not through the ``hf_ptq.py`` command; `Results on Nemotron 3.5 Bolt`_ says what differs. We
compare models by *held-out KL*, the KL divergence of a model's next-token distribution from BF16's
on documents not used for calibration (lower is better), and by AA-LCR, GPQA Diamond and SciCode.

Highlights
**********

* **QAD-release accuracy from PTQ alone.** At the release's 2.0625 bits per expert weight (22.4 GB
  of language-model weights), the recipe's held-out KL is 0.076, against the release's 0.071: within
  one standard error. It scores AA-LCR 60.1, GPQA 79.0 and SciCode 41.9, against the release's 59.3,
  76.0 and 40.2.
* **27% lower KL than uniform IQ2_XXS** at the same size, and 7.8 ± 1.4 points more on AA-LCR.
* **Scoring in a low-bit context matters most.** The default KL search scores each layer with the
  other experts in BF16. Even with its scores solved by the recipe's linear program instead of its
  threshold search, that gives 65% higher KL and costs 10.6 AA-LCR, 5.6 GPQA and 2.6 SciCode points;
  the default search itself gives 94% higher KL.
* **GPTQ matters next.** Rounding the same format assignment with llama.cpp's importance matrix
  (imatrix) alone, without GPTQ, raises KL 17% and costs 3.8 ± 1.5 points on AA-LCR.
* **On Qwen3.6-35B-A3B, level with the alternatives.** At 2.75 bits per weight, averaged over the
  language model's linears except ``lm_head`` rather than only the experts, the recipe's held-out KL
  is 0.100, against 0.105 for the default gradient search and about 0.106 for uniform IQ2: all
  within one standard error.
* **One command, two runs.** The same ``hf_ptq.py --recipe`` command searches, then finalizes and
  exports. Recipes are available for Nemotron 3.5 Bolt and Qwen3.6-35B-A3B.

Why Sub-4-Bit Needs a Different Search
**************************************

Each candidate format costs a fixed number of bits per weight:

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 10 10 10 10 10

   * - Format
     - IQ1_M
     - IQ2_XXS
     - IQ2_XS
     - IQ2_S
     - NVFP4
     - FP8
     - BF16
   * - Bits per weight
     - 1.75
     - 2.0625
     - 2.3125
     - 2.5625
     - 4.5
     - 8
     - 16

NVFP4 and FP8 are weight-only here (W4A16 and W8A16), like the IQ formats, because the budget counts
weight bits. In the Bolt recipe, the layers outside the search keep W4A16 NVFP4 or GGML's Q8_0 (8.5
bits per weight); in the Qwen3.6 recipe they stay BF16. GGML formats are usually rounded with an
*imatrix*, llama.cpp's importance matrix: each input channel's mean squared activation on
calibration data, which weights the rounding error. GPTQ goes further and updates the weights not
yet rounded to absorb each rounding error.

AutoQuantize scores how much each candidate format hurts each layer, then solves for the
lowest-scoring assignment under the budget (see :doc:`20260824-autoquantize`).
By default a layer is scored with every other searched layer in BF16. At NVFP4 and FP8 budgets that
works: each layer's error is small, so the errors add up about independently, and a layer scored
alone predicts its cost in the full model. At 2 bits it does not. On Bolt,
each routed-expert group's IQ1_M error looks small on its own, so the default KL search put every
routed expert at IQ1_M and spent the saved bytes on the shared experts. The routed experts' errors
compounded, and the model came out worse than uniform IQ2_XXS under the same 2.0625-bit budget
(22.2 GB used against 22.4 GB): held-out KL 0.146 against 0.103.

What the Recipes Change
***********************

Three changes, all set in the recipe YAML:

1. **Score in a low-bit context.** With ``auto_quantize_method: kl_div`` and
   ``method_options: {context_quant_level: k}``, each candidate is scored while the other searched
   layers sit at the format ``k`` steps above their lowest-bit candidate. ``0``, also written
   ``lowest``, is the lowest. A layer with no more than ``k`` quantized candidates sits at its
   highest quantized one (BF16 never counts), so a layer held at one format stays at it while the
   others are scored. The score then includes how a layer's error compounds
   with the others', so the scores add up closer to the model that ships. Bolt uses
   ``context_quant_level: 1`` (IQ2_XXS, since its lowest candidate is IQ1_M). Qwen3.6 uses
   ``lowest``, also IQ2_XXS. The default KL search picks formats with a threshold search, which can
   leave budget unused; with a context, AutoQuantize picks them with the linear program the
   gradient method uses.
2. **Calibrate with GPTQ, twice.** During the search, each IQ candidate is calibrated with GPTQ and
   imatrix on BF16 inputs (*local* GPTQ), so a layer's score does not depend on the formats picked
   for the layers before it. Once the formats are fixed, ``finalize_algorithm`` reruns GPTQ and
   imatrix sequentially, each layer on its quantized predecessors.
3. **Search the experts, fix the rest.** The experts hold about 90% of Bolt's linear weights. The
   recipe searches only the routed and shared experts and keeps every other layer at the release's
   format: W4A16 NVFP4 for the Mamba ``in_proj`` and ``out_proj``, and Q8_0 for attention, the MoE
   latent projections and ``lm_head``.

The search part of the Bolt recipe:

.. code-block:: yaml

   auto_quantize:
     constraints:
       effective_bits: 2.0625   # averaged over the expert weights only
     module_search_spaces:
       - module_name_patterns: ["*mixer.experts*", "*mixer.shared_experts.*"]
         candidate_formats:     # IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S with local GPTQ + imatrix,
           ...                  # then W4A16 NVFP4 and W8A16 FP8
         allow_no_quant: true   # BF16 is a candidate too
       ...                      # the other layers: one fixed format each
     auto_quantize_method: kl_div
     method_options: {context_quant_level: 1}
     finalize_algorithm:
       - method: gptq
         layerwise: {enable: true}
         ...
       - method: imatrix
     cost_excluded_layers: [...]  # every non-expert layer, so the budget counts only the experts

Results on Nemotron 3.5 Bolt
****************************

Nemotron 3.5 Bolt is a 74B-parameter hybrid Mamba-Transformer MoE with 9B active parameters. The
24GB release puts its experts at IQ2_XXS and the other linears at the formats listed above, and was
then trained with QAD. Its name counts the whole checkpoint, about 24 GB with the vision encoder;
the tables count the language model's weights, 22.4 GB for the release.

The search calibrated on 512 documents of Nemotron post-training data (up to 512 tokens each) and
scored candidates on 128 of them. Held-out KL is measured against BF16 on 128 other documents (62.2k
tokens). The 2.25-, 2.5- and 2.75-bit rows reuse the 2.0625-bit search's scores, solved at their
budgets. Every row except BF16 keeps the release's formats outside the experts.

.. list-table::
   :header-rows: 1
   :widths: 34 11 11 11 11 11 11

   * - Checkpoint
     - Expert bits
     - LM weights
     - Held-out KL
     - AA-LCR
     - GPQA
     - SciCode
   * - BF16
     - 16
     - ~148 GB
     - –
     - 64.6
     - 80.6
     - 44.4
   * - 24GB release (IQ2_XXS experts, QAD)
     - 2.0625
     - 22.4 GB
     - 0.071
     - 59.3
     - 76.0
     - 40.2
   * - Uniform IQ2_XXS experts, PTQ (GPTQ)
     - 2.0625
     - 22.4 GB
     - 0.103
     - 52.3
     - 79.3
     - 41.1
   * - **AutoQuantize recipe**
     - 2.0625
     - 22.4 GB
     - **0.076**
     - **60.1**
     - **79.0**
     - **41.9**
   * - AutoQuantize recipe
     - 2.25
     - 24.0 GB
     - 0.060
     - 59.1
     - 81.0
     - 41.6
   * - AutoQuantize recipe
     - 2.5
     - 26.1 GB
     - 0.045
     - 60.7
     - 80.2
     - 41.9
   * - AutoQuantize recipe
     - 2.75
     - 28.2 GB
     - 0.038
     - 62.1
     - 80.5
     - 42.6

Held-out KL has a standard error of 0.002-0.008, and KL percentages in this post come from unrounded
values. AA-LCR is pass@1 over 16 seeds with a 65,536-token generation cap, GPQA Diamond is averaged
over 32 repeats and SciCode subtask accuracy over 8. Between two rows, paired by question,
differences resolve to about ±1.5 points on AA-LCR, ±0.7 on GPQA and ±1 on SciCode. Our harness
scores BF16 and the release lower than the model card does on AA-LCR and GPQA, so compare rows
within this table only. Every quantized row was evaluated on an exact BF16 dequantization of its
quantized weights, so the table measures accuracy, not speed.

At the release's size, PTQ with uniform IQ2_XXS experts loses 7 AA-LCR points to the release, and
the recipe recovers them with the same bytes. On GPQA both PTQ models score about 3 points above the
release, so that gain is not the recipe's. Most of the remaining AA-LCR gap to BF16 is runaway
reasoning, not wrong answers: a generation that loops until it hits the token cap scores as wrong.
Among finished generations every model answers about 70% correctly, BF16 included, but the recipe's
22.4 GB model hits the token cap in 15.5% of generations against BF16's 7.6%. KL on 512-token
documents cannot see those loops, so adding bytes moves AA-LCR less than it moves KL. The
:doc:`GLM-5.3-Flash IQ2 post <20261028-glm53-flash-iq2>` found the same failure mode.

At 22.4 GB, the recipe puts the routed experts of 8 of the 40 MoE layers at IQ1_M, 31 at IQ2_XXS and
one at IQ2_XS: 2.01 bits on average. The bits this saves go to the shared experts, which hold under
3% of the expert weights and average 3.9 bits, mostly W4A16 NVFP4 and IQ2_S.

These numbers come from a script with the recipe's search and finalize settings, run with ModelOpt
from before `#3351 <https://github.com/NVIDIA/Model-Optimizer/pull/3351>`__ and
`#3486 <https://github.com/NVIDIA/Model-Optimizer/pull/3486>`__ changed how imatrix and GPTQ set the
IQ formats' super-block scales, so the recipe on ``main`` may give somewhat different numbers. The
script loads the checkpoint with its own weight renaming and calls ``mtq.auto_quantize``. One
setting differs from the recipe: the script's scoring context held the Mamba ``conv1d`` at FP8,
while the recipe keeps it in BF16. Both finalize it in BF16.

What Each Change Buys
=====================

Each row changes one part of the recipe and keeps the rest, except the first, which is the default
search as shipped: BF16 context and the threshold search. Differences are paired against the
recipe at 22.4 GB; a negative eval delta means lower accuracy than the recipe.

.. list-table::
   :header-rows: 1
   :widths: 44 14 14 14 14

   * - Change
     - Held-out KL
     - AA-LCR
     - GPQA
     - SciCode
   * - Default KL search: other experts in BF16 while scoring, threshold search :sup:`a`
     - +94%
     - −13.8 ± 2.0
     - −4.8 ± 0.9
     - −5.8 ± 1.8 :sup:`b`
   * - Other experts in BF16 while scoring, linear program
     - +65%
     - −10.6 ± 1.8
     - −5.6 ± 1.2
     - −2.6 ± 1.0 :sup:`b`
   * - Non-expert layers at IQ2_XXS too while scoring
     - +23%
     - −5.6 ± 1.4
     - −1.1 ± 0.8
     - −0.2 ± 1.0
   * - Non-expert layers in BF16 while scoring
     - +1.8%
     - −2.9 ± 1.6
     - −1.0 ± 0.7
     - −0.4 ± 1.0 :sup:`b`
   * - Same assignment, rounded with imatrix only (no GPTQ)
     - +17%
     - −3.8 ± 1.5
     - −0.9 ± 0.7
     - −1.1 ± 0.9
   * - Same assignment, rounded with plain max scaling
     - +32%
     - −2.0 ± 1.7
     - −1.2 ± 0.6
     - 0.0 ± 1.1
   * - Search every layer, not only the experts
     - +6%
     - −0.4 ± 1.6
     - −1.1 ± 0.7
     - −0.4 ± 0.8

:sup:`a` The threshold search left budget unused, so this model is 22.2 GB.

:sup:`b` Paired over 5, 7 and 5 of the 8 SciCode seeds, respectively; the others had failed
requests.

* **Context.** The best scoring context is the model that ships: 2-bit experts with the other layers
  at their final formats. Erring toward BF16 for the non-expert layers costs little: 1.8% in KL,
  with every eval delta within two standard errors. Scoring them at 2 bits, below their final
  formats, costs 23% in KL and 5.6 AA-LCR points. Scoring with the other experts in BF16 is the
  costliest choice, even with the linear program.
* **Calibration.** Dropping GPTQ raises KL by 17%, most of what the extra 1.6 GB from 2.0625 to 2.25
  bits (22.4 to 24.0 GB) buys.
* **Scope.** Searching the non-expert layers too, with the same single-layer scores, lost at every
  budget we tried, not only in the 22.4 GB row above: 6-17% higher KL and 1-2 fewer GPQA points.
  Their single-layer scores vary more than the gaps between their formats, so with this search a
  layer type with a well-tested format is better fixed than searched.

Results on Qwen3.6-35B-A3B
**************************

The `Qwen3.6-35B-A3B recipe
<https://github.com/NVIDIA/Model-Optimizer/tree/main/modelopt_recipes/models/Qwen/Qwen3.6-35B-A3B/auto_quantize>`__
searches the routed experts over IQ2_XXS, IQ2_XS, IQ2_S, W4A16 NVFP4, W8A16 FP8 and BF16 at 2.75
effective bits. Unlike Bolt's, its budget counts every linear except embeddings, ``lm_head`` and the
vision tower, and the linears outside the routed experts stay BF16 while counting toward it.
Held-out KL against BF16, over 128 documents (63.5k tokens; standard error about 0.01):

.. list-table::
   :header-rows: 1
   :widths: 75 25

   * - Search at 2.75 bits
     - Held-out KL
   * - **This recipe**
     - **0.100**
   * - Uniform IQ2 + sequential GPTQ (interpolated between IQ2_XXS and IQ2_XS)
     - ~0.106
   * - Default gradient search, W4A4/W8A8 NVFP4/FP8 candidates
     - 0.105
   * - KL scored in context, W4A4/W8A8 NVFP4/FP8 candidates
     - 0.101

The recipe measures lowest, but on this smaller MoE its margins are within one standard error, and
the downstream evals in `#3155 <https://github.com/NVIDIA/Model-Optimizer/pull/3155>`__, run with
fewer repeats, show no clear gain over uniform IQ2 either. The Bolt results above are where the
method's gain is clear.

Try It
******

The recipes, ``context_quant_level`` and the mixed-format serving conversion are on ``main`` but not
yet in a release (ModelOpt 0.49.0 does not have them), so install ModelOpt from a clone. Start from
a CUDA environment with PyTorch installed: the example requirements include ``flash-attn``, which
builds against that PyTorch. Bolt needs transformers 5.9 or later:

.. code-block:: bash

   git clone https://github.com/NVIDIA/Model-Optimizer.git && cd Model-Optimizer
   python -m pip install -e '.[hf]' 'transformers>=5.9'
   python -m pip install flash-attn --no-build-isolation
   python -m pip install -r examples/hf_ptq/requirements.txt

Run the command once to search, then run it again to finalize and export. Both runs share the
``--auto_quantize_checkpoint`` file. Give each new search a new path: a run that finds the file
reuses its scores and goes straight to finalizing.

.. code-block:: bash

   python examples/hf_ptq/hf_ptq.py \
       --pyt_ckpt_path nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16 \
       --trust_remote_code \
       --recipe models/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16/auto_quantize/iq1_iq2_gptq_nvfp4_fp8_experts_at_2p0625bits \
       --calib_size 512 \
       --kv_cache_qformat none \
       --auto_quantize_checkpoint <search.pth> \
       --export_path <output-path>

``--calib_size 512`` matches the results' sample count; the default is 1024. The results
calibrated on Nemotron post-training data, while ``hf_ptq.py`` without ``--dataset`` uses a mix of
cnn_dailymail and Nemotron post-training data. The recipe sets no KV-cache format, so without
``--kv_cache_qformat none`` the finalizing run also quantizes the KV cache to FP8, which the results
above do not. ``hf_ptq.py`` warns that this flag is deprecated, but for an AutoQuantize recipe
without ``kv_cache`` it is still how to keep the KV cache in BF16. For Qwen3.6-35B-A3B, use
``--pyt_ckpt_path Qwen/Qwen3.6-35B-A3B`` and
``--recipe models/Qwen/Qwen3.6-35B-A3B/auto_quantize/iq2_gptq_nvfp4_fp8_experts_at_2p75bits``.

* **Other budgets.** Change ``constraints.effective_bits`` in a copy of the recipe. The Bolt table's
  2.25- to 2.75-bit rows are the same search solved at those budgets.
* **One GPU or several.** ``hf_ptq.py`` holds Bolt on one GPU with GB200-class memory. In the
  end-to-end test of `#3487 <https://github.com/NVIDIA/Model-Optimizer/pull/3487>`__ on GB200s (16
  calibration samples, ``--batch_size 8``), one format shard of the search peaked at about 180 GB
  and the finalize at 195 GB. One process scores the six quantized formats one after another, about
  2.5 hours per 8-sample batch there, so an estimated five hours. To score them in parallel, run one
  format shard per GPU and merge them, as described in `Scoring and finalizing AutoQuantize in
  separate runs
  <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/hf_ptq#scoring-and-finalizing-autoquantize-in-separate-runs>`__:
  six shards took under two hours. In the merge run, which finalizes and exports, everything but
  replaying the shards' format choices took about half an hour; that replay then took hours, and
  `#3583 <https://github.com/NVIDIA/Model-Optimizer/pull/3583>`__ has since cut it to seconds. We
  have not timed a whole merge run on ``main``. The 512-sample command above takes longer. The `Bolt recipe's README
  <https://github.com/NVIDIA/Model-Optimizer/tree/main/modelopt_recipes/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16/auto_quantize>`__
  has the sharded commands.
* **Bolt loads through its own code**, hence ``--trust_remote_code``, and needs transformers 5.9 or
  later; it was tested with 5.18.
* **Serving.** The export is a Hugging Face checkpoint with packed GGML blocks. To serve it on
  vLLM's integer kernels, expand it with ``convert_ggml_to_int8.py``, which keeps each GGML integer
  level as int8, at about half the BF16 weight memory. Bolt's export also holds W4A16 NVFP4 Mamba
  projections, so it becomes a ModelOpt checkpoint with ``INT8_PB_WO`` GGML layers, as does any
  export whose search picks NVFP4 or FP8 experts; vLLM 0.35.0 and later serve these. See `vLLM with
  GGML recipes
  <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/hf_ptq#vllm-with-ggml-recipes-iq-q8_0>`__.

Each recipe's README lists its candidates and results: `Nemotron 3.5 Bolt
<https://github.com/NVIDIA/Model-Optimizer/tree/main/modelopt_recipes/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16/auto_quantize>`__
and `Qwen3.6-35B-A3B
<https://github.com/NVIDIA/Model-Optimizer/tree/main/modelopt_recipes/models/Qwen/Qwen3.6-35B-A3B/auto_quantize>`__.
For writing your own, the `sub-4-bit AutoQuantize guide
<https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/hf_ptq#sub-4-bit-autoquantize-ggml-formats>`__
covers the same settings.

Related posts: :doc:`20260824-autoquantize` introduces the search this post builds on, and
:doc:`20261028-glm53-flash-iq2` and :doc:`20261215-deepseek-v4-flash-iq2-qad` cover IQ2 expert
recipes and QAD for GLM-5.3-Flash and DeepSeek-V4-Flash.
