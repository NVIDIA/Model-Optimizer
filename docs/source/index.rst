Announcements
#############

Release notes, technical updates, examples, and deployment stories from the Model Optimizer team.

.. raw:: html

   <section class="announcement-section" aria-label="Announcement index">
     <div class="announcement-toolbar">
       <label class="announcement-search-label" for="announcement-search">Search announcements</label>
       <input id="announcement-search" class="announcement-search" type="search" placeholder="Search announcements" autocomplete="off" />
       <div class="announcement-tags" aria-label="Announcement tags">
         <button class="announcement-tag is-active" type="button" data-tag="all" aria-pressed="true">All</button>
         <button class="announcement-tag" type="button" data-tag="evaluation" aria-pressed="false">Evaluation</button>
         <button class="announcement-tag" type="button" data-tag="fast-experimentation" aria-pressed="false">Fast experimentation</button>
         <button class="announcement-tag" type="button" data-tag="release" aria-pressed="false">Release</button>
         <button class="announcement-tag" type="button" data-tag="autoquantize" aria-pressed="false">AutoQuantize</button>
         <button class="announcement-tag" type="button" data-tag="kv-cache" aria-pressed="false">KV cache</button>
         <button class="announcement-tag" type="button" data-tag="quantization" aria-pressed="false">Quantization</button>
         <button class="announcement-tag" type="button" data-tag="ggml" aria-pressed="false">GGML</button>
         <button class="announcement-tag" type="button" data-tag="iq2" aria-pressed="false">IQ2</button>
         <button class="announcement-tag" type="button" data-tag="gptq" aria-pressed="false">GPTQ</button>
         <button class="announcement-tag" type="button" data-tag="megatron-bridge" aria-pressed="false">Megatron-Bridge</button>
         <button class="announcement-tag" type="button" data-tag="nvfp4" aria-pressed="false">NVFP4</button>
         <button class="announcement-tag" type="button" data-tag="qad" aria-pressed="false">QAD</button>
         <button class="announcement-tag" type="button" data-tag="scale-learning" aria-pressed="false">Scale learning</button>
         <button class="announcement-tag" type="button" data-tag="local-hessian" aria-pressed="false">Local-Hessian</button>
         <button class="announcement-tag" type="button" data-tag="single-gpu" aria-pressed="false">Single GPU</button>
         <button class="announcement-tag" type="button" data-tag="speculative-decoding" aria-pressed="false">Speculative decoding</button>
         <button class="announcement-tag" type="button" data-tag="dflash" aria-pressed="false">DFlash</button>
         <button class="announcement-tag" type="button" data-tag="dspark" aria-pressed="false">DSpark</button>
         <button class="announcement-tag" type="button" data-tag="domino" aria-pressed="false">Domino</button>
         <button class="announcement-tag" type="button" data-tag="architecture" aria-pressed="false">Architecture</button>
         <button class="announcement-tag" type="button" data-tag="docs" aria-pressed="false">Docs</button>
         <button class="announcement-tag" type="button" data-tag="github-pages" aria-pressed="false">GitHub Pages</button>
       </div>
     </div>

   <div class="announcement-grid" id="announcement-grid">
     <article class="announcement-card" data-date="2026-12-31" data-title="Sub-4-Bit AutoQuantize with GGML Formats: Matching a QAD Release Without Training" data-summary="AutoQuantize recipes with GGML IQ formats: in our Nemotron 3.5 Bolt experiments on an earlier ModelOpt, PTQ at 2.0625 bits per expert weight matched the QAD-trained 24GB release without training." data-tags="autoquantize quantization ggml iq2 mixed-precision gptq">
       <div class="announcement-card-meta">December 31, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20261231-ggml-autoquantize.html">Sub-4-Bit AutoQuantize with GGML Formats: Matching a QAD Release Without Training</a></h2>
       <p>Scoring each layer in a low-bit context and finalizing with GPTQ lets AutoQuantize beat uniform IQ2 on Nemotron 3.5 Bolt, where, in our experiments on an earlier ModelOpt, PTQ matched the QAD-trained 24GB release at the same size.</p>
       <div class="announcement-card-tags"><span>autoquantize</span><span>quantization</span><span>ggml</span><span>iq2</span><span>mixed-precision</span><span>gptq</span></div>
     </article>
     <article class="announcement-card" data-date="2026-12-15" data-title="DeepSeek-V4-Flash at 2 Bits: IQ2_XXS PTQ Recipes and QAD" data-summary="IQ2_XXS routed experts reduce checkpoint tensor storage by 45.4%, from 166.88 GB to 91.13 GB. Explore GPTQ initialization and a 32-node QAD case study." data-tags="quantization ggml iq2 gptq qad megatron-bridge">
       <div class="announcement-card-meta">December 15, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20261215-deepseek-v4-flash-iq2-qad.html">DeepSeek-V4-Flash at 2 Bits: IQ2_XXS PTQ Recipes and QAD</a></h2>
       <p>IQ2_XXS routed experts reduce checkpoint tensor storage by 45.4%, from 166.88 GB to 91.13 GB. Explore GPTQ initialization and a 32-node QAD case study.</p>
       <div class="announcement-card-tags"><span>quantization</span><span>ggml</span><span>iq2</span><span>gptq</span><span>qad</span><span>megatron-bridge</span></div>
     </article>
     <article class="announcement-card" data-date="2026-11-18" data-title="Evaluating Models Efficiently During Optimization Experiments" data-summary="Compare checkpoints during optimization experiments: choose metrics, check regressions and reliability, and balance question coverage with repeated runs." data-tags="evaluation docs quantization qad fast-experimentation">
       <div class="announcement-card-meta">November 18, 2026 &middot;
         <a href="https://github.com/danielkorzekwa">Daniel Korzekwa</a>,
         <a href="https://github.com/rohansjoshi">Rohan Joshi</a>,
         <a href="https://github.com/chadvoegele">Chad Voegele</a>,
         <a href="https://github.com/cjluo-nv">Chenjie Luo</a>
       </div>
       <h2><a href="announcements/evaluating_models_efficiently_during_optimization_experiments/index.html">Evaluating Models Efficiently During Optimization Experiments</a></h2>
       <p>Compare checkpoints during optimization experiments: choose metrics, check regressions and reliability, and balance question coverage with repeated runs.</p>
       <div class="announcement-card-tags"><span>evaluation</span><span>docs</span><span>quantization</span><span>qad</span><span>fast-experimentation</span></div>
     </article>
     <article class="announcement-card" data-date="2026-11-17" data-title="Training Standalone Speculative Decoding Drafts for Fast Inference on Groq 3 LPX" data-summary="Three ModelOpt-trained standalone drafts for Qwen3.8-27B, intended for Groq 3 LPX deployment. At unbounded draft length, offline scoring gives the 4B and 0.8B drafts 59% and 6% higher acceptance lengths than the live MTP baseline." data-tags="speculative-decoding external-draft groq-lpx qwen3.8 distillation">
       <div class="announcement-card-meta">November 17, 2026 &middot; Peter Hicks et al.</div>
       <h2><a href="announcements/20261117-qwen38-27b-external-drafts-lpx.html">Training Standalone Speculative Decoding Drafts for Fast Inference on Groq 3 LPX</a></h2>
       <p>Three ModelOpt-trained standalone drafts for Qwen3.8-27B, intended for Groq 3 LPX deployment. At unbounded draft length, offline scoring gives the 4B and 0.8B drafts 59% and 6% higher acceptance lengths than the live MTP baseline.</p>
       <div class="announcement-card-tags"><span>speculative-decoding</span><span>external-draft</span><span>groq-lpx</span><span>qwen3.8</span><span>distillation</span></div>
     </article>
     <article class="announcement-card" data-date="2026-10-28" data-title="GLM-5.3-Flash at 2-3 Bits per Expert Weight: IQ2_S PTQ Recipes and QAD" data-summary="IQ2_S routed experts with layerwise GPTQ on GLM-5.3-Flash: NVFP4 down projections reach FP8 accuracy without training, and QAD recovers AA-LCR and cuts runaway generations." data-tags="quantization ggml nvfp4 qad megatron-bridge">
       <div class="announcement-card-meta">October 28, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20261028-glm53-flash-iq2.html">GLM-5.3-Flash at 2-3 Bits per Expert Weight: IQ2_S PTQ Recipes and QAD</a></h2>
       <p>IQ2_S experts with NVFP4 down projections match the FP8 checkpoint without training; QAD on the all-IQ2_S model recovers AA-LCR and cuts runaway generations.</p>
       <div class="announcement-card-tags"><span>quantization</span><span>ggml</span><span>nvfp4</span><span>qad</span><span>megatron-bridge</span></div>
     </article>
     <article class="announcement-card" data-date="2026-10-08" data-title="AutoQuant KV: Automatic Mixed-Precision KV Cache Quantization" data-summary="Learn how AutoQuant selects per-layer KV formats under a storage budget and combines with GEMM quantization, with Qwen3-8B as a case study." data-tags="autoquantize kv-cache quantization mixed-precision modelopt">
       <div class="announcement-card-meta">October 8, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20261008-autoquant-kv.html">AutoQuant KV: Automatic Mixed-Precision KV Cache Quantization</a></h2>
       <p>Learn how AutoQuant selects per-layer KV formats under a storage budget and combines with GEMM quantization, with Qwen3-8B as a case study.</p>
       <div class="announcement-card-tags"><span>autoquantize</span><span>kv-cache</span><span>quantization</span><span>mixed-precision</span><span>modelopt</span></div>
     </article>
     <article class="announcement-card" data-date="2026-09-28" data-title="Saturation-Aware AutoQuantize: Pricing Mixed-Precision Configurations with Aumann–Shapley Attributions" data-summary="A coverage model of quantization damage, fitted from Aumann–Shapley path gradients, prices mixed-precision configurations with saturation and cuts KL by up to 37% at matched effective bits." data-tags="autoquantize quantization mixed-precision modelopt">
       <div class="announcement-card-meta">September 28, 2026 &middot; Joshua Hill (Baseten Labs, Inc.)</div>
       <h2><a href="announcements/20260928-saturation-aware-autoquantize.html">Saturation-Aware AutoQuantize: Pricing Mixed-Precision Configurations with Aumann–Shapley Attributions</a></h2>
       <p>Summing per-layer sensitivities overprices aggressive configurations because quantization damage saturates. A coverage model fitted from Aumann–Shapley path gradients prices them correctly and cuts KL by up to 37% at matched effective bits.</p>
       <div class="announcement-card-tags"><span>autoquantize</span><span>quantization</span><span>mixed-precision</span><span>modelopt</span></div>
     </article>
     <article class="announcement-card" data-date="2026-09-28" data-title="Quantizing a 4.9 TB Qwen3.8 Model on a Single GPU" data-summary="Layerwise calibration and per-layer shard export drop the memory floor for PTQ from one model to one layer: a 4.9 TB Qwen3.8 checkpoint quantized on a single GB300." data-tags="quantization nvfp4 layerwise moe single-gpu modelopt">
       <div class="announcement-card-meta">September 28, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20260928-single-gpu-ptq.html">Quantizing a 4.9 TB Qwen3.8 Model on a Single GPU</a></h2>
       <p>Layerwise calibration and per-layer shard export drop the memory floor for PTQ from one model to one layer: a 4.9 TB Qwen3.8 checkpoint quantized on a single GB300.</p>
       <div class="announcement-card-tags"><span>quantization</span><span>nvfp4</span><span>layerwise</span><span>moe</span><span>single-gpu</span><span>modelopt</span></div>
     </article>
     <article class="announcement-card" data-date="2026-09-16" data-title="Scale Learning: Training NVFP4 Block Scales to Recover Accuracy" data-summary="How ModelOpt learns NVFP4 per-block weight scales with gradients instead of setting them with a calibration rule, and what that recovers." data-tags="scale-learning quantization nvfp4 qad modelopt">
       <div class="announcement-card-meta">September 16, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20260916-scale-learning.html">Scale Learning: Training NVFP4 Block Scales to Recover Accuracy</a></h2>
       <p>How ModelOpt learns NVFP4 per-block weight scales with gradients instead of setting them with a calibration rule, and what that recovers.</p>
       <div class="announcement-card-tags"><span>scale-learning</span><span>quantization</span><span>nvfp4</span><span>qad</span><span>modelopt</span></div>
     </article>
     <article class="announcement-card" data-date="2026-09-16" data-title="Recovering W4A4 NVFP4 Accuracy with Quantization-Aware Distillation" data-summary="Weight-only NVFP4 is slower than BF16 on Blackwell; W4A4 unlocks the FP4 kernels, and QAD recovers the accuracy it costs." data-tags="quantization nvfp4 w4a4 qad distillation megatron-bridge">
       <div class="announcement-card-meta">September 16, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20260916-qwen36-w4a4-qad.html">Recovering W4A4 NVFP4 Accuracy with Quantization-Aware Distillation</a></h2>
       <p>Weight-only NVFP4 is <em>slower</em> than BF16 on Blackwell. W4A4 beats it in 9 of 12 shapes, and QAD recovers the accuracy W4A4 costs on Qwen3.6-35B-A3B.</p>
       <div class="announcement-card-tags"><span>quantization</span><span>nvfp4</span><span>w4a4</span><span>qad</span><span>distillation</span><span>megatron-bridge</span></div>
     </article>
     <article class="announcement-card" data-date="2026-09-09" data-title="Improving NVFP4 Accuracy with Local-Hessian Weight Scales" data-summary="How Local-Hessian selects NVFP4 block scales to minimize layer output error, and how it compares with max, MSE, Four-over-six, and GPTQ." data-tags="local-hessian quantization nvfp4 calibration modelopt">
       <div class="announcement-card-meta">September 9, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20260909-local-hessian.html">Improving NVFP4 Accuracy with Local-Hessian Weight Scales</a></h2>
       <p>How Local-Hessian selects NVFP4 block scales to minimize layer output error, and how it compares with max, MSE, Four-over-six, and GPTQ.</p>
       <div class="announcement-card-tags"><span>local-hessian</span><span>quantization</span><span>nvfp4</span><span>calibration</span><span>modelopt</span></div>
     </article>
     <article class="announcement-card" data-date="2026-08-24" data-title="AutoQuantize: A Fast Automatic Mixed-Precision Assignment" data-summary="AutoQuantize finds low-sensitivity mixed-precision assignments with gradient-based scoring under a modeled effective-bits budget." data-tags="autoquantize quantization mixed-precision modelopt">
       <div class="announcement-card-meta">August 24, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20260824-autoquantize.html">AutoQuantize: A Fast Automatic Mixed-Precision Assignment</a></h2>
       <p>AutoQuantize finds low-sensitivity mixed-precision assignments with gradient-based scoring under a modeled effective-bits budget.</p>
       <div class="announcement-card-tags"><span>autoquantize</span><span>quantization</span><span>mixed-precision</span><span>modelopt</span></div>
     </article>
     <article class="announcement-card" data-date="2026-08-13" data-title="Model Optimizer announcements are moving to GitHub Pages" data-summary="The public Model Optimizer site is gaining a PR-updated announcements landing page within the existing Sphinx documentation." data-tags="release docs github-pages">
       <div class="announcement-card-meta">August 13, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20260813-github-pages-announcements.html">Model Optimizer announcements are moving to GitHub Pages</a></h2>
       <p>The GitHub Pages site now starts with announcements while the existing API documentation remains available in the docs navigation.</p>
       <div class="announcement-card-tags"><span>release</span><span>docs</span><span>github-pages</span></div>
     </article>
     <article class="announcement-card" data-date="2026-07-13" data-title="DSpark vs Domino: Same DFlash Backbone, Different Correction Heads" data-summary="DSpark and Domino both build on block-parallel DFlash draft generation but diverge in their token-level correction heads." data-tags="speculative-decoding dflash dspark domino architecture">
       <div class="announcement-card-meta">July 13, 2026 &middot; Model Optimizer Team</div>
       <h2><a href="announcements/20260713-dspark-vs-domino.html">DSpark vs Domino: Same DFlash Backbone, Different Correction Heads</a></h2>
       <p>DSpark and Domino share a DFlash backbone but make different correction-head tradeoffs: ModelOpt's <code>vanilla</code> Markov head versus a GRU.</p>
       <div class="announcement-card-tags"><span>speculative-decoding</span><span>dflash</span><span>dspark</span><span>domino</span><span>architecture</span></div>
     </article>
   </div>

   <p class="announcement-empty" id="announcement-empty" hidden>No announcements match this search.</p>
   <nav class="announcement-pager" id="announcement-pager" aria-label="Announcement pages" hidden>
     <button class="announcement-page-button" id="announcement-prev" type="button">Previous</button>
     <span class="announcement-page-status" id="announcement-page-status"></span>
     <button class="announcement-page-button" id="announcement-next" type="button">Next</button>
   </nav>
   </section>

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Announcements

   self

.. toctree::
   :hidden:
   :glob:
   :maxdepth: 1
   :caption: Getting Started

   getting_started/[0-9]*
   Quick Start: PTQ - PyTorch <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/hf_ptq>
   Quick Start: PTQ - ONNX <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/onnx_ptq>
   Quick Start: PTQ - PyTorch to ONNX <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/torch_onnx>
   Quick Start: PTQ - Windows <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/windows>
   Quick Start: QAT and QAD <guides/quantization_aware_training_and_distillation>
   Quick Start: Pruning <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/pruning>
   Quick Start: Distillation <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/llm_distill>
   Quick Start: Speculative Decoding <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/speculative_decoding>
   Quick Start: Sparsity <https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/llm_sparsity>

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Guides

   guides/0_support_matrix
   guides/1_quantization
   guides/quantization_aware_training_and_distillation
   guides/evaluation/index
   guides/2_save_load
   guides/3_pruning
   guides/4_distillation
   guides/5_speculative_decoding
   guides/6_sparsity
   guides/7_nas
   guides/8_autocast
   guides/9_autotune
   guides/10_recipes
   guides/11_config_system

.. toctree::
   :hidden:
   :glob:
   :maxdepth: 1
   :caption: Deployment

   deployment/[0-9]*

.. toctree::
   :hidden:
   :glob:
   :maxdepth: 1
   :caption: Examples

   examples/[0-9]*

.. toctree::
   :hidden:
   :glob:
   :maxdepth: 1
   :caption: Reference

   reference/[0-9]*

.. toctree::
   :hidden:
   :glob:
   :maxdepth: 1
   :caption: Support

   support/[0-9]*
