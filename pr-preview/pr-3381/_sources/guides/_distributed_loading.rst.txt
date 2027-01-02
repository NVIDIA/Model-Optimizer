========================================
Loading Hugging Face models across ranks
========================================

:func:`load_pretrained <modelopt.torch.utils.plugins.model_load_utils.load_pretrained>` loads a
Hugging Face model for ModelOpt to optimize and export, whole on every rank or distributed. It loads
by a :class:`DistributionPlan <modelopt.torch.utils.distributed.DistributionPlan>`. Every rank takes
rank 0's plan: the one rank 0 passes as ``distribution``, or, when it passes none, the one
:func:`resolve_distribution_plan <modelopt.torch.utils.plugins.model_load_utils.resolve_distribution_plan>`
decides from ``MODELOPT_FSDP_SIZE``, ``MODELOPT_EP_DEGREE`` and rank 0's GPU memory. The plan is
recorded on the model, where calibration and export read it.

.. code-block:: python

    # torchrun --nproc_per_node 8 quantize.py
    from modelopt.torch.utils.distributed import distributed_run
    from modelopt.torch.utils.plugins.model_load_utils import load_pretrained

    with distributed_run():
        model = load_pretrained("meta-llama/Llama-3.1-8B")  # a whole copy on every rank's GPU
        # With MODELOPT_FSDP_SIZE=world: FSDP2-sharded over the 8 ranks instead.
        moe = load_pretrained("Qwen/Qwen3-30B-A3B")  # its routed experts sharded over the 8 ranks

Routes
======

* A plan with ``ep_size > 1`` takes the expert-parallel load (``load_and_prepare_ep``): each rank
  holds ``num_experts / ep_size`` of an MoE's routed experts and the dense part, replicated or
  FSDP2-sharded as the plan says, and tokens reach their experts' ranks by all-to-all.
* A plan with ``ep_size=1`` and ``dense="fsdp"`` takes the FSDP2 load
  (``parallel_load_and_prepare_fsdp2``): a supported causal LM or VLM is sharded over the process
  group. For shard-compatible conversions, each rank reads and converts its own rows or experts
  directly from the checkpoint. Packed checkpoints and conversions that need complete weights
  use parallel layer reads, Transformers' weight loading engine, and broadcasts to place the shards.
  Checkpoints whose model spec supports on-the-fly decompression can load their packed experts
  directly. For these checkpoints, each owner stages and broadcasts one unpacked layer at a time.
  The Kimi model specs share their backbone and fused-expert preparation with expert parallelism.
* Any other plan gives every rank the whole model, through ``auto_class.from_pretrained``
  (``auto_class`` defaults to ``AutoModelForCausalLM``).

Left to decide, the EP degree of an MoE is the largest that divides both its routed experts and the
world size. An MoE the expert-parallel load cannot take (one its model spec rules out, as GPT-OSS's
and Llama-4's, one below the transformers release it needs, a quantized checkpoint, or a plan that
shards no expert weights) loads as a dense model does, whole on every rank or FSDP2-sharded, with
an EP degree left to the decision or set to 1. A warning on rank 0 says why, and the fix where
there is one (an unquantized checkpoint, a later transformers); none when both knobs ask for the
replication. An EP degree above 1 that a knob or argument asks for stands, and the load refuses
what it cannot take. A plan that leaves an expert-parallel MoE whole on every rank, which no knob
asked for, is refused, naming the ways out; ``MODELOPT_EP_DEGREE=1`` with ``MODELOPT_FSDP_SIZE=1``
asks for it. The exception is a checkpoint carrying an MTP head that neither sharded load builds:
left to decide, it loads whole on every rank (see below).

A refusal on any rank raises on every rank, before the load, and says how to load the model whole:
``MODELOPT_FSDP_SIZE=1`` for a plan the load decided, or
``distribution=DistributionPlan(<ranks>, dense="replicate")``; for an expert-parallel plan,
``MODELOPT_EP_DEGREE=1`` with ``MODELOPT_FSDP_SIZE=1``, or
``distribution=DistributionPlan(<ranks>, 1, "replicate")``.

The plan is recorded once, so ``fsdp2_wrap`` refuses a model ``load_pretrained`` returned: to shard
a model yourself, load it with ``from_pretrained``.

Whole-model loads
=================

* On a distributed run, each rank loads the model onto its own GPU when it has one, no
  ``device_map`` is passed and ``init_quantized_weights`` does not place it: the GPU its process is
  bound to once CUDA is set up, else the one its local rank numbers. ``device_map=None``,
  ``from_pretrained``'s own default, loads it on the CPU for the caller to place. A rank without a
  GPU of its own warns and loads where ``from_pretrained`` places it.
* The options only the FSDP2 load takes are refused, except at the FSDP2 load's own defaults
  (``cpu_offload=False``, ``mp_policy=None``, ``broadcast_chunk_size=8``) or
  ``cpu_offload=None``, which ask nothing of a whole-model load, so a caller can forward them
  whatever the plan. On the broadcast reader, ``broadcast_chunk_size=None`` asks for all of a
  source's layers at once.

Sharded loads
=============

* A sharded load builds the model class and places the model itself, so leave ``auto_class`` out.
  The FSDP2 load builds a text-only VLM through its image-text class and anything else through
  ``AutoModelForCausalLM``; the expert-parallel load builds the checkpoint's own class, a VLM's
  image-text class included.
* Besides its own options (the FSDP2 load's ``cpu_offload``, ``mp_policy`` and
  ``broadcast_chunk_size``; the expert-parallel load's ``freeze`` and ``require_lm_head``) each
  takes ``trust_remote_code``, ``attn_implementation`` and ``hf_config``, and refuses any other
  keyword rather than ignore it, the other sharded load's options as that load's own. An option
  passed as ``None``, ``from_pretrained``'s own default, asks nothing and is not refused, nor is an
  FSDP2 option at that load's own default. The expert-parallel load leaves the model unfrozen, as
  the other loads do, unless ``freeze=True``.
* Each chooses its load dtype from the checkpoint and refuses a ``dtype`` override. The FSDP2
  load accepts unquantized checkpoints and packed experts supported by the model spec. The EP
  load also accepts supported block-FP8 checkpoints. Neither can run the model type's loading hook,
  so each refuses a checkpoint the hook would build modules for, such as a Nemotron-H MTP head.
  Left to decide, the plan loads such a
  checkpoint whole on every rank instead, by the hook ``model_type`` selects. Each rank's GPU then
  holds a whole copy, and each node's host memory the copies its ranks stage while they load (about
  225 GiB per rank for Nemotron-3-Super-120B in BF16), so fewer ranks per node may be needed.
* Each shards onto every rank's own GPU, and a rank without one is refused with the others. The
  expert-parallel load runs with one GPU per process, each bound to ``cuda:0``, too.
* A single process, or a group of one, reads no knob: it takes the FSDP2 load only from a plan
  passed as ``distribution``, and sets a group of one up for it, which needs
  ``torchrun --nproc_per_node=1``.

The automatic layout
====================

With neither a plan nor ``MODELOPT_FSDP_SIZE``, rank 0's GPU memory decides whether the dense part
is sharded. The model is weighed in the checkpoint's own dtype (its config's, else bfloat16), not
one the load asks for: hand a load that widens it, ``dtype=torch.float32`` say, its plan.

A call that places the model (``device_map``, ``quantization_config``, a ``dtype``) loads only where
the model fits one GPU; where it does not, the refusal says the layout was decided rather than asked
for. So does the expert-parallel load's, for an MoE whose experts the decision shards with neither a
plan nor ``MODELOPT_EP_DEGREE``. To keep the load whole, set ``MODELOPT_FSDP_SIZE=1`` or pass
``distribution=DistributionPlan(<ranks>, dense="replicate")``; for that MoE, set
``MODELOPT_EP_DEGREE=1`` with ``MODELOPT_FSDP_SIZE=1``, or pass
``distribution=DistributionPlan(<ranks>, 1, "replicate")``, as ``MODELOPT_FSDP_SIZE=1`` alone leaves
the EP degree to the decision, which still shards its experts. An option at ``from_pretrained``'s
own default, ``device_map=None`` included, places nothing and does not keep the load whole.

Configs
=======

``hf_config`` is the config ``resolve_distribution_plan`` returned with the plan handed in as
``distribution``: the load builds from it as given, so without that plan it is refused. A
``config`` passed for the load, or a path to one, is the one the plan is decided from, and a sharded
load takes it as its ``hf_config``: the expert-parallel load a copy of it the model spec prepares
(``apply_distributed_support``), as deciding does.

Hub options
===========

A Hub model ID is made local first, so the export can read the source checkpoint from disk; the
``revision``, ``token``, ``cache_dir`` and ``local_files_only`` options go to that fetch. The config
read, a whole-model load and the expert-parallel load also take all but ``revision``: an
``auto_map`` entry can name custom code in another Hub repo, which Transformers fetches with them.
The FSDP2 load builds the model from the config with ``from_config``, which takes none of them, so
such code comes with the environment's Hub settings.

Launches without a process group
================================

A launch whose processes set no process group up has each process load the whole model,
with no plan to agree on and no ``device_map`` default. A plan for several ranks, a sharded
load, and a knob asking to shard need the group, so they are refused there: set it up first, with
``distributed_run()``.

Inside ``init_quantized_weights``
=================================

``init_quantized_weights`` (see :doc:`_compress_quantized_models`) quantizes and compresses the
model in the ``from_pretrained`` it patches, which the FSDP2 load never calls; the expert-parallel
load calls it with its own config and device mesh, so the patch's placement and compression do not
apply there. Inside it, a plan the load decides gives every rank the whole model, with nothing to
measure, and the load leaves the device map to ``init_quantized_weights``, which computes it and
refuses one it is passed. A knob or a plan that asks to shard is refused there.
