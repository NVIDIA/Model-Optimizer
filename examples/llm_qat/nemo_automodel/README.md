# NeMo AutoModel grouped experts for QAD

Use the ModelOpt plugin for NVFP4 or FP8 QAD with grouped GEMMs. The separate experimental
reference adapter below demonstrates the per-expert PyTorch loop.

## Use the ModelOpt plugin with grouped experts

For an AutoModel KD student built with
`BackendConfig(experts="torch_mm", enable_hf_state_dict_adapter=True)` and
`apply_router_weight_after_down=True`, install ModelOpt and NeMo AutoModel and use
the registered plugin on the student's routed experts. The example below
uses a mapping of HF scales from the matching NVFP4 checkpoint. Finish
model dtype casts and set up expert parallelism before loading scales so
the plugin keeps FP32 ranges and stores block scales only for local experts.
This path was tested with AutoModel commit `d433bc85e8d3f3bcdcf36d763aa5063ce055305f`.

```python
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.plugins.nemo_automodel import load_nvfp4_expert_scales

# Repeat for each routed expert module in the student, using its HF key prefix.
experts = layer.mlp.experts
prefix = "model.language_model.layers.0.mlp.experts"
mtq.quantize(experts, {**mtq.NVFP4_DEFAULT_CFG, "algorithm": None})
load_nvfp4_expert_scales(experts, hf_scales, prefix, freeze_block_scales=False)
```

The optimizer updates the floating-point weights. Gate and up share one global
weight scale per expert and retain separate rows of block scales. Each grouped
projection shares an input scale across experts. The loader takes the maximum
of each shared group and warns if its values disagree.
All scales must be finite and positive. Block scales use FP8 E4M3 with
shape `[out, in/16]`. Global weight and input scales are FP32 scalars.
The plugin rejects interleaved Quick-GEGLU. Export requires bias-free experts.

Choose one setup per student.

| Desired behavior | Setup |
|---|---|
| Dynamic NVFP4 with checkpoint ranges | The example above reads only `weight_scale_2` and `input_scale`. Each forward recomputes the block scales from the current weights. |
| Fixed NVFP4 weight blocks | Omit `freeze_block_scales=False` to also load and freeze `weight_scale`. Activation blocks remain dynamic. |
| Dynamic NVFP4 with calibrated ranges | Use the calibration example below without calling the loader. |
| FP8 with calibrated ranges | Use `mtq.FP8_DEFAULT_CFG` in the calibration example below without calling the NVFP4 scale loader. |

```python
# Run the full student on representative tokens so FSDP2 initializes at the root.
mtq.quantize(experts, mtq.NVFP4_DEFAULT_CFG, lambda _: student(input_ids=tokens))
```

NVFP4 keeps one global weight `amax` per expert per grouped projection. FP8
uses calibrated tensor ranges. For calibration with pipeline parallelism, call
`set_data_parallel_group(model, device_mesh)` on every stage before quantizing.

In the AutoModel KD recipe, install the quantizers after student construction
and before restoring training state. For example, override `load_checkpoint`
to prepare each student expert module as above before calling
`super().load_checkpoint(restore_from)`. Repeat this setup on restart so the
checkpoint loader finds the same quantizer classes and scale buffers.
The teacher stays unquantized.

After QAD, call ModelOpt's HF writer on the native student on **every rank**.
Use a fresh directory on a shared filesystem and the forward compute dtype.

```python
import torch
from modelopt.torch.export import export_hf_checkpoint

export_hf_checkpoint(student, dtype=torch.bfloat16, export_dir="trained-hf")
```

The native writer uses AutoModel's HF state dict adapter for dense parameters
and ModelOpt's fused expert packer for split per-expert weights and scales.
Each EP partition writes once. The full student must be present across the
participating ranks with the same layers on each rank (PP=1). Use the KD
recipe's training checkpoint to resume. For just one module, call
`export_hf_experts(experts, prefix)` on every rank in the same order. It
gathers sharded features and returns only local experts with global IDs.

When FSDP2 shards the experts, backward quantizes their weights again instead of
keeping a fake-quantized copy of every expert on each rank. Otherwise it reuses the
forward's copy, which is faster. Set `experts.recompute_fake_quant_weights` to `True`
or `False` to choose.

## Reference adapter for the torch loop

The reference adapter adds fixed-scale W4A4 fake quantization to NeMo AutoModel's native
`GroupedExperts` for QAD. It trains floating-point master weights with a
straight-through gradient and preserves published FP8 block scales and FP32
weight/input multipliers, including across module dtype casts.

The adapter uses ModelOpt's NVFP4 packing/dequantization reference. Its output
matches that reference with the supplied scales; it is a correctness-oriented
Python expert loop, not a fused training kernel. The forward pass chunks packing
work for large tensors; activations and quantized weights needed for backward
remain live. Export packs one complete projection at a time.

### Reference requirements and scope

Use a CUDA PyTorch environment with ModelOpt installed from this repository and
[NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel) installed separately.
The integration targets AutoModel commit
`16670959b86f61dc662605c0df8e7de774b71aac`. AutoModel is an optional Apache-2.0
dependency; this example imports its implementation rather than vendoring it.

Supported: materialized BF16/FP16/FP32 master weights, bias-free unclamped SwiGLU,
expert dimensions divisible by 16, routing weights applied after the down
projection, torch expert loop, torch dispatcher, and expert parallel size 1.
Attach the adapter before FSDP2 wrapping, optimizer creation, or module hooks.

Grouped GEMM, Transformer Engine, expert parallelism, meta initialization, scale
learning, automatic calibration, and `torch.compile` are outside this example.
The adapter is not registered with `mtq.quantize` or `mto.restore`. Save and load
its ordinary PyTorch state, rebuilding the adapter before loading.

This is an expert-module integration, not a complete model-training or export
pipeline. It does not convert attention, shared experts, vision, PLE, or MTP;
it does not establish full-model accuracy improvement or serving compatibility.

### Attach the reference adapter to native torch loop experts

Configure AutoModel with its torch experts and dispatcher, and
`moe_overrides={"apply_router_weight_after_down": True}`. Load the floating-point
student weights first. For one expert module:

```python
from examples.llm_qat.nemo_automodel.nvfp4 import NVFP4GroupedExperts

# hf_scales is a tensor mapping read from the published safetensors checkpoint.
# Keys: "<HF module path>.<expert>.{gate,up,down}_proj.<scale name>"
# Scale names: weight_scale [out, in/16] FP8 E4M3,
#              weight_scale_2 and input_scale scalar FP32.
layer.mlp.experts = NVFP4GroupedExperts(
    layer.mlp.experts,
    hf_scales,
    prefix="model.language_model.layers.0.mlp.experts",
)
```

Each projection keeps its own input multiplier. The adapter shares the original
Parameter objects and clones the scales. The caller must ensure the supplied
scales correspond to the same master-weight checkpoint and projection ordering.

Wrap the resulting model in FSDP2 and train against the BF16 teacher with your
distillation loop. Retain FP32 master weights for small optimizer updates;
the native forward casts them to the activation dtype before quantization.
Save both model and optimizer state for exact resume. Construct the same
adapter and FSDP2 layout before restoring that state.

### Export one expert module

Gather full state collectively before exporting. Every rank must participate in
the gather; only rank 0 needs to pack and write the result:

```python
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

from examples.llm_qat.nemo_automodel.nvfp4 import export_hf_experts

state = get_model_state_dict(
    model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
)
if dist.get_rank() == 0:
    expert_tensors = export_hf_experts(
        state,
        prefix="model.language_model.layers.0.mlp.experts",
        dtype=torch.bfloat16,  # Match the training activation dtype.
    )
```

The prefix must identify the adapter in the native state. Remap output keys if
the target HF module path differs. The exporter returns packed uint8 weights
and the original scales; it performs no collectives or device transfers.
Unrelated entries in the full-model state are ignored, including non-tensor
extra state and meta tensors outside the selected expert module.
Merge these tensors with the other model components and the appropriate
quantization configuration using a separately validated full-model exporter.

### Reference integration tests

With the optional AutoModel dependency installed, run from the repository root:

```bash
pytest tests/gpu/examples/llm_qat/test_nemo_automodel_nvfp4.py -v --durations=10
```

Tests cover packed parity, dtype preservation, routed and empty gradients,
rejection without modifying the source, and distributed FSDP2 Adam resume/export.
QDQ coverage includes the small and chunked paths, a partial final chunk,
contiguous and transposed tensors, fixed and dynamic block scales, and exact
straight-through gradients across all three supported compute dtypes.
The FSDP2 test uses all visible GPUs.

### Separate full-model experiment

A separate Qwen3.8-Flash-Next workspace experiment extended this adapter with a
streaming loader, mixed-format exporter, and serving-matched forward kernels with
recomputed backward passes. Those model-specific extensions are not included in
this example and are necessary to reproduce the following results.

In the initial pilot on 16 GB300 GPUs, BF16 and NVFP4 language-model parity passed
against vLLM 0.30 for five prompts of 256, 256, 500, 299, and 2048 tokens. All 97
captured boundaries matched exactly for each prompt. The serving comparison used TP1/EP1, isolated
uncached requests, chunked prefill, and pinned FlashInfer tactics. Zero-update
export/reload was exact; trained exports had maximum log-probability error below
6e-6 and top-1 agreement above 99.4%.

The subsequent run completed 100 QAD updates on 64 GB300 GPUs with a 16,384-token
context cap and global batch size 512. Only routed expert master weights were
trained; published scales and other model components remained frozen. The
mixed-format exporter preserved all frozen tensors, including vision weights.
Zero-update identity, checkpoint restoration, and trained-export serving
readback passed. Continuation stopped at update 160 after held-out KL exceeded
the run's quality limit; training was not resumed.

Matched BF16/PTQ/update-100 evaluations completed for GPQA-Diamond, IFBench,
MMMU-Pro, SciCode, AA-LCR, and Terminal-Bench 2.1. These comparisons have not
established a statistically clear QAD accuracy improvement. Lower distillation
loss alone does not establish task recovery. Vision forward was not exercised
during training.

The streaming loader/exporter, serving-parity kernels and bounded backward,
and full-model training/data/resume runner remain separate follow-up work.
This standalone adapter does not reproduce that pipeline by itself.
