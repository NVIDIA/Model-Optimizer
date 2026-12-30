# NVIDIA Nemotron 3.5 Decision 8B: NVFP4 / FP8 QAD layout

`nvfp4_fp8_layer_bands-kv_none` is the quantization layout and calibration that
[NVIDIA-Nemotron-3.5-Decision-8B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4)
was built from, starting from
[NVIDIA-Nemotron-3.5-Decision-8B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16).
It reproduces that checkpoint's quantization config exactly (139 NVFP4 W4A4 and 99 FP8 W8A8
decoder projections, BF16 embeddings and `lm_head`, no KV-cache quantization). It does not
reproduce the released weights: those come from quantization-aware distillation (QAD) started
from this layout, described below.

## Delta from `general/qad/nvfp4_default-kv_fp8`

| | `general/qad/nvfp4_default-kv_fp8` | this recipe |
|---|---|---|
| Layers 0-3, all projections | NVFP4 W4A4 | FP8 W8A8, per-tensor |
| Layers 4-18, 22, 25: attention q/k/v/o | NVFP4 W4A4 | FP8 W8A8, per-tensor |
| Layer 33: MLP gate/up/down | NVFP4 W4A4 | FP8 W8A8, per-tensor |
| Other decoder projections | NVFP4 W4A4 | NVFP4 W4A4 (same) |
| KV cache | FP8 | not quantized |
| Embeddings, `lm_head` | BF16 | BF16 (same) |
| Calibration | `max` | `max` (same) |

The model has 34 decoder layers. Each FP8 band covers q/k/v together, so the fused qkv
projection has one format at serving time.

## How the released checkpoint was produced

1. **Layout and calibration (ModelOpt).** The quantization config of this recipe, with `max`
   calibration on about 600 decision requests rendered in the model's serving prompt format and
   run the way the model is served (bidirectional attention, logits read at the decision
   position). The calibrated model was exported with `export_hf_checkpoint`
   (ModelOpt 0.48.0).
2. **QAD (separate trainer).** The student starts from the BF16 checkpoint with FP32 master
   weights and BF16 compute, with every decoder projection fake-quantized to the format above; a
   frozen copy of the same BF16 checkpoint is the teacher.
   - Loss: KL divergence to the teacher's decision distribution over the answer options
     (temperature 1) plus the normalized MSE of the final hidden states; no cross-entropy term.
   - NVFP4 weight scales: a per-16-element-group search over clip factors 0.8-1.5 with a
     least-squares dequantization scale, computed once at the start and kept fixed. Activation
     scales are the ones from step 1.
   - AdamW (betas 0.9 / 0.95, no weight decay), learning rate 3e-7, 5% warmup, cosine decay
     to 0 over a 500-step schedule, gradient clipping at 1.0, 256 single-question decision rows
     per step (up to 8,192 tokens each), 8 GPUs. The released checkpoint is step 250.
   - The trained weights were written back in the ModelOpt NVFP4 / FP8 format of step 1.

**What this recipe supplies.** The recipe is the calibrated starting layout: passed to
`mtq.quantize`, it gives the release's precision assignment with `max`-calibrated scales. It is
not a stock QAD workflow for this model. ModelOpt's `QADTrainer` inherits `KDTrainer`, whose loss
distills shifted next-token logits for causal language modeling; it does not implement the
decision-position KL or the hidden-state MSE used for the release. Reproducing step 2 needs a
custom training loop around the quantized model, and its weights will still differ from the
release because the release kept the searched NVFP4 weight scales described above.

## Usage

The checkpoint ships its own model class (`NemotronForDecision`, registered for `AutoModel`
through remote code), and calibration needs decision requests in its prompt format. Load the
model as shown on its model card and quantize through the Python API:

```python
import modelopt.torch.quantization as mtq
from modelopt.recipe import load_recipe

recipe = load_recipe(
    "models/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/qad/nvfp4_fp8_layer_bands-kv_none"
)
# model: NemotronForDecision loaded from nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
# forward_loop: runs the model on rendered decision requests
model = mtq.quantize(model, recipe.quantize.model_dump(), forward_loop)
```

`examples/hf_ptq/hf_ptq.py --recipe` loads checkpoints with `AutoModelForCausalLM` and
calibrates on generic text, so it does not run this model the way it is served.
