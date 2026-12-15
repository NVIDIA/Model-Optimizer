# PTQ with Megatron-LM

Run ModelOpt PTQ on an unquantized Megatron-LM language model checkpoint. Use an
environment with CUDA, Megatron-LM training and ModelOpt dependencies, including
Transformer Engine. Supply a tracked `torch_dist` checkpoint root or a native
iteration directory with a serialized builder-backed model in `run_config.yaml`.
The checkpoint's tensor, pipeline, context and expert parallel layout determines
the torchrun topology. Virtual pipeline parallelism and GTP weight rematerialization
are unsupported.

```bash
torchrun --nproc-per-node=1 examples/megatron_lm/quantize.py \
    --megatron_checkpoint /path/to/native-checkpoint \
    --recipe general/ptq/fp8_default-kv_fp8 \
    --calib_dataset_name /path/to/calibration.jsonl \
    --calib_num_samples 16 --seq_length 512 \
    --export_megatron_path /path/to/new-ptq-checkpoint
```

Use `--tokenizer_model` to supply a matching Hugging Face tokenizer when the
source checkpoint does not bundle or reference one. The destination must be a
new directory. Its iteration-zero checkpoint contains the tokenizer, model
configuration, trainable weights and ModelOpt quantizer state.
Use the Megatron-LM ModelOpt restore hook before loading the weights and start
with a fresh optimizer.

## Import a Hugging Face checkpoint

Use a supported Hugging Face model ID or local model directory. Install
Megatron-LM with its `bridge` extra. The command writes the
unquantized model, tokenizer and metadata to a fresh `--hf_import_path` and
uses that checkpoint for the native PTQ workflow.

```bash
torchrun --standalone --nproc-per-node=1 examples/megatron_lm/quantize.py \
    --hf_model_name_or_path /path/to/hf-model \
    --hf_import_path /path/to/new-native-checkpoint \
    --recipe general/ptq/fp8_default-kv_fp8 \
    --calib_dataset_name /path/to/calibration.jsonl \
    --calib_num_samples 16 --seq_length 512 \
    --export_megatron_path /path/to/new-ptq-checkpoint
```

For multi-rank launches, use a shared filesystem path for the import and
export. Rank 0 writes the import checkpoint before the PTQ ranks load it.
You can reuse the unquantized checkpoint with `--megatron_checkpoint`.

## Search quantization formats with AutoQuantize

Pass a ModelOpt AutoQuantize recipe to the same command for a text model with
pipeline and context parallel sizes of one. The initial implementation supports
gradient and KL-divergence weight scoring. Routed experts use sequential MLPs
and share the format selected for their search group. Use `--tp_size` and
`--ep_size` to override the source layout for search and export. Use the same
layout and calibration data when reusing scores.

```bash
torchrun --standalone --nproc-per-node=1 examples/megatron_lm/quantize.py \
    --megatron_checkpoint /path/to/native-checkpoint \
    --recipe general/auto_quantize/nvfp4_fp8_at_5p4bits \
    --calib_dataset_name /path/to/calibration.jsonl \
    --calib_num_samples 16 --seq_length 512 \
    --auto_quantize_checkpoint /path/to/search-scores \
    --export_megatron_path /path/to/new-ptq-checkpoint
```

The embedded AutoBridge maps Hugging Face selectors using the recorded source
model configuration. To translate Hugging Face selectors for a native model
without a recorded source, supply `--auto_quantize_hf_config` with the matching
Hugging Face model directory or ID. Native Megatron selectors work without it.

Recipes with `finalize_algorithm` require a separate
`--auto_quantize_checkpoint` directory. The first invocation saves only search
scores. Run again from the same unquantized checkpoint to freeze the formats,
run final calibration such as sequential GPTQ followed by imatrix, and save a
native checkpoint for QAD. If you initially imported Hugging Face weights, use
the saved `--hf_import_path` as `--megatron_checkpoint` on the second run. You
can change the effective-bits target when finalizing with existing scores.

## Tests

With the checked-out Megatron-LM source on `PYTHONPATH`, run the synthetic
one-GPU save, restore and backward test from the ModelOpt repository root.

```bash
python -m pytest -q tests/gpu_megatron/examples/test_native_ptq.py
```
