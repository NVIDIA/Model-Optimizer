# Fixed PTQ with Megatron-LM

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

## Tests

With the checked-out Megatron-LM source on `PYTHONPATH`, run the synthetic
one-GPU save, restore and backward test from the ModelOpt repository root.

```bash
python -m pytest -q tests/gpu_megatron/examples/test_native_ptq.py
```
