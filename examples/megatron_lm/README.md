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

With the checked-out Megatron-LM source on `PYTHONPATH`, run the synthetic
one-GPU save, restore and backward test from the ModelOpt repository root.

```bash
python -m pytest -q tests/gpu_megatron/examples/test_native_ptq.py
```
