# Megatron-Bridge Tutorials

End-to-end tutorials that combine ModelOpt optimization techniques on [NVIDIA Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge) models.
Each one walks through a complete workflow using the scripts in [examples/megatron_bridge](../README.md) (`prune_minitron.py`, `distill.py`, `quantize.py`, `export_quantized_megatron_to_hf.py`, `export_distilled_megatron_to_hf.py`).

## Available tutorials

| Tutorial | What it covers |
| --- | --- |
| [NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/README.md) | Minitron structured pruning of Nemotron-3.5-Lightning-30B-A3B (31.6B/A3.6B → 22.3B/A3.0B) → two-phase knowledge distillation (100B tokens, 8K then 32K) recovering to within about 2 points of the teacher on MMLU-Pro and GPQA, level on SciCode, and about 3 points behind on AA-LCR and IFBench. Includes calibration-data, data-blend, KD-loss, sequence-length and LR/batch-size ablations, with a learning curve. |
| [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16](NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/README.md) | **W4A4** quantization of the language model of NVIDIA Nemotron 3.5 Super VL (`NemotronH_Omni_Reasoning_V3`, Mamba-Transformer MoE): mixed NVFP4/FP8 PTQ → KD-only QAD on chat data → Hugging Face export → vLLM serving. |
| [Qwen3.6-35B-A3B](Qwen3.6-35B-A3B/README.md) | End-to-end **W4A4 NVFP4** optimization of the Qwen3.6-35B-A3B (MoE + hybrid linear/full attention VLM) model: NVFP4 W4A4 post-training quantization → quantization-aware distillation (QAD) to recover the accuracy W4A4 costs → evaluation → vLLM deployment. Includes data-format (pre-tokenized vs chat SFT) and SciCode non-termination ablations. |
