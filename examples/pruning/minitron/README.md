# Minitron Pruning — End-to-End Tutorials

> [!WARNING]
> These tutorials are deprecated and will be removed in ModelOpt 0.51. Their results and findings are kept in [this announcement](https://nvidia.github.io/Model-Optimizer/announcements/20260616-minitron-nemotron-nano.html). The maintained prune + distill recipe is the [Nemotron-3.5-Lightning-30B-A3B tutorial](../../megatron_bridge/tutorials/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/README.md).

End-to-end tutorials for [Minitron](https://arxiv.org/abs/2407.14679) structured pruning followed by knowledge distillation, quantization, evaluation,and vLLM deployment.

Each subdirectory covers a specific source model and target size, including the full data blend, pruning config, distillation hyperparameters, evaluation results, and throughput benchmarks.

## Related

- [Minitron pruning instructions](../../megatron_bridge/README.md#pruning) and [Megatron-Bridge distillation instructions](../../megatron_bridge/README.md#distillation)
- [Megatron dataset tokenization](../../dataset/MEGATRON_DATA_PREP.md)
- [Puzzletron pruning algorithm](../../puzzletron/README.md)
