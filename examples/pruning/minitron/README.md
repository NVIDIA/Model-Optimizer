# Minitron Pruning — End-to-End Tutorials

End-to-end tutorials for [Minitron](https://arxiv.org/abs/2407.14679) structured pruning followed by knowledge distillation and evaluation. Each covers a specific source model and target size, including the data blend, pruning config, distillation hyperparameters, evaluation results and throughput.

| Tutorial | Model | Pruned to |
| --- | --- | --- |
| [Nemotron-3.5-Lightning-30B-A3B](../../megatron_bridge/tutorials/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/README.md) | MoE Mamba-Transformer, 31.6B / 3.6B active | 22.3B / 3.0B active |

The earlier Nemotron-3-Nano-30B-A3B and Nemotron-Nano-9B-v2 tutorials are deprecated and will be removed in ModelOpt 0.51; their results and findings are kept in [this announcement](https://nvidia.github.io/Model-Optimizer/announcements/20260616-minitron-nemotron-nano.html).

## Related

- [Minitron pruning instructions](../../megatron_bridge/README.md#pruning) and [Megatron-Bridge distillation instructions](../../megatron_bridge/README.md#distillation)
- [Megatron dataset tokenization](../../dataset/MEGATRON_DATA_PREP.md)
- [Puzzletron pruning algorithm](../../puzzletron/README.md)
