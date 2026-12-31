# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Quantize a model with quantizers placed on its exported graph by the ONNX path's placement rules.

Module-based quantization only quantizes the inputs of quantizable modules, so functional ops between
modules (residual adds, squeeze-and-excitation multiplies, pooling) stay unquantized and TensorRT
cannot fuse them. Here the model is exported with :func:`torch.export.export`, the ONNX quantization
path decides the Q/DQ placement on its ONNX export, and :class:`TensorQuantizer` modules are inserted
into the exported graph at the same places, one quantizer per quantized tensor.
"""

from __future__ import annotations

import ast
import itertools
import math
import operator
import types
import warnings
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from fnmatch import fnmatch
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, fx
from torch._export.serde.dynamic_shapes import _dump_dynamic_shapes, _load_dynamic_shapes
from torch.export.dynamic_shapes import _DimHint
from torch.fx.graph_module import _USER_PRESERVED_ATTRIBUTES_KEY
from torch.nn.modules._functions import SyncBatchNorm as _SyncBatchNormFunction
from torch.utils import _pytree as pytree

from modelopt.torch.opt.config import ModeloptBaseConfig, ModeloptField
from modelopt.torch.opt.conversion import ModeloptStateManager, apply_mode
from modelopt.torch.opt.mode import ModeDescriptor
from modelopt.torch.utils.distributed import ParallelState

from .config import normalize_quant_cfg_list
from .mode import QuantizeModeRegistry
from .model_quant import calibrate, quantize
from .nn import QuantModuleRegistry, TensorQuantizer
from .utils import replace_function

if TYPE_CHECKING:
    import onnx

    from modelopt.onnx.quantization.placement import QdqPlacement
    from modelopt.torch.opt.searcher import ForwardLoop

__all__ = ["GraphPlacementConfig", "convert_graph_sync_batchnorm", "quantize_graph"]

_SUPPORTED_ALGORITHMS = (None, "max")
_MODE = "quantize_graph_placement"

aten = torch.ops.aten


class GraphPlacementConfig(ModeloptBaseConfig):
    """Configuration of the graph placement mode."""

    quantize_mode: Literal["int8", "fp8"] = ModeloptField(
        default="int8",
        title="Placement rules",
        description="The ONNX path's quantize mode whose Q/DQ placement rules are applied.",
    )
    placement_kwargs: dict[str, Any] = ModeloptField(
        default={},
        title="Placement options",
        description="Extra options for modelopt.onnx.quantization.quantize, e.g. nodes_to_exclude.",
    )
    dynamic_shapes: dict[str, Any] | None = ModeloptField(
        default=None,
        title="Dynamic shapes",
        description="The dynamic_shapes of torch.export.export, serialized; None for static shapes.",
    )


def quantize_graph(
    model: torch.nn.Module,
    config: dict[str, Any],
    args: tuple[torch.Tensor, ...],
    forward_loop: ForwardLoop | None = None,
    quantize_mode: str = "int8",
    dynamic_shapes: dict[str, Any] | tuple[Any, ...] | list[Any] | None = None,
    **placement_kwargs,
) -> fx.GraphModule:
    """Quantize ``model`` with quantizers placed on its graph as ModelOpt's ONNX path places Q/DQ.

    The model is captured with ``torch.export`` with the shapes of ``args``, once in eval mode and
    once in train mode, and the quantizers are placed on the eval graph.
    Quantizers are named so that ``config`` patterns apply as for module-based quantization:
    ``<module>.weight_quantizer`` for weights, ``<module>.input_quantizer`` or
    ``<module>.<tensor>_input_quantizer`` for activations. A weight quantizer whose config
    sets axis 0, the output channels of a module's weight, quantizes along the output channels of
    the op that reads the weight, e.g. axis 1 of a weight read by a matmul as ``x @ weight``.
    A quantizer shared by several modules takes the config of each of their names and classes, so
    these must agree.

    The returned graph module shares the parameters of ``model``. Its ``train()`` and ``eval()``
    switch between the two graphs, so train-only code such as stochastic depth or auxiliary heads
    runs as in ``model``. The train graph shares the quantizers of the tensors both graphs read;
    ops that run only in train mode are not quantized. A model that cannot be exported in train
    mode can be quantized; it is returned in eval mode with a warning, and its ``train()`` raises.
    Save and restore it with :meth:`mto.save<modelopt.torch.opt.conversion.save>` and
    :meth:`mto.restore<modelopt.torch.opt.conversion.restore>` on the original model; restore
    exports the model again.

    Example:

    .. code-block:: python

        batch = torch.export.Dim("batch", min=1, max=256)
        size = torch.export.Dim("size", min=64, max=512)
        gm = mtq.quantize_graph(
            model,
            mtq.INT8_DEFAULT_CFG,
            (images,),
            forward_loop,
            dynamic_shapes=({0: batch, 2: size, 3: size},),
        )

    Args:
        config: A quantization config as for :func:`quantize`. Only ``"max"`` calibration is supported.
        args: Example positional tensor inputs for ``torch.export``.
        quantize_mode: Placement rules to use: ``"int8"`` or ``"fp8"``.
        dynamic_shapes: The dynamic dimensions of ``args``, as for :func:`torch.export.export`.
            Other dimensions keep the size of ``args``. As in ``torch.export``, an example size of
            0 or 1 cannot be dynamic. The ONNX path places Q/DQ as for an ONNX model with these
            dynamic dimensions. A range must be given with a named ``torch.export.Dim``, since a
            ``Dim.DYNAMIC(min=..., max=...)`` range cannot be saved for restore.
        placement_kwargs: Extra placement options for :func:`modelopt.onnx.quantization.quantize`,
            e.g. ``nodes_to_exclude`` (ONNX node names).

    Returns:
        The exported graph module with quantizers inserted and calibrated.
    """
    algorithm = config.get("algorithm")
    method = algorithm.get("method") if isinstance(algorithm, dict) else algorithm
    if method not in _SUPPORTED_ALGORITHMS:
        raise ValueError(
            f"Graph placement supports calibration {_SUPPORTED_ALGORITHMS}, not {method!r}."
        )
    if not all(isinstance(arg, torch.Tensor) for arg in args):
        raise ValueError("Graph placement supports only positional tensor inputs.")
    if any(
        isinstance(dim, _DimHint) and (dim.min is not None or dim.max is not None)
        for dim in pytree.tree_leaves(dynamic_shapes)
    ):
        raise ValueError(
            "Give a range of a dynamic dimension with a named torch.export.Dim, e.g. "
            "Dim('batch', min=1, max=64): the range of a Dim.DYNAMIC cannot be saved for restore."
        )

    placement_config = {
        "quantize_mode": quantize_mode,
        "placement_kwargs": placement_kwargs,
        "dynamic_shapes": None
        if dynamic_shapes is None
        else _dump_dynamic_shapes(dynamic_shapes, args, to_dict=True),
    }
    graph_module = apply_mode(
        model,
        [(_MODE, placement_config)],
        registry=QuantizeModeRegistry,
        mode_kwargs={"args": args},
    )
    insertions = ModeloptStateManager(graph_module).state_dict()[-1][1]["metadata"]["insertions"]
    quant_cfg = _resolve_selectors(config.get("quant_cfg"), model, insertions)
    graph_module = quantize(graph_module, {**config, "quant_cfg": quant_cfg, "algorithm": None})
    # The config's axis 0 is the output channels of a module's weight, which is the placement's
    # axis of the op reading the weight. Another axis is kept, but TensorRT cannot fold its scales
    # into the op's output.
    params = {node.name: node.target for node in graph_module.graph.nodes if node.op == "get_attr"}
    for insertion in insertions:
        quantizer = graph_module.get_submodule(insertion["name"])
        if (
            insertion.get("axis") is None
            or not isinstance(quantizer, TensorQuantizer)
            or not quantizer.is_enabled
            or not isinstance(quantizer.axis, int)
        ):
            continue
        ndim = _get_attr(graph_module, params[insertion["source"]]).dim()
        if quantizer.axis % ndim == 0:
            quantizer.axis = insertion["axis"]
        elif quantizer.axis % ndim != insertion["axis"]:
            warnings.warn(
                f"The config quantizes '{insertion['name']}' along axis {quantizer.axis}, not its "
                f"output channels (axis {insertion['axis']}) where the ONNX path places the scales."
            )
    return calibrate(graph_module, algorithm, forward_loop)


def _resolve_selectors(
    quant_cfg: Any, model: torch.nn.Module, insertions: list[dict[str, Any]]
) -> list:
    """Apply ``quant_cfg`` to the graph's quantizers as to the modules of ``model`` that read them.

    The graph module has no such modules, so ``parent_class`` cannot match on it, and a quantizer
    shared by several modules has only one of their names. Returns ``quant_cfg`` with an entry per
    quantizer that needs one, and raises if its readers are configured differently.
    """
    entries = normalize_quant_cfg_list(quant_cfg)
    readers: defaultdict[str, dict[tuple[str, str], bool]] = defaultdict(dict)
    for insertion in insertions:
        for name, owner, votes in insertion["readers"]:
            readers[insertion["name"]][name, owner] = votes

    def of_class(parent: torch.nn.Module | None, parent_class: str) -> bool:
        # As for module-based quantization, by the class the module would be converted to.
        converted = None if parent is None else QuantModuleRegistry.get(type(parent))
        wanted = QuantModuleRegistry.get(parent_class)
        return converted is not None and wanted is not None and issubclass(converted, wanted)

    def settings(name: str, parent: torch.nn.Module | None) -> tuple[bool, Any]:
        enable, cfg = True, None
        for entry in entries:
            parent_class = entry.get("parent_class")
            if fnmatch(name, entry["quantizer_name"]) and (
                not parent_class or of_class(parent, parent_class)
            ):
                enable = entry["enable"]
                cfg = cfg if entry["cfg"] is None else entry["cfg"]
        return enable, cfg if enable else None

    overrides = []
    for quantizer, identities in readers.items():
        results = {
            name: settings(name, model.get_submodule(owner))
            for (name, owner), votes in identities.items()
            if votes
        }
        enable, cfg = next(iter(results.values()))
        if any(result != (enable, cfg) for result in results.values()):
            raise ValueError(
                f"Quantizer '{quantizer}' is shared by readers that the config sets differently: "
                f"{results}. Give the names {sorted(results)} the same settings."
            )
        # On the graph module, no quantizer has a parent of a module class.
        if settings(quantizer, None) != (enable, cfg):
            override = {"quantizer_name": quantizer, "enable": enable}
            overrides.append(override if cfg is None else {**override, "cfg": cfg})
    return [*entries, *overrides]


def convert_graph_sync_batchnorm(
    graph_module: fx.GraphModule, process_group: dist.ProcessGroup | None = None
) -> fx.GraphModule:
    """Make the batch norms of a :func:`quantize_graph` model compute statistics across ranks.

    The counterpart of :meth:`torch.nn.SyncBatchNorm.convert_sync_batchnorm`, which finds no batch
    norm modules in an exported graph. Like :class:`torch.nn.SyncBatchNorm`, it syncs in training
    mode only. A restored model needs to be converted again.

    Args:
        graph_module: The graph module returned by :func:`quantize_graph`.
        process_group: The group to compute statistics across; the default group if ``None``.

    Returns:
        ``graph_module``, converted in place.
    """
    graph = _train_graph(graph_module)
    for node in [n for n in graph.nodes if n.target == aten.batch_norm.default]:
        name = f"{node.name}_sync"
        graph_module.add_submodule(name, _GraphSyncBatchNorm(process_group))
        with graph.inserting_after(node):
            synced = graph.call_module(name, node.args)
        node.replace_all_uses_with(synced)
        graph.erase_node(node)
    if graph is graph_module.graph:
        graph_module.recompile()
    return graph_module


class _GraphSyncBatchNorm(torch.nn.Module):
    """Runs a batch norm of the train graph, with the arguments of ``aten.batch_norm``."""

    def __init__(self, process_group: dist.ProcessGroup | None):
        super().__init__()
        self.process_group = process_group

    def forward(
        self, input, weight, bias, running_mean, running_var, training, momentum, eps, cudnn
    ):
        group = self.process_group or dist.group.WORLD
        # Only batch statistics are synced, as torch.nn.SyncBatchNorm does.
        if training and dist.is_initialized() and dist.get_world_size(group) > 1:
            return _SyncBatchNormFunction.apply(
                input,
                weight,
                bias,
                running_mean,
                running_var,
                eps,
                momentum,
                group,
                dist.get_world_size(group),
            )
        return aten.batch_norm(
            input, weight, bias, running_mean, running_var, training, momentum, eps, cudnn
        )


@QuantizeModeRegistry.register_mode
class GraphPlacementModeDescriptor(ModeDescriptor):
    """Mode that exports the model and inserts quantizers where the ONNX path places Q/DQ."""

    @property
    def name(self) -> str:
        """Returns the value (str representation) of the mode."""
        return _MODE

    @property
    def config_class(self) -> type[ModeloptBaseConfig]:
        """Specifies the config class for the mode."""
        return GraphPlacementConfig

    @property
    def convert(self):
        """The mode's entrypoint for converting a model."""
        return _convert

    @property
    def restore(self):
        """The mode's entrypoint for restoring a model."""
        return _restore


def _convert(
    model: torch.nn.Module, config: GraphPlacementConfig, args: tuple[torch.Tensor, ...]
) -> tuple[fx.GraphModule, dict[str, Any]]:
    # The ONNX path is an optional dependency of the torch path.
    from modelopt.onnx.quantization.placement import ExampleDataReader, find_qdq_placement

    exported = _export(model, args, config.dynamic_shapes)
    # The exporter decomposes the graph further before translating it; the ONNX model refers to
    # the nodes of its decomposed program.
    program = torch.onnx.export(exported, dynamo=True, verbose=False)
    placement_kwargs = dict(config.placement_kwargs)
    if not any(key.startswith("calibration_") for key in placement_kwargs):
        # Random data would have size 1 in every dynamic dimension, which the model may not run at.
        # numpy has no bf16; the reader casts back to the input's type.
        arrays = [
            (arg.float() if arg.dtype == torch.bfloat16 else arg).detach().cpu().numpy()
            for arg in args
        ]
        placement_kwargs["calibration_data_reader"] = ExampleDataReader(program.model_proto, arrays)
    placement = find_qdq_placement(program.model_proto, config.quantize_mode, **placement_kwargs)
    graph_module = exported.module()
    insertions = _map_placement(
        model,
        graph_module,
        id(exported.graph),
        program.exported_program.graph,
        program.model_proto,
        placement,
    )
    metadata = {
        "inputs": [(tuple(arg.shape), str(arg.dtype).removeprefix("torch.")) for arg in args],
        "insertions": insertions,
    }
    return _build(model, graph_module, args, config.dynamic_shapes, insertions), metadata


def _restore(
    model: torch.nn.Module, config: GraphPlacementConfig, metadata: dict[str, Any]
) -> fx.GraphModule:
    device = next(itertools.chain(model.parameters(), model.buffers()), torch.empty(0)).device
    args = tuple(
        torch.zeros(shape, dtype=getattr(torch, dtype), device=device)
        for shape, dtype in metadata["inputs"]
    )
    graph_module = _export(model, args, config.dynamic_shapes).module()
    return _build(model, graph_module, args, config.dynamic_shapes, metadata["insertions"])


def _build(
    model: torch.nn.Module,
    graph_module: fx.GraphModule,
    args: tuple,
    dynamic_shapes: dict[str, Any] | None,
    insertions: list[dict[str, Any]],
) -> fx.GraphModule:
    """Insert the quantizers into the eval export ``graph_module`` and add the train graph."""
    # A model whose train mode cannot be captured still quantizes for deployment; train() refuses.
    try:
        train_module = _export(model, args, dynamic_shapes, training=True).module()
        train_insertions = _follow_insertions(graph_module.graph, train_module.graph, insertions)
    except Exception as error:  # e.g. a model that needs targets in train mode
        train_graph, train_error = None, f"{type(error).__name__}: {error}"
    else:
        train_graph, train_error = _adopt_graph(graph_module, train_module), None
        _insert_quantizers(graph_module, train_graph, train_insertions)
    _insert_quantizers(graph_module, graph_module.graph, insertions)
    graph_module.recompile()
    return _replace_model(model, graph_module, train_graph, train_error)


def _export(
    model: torch.nn.Module,
    args: tuple,
    dynamic_shapes: dict[str, Any] | None,
    training: bool = False,
) -> torch.export.ExportedProgram:
    # The ONNX path quantizes the matmuls inside attention, so attention is traced from its math
    # form.
    modes = {module: module.training for module in model.modules()}
    # Non-strict export puts copies of plain attributes back on the model; keep the modelopt state
    # that the mode's state manager is recording into.
    state_keys = (ModeloptStateManager._state_key, ModeloptStateManager._state_version_key)
    state = {key: vars(model)[key] for key in state_keys if key in vars(model)}
    model.train(training)
    try:
        with replace_function(F, "scaled_dot_product_attention", _sdpa_math):
            shapes = None if dynamic_shapes is None else _load_dynamic_shapes(dynamic_shapes, True)
            return torch.export.export(model, args, dynamic_shapes=shapes, strict=False)
    finally:
        for module, mode in modes.items():
            module.training = mode
        vars(model).update(state)


def _sdpa_math(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    """Trace ``F.scaled_dot_product_attention`` as separate ops, so its matmuls can be quantized.

    Adapted from the reference implementation in the documentation of
    ``torch.nn.functional.scaled_dot_product_attention``, with these differences:

    - ``query`` is scaled before the first matmul, not the product after it, so an fp16 product
      only overflows if the logits themselves do. This needs no cast around the matmul, which
      would change where the ONNX path places Q/DQ.
    - A row that ``attn_mask`` masks entirely gets zero weights, as from the fused op, instead of
      NaN. The scores and the weights are both filled to keep the gradients finite.
    - Masks are applied to the scores directly, not summed into an ``attn_bias`` tensor first, so
      a call without a mask traces no extra ops.
    - Dropout is traced only if ``dropout_p > 0``.
    """
    if is_causal and attn_mask is not None:
        raise ValueError("attn_mask should not be specified if is_causal is True")
    if enable_gqa:
        key = key.repeat_interleave(query.size(-3) // key.size(-3), -3)
        value = value.repeat_interleave(query.size(-3) // value.size(-3), -3)
    scale = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    scores = (query * scale) @ key.transpose(-2, -1)
    if is_causal:
        attn_mask = torch.ones(
            query.size(-2), key.size(-2), dtype=torch.bool, device=query.device
        ).tril()
    if attn_mask is not None and attn_mask.dtype == torch.bool:
        scores = scores.masked_fill(~attn_mask, float("-inf"))
    elif attn_mask is not None:
        scores = scores + attn_mask
    masked_rows = None
    if attn_mask is not None and not is_causal:
        masked_rows = (scores == float("-inf")).all(-1, keepdim=True)
        scores = scores.masked_fill(masked_rows, 0.0)
    weights = torch.softmax(scores, dim=-1)
    if masked_rows is not None:
        weights = weights.masked_fill(masked_rows, 0.0)
    if dropout_p > 0:
        weights = torch.dropout(weights, dropout_p, train=True)
    return weights @ value


def _adopt_graph(graph_module: fx.GraphModule, train_module: fx.GraphModule) -> fx.Graph:
    """Return the graph of ``train_module`` with its attributes resolved on ``graph_module``."""
    graph = train_module.graph
    renamed: dict[str, str] = {}
    for node in graph.nodes:
        if node.op not in ("get_attr", "call_module"):
            continue
        attr = _get_attr(train_module, node.target)
        try:
            shared = _get_attr(graph_module, node.target) is attr
        except AttributeError:
            shared = False
        if shared:  # the parameters and buffers of the model
            continue
        # E.g. the export's guards or constants, which differ between the exports.
        if node.target in renamed:
            node.target = renamed[node.target]
            continue
        base = name = "_train_" + node.target.replace(".", "_")
        for index in itertools.count(1):  # e.g. ``a.b`` and ``a_b`` flatten to the same name
            if not hasattr(graph_module, name):
                break
            name = f"{base}_{index}"
        if isinstance(attr, torch.nn.Module):
            graph_module.add_submodule(name, attr)
        elif isinstance(attr, torch.Tensor) and not isinstance(attr, torch.nn.Parameter):
            graph_module.register_buffer(name, attr, persistent=False)
        else:
            raise ValueError(f"The train graph reads '{node.target}' that the eval graph lacks.")
        renamed[node.target] = node.target = name
    graph.owning_module = graph_module
    return graph


def _get_attr(module: torch.nn.Module, target: str) -> Any:
    for item in target.split("."):
        module = getattr(module, item)
    return module


def _match_nodes(
    graph: fx.Graph, train_graph: fx.Graph
) -> tuple[dict[fx.Node, fx.Node | None], set[fx.Node]]:
    """Match the nodes of the eval ``graph`` to those of ``train_graph``, another export of the model.

    The calls of one op of one module are aligned by source location, so ops that only one export
    traces, e.g. stochastic depth or an auxiliary head, leave the others matched, while a call on its
    own line in each branch of ``if self.training:`` still matches, as does a call that runs in
    another order in train mode. Returns the counterpart of each eval node, ``None`` for one that
    runs in eval mode only, and the train-only nodes. Nodes that cannot be told apart, e.g. two
    calls on new lines for one, are in neither.
    """
    calls: list[defaultdict[tuple, list[fx.Node]]] = [defaultdict(list), defaultdict(list)]
    for scopes, export in zip(calls, (graph, train_graph)):
        for node in export.nodes:
            scopes[_scope(node)].append(node)
    matches: dict[fx.Node, fx.Node | None] = {}
    train_only = {node for scope, ns in calls[1].items() if scope not in calls[0] for node in ns}
    for scope, nodes in calls[0].items():
        train_nodes = calls[1].get(scope, [])
        aligner = SequenceMatcher(
            a=[node.meta.get("stack_trace") for node in nodes],
            b=[node.meta.get("stack_trace") for node in train_nodes],
            autojunk=False,
        )
        deleted: list[fx.Node] = []
        inserted: list[fx.Node] = []
        for tag, i, i_end, j, j_end in aligner.get_opcodes():
            if tag == "equal" or (tag == "replace" and i_end - i == j_end - j):
                matches.update(zip(nodes[i:i_end], train_nodes[j:j_end]))
            elif tag != "replace":  # ops that one export traces only, or that moved
                deleted += nodes[i:i_end]
                inserted += train_nodes[j:j_end]
        # A call that runs in another order in train mode aligns as deleted and inserted; it is
        # matched by its trace if that is unique on both sides, and left unmatched if ambiguous.
        eval_traces = Counter(node.meta.get("stack_trace") for node in deleted)
        train_traces = Counter(node.meta.get("stack_trace") for node in inserted)
        for node in deleted:
            trace = node.meta.get("stack_trace")
            if not train_traces[trace]:
                matches[node] = None
            elif trace is not None and eval_traces[trace] == train_traces[trace] == 1:
                matches[node] = next(n for n in inserted if n.meta.get("stack_trace") == trace)
        train_only.update(n for n in inserted if not eval_traces[n.meta.get("stack_trace")])
    return matches, train_only


def _scope(node: fx.Node) -> tuple:
    if node.op in ("placeholder", "get_attr", "output"):
        return (node.op, node.target)
    stack = node.meta.get("nn_module_stack") or {}
    owner = next(reversed(stack.values()))[0] if stack else ""
    return (node.op, owner, str(node.target))


def _follow_insertions(
    graph: fx.Graph, train_graph: fx.Graph, insertions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Map quantizer insertions on the eval ``graph`` to ``train_graph``.

    A quantizer goes on the same input of the same consumer, which in train mode may read the
    tensor through a train-only op, e.g. a residual add through stochastic depth.
    """
    matches, train_only = _match_nodes(graph, train_graph)
    nodes = {node.name: node for node in graph.nodes}
    followed = []
    for insertion in insertions:
        source = nodes[insertion["source"]]
        consumers_of: dict[fx.Node, list[fx.Node]] = {}
        for consumer in map(nodes.__getitem__, insertion["consumers"]):
            if consumer not in matches:
                raise ValueError(f"Cannot tell which op of the train graph is '{consumer.name}'.")
            train_consumer = matches[consumer]
            if train_consumer is None:  # runs in eval mode only
                continue
            inputs, train_inputs = _node_inputs(consumer), _node_inputs(train_consumer)
            for index in (i for i, node in enumerate(inputs) if node is source):
                train_source = train_inputs[index] if index < len(train_inputs) else None
                # The input must be the source's counterpart or a train-only op.
                if train_source is None or (
                    train_source is not matches.get(source) and train_source not in train_only
                ):
                    raise ValueError(
                        f"Cannot place quantizer '{insertion['name']}' on the train graph: "
                        f"the inputs of '{consumer.name}' differ from those in the eval graph."
                    )
                consumers_of.setdefault(train_source, []).append(train_consumer)
        for train_source, consumers in consumers_of.items():
            names = [consumer.name for consumer in dict.fromkeys(consumers)]
            followed.append(
                {"name": insertion["name"], "source": train_source.name, "consumers": names}
            )
    return followed


def _node_inputs(node: fx.Node) -> list[fx.Node]:
    inputs: list[fx.Node] = []
    fx.node.map_arg((node.args, node.kwargs), inputs.append)
    return inputs


def _train_graph(graph_module: fx.GraphModule) -> fx.Graph:
    graph = graph_module._graphs[True]
    if graph is None:
        raise NotImplementedError(
            "The model could not be exported in train mode, so its graph cannot be trained: "
            + graph_module._train_error
        )
    return graph


def _replace_model(
    model: torch.nn.Module,
    graph_module: fx.GraphModule,
    train_graph: fx.Graph | None,
    train_error: str | None,
) -> fx.GraphModule:
    # The graph module replaces the model, so it carries the modelopt state from here on.
    if ModeloptStateManager.is_converted(model, is_root=True):
        ModeloptStateManager.transfer_state_dict(model, graph_module)
    attributes = {
        # Calibration syncs the inserted quantizers over the data-parallel group, the default group.
        "parallel_state": ParallelState(),
        "train": types.MethodType(_train, graph_module),
        "eval": types.MethodType(torch.nn.Module.eval, graph_module),
        "_graphs": {False: graph_module.graph, True: train_graph},
        "_train_error": train_error,
    }
    vars(graph_module).update(attributes)
    # GraphModule's deepcopy keeps only these of the instance attributes, bound to the copy.
    graph_module.meta.setdefault(_USER_PRESERVED_ATTRIBUTES_KEY, {}).update(attributes)
    # The eval graph still serves deployment when the train graph could not be captured.
    if model.training and train_graph is None:
        warnings.warn(
            "The model could not be exported in train mode, so its graph module is returned in "
            f"eval mode: {train_error}"
        )
    graph_module.train(model.training and train_graph is not None)
    return graph_module


def _train(self: fx.GraphModule, mode: bool = True) -> fx.GraphModule:
    graph = _train_graph(self) if mode else self._graphs[False]
    if graph is not self.graph:
        self.graph = graph  # recompiles
    return torch.nn.Module.train(self, mode)


def _map_placement(
    model: torch.nn.Module,
    graph_module: fx.GraphModule,
    graph_id: int,
    decomposed: fx.Graph,
    onnx_model: onnx.ModelProto,
    placement: QdqPlacement,
) -> list[dict[str, Any]]:
    """Map the ONNX placement to quantizer insertions on ``graph_module``, by node name."""
    nodes = {node.name: node for node in graph_module.graph.nodes}
    decomposed_nodes = {node.name: node for node in decomposed.nodes}

    def original(decomposed_node: fx.Node) -> fx.Node | None:
        # The exporter's decomposition records which node of the exported graph each node is from.
        sources = decomposed_node.meta.get("from_node")
        while sources:
            if sources[-1].graph_id == graph_id:
                return nodes.get(sources[-1].name)
            sources = sources[-1].from_node
        return None

    def traced(decomposed_node: fx.Node) -> fx.Node:
        node = original(decomposed_node)
        if node is None:
            raise ValueError(
                f"Cannot trace decomposed node '{decomposed_node.name}' to the export."
            )
        return node

    # Nodes the decomposition dropped as identities in eval mode, e.g. dropout, which torch < 2.14
    # decomposes to a clone instead.
    kept = {original(node) for node in decomposed.nodes if node.target != aten.clone.default}
    elided = {node for node in graph_module.graph.nodes if node.op == "call_function"} - kept

    params = {node.target: node for node in graph_module.graph.nodes if node.op == "get_attr"}
    placeholders = [node for node in graph_module.graph.nodes if node.op == "placeholder"]
    # Graph inputs are named after the forward arguments in ONNX but may be renamed in FX.
    inputs = dict(zip((value.name for value in onnx_model.graph.input), placeholders, strict=True))
    onnx_nodes = {node.name: node for node in onnx_model.graph.node}
    producers = {output: node for node in onnx_model.graph.node for output in node.output}
    initializers = {init.name: init for init in onnx_model.graph.initializer}

    insertions = []
    reads: list[tuple[fx.Node, list[fx.Node]]] = []  # the source and readers of each insertion
    for tensor in placement.tensors.values():
        consumers = list(
            dict.fromkeys(
                traced(decomposed_nodes[_fx_node_name(onnx_nodes[name])])
                for name, _ in tensor.consumers
            )
        )
        if tensor.name in inputs:
            source = inputs[tensor.name]
        elif tensor.name in params:
            source = params[tensor.name]
        elif tensor.name in decomposed_nodes:
            source = traced(decomposed_nodes[tensor.name])
            # The tensor must be the output of the exported node, not internal to its decomposition.
            if not any(
                user.op == "output" or original(user) is not source
                for user in decomposed_nodes[tensor.name].users
            ):
                raise ValueError(
                    f"Quantized tensor '{tensor.name}' is internal to the decomposition of "
                    f"'{source.name}' and has no counterpart in the exported graph."
                )
        elif (getitem := _split_output(tensor.name, producers, decomposed_nodes)) is not None:
            source = traced(getitem)
        elif tensor.is_constant:
            numel = math.prod(initializers[tensor.name].dims)
            source = _find_folded_param(tensor.name, consumers, numel)
        else:
            raise ValueError(
                f"Quantized tensor '{tensor.name}' is internal to the ONNX translation of "
                f"{[c.name for c in consumers]} and has no counterpart in the exported graph."
            )

        edges = dict.fromkeys(_reader_of(source, consumer, elided) for consumer in consumers)
        if len({input_ for _, input_ in edges}) != 1:
            raise ValueError(
                f"The readers of quantized tensor '{tensor.name}' read it through different "
                "nodes in the exported graph, so one quantizer cannot serve them."
            )
        consumers = [reader for reader, _ in edges]
        source = next(iter(edges))[1]
        name = _quantizer_name(source, consumers[0], tensor.axis is not None, insertions)
        reads.append((source, consumers))
        axis = None
        if source.op == "get_attr" and tensor.axis is not None:
            param = _get_attr(graph_module, source.target)
            axis = _param_axis(initializers[tensor.name], tensor.axis, param, source.target)
        insertions.append(
            {
                "name": name,
                "source": source.name,
                "consumers": [c.name for c in consumers],
                "axis": axis,
            }
        )

    # Tensors that must share a scale (e.g. around a Concat, so TensorRT can drop the Q/DQ pairs it
    # moves across it) share one quantizer, which then calibrates on all of them.
    by_tensor = dict(zip(placement.tensors, insertions))
    for group in placement.scale_groups:
        members = [name for name in placement.tensors if name in group]
        if any(placement.tensors[name].axis is not None for name in members):
            raise ValueError(f"Cannot share one per-tensor scale among {members}.")
        for name in members[1:]:
            by_tensor[name]["name"] = by_tensor[members[0]]["name"]
    names = {insertion["name"] for insertion in insertions}
    for insertion, (source, consumers) in zip(insertions, reads):
        insertion["readers"] = _reader_identities(
            model, insertion["name"], source, consumers, names
        )
    return insertions


def _insert_quantizers(
    graph_module: fx.GraphModule, graph: fx.Graph, insertions: list[dict[str, Any]]
) -> None:
    nodes = {node.name: node for node in graph.nodes}
    missing = {i["source"] for i in insertions} | {c for i in insertions for c in i["consumers"]}
    missing -= nodes.keys()
    if missing:
        raise ValueError(
            f"The exported graph has no nodes {sorted(missing)} to place quantizers on."
        )
    last_placeholder = [node for node in graph.nodes if node.op == "placeholder"][-1]
    modules = dict(graph_module.named_modules())
    for insertion in insertions:
        source = nodes[insertion["source"]]
        # The eval and train graphs share a quantizer, as may several sources in the train graph.
        if insertion["name"] not in modules:
            modules[insertion["name"]] = TensorQuantizer()
            graph_module.add_submodule(insertion["name"], modules[insertion["name"]])
        with graph.inserting_after(last_placeholder if source.op == "placeholder" else source):
            quantized = graph.call_module(insertion["name"], (source,))
        for consumer in insertion["consumers"]:
            nodes[consumer].replace_input_with(source, quantized)
    graph.lint()


def _fx_node_name(onnx_node: onnx.NodeProto) -> str:
    # The exporter records the FX node an ONNX node was translated from as the last name scope.
    metadata = {prop.key: prop.value for prop in onnx_node.metadata_props}
    return ast.literal_eval(metadata["pkg.torch.onnx.name_scopes"])[-1]


def _reader_of(source: fx.Node, consumer: fx.Node, elided: set[fx.Node]) -> tuple[fx.Node, fx.Node]:
    """Return the FX node reading ``source`` for ``consumer`` and the input it reads it through.

    An ONNX node fused from several FX nodes (e.g. Conv with a folded BatchNorm) records the last
    of them; the reader is then one of its ancestors. The reader may read ``source`` through
    ``elided`` nodes (eval-mode identities such as dropout); the quantizer goes after them so they
    still apply in train mode.
    """
    pending, seen = [consumer], set()
    while pending:
        node = pending.pop()
        for input_ in node.all_input_nodes:
            through = input_
            while through in elided and through.args and isinstance(through.args[0], fx.Node):
                through = through.args[0]
            if through is source:
                return node, input_
        seen.add(node)
        pending.extend(n for n in node.all_input_nodes if n not in seen and n.op == "call_function")
    raise ValueError(f"No FX node at or above '{consumer.name}' reads '{source.name}'.")


def _split_output(
    tensor_name: str, producers: dict[str, onnx.NodeProto], decomposed_nodes: dict[str, fx.Node]
) -> fx.Node | None:
    """Return the ``getitem`` of an ``aten.split`` that the exporter folded into an ONNX Split."""
    # The folded Split has no FX metadata, so output k is matched to getitem k of the only split
    # of the same input.
    producer = producers.get(tensor_name)
    if producer is None or producer.op_type != "Split" or producer.input[0] not in decomposed_nodes:
        return None
    index = list(producer.output).index(tensor_name)
    splits = [
        user
        for user in decomposed_nodes[producer.input[0]].users
        if user.target in (torch.ops.aten.split.Tensor, torch.ops.aten.split_with_sizes.default)
    ]
    getitems = [
        user
        for split in splits
        for user in split.users
        if user.target is operator.getitem and user.args[1] == index
    ]
    return getitems[0] if len(splits) == 1 and len(getitems) == 1 else None


def _find_folded_param(tensor_name: str, consumers: list[fx.Node], numel: int) -> fx.Node:
    # The exporter folds parameter transforms (e.g. the transposed weight of a batched linear) into
    # new initializers; the parameter is the consumer's only parameter input of the same size.
    candidates = {
        arg
        for consumer in consumers
        for arg in consumer.all_input_nodes
        if arg.op == "get_attr" and arg.meta["val"].numel() == numel
    }
    if len(candidates) != 1:
        raise ValueError(
            f"Cannot map quantized ONNX constant '{tensor_name}' to a parameter of "
            f"{[c.name for c in consumers]}: candidates {[c.target for c in candidates]}."
        )
    return candidates.pop()


def _param_axis(initializer: onnx.TensorProto, axis: int, param: Tensor, target: str) -> int:
    """Map the quantization axis of ``initializer`` to ``param``, which it holds as is or transposed."""
    axis %= len(initializer.dims)
    if initializer.name == target:
        return axis
    # A transform the exporter folded into a new initializer, e.g. the transposed weight of a
    # batched linear; a square weight is told apart by its values.
    from onnx.numpy_helper import to_array

    values = torch.from_numpy(to_array(initializer).astype("float32"))
    param = param.detach().float().cpu()
    if values.shape == param.shape and torch.equal(values, param):
        return axis
    if param.dim() == 2 and values.shape == param.T.shape and torch.equal(values, param.T):
        return 1 - axis
    raise ValueError(
        f"Cannot map quantization axis {axis} of ONNX constant '{initializer.name}' to parameter "
        f"'{target}', which it holds neither as is nor transposed."
    )


def _quantizer_name(
    source: fx.Node, first_consumer: fx.Node, per_channel: bool, insertions: list[dict[str, Any]]
) -> str:
    if source.op == "get_attr":
        owner, _, attr = source.target.rpartition(".")
        suffix = "weight_quantizer" if per_channel else "input_quantizer"
        leaf = suffix if attr == "weight" and per_channel else f"{attr}_{suffix}"
        # A parameter quantized along another axis for another reader, e.g. read transposed.
        if any(i["name"] == _join(owner, leaf) for i in insertions):
            leaf = f"{first_consumer.name}_{leaf}"
    else:
        owner, own_op = _owner(first_consumer)
        leaf = "input_quantizer" if own_op else f"{source.name}_input_quantizer"
        if own_op and any(i["name"] == _join(owner, leaf) for i in insertions):
            leaf = f"{source.name}_input_quantizer"
    return _join(owner, leaf)


def _owner(node: fx.Node) -> tuple[str, bool]:
    """The module that runs ``node``, and whether ``node`` is its own op, e.g. a Conv2d's conv."""
    stack = node.meta.get("nn_module_stack", {})
    owner = next(reversed(stack.values()))[0] if stack else ""
    # The root has no prefix, so only its direct attributes count as its own.
    own_op = any(
        arg.op == "get_attr"
        and (arg.target.startswith(f"{owner}.") if owner else "." not in arg.target)
        for arg in node.all_input_nodes
    )
    return owner, own_op


def _reader_identities(
    model: torch.nn.Module,
    name: str,
    source: fx.Node,
    consumers: list[fx.Node],
    names: set[str],
) -> list[tuple[str, str, bool]]:
    """Return ``(quantizer name, module, votes)`` of the modules reading a quantizer.

    The name is the one the reading module's own quantizer would have. A module votes on the
    config of a shared quantizer if module-based quantization would quantize its input, unlike
    e.g. the block around a residual add. The quantizer's own name always votes.
    """
    if source.op == "get_attr":  # a weight belongs to its module, whoever reads it
        return [(name, source.target.rpartition(".")[0], True)]
    first_owner = _owner(consumers[0])[0]
    identities = [(name, first_owner, True)]
    for consumer in consumers:
        owner, own_op = _owner(consumer)
        if owner == first_owner:
            continue
        alias = _join(owner, "input_quantizer")
        if not own_op or (alias != name and alias in names):
            alias = _join(owner, f"{source.name}_input_quantizer")
        leaf_module = not next(model.get_submodule(owner).children(), None)
        identities.append((alias, owner, own_op or leaf_module))
    return identities


def _join(owner: str, leaf: str) -> str:
    return f"{owner}.{leaf}" if owner else leaf
