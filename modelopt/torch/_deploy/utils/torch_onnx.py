# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Utility functions related to Onnx."""

import base64
import contextlib
import inspect
import json
import logging
import os
import re
import shutil
import tempfile
from contextlib import nullcontext
from typing import Any

import onnx
import onnxconverter_common.float16 as _f16_module
import torch
import torch.nn as nn
from onnx import ModelProto
from onnxconverter_common import convert_float_to_float16
from torch.nn.parallel import DataParallel, DistributedDataParallel

from modelopt.onnx.autocast.convert import convert_to_f16
from modelopt.onnx.export import (
    FP8QuantExporter,
    INT4QuantExporter,
    INT8QuantExporter,
    MXFP8QuantExporter,
    NVFP4QuantExporter,
    ONNXQuantExporter,
)
from modelopt.onnx.export._dynamo_adapter import (
    _DYNAMO_BLOCK_QUANT_OPS,
    _DYNAMO_INT4_NODE_PREFIX,
    _DYNAMO_MXFP8_NODE_PREFIX,
    _sync_initializer_metadata,
    finalize_dynamo_export,
    normalize_dynamo_weight_paths,
)
from modelopt.onnx.export.fp8_exporter import _DynamoFP8QuantExporter
from modelopt.onnx.quantization.qdq_utils import qdq_to_dq, replace_zero_scale_with_smallest_nonzero
from modelopt.onnx.utils import (
    change_casts_to_fp16,
    check_model_uses_external_data,
    fold_dq_fp32_to_fp16_casts,
    fold_q_fp16_to_fp32_casts,
    fold_qdq_scale_fp16_to_fp32_casts,
    get_input_names,
    get_input_shapes,
    get_node_names,
    get_output_names,
    get_output_shapes,
    infer_shapes,
    is_model_too_large_for_protobuf,
    name_onnx_nodes,
    remove_node_training_mode,
    remove_redundant_casts,
)
from modelopt.torch.quantization.export_onnx import configure_linear_module_onnx_quantizers
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.utils import flatten_tree, standardize_named_model_args
from modelopt.torch.utils._pytree import TreeSpec

from ..utils.onnx_optimizer import Optimizer

# Monkey-patch for onnxconverter_common bug in remove_unnecessary_cast_node():
# cast_node_downstream_dict stores either a single node or a list of nodes, but the
# downstream-node handling at lines ~770/787 always does `downstream_node.input`,
# which raises AttributeError("'list' object has no attribute 'input'") when the
# value is a list (i.e. a Cast output feeds multiple consumers).
# TODO: Remove this patch once onnxconverter-common ships a fix.
#   Upstream issue: https://github.com/microsoft/onnxconverter-common/issues/261
_original_remove_unnecessary_cast_node = _f16_module.remove_unnecessary_cast_node

_logger = logging.getLogger(__name__)


def _patched_remove_unnecessary_cast_node(graph):
    try:
        _original_remove_unnecessary_cast_node(graph)
    except AttributeError as e:
        if "'list' object has no attribute 'input'" in str(e):
            _logger.debug("Skipping remove_unnecessary_cast_node due to known upstream bug: %s", e)
        else:
            raise


_f16_module.remove_unnecessary_cast_node = _patched_remove_unnecessary_cast_node

ModelMetadata = dict[str, Any]
ModelType = Any
ValueInfoType = Any

# a few constants...
DEFAULT_ONNX_OPSET = 20
_DEFAULT_DYNAMO_ONNX_OPSET = 23
ONNX_EXPORT_OUT_PREFIX = "out"


class OnnxBytes:
    """A class to save and load onnx models as bytes."""

    def __init__(self, onnx_load_path: str) -> None:
        """Loads the model from the specified path.

        If the model is loaded without external data format, then it is saved as a dictionary where
        the key is the model name and the value is the model bytes.
        If the model is loaded with external data format, then the model is saved as a dictionary
        where the keys include all the file names in the model directory and the value are the corresponding file bytes.
        For external data format, we assume that the external data for the model is saved in the same directory
        as the model file.

        Args:
            onnx_load_path: The path to load the .onnx model file.
        """
        self.onnx_load_path = os.path.abspath(onnx_load_path)
        self.onnx_model = {}
        self.model_name = ""

        if has_external_data(onnx_load_path):
            onnx_model_dir = os.path.dirname(self.onnx_load_path)
            for onnx_model_file in os.listdir(onnx_model_dir):
                with open(os.path.join(onnx_model_dir, onnx_model_file), "rb") as f:
                    self.onnx_model[onnx_model_file] = f.read()
                if onnx_model_file.endswith(".onnx"):
                    if self.model_name != "":
                        raise ValueError("Multiple onnx files found in the directory")
                    self.model_name = onnx_model_file.replace(".onnx", "")
        else:
            onnx_model_file = os.path.basename(self.onnx_load_path)
            if not onnx_model_file.endswith(".onnx"):
                raise ValueError("The file should be a .onnx file")
            with open(self.onnx_load_path, "rb") as f:
                self.onnx_model[onnx_model_file] = f.read()
            self.model_name = onnx_model_file.replace(".onnx", "")

    def write_to_disk(self, onnx_save_dir: str = "", clean_dir: bool = True) -> None:
        """Write ONNX model(s) to the specified directory.

        Args:
            onnx_save_dir: Directory path for saving. Defaults to current directory if empty.
            clean_dir: Whether to remove existing directory first.
        """
        # Determine save directory
        save_dir = os.path.abspath(onnx_save_dir) if onnx_save_dir else os.getcwd()

        # Clean existing directory if requested
        if clean_dir and os.path.exists(save_dir) and onnx_save_dir:
            print(f"Removing existing directory: {save_dir}")
            shutil.rmtree(save_dir)

        # Ensure directory exists
        os.makedirs(save_dir, exist_ok=True)

        # Write model files
        print(f"Writing ONNX model to directory: {save_dir}")
        for filename, file_bytes in self.onnx_model.items():
            with open(os.path.join(save_dir, filename), "wb") as f:
                f.write(file_bytes)

    def to_bytes(self) -> bytes:
        """Returns the bytes of the object that can be restored using the OnnxBytes.from_bytes method."""
        serialized_model = {}
        for file_name, file_bytes in self.onnx_model.items():
            serialized_model[file_name] = base64.b64encode(file_bytes).decode("utf-8")

        # Create a dictionary with all necessary attributes
        data = {
            "onnx_load_path": self.onnx_load_path,
            "model_name": self.model_name,
            "onnx_model": serialized_model,
        }

        return json.dumps(data).encode("utf-8")

    def get_onnx_model_file_bytes(self) -> bytes:
        """Returns the bytes of the onnx model file.

        Note: Even if the model has external data, this function will return the bytes of the main onnx model file.
        To get the bytes of the external data, use the get_external_data_bytes() method.
        """
        return self.onnx_model[self.model_name + ".onnx"]

    @classmethod
    def from_bytes(cls, onnx_bytes: bytes) -> "OnnxBytes":
        """Returns the OnnxBytes object from the bytes."""
        data = json.loads(onnx_bytes.decode("utf-8"))

        # Create a new instance without calling __init__ and set the attributes
        instance = cls.__new__(cls)
        instance.onnx_load_path = data["onnx_load_path"]
        instance.model_name = data["model_name"]
        instance.onnx_model = {}
        for file_name, encoded_bytes in data["onnx_model"].items():
            instance.onnx_model[file_name] = base64.b64decode(encoded_bytes)

        return instance


def _to_expected_onnx_type(val: Any) -> Any:
    """Convert the given value to the expected onnx type.

    During the onnx export process, plain numeric types (floats and ints) are converted to torch
    tensors. This function pre-converts the given val to a tensor in case val is a int or float for
    easier handling of such input values during the onnx export process.
    """
    if isinstance(val, (int, float)):
        return torch.tensor(val).to(type(val))
    return val


def generate_onnx_input(
    model_metadata: ModelMetadata, input: Any | tuple, ignore_nesting: bool = False
) -> dict[str, Any]:
    """Generate input for onnx model from model's forward signature and provided input.

    Args:
        model_metadata: The model's metadata.
        input: A tuple of args/kwargs or torch.Tensor feed into the model's ``forward()`` method,
            see :meth:`standardize_model_args() <modelopt.torch.utils.network.standardize_model_args>`
            for more info on the convention.
        ignore_nesting: If True, only the last part of the nested input name will be considered.
            eg. if the input name is x.y.z, only z will be considered.

    Returns:
        Args flattened into one dictionary with serialized keys compatible with provided onnx.

    .. note::

        This function performs a sanity check on the provided input data to filter out args that
        are constants (instead of input nodes) in the onnx graph.


    Some more relevant background of why we want to flatten the input pytree here:

        * In the onnx export process, nested python data structures (like nested lists, tuples,
            dictionaries) are being recursed into until leaf objects corresponding to tensors are
            encountered.

        * This is used to flatten the input in an onnx model to a list of tensors.

        * However, this is a fairly complex process for the user to understand in case their models
            takes a nested data structure. They have to understand how to manually flatten the data
            structure in the *correct* order in order for them to run inference on a device_model or
            onnx model.

        * With this function this additional complexity can be abstracted away from the user.

        * Example: if the original model took ``[x, {"y":y, "z" : [z1,z2]}]`` they can still provide
            this nested data structure instead of the expected onnx input list of ``[x, y, z1, z2]``
            --> flattening and unflattering is handled internally.
    """
    # get named args and set of params where we added default values
    named_args, args_with_default = standardize_named_model_args(model_metadata["signature"], input)

    # retrieve onnx input names
    onnx_input_names = model_metadata["input_onnx_names"]
    input_none_names = model_metadata["input_none_names"]

    # capture flattened names of args from default values
    named_default_args = {k: v for k, v in named_args.items() if k in args_with_default}
    _, tree_spec_default_args = flatten_tree(named_default_args)

    # capture flattened args without default args that do not appear in onnx graph
    values, tree_spec = flatten_tree(named_args)
    full_kv = dict(zip(tree_spec.names, values))

    # Dynamo bakes Python scalars into the graph, so a different value would be silently ignored.
    # Check full names: dropping the nesting can make distinct arguments collide.
    for name, captured in model_metadata.get("input_constants", {}).items():
        if name not in full_kv:
            continue
        value = full_kv[name]
        if isinstance(value, torch.Tensor):
            value = value.item() if value.numel() == 1 else value.tolist()
        if value != captured:
            raise ValueError(
                f"Input {name!r} was exported as the constant {captured!r} and cannot be "
                f"{value!r} at inference; re-export the model with the new value."
            )

    if not ignore_nesting:
        flat_kv = full_kv
    else:
        flat_kv = {k.split(".")[-1]: v for k, v in full_kv.items()}

    # We wanna consider four types of flattened args:
    # 1. Args that appear in the onnx graph
    # 2. Args that are not their default value
    # 3. Args that were provided as None during conversion but are not None right now
    # 4. Args that were provided as None during conversion and are None right now

    args_in_onnx = {k for k in flat_kv if k in onnx_input_names}
    args_not_default = {k for k in flat_kv if k not in tree_spec_default_args.names}
    args_not_none = {k for k, v in flat_kv.items() if k in input_none_names and v is not None}
    args_none = {k for k, v in flat_kv.items() if k in input_none_names and v is None}

    # identify unexpected args from these 4 types
    unexpected_args = ((args_not_default - args_none) | args_not_none) - args_in_onnx
    if unexpected_args:
        print(
            "The following args were provided that do not appear in the onnx graph of your model "
            "since they are treated as constants in the onnx graph:"
            + "\t\n".join(unexpected_args)
            + "\nConsider removing these args from your input that are constants in the onnx model "
            "or recompiling your onnx model with new constant values!"
        )

    # return the args that are relevant for the onnx graph in the right type
    return {k: _to_expected_onnx_type(v) for k, v in flat_kv.items() if k in args_in_onnx}


def optimize(name, onnx_graph, verbose=False):
    """Optimizes onnx graph."""
    opt = Optimizer(onnx_graph, verbose=verbose)
    opt.info(name + ": original")
    opt.cleanup()
    opt.info(name + ": cleanup")
    # TODO: fold constants is not working for some models from deploy_models(NestedOutModel, ArgsKwargsModel1)
    # opt.fold_constants()
    # opt.info(name + ": fold_constants")
    onnx_graph = opt.infer_shapes(return_onnx=True)
    opt.info(name + ": shape inference")
    return onnx_graph


def split_args_kwargs(args_tuple):
    """Splits args_tuple into positional arguments and keyword arguments."""
    split_index = len(args_tuple)

    for i, item in enumerate(reversed(args_tuple)):
        if not isinstance(item, dict):
            split_index = len(args_tuple) - i
            break

    pos_args = args_tuple[:split_index]
    kw_args = {}
    for d in args_tuple[split_index:]:
        kw_args.update(d)

    kw_args = None if kw_args == {} else kw_args

    # remove empty dict if it is the last element
    if pos_args[-1] == {}:
        pos_args = pos_args[:-1]

    return pos_args, kw_args


def is_int4_quantized(model: nn.Module) -> bool:
    """Check whether the model contains enabled INT4 weight-only quantization."""
    for _, module in model.named_modules():
        if (
            hasattr(module, "input_quantizer")
            and hasattr(module, "weight_quantizer")
            and module.weight_quantizer.is_enabled
            and module.weight_quantizer._num_bits == 4
            and module.input_quantizer._disabled
        ):
            return True
    return False


def is_fp4_quantized(model: nn.Module) -> bool:
    """Check if the model is quantized in NVFP4 mode."""
    for _, module in model.named_modules():
        if (
            hasattr(module, "input_quantizer")
            and module.input_quantizer.block_sizes
            and module.input_quantizer.block_sizes.get("scale_bits", None) == (4, 3)
        ):
            return True
    return False


def is_mxfp8_quantized(model: nn.Module) -> bool:
    """Check if the model is quantized in MXFP8 mode."""
    for _, module in model.named_modules():
        if (
            hasattr(module, "input_quantizer")
            and module.input_quantizer.block_sizes
            and module.input_quantizer.block_sizes.get("scale_bits", None) == (8, 0)
        ):
            return True
    return False


def is_int8_quantized(model: nn.Module, *, dynamo_export: bool = False) -> bool:
    """Check if the model is quantized in INT8 mode.

    With ``dynamo_export``, any enabled INT8 quantizer counts, such as one on quantized pooling or a
    module output: the Dynamo export must keep its Q/DQ scales in FP32.
    """
    for _, module in model.named_modules():
        if (
            dynamo_export
            and isinstance(module, TensorQuantizer)
            and module.is_enabled
            and module._num_bits == 8
        ):
            return True
        if (
            hasattr(module, "weight_quantizer")
            and hasattr(module, "input_quantizer")
            and module.weight_quantizer.is_enabled
            and module.input_quantizer.is_enabled
            and module.weight_quantizer._num_bits == 8
            and module.input_quantizer._num_bits == 8
        ):
            return True
    return False


def is_fp8_quantized(model: nn.Module, *, dynamo_export: bool = False) -> bool:
    """Check if the model is quantized in FP8 mode.

    With ``dynamo_export``, weight-only FP8 Conv layers and activation-only FP8 modules, such as
    quantized pooling, also count: Dynamo leaves their Q/DQ for the FP8 exporter to lower.
    """
    for _, module in model.named_modules():
        if not hasattr(module, "input_quantizer"):
            continue
        input_quantizer = module.input_quantizer
        # Exclude MXFP8 which also uses (4,3) but has block_sizes with scale_bits
        if input_quantizer.block_sizes and input_quantizer.block_sizes.get("scale_bits") == (8, 0):
            continue
        input_fp8 = input_quantizer.is_enabled and input_quantizer._num_bits == (4, 3)
        if not hasattr(module, "weight_quantizer"):
            if dynamo_export and input_fp8:
                return True
            continue
        if (
            module.weight_quantizer.is_enabled
            and module.weight_quantizer._num_bits == (4, 3)
            and (
                input_fp8
                or (dynamo_export and isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)))
            )
        ):
            return True
    return False


@contextlib.contextmanager
def _disable_fp8_conv_weight_quantizers(model: nn.Module):
    """Temporarily disable FP8 weight quantizers on Conv layers during ONNX export.

    The TorchScript ONNX exporter requires static kernel shapes for Conv operations,
    but the TRT_FP8DequantizeLinear custom op produces outputs with unknown shapes in
    the TorchScript IR, causing the _convolution symbolic to fail. Disabling Conv weight
    quantizers during export allows the Conv to export with static-shape FP16/FP32 weights.
    FP8 weight quantization is restored as a post-processing step in FP8QuantExporter.
    """
    disabled = []
    for _, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            if hasattr(module, "weight_quantizer") and module.weight_quantizer.is_enabled:
                module.weight_quantizer.disable()
                disabled.append(module)
    try:
        yield
    finally:
        for module in disabled:
            module.weight_quantizer.enable()


def _collect_fp32_hadamard_nodes(graph: onnx.GraphProto) -> list[onnx.NodeProto]:
    """Return Hadamard butterfly subgraph nodes that should stay in FP32 during FP16 conversion."""
    graph_nodes = list(graph.node)
    producers = {out: node for node in graph_nodes for out in node.output if out}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph_nodes:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)

    butterfly_nodes: dict[tuple[str, str, tuple[str, ...]], onnx.NodeProto] = {}

    def _add(node: onnx.NodeProto | None) -> None:
        if node is not None:
            butterfly_nodes[(node.op_type, node.name, tuple(node.output))] = node

    stage_concats: list[onnx.NodeProto] = []
    stage_sources: list[str] = []
    for concat_node in graph_nodes:
        if concat_node.op_type != "Concat" or len(concat_node.input) != 2:
            continue
        add_node = producers.get(concat_node.input[0])
        sub_node = producers.get(concat_node.input[1])
        if (
            add_node is None
            or sub_node is None
            or add_node.op_type != "Add"
            or sub_node.op_type != "Sub"
            or len(add_node.input) < 2
            or len(sub_node.input) < 2
        ):
            continue
        a_name, b_name = sub_node.input[0], sub_node.input[1]
        if a_name == b_name or set(add_node.input[:2]) != {a_name, b_name}:
            continue
        prod_a = producers.get(a_name)
        prod_b = producers.get(b_name)
        if prod_a is None or prod_b is None or not prod_a.input or not prod_b.input:
            continue
        # Dynamo traces x.chunk(2, dim=1) as a 2-output Split; TorchScript traces two Slice ops.
        if (
            prod_a.op_type == "Split"
            and list(prod_a.output) == [a_name, b_name]
            and list(prod_b.output) == [a_name, b_name]
        ):
            entry_nodes: tuple[onnx.NodeProto, ...] = (prod_a,)
            source_name = prod_a.input[0]
        elif (
            prod_a.op_type == "Slice"
            and prod_b.op_type == "Slice"
            and prod_a.input[0] == prod_b.input[0]
        ):
            entry_nodes = (prod_a, prod_b)
            source_name = prod_a.input[0]
        else:
            continue
        for stage_node in (*entry_nodes, add_node, sub_node, concat_node):
            _add(stage_node)
        stage_sources.append(source_name)
        stage_concats.append(concat_node)

    if not stage_concats:
        return []

    for src_name in stage_sources:
        cur = producers.get(src_name)
        while cur is not None and cur.op_type in {"Reshape", "Identity"}:
            _add(cur)
            cur = producers.get(cur.input[0])

    for concat_node in stage_concats:
        cur_name = concat_node.output[0]
        seen_tensors: set[str] = set()
        while cur_name not in seen_tensors:
            seen_tensors.add(cur_name)
            next_nodes = consumers.get(cur_name, [])
            if len(next_nodes) != 1:
                break
            next_node = next_nodes[0]
            if next_node.op_type in {"Reshape", "Identity"}:
                _add(next_node)
                cur_name = next_node.output[0]
                continue
            if next_node.op_type == "Mul":
                _add(next_node)
                for mul_inp in next_node.input:
                    inp_prod = producers.get(mul_inp)
                    if inp_prod is not None and inp_prod.op_type == "Constant":
                        _add(inp_prod)
                post_name = next_node.output[0]
                while True:
                    post_nodes = consumers.get(post_name, [])
                    if len(post_nodes) != 1:
                        break
                    post_node = post_nodes[0]
                    if post_node.op_type in {"Reshape", "Identity"}:
                        _add(post_node)
                        post_name = post_node.output[0]
                    else:
                        break
            break

    return list(butterfly_nodes.values())


def _collapse_blocked_fp16_roundtrip_casts(
    graph: onnx.GraphProto, blocked_node_names: set[str]
) -> None:
    """Remove redundant FP32->FP16->FP32 Cast pairs between blocked FP32 nodes.

    ``onnxconverter_common.float16.convert_float_to_float16`` wraps every blocked node with
    ``Cast(FP32->FP16)`` / ``Cast(FP16->FP32)`` and only cancels 1-to-1 pairs, leaving
    multi-consumer round-trips (such as ``Split -> Cast(FP16) -> {Cast(FP32)->Add, Sub}``)
    and ``Constant -> Cast(FP16) -> Cast(FP32) -> Mul`` that truncate intermediates to FP16.
    """
    graph_nodes = list(graph.node)
    producers = {out: node for node in graph_nodes for out in node.output if out}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph_nodes:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)
    graph_outputs = {out.name for out in graph.output}

    def _cast_to_type(node: onnx.NodeProto) -> int | None:
        if node.op_type != "Cast":
            return None
        for attr in node.attribute:
            if attr.name == "to":
                return attr.i
        return None

    node_index_by_out = {
        node.output[0]: idx
        for idx, node in enumerate(graph_nodes)
        if len(node.output) == 1 and node.output[0]
    }
    to_remove: set[int] = set()
    removed_tensors: set[str] = set()
    for idx, out_cast in enumerate(graph_nodes):
        if (
            _cast_to_type(out_cast) != onnx.TensorProto.FLOAT16
            or not out_cast.input
            or not out_cast.output
        ):
            continue
        src_name, mid_name = out_cast.input[0], out_cast.output[0]
        if mid_name in graph_outputs:
            continue
        prod = producers.get(src_name)
        if prod is None or prod.name not in blocked_node_names:
            continue
        mid_consumers = consumers.get(mid_name, [])
        if not mid_consumers or not all(
            _cast_to_type(c) == onnx.TensorProto.FLOAT
            and len(c.output) == 1
            and c.output[0]
            and c.output[0] not in graph_outputs
            and consumers.get(c.output[0])
            and all(gc.name in blocked_node_names for gc in consumers[c.output[0]])
            for c in mid_consumers
        ):
            continue
        to_remove.add(idx)
        removed_tensors.add(mid_name)
        for in_cast in mid_consumers:
            in_out = in_cast.output[0]
            in_idx = node_index_by_out.get(in_out)
            if in_idx is not None:
                to_remove.add(in_idx)
            removed_tensors.add(in_out)
            for gc in consumers[in_out]:
                for inp_idx, inp in enumerate(gc.input):
                    if inp == in_out:
                        gc.input[inp_idx] = src_name

    if to_remove:
        for idx in sorted(to_remove, reverse=True):
            del graph.node[idx]
        for idx in reversed(range(len(graph.value_info))):
            if graph.value_info[idx].name in removed_tensors:
                del graph.value_info[idx]


def _keep_nvfp4_in_fp32(graph: onnx.GraphProto) -> list[str]:
    """Returns the NVFP4 quantize and DQ nodes for FP16 conversion to block, and unlists their inputs.

    NVFP4's per-tensor scale is amax / 2688, which FP16 cannot hold for ranges below about 1.6e-4.
    FP16 conversion casts graph inputs, and the NVFP4 packer lists scale initializers as inputs.
    """
    graph_nodes = list(graph.node)
    blocked = [node for node in graph_nodes if node.op_type == "TRT_FP4DynamicQuantize"]
    fp4_tensors = {node.output[0] for node in blocked} | {
        tensor.name
        for tensor in graph.initializer
        if tensor.data_type == onnx.TensorProto.FLOAT4E2M1
    }
    producers = {output: node for node in graph_nodes for output in node.output}
    for node in graph_nodes:
        if node.op_type == "DequantizeLinear" and node.input[0] in fp4_tensors:
            blocked.append(node)
            scale_dq = producers.get(node.input[1])
            if scale_dq is not None and scale_dq.op_type == "DequantizeLinear":
                blocked.append(scale_dq)

    def _node_key(node: onnx.NodeProto) -> tuple[str, str, tuple[str, ...]]:
        return (node.op_type, node.name, tuple(node.output))

    seen_keys = {_node_key(node) for node in blocked}
    for node in _collect_fp32_hadamard_nodes(graph):
        key = _node_key(node)
        if key not in seen_keys:
            blocked.append(node)
            seen_keys.add(key)
    initializers = {tensor.name for tensor in graph.initializer}
    blocked_initializers = {name for node in blocked for name in node.input if name in initializers}
    inputs = [value for value in graph.input if value.name not in blocked_initializers]
    graph.ClearField("input")
    graph.input.extend(inputs)
    return [node.name for node in blocked if node.name]


def quantize_weights(
    model: nn.Module, onnx_model: onnx.ModelProto, *, dynamo_export: bool = False
) -> onnx.ModelProto:
    """Real quantizes the weights in the onnx model.

    Applies weight quantization to an ONNX model based on the quantization scheme detected
    in the PyTorch model. Supports INT4, FP4, and MXFP8 quantization formats.

    The function performs a four-stage process for each detected quantization type:
    1. Pre-process - Restructure the graph for quantization
    2. Compute scales - Calculate quantization scaling factors
    3. Compress weights - Convert weights to the target quantized format
    4. Post-process - Apply any final transformations or cleanup

    Args:
        model (nn.Module): The original PyTorch model used to detect quantization schemes.
            This model should have been quantized using modelopt's quantization APIs.
        onnx_model (onnx.ModelProto): The ONNX model whose weights will be quantized.
        dynamo_export: Whether the graph comes from Dynamo, which packs only the layers it
            captured and whose Conv quantizers supply their own scales and exclusions.

    Returns:
        onnx.ModelProto: The ONNX model with quantized weights applied. The returned model
            contains compressed weight tensors in the appropriate quantization format.

    Notes:
        - Multiple quantization formats can be applied sequentially if the model contains
          different quantization schemes for different layers
        - The function checks for INT4, FP4, and MXFP8 quantization in the PyTorch model
        - Each quantization exporter modifies the ONNX graph in-place before returning
    """

    def captured(prefix: str) -> bool:
        # Dynamo can specialize away every layer of a format, and its packer would then treat the
        # graph as legacy.
        return not dynamo_export or any(
            node.name.startswith(prefix) for node in onnx_model.graph.node
        )

    onnx_exporters: list[type[ONNXQuantExporter]] = []
    if is_int4_quantized(model) and captured(_DYNAMO_INT4_NODE_PREFIX):
        onnx_exporters.append(INT4QuantExporter)
    if is_fp4_quantized(model):
        onnx_exporters.append(NVFP4QuantExporter)
    if is_mxfp8_quantized(model) and captured(_DYNAMO_MXFP8_NODE_PREFIX):
        onnx_exporters.append(MXFP8QuantExporter)
    if is_fp8_quantized(model, dynamo_export=dynamo_export):
        onnx_exporters.append(_DynamoFP8QuantExporter if dynamo_export else FP8QuantExporter)
    if is_int8_quantized(model):
        onnx_exporters.append(INT8QuantExporter)

    if len(onnx_exporters) == 0:
        print("No quantization exporters found for the model.")
        return onnx_model

    for onnx_exporter in onnx_exporters:
        onnx_model = onnx_exporter.process_model(onnx_model)

    return onnx_model


def get_onnx_bytes_and_metadata(
    model: nn.Module,
    dummy_input: Any | tuple,
    model_name: str = "",
    onnx_load_path: str = "",
    dynamic_axes: dict = {},
    remove_exported_model: bool = True,
    dynamo_export: bool = False,
    onnx_opset: int | None = None,
    dq_only: bool = False,
    weights_dtype: str = "fp32",
) -> tuple[bytes, ModelMetadata]:
    """Get onnx model in bytes from input pytorch model together with the input/output of model.

    Arguments:
        model: PyTorch model to export to onnx.
        dummy_input: A tuple of args/kwargs or torch.Tensor, see
            `torch.onnx.export <https://pytorch.org/docs/stable/onnx.html#torch.onnx.export>`_
            for more info on the convention.
        model_name: The name of the model. If not provided, the model name will be inferred from the model class name.
        onnx_load_path: The path to load the onnx model.
        dynamic_axes: A dictionary of dynamic shapes used for exporting the torch model to onnx.
        remove_exported_model: If True, the onnx model will be cleared from the disk after the
            export process.
        dynamo_export: If True, the model is exported using `dynamo=True` in
            `torch.onnx.export <https://pytorch.org/docs/stable/onnx.html#torch.onnx.export>`_.
        onnx_opset: The ONNX opset version. Defaults to 20 for legacy export and 23 for
            Dynamo export.
        dq_only: If True, the exported onnx model is converted to a dq_only model.
        weights_dtype: Requested high-precision dtype for exported weights. Dynamo FP8 and INT8
            with FP16 parameters preserve FP32 quantizer math when requesting FP16. Dynamo NVFP4
            rejects BF16 requests. For an FP8 model, ``"bf16"`` is accepted only when every
            floating parameter is already BF16. This is a weight-focused no-op, not a graph-wide
            conversion: floating buffers are not considered for eligibility and may preserve
            higher-precision regions.

    Returns:
        bytes: Onnx model in bytes.
        ModelMetadata: The model's meta data.

    Raises:
        ValueError: If model is not an nn.Module or the requested export configuration is unsupported.
        NotImplementedError: If Dynamo export is requested with dynamic axes.
    """
    if not isinstance(model, nn.Module):
        raise ValueError("Only PyTorch model compilation is supported.")

    assert weights_dtype in ["fp32", "fp16", "bf16"], (
        "weights_dtype must be one of fp32, fp16, or bf16"
    )

    # unwrap DDP and DP models
    if isinstance(model, (DataParallel, DistributedDataParallel)):
        model = model.module

    source_parameter_dtypes = {
        parameter.dtype for parameter in model.parameters() if parameter.is_floating_point()
    }
    source_parameter_dtype_names = ", ".join(sorted(map(str, source_parameter_dtypes))) or "none"
    uses_fp4 = is_fp4_quantized(model)
    uses_mxfp8 = is_mxfp8_quantized(model)
    uses_fp8 = is_fp8_quantized(model, dynamo_export=dynamo_export)
    uses_int8 = is_int8_quantized(model, dynamo_export=dynamo_export)
    preserve_dynamo_qdq_precision = dynamo_export and (uses_fp8 or uses_int8)
    uses_int4 = is_int4_quantized(model)
    uses_other_unsupported_quantizer = uses_int4 or uses_mxfp8 or uses_int8
    is_bf16_fp8_noop = (
        weights_dtype == "bf16"
        and source_parameter_dtypes == {torch.bfloat16}
        and uses_fp8
        and not (uses_fp4 or uses_other_unsupported_quantizer)
    )

    # Standardize model args and also tensorize them so they also appear in the onnx graph!
    # Floats/ints are tensorized when they are provided, but not tensorized when they are not
    # provided which is somewhat inconsistent (we always tensorize them!)
    named_args, _ = standardize_named_model_args(model, dummy_input)
    # Only a fresh Dynamo export keeps Python scalars; loading a graph runs the legacy forward.
    if not dynamo_export or onnx_load_path:
        named_args = {name: _to_expected_onnx_type(value) for name, value in named_args.items()}

    # Also standardize dummy_input again so we can use it
    dummy_input = tuple(named_args.values())
    if dummy_input and isinstance(dummy_input[-1], dict):
        dummy_input = (*dummy_input, {})  # we need to add an extra dict for the fake kwargs!

    # Get input tree spec, see generate_onnx_input for more info as well on this
    flat_input, tree_spec_input = flatten_tree(named_args)

    # Dynamo specializes Python scalars, so only tensor leaves become graph inputs.
    input_names = [
        k
        for k, v in zip(tree_spec_input.names, flat_input)
        if (isinstance(v, torch.Tensor) if dynamo_export else v is not None)
    ]

    # we also want to record the input names that are None so we can remove them from the input
    # during inference.
    input_none_names = [k for k, v in zip(tree_spec_input.names, flat_input) if v is None]
    # Record the scalars Dynamo bakes into the graph so inference can reject different values.
    # A loaded graph's own export is unknown, so the load path below does not record them.
    input_constants = {
        k: v
        for k, v in zip(tree_spec_input.names, flat_input)
        if dynamo_export and v is not None and not isinstance(v, torch.Tensor)
    }

    if not onnx_load_path:
        if onnx_opset is None:
            onnx_opset = _DEFAULT_DYNAMO_ONNX_OPSET if dynamo_export else DEFAULT_ONNX_OPSET
        if dynamo_export and onnx_opset < _DEFAULT_DYNAMO_ONNX_OPSET:
            raise ValueError(
                f"Dynamo ONNX export requires opset {_DEFAULT_DYNAMO_ONNX_OPSET} or newer."
            )
        if dynamo_export and dynamic_axes:
            raise NotImplementedError("Dynamo ONNX export does not support dynamic_axes yet.")

    if dynamo_export and not onnx_load_path and uses_fp4 and weights_dtype == "bf16":
        raise ValueError("Dynamo NVFP4 export does not support weights_dtype=bf16.")

    use_torch_autocast = not (
        uses_fp4 or uses_mxfp8 or uses_fp8 or uses_int8 or weights_dtype == "fp32"
    )
    autocast = torch.autocast("cuda") if use_torch_autocast else nullcontext()

    if dynamo_export and not onnx_load_path:
        # ONNXScript is an optional Dynamo dependency; legacy export must not import it.
        from modelopt.torch.quantization._dynamo_onnx import (
            _get_dynamo_onnx_translation_table,
            _validate_dynamo_quantization,
        )

        dynamo_validation = _validate_dynamo_quantization(model)
    else:
        dynamo_validation = nullcontext()
    # Get output once (we export in inference mode - so also using inference mode here!)
    with torch.inference_mode(), autocast, dynamo_validation:
        output = model(*named_args.values())

    # Get output tree spec
    flat_output, tree_spec_output = flatten_tree(output, prefix=ONNX_EXPORT_OUT_PREFIX)

    # output names are the names of the flattened input tree spec but without None values
    output_names = [k for k, v in zip(tree_spec_output.names, flat_output) if v is not None]

    if onnx_load_path != "":
        onnx_model = OnnxBytes(onnx_load_path)
        onnx_model_graph = onnx.load(onnx_load_path)
        model_metadata = create_model_metadata(
            tree_spec_input,
            tree_spec_output,
            input_none_names,
            onnx_model_graph,
            model,
        )
        return onnx_model.to_bytes(), model_metadata

    if weights_dtype == "fp16" and uses_fp8 and torch.bfloat16 in source_parameter_dtypes:
        raise ValueError(
            "Converting a BF16 FP8 ONNX graph to FP16 is not supported yet "
            f"(source parameter dtypes: {source_parameter_dtype_names})"
        )

    if (
        weights_dtype == "bf16"
        and (uses_fp8 or uses_other_unsupported_quantizer)
        and not is_bf16_fp8_noop
    ):
        raise ValueError(
            "Converting a quantized ONNX graph to BF16 is not supported yet "
            f"(source parameter dtypes: {source_parameter_dtype_names})"
        )

    # Export onnx model from pytorch model
    # As the maximum size of protobuf is 2GB, we cannot use io.BytesIO() buffer during export.
    model_name = model_name or model.__class__.__name__
    onnx_path = tempfile.mkdtemp(prefix=f"modelopt_{model_name}_")
    onnx_save_path = os.path.join(onnx_path, f"{model_name}.onnx")

    # Configure quantizers if the model is quantized in NVFP4 or MXFP8 mode
    quantizer_context = (
        configure_linear_module_onnx_quantizers(model) if uses_fp4 or uses_mxfp8 else nullcontext()
    )
    # Only TorchScript needs the workaround for custom Conv outputs with unknown shapes.
    # Dynamo preserves weight markers so packing uses calibrated scales and exclusions.
    conv_wq_context = (
        _disable_fp8_conv_weight_quantizers(model)
        if uses_fp8 and not dynamo_export
        else nullcontext()
    )
    with torch.inference_mode(), autocast, quantizer_context, conv_wq_context:
        additional_kwargs = {}
        if dynamo_export:
            additional_kwargs["custom_translation_table"] = _get_dynamo_onnx_translation_table()
        else:
            additional_kwargs["dynamic_axes"] = dynamic_axes
        torch.onnx.export(
            model,
            dummy_input,
            onnx_save_path,
            input_names=input_names,
            output_names=output_names,
            opset_version=onnx_opset,
            dynamo=dynamo_export,
            **additional_kwargs,
        )

    # Check that export worked
    assert len(os.listdir(onnx_path)) > 0, "Torch to onnx export failed."

    # Load the onnx graph for optimizaiton
    onnx_graph = onnx.load(onnx_save_path, load_external_data=True)

    try:
        onnx_graph = infer_shapes(onnx_graph)
    except Exception as e:
        print(f"Shape inference failed: {e}")

    # Optimize the onnx graph
    onnx_opt_graph = optimize(model.__class__.__name__, onnx_graph)

    # Remove training_mode attribute from BatchNormalization nodes
    onnx_opt_graph = remove_node_training_mode(onnx_opt_graph, "BatchNormalization")

    model_metadata = create_model_metadata(
        tree_spec_input,
        tree_spec_output,
        input_none_names,
        onnx_opt_graph,
        model,
        input_constants,
    )

    if dynamo_export:
        onnx_opt_graph = normalize_dynamo_weight_paths(onnx_opt_graph)
    # Dynamo can specialize away every NVFP4 and MXFP8 layer, and the graph then needs no FP16 for
    # them. Check before the NVFP4 packer replaces TRT_FP4QDQ.
    has_block_quant_nodes = dynamo_export and any(
        node.op_type in _DYNAMO_BLOCK_QUANT_OPS for node in onnx_opt_graph.graph.node
    )

    onnx_opt_graph = quantize_weights(model, onnx_opt_graph, dynamo_export=dynamo_export)
    if preserve_dynamo_qdq_precision:
        assert onnx_opset is not None
        onnx_opt_graph = finalize_dynamo_export(onnx_opt_graph, onnx_opset)
        onnx_opt_graph = infer_shapes(onnx_opt_graph)

    if dq_only:
        onnx_opt_graph = qdq_to_dq(onnx_opt_graph)

    is_fp16_qdq_noop = (
        preserve_dynamo_qdq_precision
        and weights_dtype == "fp16"
        and source_parameter_dtypes == {torch.float16}
        and not (uses_fp4 or uses_mxfp8 or uses_int4)
    )
    preserve_block_io_types = has_block_quant_nodes and weights_dtype == "fp32"
    if (weights_dtype in ["fp16", "bf16"] or preserve_block_io_types) and not (
        is_bf16_fp8_noop or is_fp16_qdq_noop
    ):
        if (dynamo_export and uses_fp4) or uses_other_unsupported_quantizer or uses_fp8:
            name_onnx_nodes(onnx_opt_graph.graph)
            nvfp4_nodes = (
                _keep_nvfp4_in_fp32(onnx_opt_graph.graph)
                if dynamo_export
                else [
                    node.name
                    for node in _collect_fp32_hadamard_nodes(onnx_opt_graph.graph)
                    if node.name
                ]
            )
            nvfp4_node_set = set(nvfp4_nodes)
            blocked_outputs = {
                out
                for node in onnx_opt_graph.graph.node
                if node.name in nvfp4_node_set
                for out in node.output
                if out
            }
            saved_elem_types = {
                vi.name: vi.type.tensor_type.elem_type
                for vi in onnx_opt_graph.graph.value_info
                if vi.name in blocked_outputs and vi.type.tensor_type.elem_type != 0
            }
            per_tensor_qdq_nodes = (
                [
                    node.name
                    for node in onnx_opt_graph.graph.node
                    if node.op_type in {"QuantizeLinear", "DequantizeLinear"}
                    and not any(attr.name == "block_size" for attr in node.attribute)
                ]
                if preserve_dynamo_qdq_precision
                else []
            )
            blocked_ops = (
                ["Div"]
                if preserve_block_io_types
                else ["QuantizeLinear", "DequantizeLinear", "Div"]
            )
            onnx_opt_graph = convert_float_to_float16(
                onnx_opt_graph,
                keep_io_types=preserve_block_io_types,
                disable_shape_infer=True,
                check_fp16_ready=False,
                op_block_list=blocked_ops,
                node_block_list=per_tensor_qdq_nodes + nvfp4_nodes,
            )
            if nvfp4_node_set:
                _collapse_blocked_fp16_roundtrip_casts(onnx_opt_graph.graph, nvfp4_node_set)
            if saved_elem_types or nvfp4_node_set:
                cast_to_by_output = {
                    node.output[0]: attr.i
                    for node in onnx_opt_graph.graph.node
                    if node.op_type == "Cast" and node.output
                    for attr in node.attribute
                    if attr.name == "to"
                }
                still_blocked_outputs = {
                    out
                    for node in onnx_opt_graph.graph.node
                    if node.name in nvfp4_node_set
                    for out in node.output
                    if out
                }
                for vi in onnx_opt_graph.graph.value_info:
                    if vi.name in cast_to_by_output:
                        vi.type.tensor_type.elem_type = cast_to_by_output[vi.name]
                    elif vi.name in still_blocked_outputs and vi.name in saved_elem_types:
                        vi.type.tensor_type.elem_type = saved_elem_types[vi.name]
            # Change FP32 cast nodes feeding into Concat/Add to FP16
            op_list = ["Concat", "Add", "Sqrt", "LayerNormalization", "Clip", "Mul", "Exp"]
            onnx_opt_graph = change_casts_to_fp16(
                onnx_opt_graph, op_list, skip_node_names=nvfp4_node_set
            )
            # Dynamo FP8 and INT8 need FP32 scales even when the surrounding graph is FP16.
            if not preserve_dynamo_qdq_precision:
                # Remove Cast(FP32->FP16) nodes after DQ by setting DQ output to FP16 directly
                onnx_opt_graph = fold_dq_fp32_to_fp16_casts(onnx_opt_graph, nvfp4_nodes)
                # Remove Cast(FP16->FP32) feeding Q/DQ scales so DQ stays FP16 for downstream
                # MatMul/Add layers under strongly-typed TRT parsing.
                onnx_opt_graph = fold_qdq_scale_fp16_to_fp32_casts(onnx_opt_graph)
            if preserve_block_io_types:
                _sync_initializer_metadata(onnx_opt_graph.graph)
        else:
            name_onnx_nodes(onnx_opt_graph.graph)
            fp32_nodes = (
                _keep_nvfp4_in_fp32(onnx_opt_graph.graph)
                if uses_fp4
                else [
                    node.name
                    for node in _collect_fp32_hadamard_nodes(onnx_opt_graph.graph)
                    if node.name
                ]
            )
            fp32_exclusions = [f"^{re.escape(name)}$" for name in fp32_nodes]
            onnx_opt_graph = convert_to_f16(
                onnx_opt_graph,
                low_precision_type=weights_dtype,
                keep_io_types=False,
                nodes_to_exclude=fp32_exclusions or None,
            )

    onnx_opt_graph = remove_redundant_casts(onnx_opt_graph)

    # Remove Cast nodes around Q/DQ for optimal TRT fusion
    if uses_fp8 and not dynamo_export:
        onnx_opt_graph = fold_q_fp16_to_fp32_casts(onnx_opt_graph)
        onnx_opt_graph = fold_dq_fp32_to_fp16_casts(onnx_opt_graph)

    # TensorRT expects all scales to be postive
    onnx_opt_graph = replace_zero_scale_with_smallest_nonzero(onnx_opt_graph)

    if dynamo_export:
        assert onnx_opset is not None
        onnx_opt_graph = finalize_dynamo_export(onnx_opt_graph, onnx_opset)

    # TODO: Remove manual ir_version change once ORT supports ir_version 11
    # Must be set after all gs.export_onnx() calls as graphsurgeon resets ir_version
    onnx_opt_graph.ir_version = 10

    # If the onnx model contains external data store the external tensors in one file and save the onnx model
    if has_external_data(onnx_save_path):
        tensor_paths = get_external_tensor_paths(onnx_path)
        onnx.save_model(
            onnx_opt_graph,
            onnx_save_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=f"{model_name}.onnx_data",
            size_threshold=1024,
            convert_attribute=False,
        )
        for path in tensor_paths:
            os.remove(path)
    else:
        onnx.save_model(onnx_opt_graph, onnx_save_path)

    onnx_bytes = OnnxBytes(onnx_save_path)

    if remove_exported_model:
        shutil.rmtree(onnx_path)
    return onnx_bytes.to_bytes(), model_metadata


def get_external_tensor_paths(model_dir: str) -> list[str]:
    """Get the paths of the external data tensors in the model."""
    return [
        os.path.join(model_dir, file)
        for file in os.listdir(model_dir)
        if not file.endswith(".onnx")
    ]


def has_external_data(onnx_model_path: str):
    """Check if the onnx model has external data."""
    onnx_model = onnx.load(onnx_model_path, load_external_data=False)
    return check_model_uses_external_data(onnx_model)


def create_model_metadata(
    tree_spec_input: TreeSpec,
    tree_spec_output: TreeSpec,
    input_none_names: list[str],
    onnx_graph: ModelProto,
    model: nn.Module,
    input_constants: dict[str, Any] | None = None,
) -> ModelMetadata:
    """Create model metadata from the given input.

    Args:
        tree_spec_input: pytree spec describing the structure of the pytree for the model input.
        tree_spec_output: pytree spec describing the structure of the pytree for the model output.
        input_none_names: List of input names with values that are None.
        onnx_opt_graph: Graph of the onnx model.
        model: Pytorch model.
        input_constants: Python scalar inputs that Dynamo baked into the graph, by input name.

    Returns:
        ModelMetadata: The DeviceModel metadata.
    """
    return {
        "input_tree_spec": tree_spec_input,
        "input_shapes": get_input_shapes(onnx_graph),
        "input_onnx_names": get_input_names(onnx_graph),
        "input_none_names": input_none_names,
        "input_constants": input_constants or {},
        "output_tree_spec": tree_spec_output,
        "output_shapes": get_output_shapes(onnx_graph),
        "output_onnx_names": get_output_names(onnx_graph),
        "signature": inspect.signature(model.forward),
        "onnx_node_names": get_node_names(onnx_graph),
        "is_bytes_pickled": is_model_too_large_for_protobuf(onnx_graph),
        "config": model.config if hasattr(model, "config") else None,
    }
