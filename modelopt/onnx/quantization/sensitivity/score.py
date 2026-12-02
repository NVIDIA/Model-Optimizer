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

"""Core sensitivity primitive: rank quantizable targets by per-target Q/DQ drift.

For every op type or node, :func:`score` inserts calibrated Q/DQ on that target only via
:func:`modelopt.onnx.quantization.quantize`, runs both the reference and quantized graphs through
ONNXRuntime, and computes a proxy metric between their outputs. Higher score means the target
degrades the model more if quantized.
"""

from __future__ import annotations

import contextlib
import glob
import io
import json
import logging
import os
import re
import tempfile
import time
from contextlib import contextmanager
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
import onnx

from modelopt.onnx.logging_config import configure_logging, logger
from modelopt.onnx.op_types import (
    get_activation_ops,
    is_copy_op,
    is_default_quantizable_op_by_ort,
    is_fusible_reduction_op,
    is_normalization_op,
)
from modelopt.onnx.quantization.ort_utils import create_inference_session
from modelopt.onnx.quantization.quantize import quantize
from modelopt.onnx.quantization.sensitivity.metrics import cos_dist, kl_div, mse
from modelopt.onnx.quantization.sensitivity.qdq_probe import QdqProbeBuilder
from modelopt.onnx.utils import gen_random_inputs, get_input_names, get_op_types_in_graph, save_onnx

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = ["CalibrationSource", "Granularity", "Metric", "ProbeMode", "ScanMode", "score"]


class Metric(str, Enum):
    """Proxy metrics between reference-graph and per-target-quantized graph outputs."""

    KL_DIV = "kl_div"
    MSE = "mse"
    COS = "cos"


class Granularity(str, Enum):
    """Enumeration granularity for sensitivity targets."""

    OP_TYPE = "op_type"
    NODE = "node"


class ScanMode(str, Enum):
    """How per-target probes are produced."""

    # One quantize() over every target, then per-target probes cut from that calibrated graph.
    CALIBRATE_ONCE = "calibrate_once"
    # One quantize() (full recalibration) per target.
    PER_TARGET = "per_target"


class ProbeMode(str, Enum):
    """Which graph each target is scored in."""

    # FP graph with Q/DQ on just the target; score = drift vs the FP reference.
    ADD_ONE = "add_one"
    # Fully quantized graph with the target's Q/DQ removed; score = drift reduction vs the fully
    # quantized graph. Captures targets whose damage only shows when the rest is quantized too.
    REMOVE_ONE = "remove_one"


class CalibrationSource(str, Enum):
    """Origin of the calibration data used for scoring."""

    REAL = "real"
    SYNTHETIC = "synthetic"


_METRIC_FUNCS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    Metric.KL_DIV.value: kl_div,
    Metric.MSE.value: mse,
    Metric.COS.value: cos_dist,
}

# Fixed seed for the synthetic-random calibration fallback so that repeated invocations produce
# identical inputs and, therefore, comparable rankings within one machine.
_SYNTHETIC_SEED = 0


def _default_op_types_scope(onnx_model: onnx.ModelProto) -> set[str]:
    """Return op types worth probing by default.

    Intersects ops present in the graph with ORT's default quantizable set / activation /
    normalization / fusible-reduction ops, minus copy ops (such as Transpose and Reshape)
    because TensorRT never produces INT8 kernels for them.

    Args:
        onnx_model: Loaded ONNX model to enumerate.

    Returns:
        Set of op-type strings to probe.
    """
    activation_ops = get_activation_ops()
    return {
        op
        for op in get_op_types_in_graph(onnx_model)
        if (
            is_default_quantizable_op_by_ort(op)
            or op in activation_ops
            or is_normalization_op(op)
            or is_fusible_reduction_op(op)
        )
        and not is_copy_op(op)
    }


@contextmanager
def _quiet_sublogs_during_probe(active_level: int):
    """Silence per-probe ``quantize()`` / inference chatter and restore the
    operator's chosen log level afterwards.

    Yields a ``(log_level_str, stdout_capture)`` tuple:

    * ``log_level_str`` is passed to ``quantize()``, which reconfigures the
      shared ``modelopt.onnx`` logger globally as a side effect at
      ``modelopt/onnx/quantization/quantize.py:configure_logging``. Maps
      ``INFO`` -> ``WARNING`` so the per-target ``[idx/total] scored ...``
      progress line stays readable at the default level; ``DEBUG`` /
      ``WARNING`` / ``ERROR`` pass through unchanged. On block exit,
      restore the CLI level so the progress ``logger.info`` still emits
      and the next probe starts consistent.
    * ``stdout_capture`` is a ``StringIO`` that catches ``print()``
      output from inside the block when quieting is active. Onnxruntime's
      calibrators (``EntropyCalibrater`` / ``MinMaxCalibrater``) emit
      per-probe progress via raw ``print()`` -- bypassing logging -- so
      logger-level tweaks alone can't suppress them. Redirecting stdout
      catches those lines; failure handlers can dump ``.getvalue()`` at
      ``logger.debug`` for post-mortem. When the level passes through
      (DEBUG), stdout is not redirected and the buffer stays empty.
    """
    quiet = logging.WARNING if active_level == logging.INFO else active_level
    if quiet != active_level:
        configure_logging(level=quiet)
    capture = io.StringIO()
    stdout_ctx = (
        contextlib.redirect_stdout(capture) if quiet != active_level
        else contextlib.nullcontext()
    )
    try:
        with stdout_ctx:
            yield logging.getLevelName(quiet), capture
    finally:
        if quiet != active_level:
            configure_logging(level=active_level)


def _load_checkpoint(checkpoint_path: str | None) -> tuple[dict[str, float], list[str]]:
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        return {}, []
    try:
        with open(checkpoint_path, encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as e:
        logger.warning("Ignoring unreadable sensitivity checkpoint %s (%s).", checkpoint_path, type(e).__name__)
        return {}, []
    raw_scores = payload.get("scores") or {}
    raw_failed = payload.get("failed") or []
    if not isinstance(raw_scores, dict):
        logger.warning("Ignoring sensitivity checkpoint %s with non-dict scores.", checkpoint_path)
        return {}, []
    scores: dict[str, float] = {}
    for name, value in raw_scores.items():
        try:
            scores[str(name)] = float(value)
        except (TypeError, ValueError):
            logger.warning("Skipping non-numeric checkpoint score for %s in %s.", name, checkpoint_path)
    failed = [str(name) for name in raw_failed] if isinstance(raw_failed, list) else []
    return scores, failed


def _write_checkpoint(checkpoint_path: str | None, payload: dict) -> None:
    if not checkpoint_path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)) or ".", exist_ok=True)
    tmp_path = f"{checkpoint_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, checkpoint_path)


def score(
    onnx_path: str,
    calibration_data: (
        Sequence[dict[str, np.ndarray]] | dict[str, np.ndarray] | np.ndarray | str | None
    ) = None,
    *,
    num_synthetic_samples: int = 100,
    target_precision: str = "int8",
    granularity: str = "op_type",
    metric: str = "kl_div",
    calibration_method: str = "entropy",
    log_level: str = "info",
    calibration_eps: list[str] = ["cpu", "cuda:0", "trt"],
    op_types_scope: Sequence[str] | None = None,
    work_dir: str | None = None,
    checkpoint_path: str | None = None,
    scan_mode: str = "calibrate_once",
    num_score_samples: int | None = None,
    score_eps: list[str] | None = None,
    probe_mode: str = "add_one",
    nodes_scope: Sequence[str] | None = None,
) -> dict:
    """Rank quantization targets by their impact on model output.

    Runs one reference forward pass on the unquantized ``onnx_path``, then for each target (op type
    or node) builds a graph with calibrated Q/DQ on just that target, re-runs the model, and
    computes ``metric`` between the reference and quantized graph outputs. Scores are summed across
    output tensors and averaged across samples inside each metric function; higher score means more
    accuracy loss if the target is quantized.

    With ``scan_mode="calibrate_once"`` (default), :func:`modelopt.onnx.quantization.quantize` runs
    once with every target quantized and each probe keeps only the Q/DQ pairs feeding its target
    (see :class:`QdqProbeBuilder`). ``scan_mode="per_target"`` calls ``quantize()`` per target,
    recalibrating the whole model each time.

    Args:
        onnx_path: Path to the ONNX model to score. The model is treated as the FP-precision
            reference and is quantized once per target below.
        calibration_data: Calibration inputs. Accepts a ``dict[str, np.ndarray]`` (batch-first),
            a ``Sequence[dict[str, np.ndarray]]`` of single-sample dicts, a raw ``np.ndarray``
            (single-input models only), or a path to real data on disk (``.npy`` file, ``.npz``
            file, or directory of ``.npz`` files). Passing ``None`` falls back to synthetic random
            tensors of the ONNX's declared input shapes. Synthetic random calibration produces
            directional rankings only; see :class:`CalibrationSource` in the returned dict.
        num_synthetic_samples: Number of synthetic samples generated when
            ``calibration_data is None``. Ignored otherwise.
        target_precision: Quantization mode passed through to
            :func:`modelopt.onnx.quantization.quantize` for each per-target probe. Supported values
            are ``"int8"`` and ``"fp8"``.
        granularity: ``"op_type"`` scores each quantizable op type once (one probe per type);
            ``"node"`` scores each individual quantizable node (one probe per node), which is
            substantially more expensive but pinpoints single-node offenders.
        metric: One of :class:`Metric` values -- ``"kl_div"`` (default), ``"mse"``, or ``"cos"``.
        calibration_method: Passed through to :func:`modelopt.onnx.quantization.quantize` (defaults
            to ``"entropy"`` for int8/fp8).
        log_level: Logger level requested by the caller; per-probe chatter is quieted from INFO
            to WARNING while preserving the per-target progress line.
        calibration_eps: ONNXRuntime execution providers to use for both the reference and the
            per-target forward passes, and for calibration inside :func:`quantize`. Same schema as
            the ``--calibration_eps`` CLI flag.
        op_types_scope: Optional whitelist of op types to probe. If omitted, defaults to the
            intersection of ops present in ``onnx_path`` and the union of ORT's default
            quantizable set, activation ops, normalization ops, and fusible reduction ops
            (see :func:`_default_op_types_scope`). Graph plumbing (``Cast`` / ``Constant`` /
            ``Shape`` / ...) is skipped by default because it produces zero-drift probes.
            Ops that slip past the filter but that the underlying
            :func:`modelopt.onnx.quantization.quantize` still cannot quantize are appended
            to the returned ``failed`` list so callers can tell "unprobed" from
            "quantizing this target is free."
        work_dir: Directory to place intermediate per-target quantized ONNX files. Defaults to a
            fresh temporary directory that is removed after the call returns.
        checkpoint_path: JSON file updated after every target so an interrupted scan can resume.
            In ``calibrate_once`` mode the calibrated graph is cached next to it as
            ``<checkpoint_path>.qdq_max.onnx`` and reused on resume.
        scan_mode: One of :class:`ScanMode` values -- ``"calibrate_once"`` or ``"per_target"``.
        num_score_samples: Score probes on only the first N calibration samples. Calibration
            always uses every sample. ``None`` scores on all of them.
        score_eps: ORT execution providers for the reference and per-target scoring passes.
            ``None`` reuses ``calibration_eps``. With ``"trt"`` every probe pays a TensorRT engine
            build, so ``["cpu"]`` is much faster for node-granularity scans.
        probe_mode: One of :class:`ProbeMode` values. ``"remove_one"`` requires
            ``scan_mode="calibrate_once"``; scores are clamped at 0.
        nodes_scope: Optional node names to restrict node-granularity targets to, e.g. the nodes
            quantized in a production QDQ model so ``"remove_one"`` probes run in that context.

    Returns:
        A dict with keys:

        * ``scores``: mapping of ``op_type`` (op-type granularity) or ``node_name`` (node
          granularity) to the summed metric across graph outputs.
        * ``failed``: list of targets whose probe was NOT recorded in ``scores``. Populated when
          :func:`quantize` raised or when the probe ran successfully but inserted zero Q/DQ
          nodes (i.e. the underlying quantize path silently declined to quantize this target).
          Distinguishing this from ``scores == 0.0`` matters because ``0.0`` means "quantizing
          this target is free" while ``failed`` means "we don't know."
        * ``calibration_source``: ``"real"`` if the caller supplied calibration data, ``"synthetic"``
          when the primitive fell back to random tensors.
        * ``num_calibration_samples``: number of samples used for the scoring pass.
        * ``metric``: the metric name as passed in.
        * ``granularity``: ``"op_type"`` or ``"node"``.
        * ``target_precision``: the requested quantization precision.
        * ``scan_mode``: ``"calibrate_once"`` or ``"per_target"``.
        * ``num_score_samples``: number of samples the probes were scored on.
    """
    if metric not in _METRIC_FUNCS:
        raise ValueError(
            f"Unknown metric '{metric}'. Expected one of {list(_METRIC_FUNCS.keys())}."
        )
    if granularity not in (Granularity.OP_TYPE.value, Granularity.NODE.value):
        raise ValueError(f"Unknown granularity '{granularity}'. Expected 'op_type' or 'node'.")
    if target_precision not in ("int8", "fp8"):
        raise ValueError(
            f"Unsupported target_precision '{target_precision}'. Expected 'int8' or 'fp8'."
        )
    if scan_mode not in (ScanMode.CALIBRATE_ONCE.value, ScanMode.PER_TARGET.value):
        raise ValueError(
            f"Unknown scan_mode '{scan_mode}'. Expected 'calibrate_once' or 'per_target'."
        )
    if probe_mode not in (ProbeMode.ADD_ONE.value, ProbeMode.REMOVE_ONE.value):
        raise ValueError(f"Unknown probe_mode '{probe_mode}'. Expected 'add_one' or 'remove_one'.")
    remove_one = probe_mode == ProbeMode.REMOVE_ONE.value
    if remove_one and scan_mode != ScanMode.CALIBRATE_ONCE.value:
        raise ValueError("probe_mode='remove_one' requires scan_mode='calibrate_once'.")

    onnx_model = onnx.load(onnx_path)
    calib_dict, calibration_source = _resolve_calibration_data(
        onnx_model, calibration_data, num_synthetic_samples
    )
    num_samples = _num_samples(calib_dict)
    logger.debug(
        f"Sensitivity scan: {calibration_source.value} calibration, {num_samples} samples, "
        f"granularity={granularity}, metric={metric}, target_precision={target_precision}"
    )

    quantizable_ops = set(op_types_scope) if op_types_scope else _default_op_types_scope(onnx_model)
    if nodes_scope is not None:
        if granularity != Granularity.NODE.value:
            raise ValueError("nodes_scope requires granularity='node'.")
        scope_names = set(nodes_scope)
        quantizable_ops |= {n.op_type for n in onnx_model.graph.node if n.name in scope_names}
    if granularity == Granularity.OP_TYPE.value:
        targets = _enumerate_op_type_targets(onnx_model, quantizable_ops)
    else:
        targets = _enumerate_node_targets(onnx_model, quantizable_ops)
    if nodes_scope is not None:
        targets = [t for t in targets if t[0] in scope_names]
    if not targets:
        logger.warning("No quantizable targets found under the requested scope.")

    scores, failed = _load_checkpoint(checkpoint_path)
    failed_set = set(failed)

    def result_payload(complete: bool) -> dict:
        return {
            "scores": scores,
            "failed": sorted(failed_set),
            "calibration_source": calibration_source.value,
            "num_calibration_samples": num_samples,
            "metric": metric,
            "granularity": granularity,
            "target_precision": target_precision,
            "scan_mode": scan_mode,
            "num_score_samples": min(num_samples, num_score_samples or num_samples),
            "score_eps": score_eps_list,
            "probe_mode": probe_mode,
            "full_graph_score": full_graph_score,
            "complete": complete,
        }

    def save_checkpoint(complete: bool = False) -> None:
        payload = {"onnx_path": os.path.abspath(onnx_path), **result_payload(complete)}
        _write_checkpoint(checkpoint_path, payload)

    completed_targets = set(scores) | failed_set
    if completed_targets:
        logger.info(
            "Resuming sensitivity scan from %s (%d scored, %d unprobed).",
            checkpoint_path, len(scores), len(failed_set),
        )

    metric_fn = _METRIC_FUNCS[metric]
    calibration_eps_list = list(calibration_eps)
    score_eps_list = list(score_eps) if score_eps else calibration_eps_list
    full_graph_score: float | None = None
    active_level = getattr(logging, log_level.upper(), logging.INFO)
    if len(completed_targets) >= len(targets):
        save_checkpoint(complete=True)
        return result_payload(complete=True)

    score_dict = calib_dict
    if num_score_samples is not None and num_score_samples < num_samples:
        score_dict = {k: v[:num_score_samples] for k, v in calib_dict.items()}
    with _quiet_sublogs_during_probe(active_level):
        # (log_level_str, capture) unused for the one-shot reference forward pass -- if it fails,
        # the whole score() call fails and the traceback carries the detail.
        ref_outputs = _run_inference(onnx_path, score_dict, score_eps_list)

    def quantize_probe(output_path: str, probe_log_level: str, **quantize_kwargs) -> None:
        quantize(
            onnx_path=onnx_path,
            quantize_mode=target_precision,
            calibration_data=calib_dict,
            calibration_method=calibration_method,
            calibration_eps=calibration_eps_list,
            output_path=output_path,
            # Keep non-quantized ops at fp32 to avoid I/O dtype drift between the reference and
            # quantized graphs -- the metric then reflects pure Q/DQ distortion.
            high_precision_dtype="fp32",
            keep_intermediate_files=False,
            log_level=probe_log_level,
            **quantize_kwargs,
        )

    use_tempdir = work_dir is None
    tmp_ctx = tempfile.TemporaryDirectory() if use_tempdir else None
    target_dir = tmp_ctx.name if tmp_ctx is not None else work_dir
    assert target_dir is not None
    try:
        os.makedirs(target_dir, exist_ok=True)
        builder = None
        target_nodes: dict[str, list[str]] = {}
        if scan_mode == ScanMode.CALIBRATE_ONCE.value:
            target_nodes = _target_node_names(onnx_model, targets, granularity)
            max_path = (
                f"{checkpoint_path}.qdq_max.onnx" if checkpoint_path
                else os.path.join(target_dir, "qdq_max.quant.onnx")
            )
            builder = _calibrate_once(
                max_path, target_nodes, active_level,
                lambda path, level, nodes: quantize_probe(
                    path, level,
                    nodes_to_quantize=["^(?:" + "|".join(re.escape(n) for n in nodes) + ")$"],
                    # Weights need a Q in front of their DQ so probes can restore the FP weight.
                    dq_only=False,
                ),
            )
        all_target_nodes = [n for nodes in target_nodes.values() for n in nodes]
        if remove_one:
            full_path = os.path.join(target_dir, "probe_full.quant.onnx")
            save_onnx(builder.model, full_path)
            with _quiet_sublogs_during_probe(active_level):
                full_outputs = _run_inference(full_path, score_dict, score_eps_list)
            _remove_onnx(full_path)
            full_graph_score = _pair_metric(ref_outputs, full_outputs, metric_fn)
            logger.info(f"Fully quantized graph score = {full_graph_score:.6g}")
        wall_start = time.monotonic()
        for idx, (target_name, quantize_kwargs) in enumerate(targets, start=1):
            if target_name in scores or target_name in failed_set:
                continue
            probe_path = os.path.join(
                target_dir, f"probe_{_sanitize_filename(target_name)}.quant.onnx"
            )
            step_start = time.monotonic()
            captured_stdout = None
            try:
                with _quiet_sublogs_during_probe(active_level) as (probe_log_level, captured_stdout):
                    if builder is not None:
                        own = target_nodes.get(target_name, [])
                        keep = (
                            [n for n in all_target_nodes if n not in set(own)] if remove_one
                            else own
                        )
                        if not builder.has_qdq(own):
                            logger.warning(
                                f"[{idx}/{len(targets)}] calibrated graph has no Q/DQ feeding "
                                f"'{target_name}' -- recording as unprobed instead of a 0.0 "
                                "drift score."
                            )
                            failed_set.add(target_name)
                            save_checkpoint()
                            continue
                        try:
                            save_onnx(builder.build(keep), probe_path)
                        finally:
                            builder.restore()
                    else:
                        quantize_probe(probe_path, probe_log_level, **quantize_kwargs)
                    # inference inherits the raised level so its INFO chatter stays out of the log.
                    quant_outputs = _run_inference(probe_path, score_dict, score_eps_list)
                    if builder is not None:
                        _remove_onnx(probe_path)
            except Exception as e:
                logger.warning(
                    f"[{idx}/{len(targets)}] probe failed for target '{target_name}' "
                    f"({type(e).__name__}); recording as unprobed."
                )
                logger.debug(f"probe failure detail for '{target_name}':", exc_info=True)
                # Surface the swallowed stdout (ORT calibrator prints, etc.) at DEBUG so operators
                # who set ``--log_level DEBUG`` and re-run get the pre-crash trace back.
                if captured_stdout is not None:
                    swallowed = captured_stdout.getvalue()
                    if swallowed:
                        logger.debug(
                            f"suppressed stdout from probe '{target_name}':\n{swallowed}"
                        )
                failed_set.add(target_name)
                save_checkpoint()
                continue

            # Distinguish "probe inserted no QDQ" (unprobed) from "probe inserted QDQ and drift
            # was zero" (safe to quantize) -- otherwise both look identical as ``scores == 0.0``.
            if builder is None and _count_qdq_nodes(probe_path) == 0:
                logger.warning(
                    f"[{idx}/{len(targets)}] quantize() inserted no Q/DQ nodes for target "
                    f"'{target_name}' -- recording as unprobed instead of a 0.0 drift score."
                )
                failed_set.add(target_name)
                save_checkpoint()
                continue

            drift = _pair_metric(ref_outputs, quant_outputs, metric_fn)
            scores[target_name] = max(0.0, full_graph_score - drift) if remove_one else drift
            save_checkpoint()
            logger.info(
                f"[{idx}/{len(targets)}] scored '{target_name}' = {scores[target_name]:.6g} "
                f"(step {time.monotonic() - step_start:.1f}s, total {time.monotonic() - wall_start:.1f}s)"
            )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    save_checkpoint(complete=True)
    return result_payload(complete=True)


def _resolve_calibration_data(
    onnx_model: onnx.ModelProto,
    calibration_data: (
        Sequence[dict[str, np.ndarray]] | dict[str, np.ndarray] | np.ndarray | str | None
    ),
    num_synthetic_samples: int,
) -> tuple[dict[str, np.ndarray], CalibrationSource]:
    """Normalize any accepted calibration input into a batch-first ``dict[str, ndarray]``.

    Args:
        onnx_model: Loaded ONNX model, used to resolve input names and shapes when the caller
            passes an ``ndarray`` (single-input models) or ``None`` (synthetic fallback).
        calibration_data: One of the forms documented on :func:`score`.
        num_synthetic_samples: Number of synthetic samples to generate when ``calibration_data`` is
            ``None``.

    Returns:
        A tuple ``(calib_dict, source)`` where ``calib_dict`` has each input as a batch-first
        numpy array and ``source`` is either ``CalibrationSource.REAL`` or
        ``CalibrationSource.SYNTHETIC``.
    """
    input_names = get_input_names(onnx_model)
    if calibration_data is None:
        # np.random is used inside gen_random_inputs; reseed here so the fallback is deterministic
        # across invocations on the same model.
        np.random.seed(_SYNTHETIC_SEED)
        samples = [gen_random_inputs(onnx_model) for _ in range(num_synthetic_samples)]
        return _stack_sample_list(samples), CalibrationSource.SYNTHETIC
    if isinstance(calibration_data, str):
        return _load_calibration_from_path(calibration_data, input_names), CalibrationSource.REAL
    if isinstance(calibration_data, np.ndarray):
        assert len(input_names) == 1, (
            "ndarray calibration_data is only valid for single-input models."
        )
        return {input_names[0]: calibration_data}, CalibrationSource.REAL
    if isinstance(calibration_data, dict):
        return {k: np.asarray(v) for k, v in calibration_data.items()}, CalibrationSource.REAL
    # Sequence[dict]
    return _stack_sample_list(list(calibration_data)), CalibrationSource.REAL


def _load_calibration_from_path(path: str, input_names: list[str]) -> dict[str, np.ndarray]:
    """Load real calibration data from ``.npy``, ``.npz``, or a directory of ``.npz`` files.

    Args:
        path: Filesystem location.
        input_names: ONNX input names, used to attach ``.npy`` arrays to the sole input.

    Returns:
        Batch-first ``dict[str, ndarray]``.
    """
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.npz")))
        assert files, f"No .npz files found under directory {path}"
        parts: dict[str, list[np.ndarray]] = {}
        for f in files:
            payload = np.load(f, allow_pickle=False)
            for key in payload.files:
                parts.setdefault(key, []).append(payload[key])
        return {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    if path.endswith(".npz"):
        payload = np.load(path, allow_pickle=False)
        return {key: payload[key] for key in payload.files}
    if path.endswith(".npy"):
        arr = np.load(path, allow_pickle=False)
        assert len(input_names) == 1, (
            f"{path} is a single-tensor .npy but the model has {len(input_names)} inputs."
        )
        return {input_names[0]: arr}
    raise ValueError(f"Unsupported calibration_data path: {path}")


def _stack_sample_list(samples: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate a sequence of single-sample dicts into one batch-first dict."""
    assert samples, "Empty calibration sample sequence."
    keys = list(samples[0].keys())
    return {k: np.concatenate([np.asarray(s[k]) for s in samples], axis=0) for k in keys}


def _num_samples(calib_dict: dict[str, np.ndarray]) -> int:
    """Return the batch-axis length of the first array in ``calib_dict``."""
    first = next(iter(calib_dict.values()))
    return int(first.shape[0])


def _enumerate_op_type_targets(
    onnx_model: onnx.ModelProto, quantizable_ops: set[str]
) -> list[tuple[str, dict]]:
    """Return one probe per op type present in the model and in ``quantizable_ops``.

    Args:
        onnx_model: Loaded model to enumerate.
        quantizable_ops: Whitelist of op types considered quantizable.

    Returns:
        List of ``(op_type, quantize_kwargs)`` pairs where ``quantize_kwargs`` restricts
        :func:`quantize` to that op type only.
    """
    present = {node.op_type for node in onnx_model.graph.node}
    scoped = sorted(present & quantizable_ops)
    return [(op, {"op_types_to_quantize": [op]}) for op in scoped]


def _enumerate_node_targets(
    onnx_model: onnx.ModelProto, quantizable_ops: set[str]
) -> list[tuple[str, dict]]:
    """Return one probe per named quantizable node.

    Args:
        onnx_model: Loaded model to enumerate.
        quantizable_ops: Whitelist of op types considered quantizable.

    Returns:
        List of ``(node_name, quantize_kwargs)`` pairs where ``quantize_kwargs`` restricts
        :func:`quantize` to a regex matching that node only.
    """
    targets: list[tuple[str, dict]] = []
    for node in onnx_model.graph.node:
        if node.op_type not in quantizable_ops or not node.name:
            continue
        regex = f"^{re.escape(node.name)}$"
        targets.append((node.name, {"nodes_to_quantize": [regex]}))
    return targets


def _target_node_names(
    onnx_model: onnx.ModelProto, targets: list[tuple[str, dict]], granularity: str
) -> dict[str, list[str]]:
    """Map each target to the named nodes it covers."""
    if granularity == Granularity.NODE.value:
        return {name: [name] for name, _ in targets}
    by_op: dict[str, list[str]] = {}
    for node in onnx_model.graph.node:
        if node.name:
            by_op.setdefault(node.op_type, []).append(node.name)
    return {op: by_op.get(op, []) for op, _ in targets}


def _calibrate_once(
    max_path: str,
    target_nodes: dict[str, list[str]],
    active_level: int,
    quantize_fn: Callable[[str, str, list[str]], None],
) -> QdqProbeBuilder:
    """Quantize every target in one calibration pass (or reuse ``max_path``) and wrap it."""
    all_nodes = sorted({n for nodes in target_nodes.values() for n in nodes})
    model = None
    if os.path.exists(max_path):
        try:
            model = onnx.load(max_path)
            logger.info(f"Reusing calibrated QDQ graph {max_path}.")
        except Exception as e:
            logger.warning(f"Ignoring unreadable calibrated QDQ graph {max_path} ({type(e).__name__}).")
    if model is None:
        started = time.monotonic()
        with _quiet_sublogs_during_probe(active_level) as (log_level_str, _):
            quantize_fn(max_path, log_level_str, all_nodes)
        model = onnx.load(max_path)
        logger.info(
            f"Calibrated {len(all_nodes)} target node(s) in one pass "
            f"({time.monotonic() - started:.1f}s) -> {max_path}"
        )
    return QdqProbeBuilder(model, all_nodes)


def _remove_onnx(onnx_path: str) -> None:
    """Delete a probe ONNX file and its external-data sidecar if one was written."""
    for path in (onnx_path, f"{onnx_path}_data"):
        if os.path.exists(path):
            os.remove(path)


def _run_inference(
    onnx_path: str, calib_dict: dict[str, np.ndarray], calibration_eps: list[str]
) -> list[np.ndarray]:
    """Run every sample through ORT and stack outputs along the batch axis.

    Args:
        onnx_path: ONNX file to load into an ORT ``InferenceSession``.
        calib_dict: Batch-first input dict.
        calibration_eps: ORT execution providers, same schema as
            :func:`quantize`'s ``calibration_eps``.

    Returns:
        List of numpy arrays, one per graph output, each shaped ``(num_samples, ...)``.
    """
    # ORT's default pool sizes to the host's physical cores and pins threads to them, which
    # fails and oversubscribes inside a cpuset-limited container (~5x slower CPU scoring).
    session = create_inference_session(
        onnx_path, calibration_eps, intra_op_num_threads=len(os.sched_getaffinity(0))
    )
    num_output = len(session.get_outputs())
    num_samples = _num_samples(calib_dict)
    per_output: list[list[np.ndarray]] = [[] for _ in range(num_output)]
    for i in range(num_samples):
        feed = {name: arr[i : i + 1] for name, arr in calib_dict.items()}
        outputs = session.run(None, feed)
        for j, out in enumerate(outputs):
            per_output[j].append(np.asarray(out))
    return [np.concatenate(chunks, axis=0) for chunks in per_output]


def _pair_metric(
    ref_outputs: list[np.ndarray],
    quant_outputs: list[np.ndarray],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
) -> float:
    """Sum the metric across matched graph outputs of the reference and quantized models."""
    return float(sum(metric_fn(ref, quant) for ref, quant in zip(ref_outputs, quant_outputs)))


def _sanitize_filename(name: str) -> str:
    """Turn an arbitrary op/node name into a filesystem-safe token."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:80] or "unnamed"


def _count_qdq_nodes(onnx_path: str) -> int:
    """Return the number of QuantizeLinear + DequantizeLinear nodes in ``onnx_path``.

    Used to distinguish a probe that ran successfully but inserted zero Q/DQ (silently no-op
    because ORT's registry dropped the target op type) from one that inserted real Q/DQ and
    happened to produce zero drift.
    """
    model = onnx.load(onnx_path, load_external_data=False)
    return sum(
        1 for node in model.graph.node if node.op_type in {"QuantizeLinear", "DequantizeLinear"}
    )
