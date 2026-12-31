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

"""Load deployment cases and resolve explicit run overrides without importing engines."""

import copy
import json
import re
from pathlib import Path

import yaml
from packaging.version import InvalidVersion, Version

__all__ = [
    "BACKENDS",
    "IMAGE_PIPELINE_CLASSES",
    "RESERVED_ENGINE_FIELDS",
    "VIDEO_PIPELINE_CLASSES",
    "VISUAL_QUANT_ALGOS",
    "engine_tp_kwargs",
    "engine_version_meets_minimum",
    "load_deploy_cases",
    "load_deploy_config",
    "reserved_engine_fields",
    "resolve_deploy_config",
]

BACKENDS = ("vllm", "sglang", "trtllm")
IMAGE_PIPELINE_CLASSES = frozenset({"QwenImagePipeline"})
VIDEO_PIPELINE_CLASSES = frozenset({"MiniMaxH3ModularPipeline", "WanPipeline"})
VISUAL_QUANT_ALGOS = frozenset({"NVFP4", "FP8"})
_VISUAL_TASKS = frozenset({"image-generation", "video-generation"})
_PARAMETER_MAPS = {"engine_kwargs", "sampling_kwargs", "chat_kwargs"}
_BACKEND_FIELDS = _PARAMETER_MAPS | {"mini_sm", "sm_family", "sm_versions", "engine_version"}
_CASE_FIELDS = {
    "model_id",
    "tensor_parallel_size",
    "mini_sm",
    "base_model",
    "draft_revision",
    "input_config",
    "require_speculation",
    "task",
    "revision",
    "pipeline_class",
    "quant_algo",
    "backends",
}
RESERVED_ENGINE_FIELDS = frozenset({"model", "model_path", "tensor_parallel_size", "tp_size"})


class _LocatedYAMLError(yaml.YAMLError):
    def __init__(self, reason, node):
        super().__init__(reason)
        self.problem_mark = node.start_mark


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_object(self, node, deep=False):
        try:
            return super().construct_object(node, deep=deep)
        except (ValueError, TypeError, LookupError, ArithmeticError, AttributeError):
            # PyYAML's native scalar constructors can echo the value, e.g. invalid !!int.
            raise _LocatedYAMLError("invalid YAML value", node) from None

    def flatten_mapping(self, node):
        # Aliases can revisit a node whose inherited keys have already been flattened.
        if getattr(node, "_modelopt_flattened", False):
            return
        # PyYAML also flattens inline merge sources without calling construct_mapping on them.
        merges = [key for key, _ in node.value if key.tag == "tag:yaml.org,2002:merge"]
        if len(merges) > 1:
            raise _LocatedYAMLError("Duplicate YAML merge key", merges[1])
        keys = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=False)
            try:
                if key in keys:
                    raise _LocatedYAMLError("Duplicate YAML key", key_node)
                keys.add(key)
            except TypeError:
                raise _LocatedYAMLError("Invalid YAML key", key_node) from None
        super().flatten_mapping(node)
        node._modelopt_flattened = True


def _mapping(value, name, allowed=None):
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a mapping with string keys")
    if allowed is not None and (unknown := value.keys() - allowed):
        raise ValueError(f"Unknown {name} field(s): {sorted(unknown)}")
    return value


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _read_yaml(path):
    try:
        with Path(path).open(encoding="utf-8") as source:
            data = yaml.load(source, Loader=_UniqueKeyLoader)
    except (yaml.YAMLError, ValueError) as exc:
        reason = str(exc) if isinstance(exc, _LocatedYAMLError) else "invalid YAML"
        mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ValueError(f"{path}: {reason}{where}") from None
    return _mapping(data, str(path))


def reserved_engine_fields(values):
    """Reserved engine option names present in a mapping."""
    return sorted(RESERVED_ENGINE_FIELDS & values.keys())


def _parameter_maps(config, name):
    for field in sorted(_PARAMETER_MAPS & config.keys()):
        values = _mapping(config[field], f"{name}.{field}")
        if field == "engine_kwargs" and (reserved := reserved_engine_fields(values)):
            raise ValueError(f"Set model_id/tensor_parallel_size outside engine_kwargs: {reserved}")
        try:
            json.dumps(values, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}.{field} must contain JSON-compatible values") from exc


def load_deploy_config(path=None):
    """Read optional run/backend overrides; nested engine fields replace whole fields."""
    config = _read_yaml(path) if path is not None else {}
    _mapping(config, "deploy config", {"run", "backends"})
    run = _mapping(config.get("run", {}), "run", {"backend", "tensor_parallel_size"})
    if "backend" in run and run["backend"] not in BACKENDS:
        raise ValueError(f"run.backend must be one of {BACKENDS}")
    if "tensor_parallel_size" in run:
        _positive_int(run["tensor_parallel_size"], "run.tensor_parallel_size")
    backends = _mapping(config.get("backends", {}), "backends", set(BACKENDS))
    for backend, values in backends.items():
        _mapping(values, f"backends.{backend}", _PARAMETER_MAPS)
        _parameter_maps(values, f"backends.{backend}")
    return {"run": run, "backends": backends}


def _collect_case_paths(directory, template_file):
    paths = sorted(
        path
        for path in directory.rglob("*")
        if path != template_file and path.suffix in {".yaml", ".yml"} and path.is_file()
    )
    for path in paths:
        if path.stem.lower() == "templates":
            raise ValueError(f"Deployment templates must live in {template_file}, not {path}")
    if not paths:
        raise ValueError(f"No deployment YAML files in {directory}")
    return paths


def _register_case_groups(groups, sources, file_groups, path):
    for group, cases in file_groups.items():
        for case in cases:
            for backend in case["backends"]:
                identity = (group, case["model_id"], backend)
                if identity in sources:
                    raise ValueError(
                        f"Duplicate deployment case {identity} in {sources[identity]} and {path}"
                    )
                sources[identity] = path
        groups.setdefault(group, []).extend(cases)


def load_deploy_cases(directory):
    """Load checkpoint files in path order and reject duplicate group/model/backend cases."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Deployment case directory does not exist: {directory}")
    template_file = directory / "templates.yaml"
    templates = _load_templates(template_file) if template_file.is_file() else {}
    groups, sources = {}, {}
    for path in _collect_case_paths(directory, template_file):
        try:
            file_groups = _load_case_file(path, templates)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        _register_case_groups(groups, sources, file_groups, path)
    return groups


def _load_templates(path):
    templates = _mapping(_read_yaml(path), str(path), set(BACKENDS))
    for backend, recipes in templates.items():
        for name, recipe in _mapping(recipes, f"{path}: {backend}").items():
            location = f"{path}: {backend}.{name}"
            _mapping(recipe, location, {"engine_kwargs", "sampling_kwargs"})
            _parameter_maps(recipe, location)
    return templates


def _check_nested_override(default_map, override_map, location, *, require_all_keys=False):
    """Enforce full key coverage on nested mapping overrides while allowing sparse top-level maps."""
    if require_all_keys and (missing := sorted(default_map.keys() - override_map.keys(), key=str)):
        raise ValueError(
            f"{location}: nested template override replaces the whole mapping; "
            f"missing keys: {missing}. Copy the complete nested block or remove "
            "the template for a whole replacement."
        )
    for key, default_value in default_map.items():
        if isinstance(default_value, dict) and isinstance(override_map.get(key), dict):
            _check_nested_override(
                default_value, override_map[key], f"{location}.{key}", require_all_keys=True
            )


def _validate_speculation(case, model):
    if "require_speculation" not in case:
        return
    if type(case["require_speculation"]) is not bool:
        raise ValueError(f"{model}.require_speculation must be a boolean")
    if case["require_speculation"] and not case.get("base_model"):
        raise ValueError(f"{model}: speculative execution requires base_model")


def _validate_input_config(case, model, path):
    if "input_config" not in case:
        return
    inputs = _mapping(case["input_config"], f"{model}.input_config", {"prompt", "image"})
    for field in ("prompt", *inputs):
        if not isinstance(inputs.get(field), str) or not inputs[field]:
            raise ValueError(f"{model}.input_config.{field} must be a nonempty string")
    if "image" in inputs:
        image = (path.parent / inputs["image"]).resolve()
        if not image.is_file():
            raise ValueError(f"{model}: input image does not exist: {image}")
        inputs["image"] = str(image)


def _validate_case(case, group, path):
    _mapping(case, group, _CASE_FIELDS)
    model = case.get("model_id")
    if not isinstance(model, str) or not model:
        raise ValueError(f"{group}: model_id must be a nonempty string")
    _positive_int(case.get("tensor_parallel_size", 1), f"{model}.tensor_parallel_size")
    if "mini_sm" in case:
        _positive_int(case["mini_sm"], f"{model}.mini_sm")
    if "base_model" in case and not isinstance(case["base_model"], str):
        raise ValueError(f"{model}.base_model must be a string")
    if "draft_revision" in case:
        if not case.get("base_model"):
            raise ValueError(f"{model}: draft_revision requires base_model")
        if not isinstance(case["draft_revision"], str) or not re.fullmatch(
            r"[0-9a-f]{40}", case["draft_revision"]
        ):
            raise ValueError(f"{model}: draft_revision must be a complete 40-char HF revision")
    if "task" in case and case["task"] not in _VISUAL_TASKS:
        raise ValueError(f"{model}: task must be one of {sorted(_VISUAL_TASKS)} when specified")
    _validate_speculation(case, model)
    _validate_input_config(case, model, path)
    backends = _mapping(case.get("backends"), f"{model}.backends", set(BACKENDS))
    if not backends:
        raise ValueError(f"{model}.backends must not be empty")
    return model


def _validate_image_case(case, model):
    task = case["task"]
    allowed_pipelines = (
        IMAGE_PIPELINE_CLASSES if task == "image-generation" else VIDEO_PIPELINE_CLASSES
    )
    allowed_backends = {"trtllm", "sglang"} if task == "image-generation" else {"trtllm"}
    if not isinstance(case.get("revision"), str) or not re.fullmatch(
        r"[0-9a-f]{40}", case["revision"]
    ):
        raise ValueError(f"{model}: {task} deployment requires a complete HF revision")
    pipeline = case.get("pipeline_class")
    if not isinstance(pipeline, str) or pipeline not in allowed_pipelines:
        raise ValueError(
            f"{model}: {task} deployment requires pipeline_class in {sorted(allowed_pipelines)}"
        )
    quant_algo = case.get("quant_algo", "NVFP4")
    if not isinstance(quant_algo, str) or quant_algo not in VISUAL_QUANT_ALGOS:
        raise ValueError(
            f"{model}: {task} deployment requires quant_algo in {sorted(VISUAL_QUANT_ALGOS)}"
        )
    if {"base_model", "draft_revision", "require_speculation"} & case.keys():
        raise ValueError(f"{model}: {task} deployment does not accept a draft model")
    if set(case["backends"]) - allowed_backends:
        raise ValueError(
            f"{model}: {task} deployment requires backend in {sorted(allowed_backends)}"
        )
    if not case.get("input_config", {}).get("prompt") or "image" in case["input_config"]:
        raise ValueError(f"{model}: {task} requires a text prompt")


def _reject_image_only_fields(case, model):
    if {"revision", "pipeline_class", "quant_algo"} & case.keys():
        raise ValueError(
            f"{model}: revision/pipeline_class/quant_algo require task in {sorted(_VISUAL_TASKS)}"
        )


def _validate_backend(values, model, backend, *, is_image):
    if is_image and (not values.get("engine_version") or "sm_family" in values):
        raise ValueError(
            f"{model}.{backend}: image/video deployment requires engine_version; "
            "use sm_versions for candidate GPUs"
        )
    if "engine_version" in values and (
        not is_image
        or not isinstance(values["engine_version"], str)
        or not values["engine_version"]
    ):
        raise ValueError(f"{model}.{backend}: engine_version requires an image/video case")
    for field in ("mini_sm", "sm_family"):
        if field in values:
            _positive_int(values[field], f"{model}.{backend}.{field}")
    if "sm_versions" in values:
        versions = values["sm_versions"]
        if not isinstance(versions, list) or not versions:
            raise ValueError(f"{model}.{backend}.sm_versions must be a nonempty list")
        for version in versions:
            _positive_int(version, f"{model}.{backend}.sm_versions")


def _expand_backends(case, model, templates, *, is_image):
    backends = case["backends"]
    for backend, values in backends.items():
        _mapping(values, f"{model}.{backend}", _BACKEND_FIELDS | {"template"})
        _parameter_maps(values, f"{model}.{backend}")
        if "template" in values:
            values = values.copy()
            name = values.pop("template")
            choices = templates.get(backend, {})
            if not isinstance(name, str) or name not in choices:
                raise ValueError(
                    f"{model}.{backend}: unknown template; available: {sorted(choices)}"
                )
            for field, defaults in choices[name].items():
                overrides = values.get(field, {})
                _check_nested_override(defaults, overrides, f"{model}.{backend}.{field}")
                values[field] = {**copy.deepcopy(defaults), **overrides}
            backends[backend] = values
        _validate_backend(values, model, backend, is_image=is_image)


def _load_case(case, group, path, templates):
    model = _validate_case(case, group, path)
    is_visual = case.get("task") in _VISUAL_TASKS
    if is_visual:
        _validate_image_case(case, model)
    else:
        _reject_image_only_fields(case, model)
    _expand_backends(case, model, templates, is_image=is_visual)


def _load_case_file(path, templates):
    groups = _read_yaml(path)
    if not groups:
        raise ValueError("Deployment case file must not be empty")
    for group, cases in groups.items():
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"{group} must contain a nonempty case list")
        for case in cases:
            _load_case(case, group, path, templates)
    return groups


def resolve_deploy_config(case, backend, overrides, *, tensor_parallel_size=None):
    """Resolve case defaults, YAML overrides, then explicit CLI TP into constructor args."""
    params = {key: copy.deepcopy(value) for key, value in case.items() if key != "backends"}
    params.update(copy.deepcopy(case["backends"][backend]))
    params["backend"] = backend
    for field in _PARAMETER_MAPS:
        params[field] = {
            **params.get(field, {}),
            **copy.deepcopy(overrides["backends"].get(backend, {}).get(field, {})),
        }
    tp = overrides["run"].get("tensor_parallel_size", params.get("tensor_parallel_size", 1))
    if tensor_parallel_size is not None:
        tp = tensor_parallel_size
    params["tensor_parallel_size"] = _positive_int(tp, "tensor_parallel_size")
    return params


def engine_tp_kwargs(backend, tensor_parallel_size):
    """Map the common run TP to the selected engine's constructor argument."""
    if backend not in BACKENDS:
        raise ValueError(f"Unknown deployment backend: {backend}")
    return {"tp_size" if backend == "sglang" else "tensor_parallel_size": tensor_parallel_size}


def engine_version_meets_minimum(
    installed_raw: str, minimum_raw: str, *, allow_unparseable: bool = False
) -> bool:
    """Return whether ``installed_raw`` satisfies ``>= minimum_raw``, allowing matching dev builds."""
    try:
        installed = Version(installed_raw)
    except (InvalidVersion, TypeError):
        if allow_unparseable:
            return True
        raise
    minimum = Version(minimum_raw)
    same_or_newer_dev = (
        installed.is_devrelease
        and installed.epoch == minimum.epoch
        and installed.release == minimum.release
        and (minimum.pre is None or (installed.pre is not None and installed.pre >= minimum.pre))
    )
    return installed >= minimum or same_or_newer_dev
