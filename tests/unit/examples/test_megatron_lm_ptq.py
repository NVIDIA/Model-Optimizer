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


import importlib.util
from pathlib import Path

import pytest

from modelopt.recipe.presets import resolve_ptq_config

_SCRIPT = Path(__file__).resolve().parents[3] / "examples" / "megatron_lm" / "quantize.py"
_SPEC = importlib.util.spec_from_file_location("native_megatron_ptq", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
ptq = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ptq)


def test_native_ptq_help_does_not_need_megatron(capsys):
    with pytest.raises(SystemExit) as error:
        ptq.get_args(["--help"])
    assert error.value.code == 0
    assert "--megatron_checkpoint" in capsys.readouterr().out


def test_native_ptq_recipe_controls_quantization():
    recipe = "general/ptq/fp8_default-kv_fp8"
    expected = resolve_ptq_config(recipe, None)
    assert expected["algorithm"] == "max"
    assert resolve_ptq_config(recipe, "INT8_DEFAULT_CFG", weight_only=True) == expected
    assert (
        resolve_ptq_config(None, "INT8_DEFAULT_CFG", weight_only=True)["quant_cfg"]
        != (resolve_ptq_config(None, "INT8_DEFAULT_CFG")["quant_cfg"])
    )
