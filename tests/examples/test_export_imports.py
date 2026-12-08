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
"""Export imports work without the deprecated Megatron writer."""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest


@pytest.mark.parametrize("legacy", [False, True], ids=["without-native-writer", "legacy-imports"])
def test_export_imports(legacy):
    """Bridge preflight imports no writer, while explicit legacy imports remain available."""
    script = """
        import importlib.abc
        import sys
        from inspect import isroutine
        from types import ModuleType

        blocked = {
            "modelopt.torch.export.unified_export_megatron",
            "modelopt.torch.export.plugins.vllm_fakequant_megatron",
        }
        attempted = []

        class WithoutNativeWriter(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname in blocked:
                    attempted.append(fullname)
                    raise ImportError(f"Deprecated writer is unavailable: {fullname}")

        sys.meta_path.insert(0, WithoutNativeWriter())

        import torch
        import modelopt.torch.export
        from modelopt.torch.export import check_mcore_vllm_fakequant_quantizers
        from modelopt.torch.quantization.config import QuantizerAttributeConfig
        from modelopt.torch.quantization.nn import TensorQuantizer

        export = modelopt.torch.export
        declared_modules = {
            name: value
            for name in export.__all__
            if isinstance(value := vars(export).get(name), ModuleType)
        }
        assert "quantized_weight_export" in declared_modules
        assert all(
            module.__name__.startswith(export.__name__ + ".")
            for module in declared_modules.values()
        ), declared_modules
        from modelopt.torch.export.registry import ExportHandler
        foreign_apis = {
            name: value
            for name in export.__all__
            if (isroutine(value := vars(export).get(name)) or isinstance(value, type))
            and not getattr(value, "__module__", "").startswith("modelopt.")
        }
        assert not foreign_apis, foreign_apis
        assert "ExportHandler" in export.__all__
        assert export.ExportHandler is ExportHandler
        from modelopt.torch.utils.plugins.hf_checkpoint_utils import copy_non_model_files
        assert export.copy_non_model_files is copy_non_model_files
        assert "copy_non_model_files" in export.__all__
        assert "QUANTIZATION_IQ2_XXS" in export.__all__
        assert export.QUANTIZATION_IQ2_XXS == "iq2_xxs"
        assert {
            "export_mcore_gpt_to_hf",
            "export_mcore_gpt_to_hf_vllm_fq",
            "import_mcore_gpt_from_hf",
        } <= set(export.__all__)
        # Incidental aliases remain available to explicit imports, outside the declared API.
        from modelopt.torch.export import torch as exported_torch, save_file as exported_save_file
        from safetensors.torch import save_file
        assert exported_torch is torch
        assert exported_save_file is save_file

        model = torch.nn.Linear(2, 2, bias=False)
        model.weight_quantizer = TensorQuantizer()
        check_mcore_vllm_fakequant_quantizers(model)
        model.input_quantizer = TensorQuantizer(QuantizerAttributeConfig(fake_quant=False))
        try:
            check_mcore_vllm_fakequant_quantizers(model)
        except ValueError:
            pass
        else:
            raise AssertionError("Real activation quantization must fail fake-quant preflight")
        assert not model.input_quantizer.fake_quant
        assert not attempted, attempted
        assert not (blocked & sys.modules.keys())
    """
    if legacy:
        script = """
            from modelopt.torch.export import (
                export_mcore_gpt_to_hf,
                export_mcore_gpt_to_hf_vllm_fq,
                import_mcore_gpt_from_hf,
            )
            from modelopt.torch.export.plugins import (
                export_mcore_gpt_to_hf_vllm_fq as plugin_fake_export,
            )

            assert callable(export_mcore_gpt_to_hf)
            assert callable(import_mcore_gpt_from_hf)
            assert callable(export_mcore_gpt_to_hf_vllm_fq)
            assert plugin_fake_export is export_mcore_gpt_to_hf_vllm_fq
        """
    result = subprocess.run(
        [sys.executable, "-c", dedent(script)],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
