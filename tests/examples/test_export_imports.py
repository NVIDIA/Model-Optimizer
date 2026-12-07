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
    """Bridge preflight stays backend-free, while explicit legacy imports remain available."""
    script = """
        import importlib.abc
        import sys

        blocked = {
            "modelopt.torch.export.unified_export_megatron",
            "modelopt.torch.export.plugins.mcore_common",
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
