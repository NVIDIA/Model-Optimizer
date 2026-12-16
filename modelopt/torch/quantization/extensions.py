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

"""Module to load C++ / CUDA extensions."""

from pathlib import Path

from modelopt.torch.utils import load_cpp_extension

__all__ = [
    "get_cuda_ext",
    "get_cuda_ext_fp8",
    "get_cuda_ext_ggml",
    "get_cuda_ext_mx",
    "get_cuda_ext_prq",
    "precompile",
]

path = Path(__file__).parent
kernels_gemm = path.parent / "kernels" / "quantization" / "gemm"
kernels_ggml = path.parent / "kernels" / "quantization" / "ggml"
kernels_prq = path.parent / "kernels" / "quantization" / "prq"


def get_cuda_ext(raise_if_failed: bool = False):
    """Returns the cuda extension for tensor_quant."""
    if not hasattr(get_cuda_ext, "extension"):
        get_cuda_ext.extension = load_cpp_extension(  # type:ignore[attr-defined]
            name="modelopt_cuda_ext",
            sources=[kernels_gemm / "tensor_quant.cpp", kernels_gemm / "tensor_quant_gpu.cu"],
            cuda_version_specifiers=">=11",
            raise_if_failed=raise_if_failed,
        )
    return get_cuda_ext.extension  # type:ignore[attr-defined]


def get_cuda_ext_fp8(raise_if_failed: bool = False):
    """Returns the cuda extension for tensor_quant_fp8."""
    if not hasattr(get_cuda_ext_fp8, "extension"):
        get_cuda_ext_fp8.extension = load_cpp_extension(  # type:ignore[attr-defined]
            name="modelopt_cuda_ext_fp8",
            sources=[kernels_gemm / "tensor_quant_gpu_fp8.cu"],
            cuda_version_specifiers=">=11.8",
            fail_msg=(
                "CUDA extension for FP8 quantization could not be built and loaded, FP8 simulated"
                " quantization will not be available."
            ),
            raise_if_failed=raise_if_failed,
        )
    return get_cuda_ext_fp8.extension  # type:ignore[attr-defined]


def get_cuda_ext_mx(raise_if_failed: bool = False):
    """Returns the cuda extension for tensor_quant_mx."""
    if not hasattr(get_cuda_ext_mx, "extension"):
        get_cuda_ext_mx.extension = load_cpp_extension(  # type:ignore[attr-defined]
            name="modelopt_cuda_ext_mx",
            sources=[
                kernels_gemm / "tensor_quant_mx.cu",
            ],
            cuda_version_specifiers=">=11.8",
            fail_msg=(
                "CUDA extension for MX quantization could not be built and loaded, MX simulated"
                " quantization will not be available."
            ),
            extra_cuda_cflags=["--use_fast_math"],
            raise_if_failed=raise_if_failed,
        )
    return get_cuda_ext_mx.extension  # type:ignore[attr-defined]


def get_cuda_ext_prq(raise_if_failed: bool = False):
    """Return the PRQ fake-quantization extension.

    It exposes ``fake_quant_exhaustive(x, block_size, values, dmax, global_amax, sign_scale)``,
    which rounds exactly as :mod:`modelopt.torch.quantization.prq.reference` does, so their
    outputs are bit-identical.
    """
    if not hasattr(get_cuda_ext_prq, "extension") or (
        raise_if_failed and get_cuda_ext_prq.extension is None
    ):
        get_cuda_ext_prq.extension = load_cpp_extension(  # type:ignore[attr-defined]
            name="modelopt_cuda_ext_prq",
            sources=[kernels_prq / "prq.cpp", kernels_prq / "prq.cu"],
            cuda_version_specifiers=">=11.8",
            fail_msg="PRQ CUDA extension is unavailable; PRQ fake quantization needs it on CUDA.",
            # No fast math or FMA contraction: every rounding then matches the reference.
            extra_cuda_cflags=["-O3", "--fmad=false"],
            raise_if_failed=raise_if_failed,
        )
    return get_cuda_ext_prq.extension  # type:ignore[attr-defined]


def get_cuda_ext_ggml(raise_if_failed: bool = False):
    """Return the GGML-compatible packing extension, exposing one packer per format.

    The formats share their packing helpers, CUDA version requirement, and build flags, so they
    build as a single extension:
    ``iq1_s_pack(input, grid, scales, importance=None, choices=None, every_choice=False)``, the
    same for ``iq1_m_pack``, ``iq2_xs_pack``, ``iq2_xxs_pack`` and ``iq2_s_pack``, and
    ``q8_0_pack(input)``. Each IQ format also has ``<format>_unpack(payload, grid, dtype)``, and
    ``search_choices(errors, hessian, groups, sweeps)`` runs the local-Hessian choice search, and
    ``fit_scales(input, importance, group, top, levels, magnitudes)`` derives the IQ super-block
    scales.

    The packers are the building blocks of the Python encoders (``quantize_iq1_s`` and the like),
    which are the entry points. They check shapes, dtypes and devices; the encoders check that
    ``scales`` and ``importance`` are finite and non-negative, so a direct caller must too.
    """
    if not hasattr(get_cuda_ext_ggml, "extension") or (
        raise_if_failed and get_cuda_ext_ggml.extension is None
    ):
        get_cuda_ext_ggml.extension = load_cpp_extension(  # type:ignore[attr-defined]
            name="modelopt_cuda_ext_ggml",
            sources=[
                kernels_ggml / "ggml.cpp",
                kernels_ggml / "iq1_s.cu",
                kernels_ggml / "iq2_xs.cu",
                kernels_ggml / "iq2_xxs.cu",
                kernels_ggml / "iq2_s.cu",
                kernels_ggml / "iq1_m.cu",
                kernels_ggml / "q8_0.cu",
                kernels_ggml / "choice_search.cu",
                kernels_ggml / "scale_fit.cu",
            ],
            cuda_version_specifiers=">=11.8",
            fail_msg="GGML IQ CUDA packing extension is unavailable.",
            extra_cuda_cflags=["-O3"],
            raise_if_failed=raise_if_failed,
        )
    return get_cuda_ext_ggml.extension  # type:ignore[attr-defined]


def __getattr__(name):
    if name == "cuda_ext":
        return get_cuda_ext()
    elif name == "cuda_ext_fp8":
        return get_cuda_ext_fp8()
    elif name == "cuda_ext_mx":
        return get_cuda_ext_mx()
    elif name == "cuda_ext_ggml":
        return get_cuda_ext_ggml()
    else:
        raise AttributeError(f"module {__name__} has no attribute {name}")


def precompile():
    """Precompile the CUDA extensions."""
    print(get_cuda_ext())
    print(get_cuda_ext_fp8())
    print(get_cuda_ext_mx())
    print(get_cuda_ext_ggml())
    print(get_cuda_ext_prq())
