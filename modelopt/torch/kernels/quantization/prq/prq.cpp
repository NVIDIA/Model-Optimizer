/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <torch/extension.h>

#include <optional>

at::Tensor prq_fake_quant_exhaustive(at::Tensor x, int64_t block_size, at::Tensor values,
                                     double dmax, at::Tensor global_amax, bool sign_scale,
                                     std::optional<at::Tensor> rows_out,
                                     std::optional<at::Tensor> scales_out);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("fake_quant_exhaustive", &prq_fake_quant_exhaustive,
             "Quantize-dequantize contiguous x (float32/float16/bfloat16, CUDA) to its nearest "
             "codewords of values [entries, 4|8|16], whose largest magnitude is dmax, over "
             "consecutive blocks of block_size elements. Each block's E4M3 scale comes from its "
             "amax on the grid anchored at global_amax (a one-element float32 tensor on x's "
             "device) and is refit after the search. sign_scale also tries the negated scale per "
             "block. rows_out (int32, one per vector) and scales_out (float32, one per block), if "
             "given, receive each vector's chosen row of values and each block's signed decode "
             "scale.",
             py::arg("x"), py::arg("block_size"), py::arg("values"), py::arg("dmax"),
             py::arg("global_amax"), py::arg("sign_scale"), py::arg("rows_out") = py::none(),
             py::arg("scales_out") = py::none());
}
