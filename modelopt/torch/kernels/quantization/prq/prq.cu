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

// PRQ fake quantization: nearest-codeword search over a PRQ codebook with per-block E4M3 scales.
//
// TPV threads per vector, each holding VS / TPV of its elements at stride TPV: a thread sums its
// squared errors in the order the upper levels of a warp-shuffle butterfly over VS lanes would,
// and the last log2(TPV) levels are shuffles, so every sum matches the reference's. The threads
// of a block reduce block statistics through shared memory in element order. Each block's scale
// comes from its amax and is refit to the chosen codewords afterwards. With SIGN, each block also
// tries the negated scale and keeps the lower-error sign. With ENCODE, each vector's chosen
// codebook row and each block's signed decode scale are also written out, so an exporter can
// store seeds and scales instead of values. The extension is built without fast math
// or FMA contraction, so its codeword choices are bit-identical to the PyTorch reference in
// modelopt/torch/quantization/prq/reference.py. Weights must be finite.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cfloat>
#include <optional>

namespace {

constexpr int kCta = 256;
constexpr int kSmemFloats = 12288; // 48 KB, the default dynamic shared memory limit
constexpr float kE4M3Max = 448.0f;

__device__ __forceinline__ float tofloat(float x) { return x; }
__device__ __forceinline__ float tofloat(__half x) { return __half2float(x); }
__device__ __forceinline__ float tofloat(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ void fromfloat(float *out, float x) { *out = x; }
__device__ __forceinline__ void fromfloat(__half *out, float x) { *out = __float2half_rn(x); }
__device__ __forceinline__ void fromfloat(__nv_bfloat16 *out, float x) {
  *out = __float2bfloat16_rn(x);
}

// Absolute maximum of the block holding this thread's elements: the n consecutive threads that
// hold the block, each with the amax of its own elements.
__device__ __forceinline__ float block_amax(const float thread_amax, const int n, float *smem) {
  smem[threadIdx.x] = thread_amax;
  __syncthreads();
  float max = thread_amax;
  const int first = n * (threadIdx.x / n);
  for (int i = 0; i < n; i++) {
    const float y = smem[first + i];
    max = max > y ? max : y;
  }
  __syncthreads();
  return max;
}

// Squared error of the block holding this thread's elements, summed left to right over its
// block_size elements. The thread holds elements lane + TPV * j of its vector.
template <int EPT, int TPV>
__device__ __forceinline__ float block_sse(const float (&x)[EPT], const float (&y)[EPT],
                                           const int block_size, float *smem) {
  constexpr int VS = EPT * TPV;
  const int vector_start = (threadIdx.x / TPV) * VS, lane = threadIdx.x % TPV;
#pragma unroll
  for (int j = 0; j < EPT; j++)
    smem[vector_start + lane + TPV * j] = (y[j] - x[j]) * (y[j] - x[j]);
  __syncthreads();
  float sum = 0;
  const int first = block_size * (vector_start / block_size);
  for (int i = 0; i < block_size; i++)
    sum += smem[first + i];
  __syncthreads();
  return sum;
}

// The float32 per-tensor scale of the two-level grid: an E4M3 code e decodes to e * it, as the
// exported checkpoint's weight_scale * weight_scale_2 does.
__device__ __forceinline__ float grid_scale(const double two_level) {
  return static_cast<float>(1.0 / two_level);
}

// Decode scale amax / dmax, rounded to E4M3 on the two-level grid anchored at global_amax.
__device__ __forceinline__ float e4m3_scale(const float global_amax, const float amax,
                                            const float dmax) {
  // A zero scale makes an all-zero block decode to zeros whichever codeword it picks.
  if (amax == 0)
    return 0.f;
  if (isinf(amax) || isnan(amax))
    return 1.f;
  if (global_amax == 0 || isinf(global_amax) || isnan(global_amax))
    return 1.f;
  float scale = amax / dmax;
  const double two_level = static_cast<double>(kE4M3Max * (dmax / global_amax));
  scale = static_cast<float>(scale * two_level);
  scale = static_cast<float>(static_cast<__nv_fp8_e4m3>(scale));
  return scale * grid_scale(two_level);
}

__device__ __forceinline__ float e4m3_grid(const int encoding) {
  const int exponent = encoding >> 3;
  const int mantissa = encoding & 7;
  return exponent == 0 ? ldexpf(static_cast<float>(mantissa), -9)
                       : ldexpf(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
}

// Refit the scale so the chosen codewords reproduce the block amax: the largest E4M3 grid scale
// not above x_amax / q_amax, clamped to the grid, keeping the sign of previous_scale.
__device__ __forceinline__ float refit_amax_scale(const float x_amax, const float q_amax,
                                                  const float previous_scale,
                                                  const float global_amax, const float dmax) {
  // A zero scale (an all-zero block, or one too small for the E4M3 grid) stays zero.
  if (previous_scale == 0.0f)
    return previous_scale;
  if (!(x_amax > 0.0f) || !(q_amax > 0.0f) || !isfinite(x_amax) || !isfinite(q_amax))
    return previous_scale;
  const float fitted = x_amax / q_amax;
  if (!(fitted > 0.0f) || !isfinite(fitted))
    return previous_scale;
  if (!(global_amax > 0.0f) || !isfinite(global_amax))
    return previous_scale;
  const double two_level = static_cast<double>(kE4M3Max * (dmax / global_amax));
  if (!(two_level > 0.0) || !isfinite(two_level))
    return previous_scale;
  const float grid = grid_scale(two_level);
  int lower = 1, upper = 126;
  while (lower < upper) {
    const int encoding = (lower + upper + 1) / 2;
    const float candidate = e4m3_grid(encoding) * grid;
    if (candidate <= fitted)
      lower = encoding;
    else
      upper = encoding - 1;
  }
  return copysignf(e4m3_grid(lower) * grid, previous_scale);
}

// Exponent of a positive finite amax, clamped so that 2^-shift stays a normal float; 0 otherwise.
__device__ __forceinline__ int pow2_shift(const float amax) {
  if (!(amax > 0.0f) || !isfinite(amax))
    return 0;
  return max(-126, min(126, ilogbf(amax)));
}

// The sum a shuffle-xor butterfly over VS = EPT * TPV lanes leaves in every lane: at each level,
// element i adds element i ^ off. Levels off >= TPV pair elements this thread holds (lane + TPV *
// j); the rest are shuffles across the TPV threads of the vector. Floating-point addition
// commutes, so every lane, and every thread of the vector, ends with the same value.
template <int EPT, int TPV> __device__ __forceinline__ float butterfly_sum(float (&v)[EPT]) {
#pragma unroll
  for (int off = EPT / 2; off > 0; off >>= 1) {
#pragma unroll
    for (int j = 0; j < off; j++)
      v[j] = v[j] + v[j + off];
  }
  float sum = v[0];
#pragma unroll
  for (int off = TPV / 2; off > 0; off >>= 1)
    sum += __shfl_xor_sync(0xffffffff, sum, off);
  return sum;
}

// Threads per vector: enough elements per thread to skip most shuffles, few enough to stay in
// registers.
__host__ __device__ constexpr int threads_per_vector(const int vs) { return vs == 16 ? 2 : 1; }

// Exhaustive search over all codewords, staged through shared memory in tiles.
template <typename T, int VS, bool SIGN, bool ENCODE>
__global__ void prq_exhaustive_kernel(T *dst, const T *src, const int64_t num_vectors,
                                      const int block_size, const int num_entries,
                                      const float *__restrict__ values,
                                      const float *__restrict__ global_amax_ptr, const float dmax,
                                      const int tile_size, int32_t *rows_out, float *scales_out) {
  constexpr int TPV = threads_per_vector(VS), EPT = VS / TPV;
  // Read on the device so that callers need no device-to-host copy of the amax. Search on x
  // scaled by the power of two that brings the global amax to [1, 2): the scaling is exact, so
  // codeword choices are unchanged, but squared errors and the two-level scale cannot underflow
  // or overflow for tiny or huge weights.
  const float raw_global_amax = *global_amax_ptr;
  const int shift = pow2_shift(raw_global_amax);
  const float global_amax = ldexpf(raw_global_amax, -shift);
  const int64_t vec = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPV;
  const int lane = threadIdx.x % TPV;
  extern __shared__ float smem[];
  float *smem_tile = smem + blockDim.x * EPT;
  const int threads_per_block = block_size / EPT;

  const bool active = vec < num_vectors;
  float x[EPT];
  float x_amax = 0.0f;
#pragma unroll
  for (int j = 0; j < EPT; j++) {
    x[j] = active ? ldexpf(tofloat(src[vec * VS + lane + TPV * j]), -shift) : 0.0f;
    x_amax = x_amax > fabsf(x[j]) ? x_amax : fabsf(x[j]);
  }

  const float amax = block_amax(x_amax, threads_per_block, smem);
  const float ds_pos = e4m3_scale(global_amax, amax, dmax);

  float mm_pos = FLT_MAX, mm_neg = FLT_MAX;
  int ib_pos = 0, ib_neg = 0;
  for (int tile_start = 0; tile_start < num_entries; tile_start += tile_size) {
    const int tile_count = min(tile_size, num_entries - tile_start);
    for (int j = threadIdx.x; j < tile_count * VS; j += blockDim.x)
      smem_tile[j] = values[tile_start * VS + j];
    __syncthreads();

    for (int i = 0; i < tile_count; i++) {
      float e_pos[EPT], e_neg[EPT];
#pragma unroll
      for (int j = 0; j < EPT; j++) {
        const float xq = smem_tile[i * VS + lane + TPV * j] * ds_pos;
        e_pos[j] = (xq - x[j]) * (xq - x[j]);
        // The negated scale's codeword is -xq exactly, and -xq - x is -(xq + x) exactly.
        if constexpr (SIGN)
          e_neg[j] = (xq + x[j]) * (xq + x[j]);
      }
      const float s_pos = butterfly_sum<EPT, TPV>(e_pos);
      if (s_pos < mm_pos) {
        mm_pos = s_pos;
        ib_pos = tile_start + i;
      }
      if constexpr (SIGN) {
        const float s_neg = butterfly_sum<EPT, TPV>(e_neg);
        if (s_neg < mm_neg) {
          mm_neg = s_neg;
          ib_neg = tile_start + i;
        }
      }
    }
    __syncthreads();
  }

  // The chosen codewords, unscaled (zero if every error was inf/NaN); the refit scale is applied
  // on output.
  float xb_pos[EPT], xb_neg[EPT], y[EPT];
#pragma unroll
  for (int j = 0; j < EPT; j++) {
    xb_pos[j] = mm_pos < FLT_MAX ? values[ib_pos * VS + lane + TPV * j] : 0.0f;
    xb_neg[j] = mm_neg < FLT_MAX ? -values[ib_neg * VS + lane + TPV * j] : 0.0f;
  }
  bool use_neg = false;
  if constexpr (SIGN) {
#pragma unroll
    for (int j = 0; j < EPT; j++)
      y[j] = xb_pos[j] * ds_pos;
    const float mb_pos = block_sse<EPT, TPV>(x, y, block_size, smem);
#pragma unroll
    for (int j = 0; j < EPT; j++)
      y[j] = xb_neg[j] * ds_pos;
    const float mb_neg = block_sse<EPT, TPV>(x, y, block_size, smem);
    use_neg = mb_neg < mb_pos;
  }

  float best_amax = 0.0f;
#pragma unroll
  for (int j = 0; j < EPT; j++) {
    y[j] = use_neg ? xb_neg[j] : xb_pos[j];
    best_amax = best_amax > fabsf(y[j]) ? best_amax : fabsf(y[j]);
  }
  float selected = use_neg ? -ds_pos : ds_pos;
  selected = refit_amax_scale(amax, block_amax(best_amax, threads_per_block, smem), selected,
                              global_amax, dmax);
  if (active) {
#pragma unroll
    for (int j = 0; j < EPT; j++)
      fromfloat(&dst[vec * VS + lane + TPV * j], ldexpf(y[j] * fabsf(selected), shift));
    if constexpr (ENCODE) {
      if (lane == 0) {
        rows_out[vec] = use_neg ? ib_neg : ib_pos;
        if ((vec * VS) % block_size == 0)
          scales_out[vec * VS / block_size] = ldexpf(selected, shift);
      }
    }
  }
}

struct Launch {
  int64_t grid;
  int vector_size;
  float dmax;
};

Launch check_and_plan(const at::Tensor &x, int64_t block_size, const at::Tensor &values,
                      double dmax, const at::Tensor &global_amax) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x must be a contiguous CUDA tensor");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "x must be float32, float16 or bfloat16");
  TORCH_CHECK(values.is_cuda() && values.is_contiguous() && values.scalar_type() == at::kFloat &&
                  values.dim() == 2 && values.size(0) > 0 && values.device() == x.device(),
              "values must be a non-empty contiguous float32 [entries, vector_size] tensor on x's "
              "device");
  const int vs = static_cast<int>(values.size(1));
  TORCH_CHECK(vs == 4 || vs == 8 || vs == 16, "vector_size must be 4, 8 or 16");
  // Blocks must tile the CTA exactly for the shared-memory block reductions.
  TORCH_CHECK(block_size >= vs && block_size % vs == 0 && kCta % block_size == 0,
              "block_size must be a multiple of vector_size that divides ", kCta);
  TORCH_CHECK(x.numel() % block_size == 0, "x.numel() must be a multiple of block_size");
  TORCH_CHECK(global_amax.is_cuda() && global_amax.scalar_type() == at::kFloat &&
                  global_amax.numel() == 1 && global_amax.device() == x.device(),
              "global_amax must be a one-element float32 tensor on x's device");
  // The caller passes the codebook's max |value| so that no launch waits on a device reduction.
  TORCH_CHECK(dmax > 0.0, "dmax, the codebook's largest magnitude, must be positive");
  return {(x.numel() / vs * threads_per_vector(vs) + kCta - 1) / kCta, vs,
          static_cast<float>(dmax)};
}

template <typename Fn> void dispatch_vs(int vs, Fn &&fn) {
  switch (vs) {
  case 4:
    fn(std::integral_constant<int, 4>{});
    break;
  case 8:
    fn(std::integral_constant<int, 8>{});
    break;
  default:
    fn(std::integral_constant<int, 16>{});
    break;
  }
}

// Calls fn with a value of the CUDA element type matching x (float32, float16 or bfloat16).
template <typename Fn> void dispatch_dtype(at::ScalarType dtype, Fn &&fn) {
  switch (dtype) {
  case at::kHalf:
    fn(__half{});
    break;
  case at::kBFloat16:
    fn(__nv_bfloat16{});
    break;
  default:
    fn(float{});
    break;
  }
}

template <typename Fn> void dispatch_bool(bool b, Fn &&fn) {
  if (b)
    fn(std::true_type{});
  else
    fn(std::false_type{});
}

struct Encoding {
  int32_t *rows = nullptr;
  float *scales = nullptr;
};

// Optional encode outputs: one int32 codebook row per vector and one float32 signed decode scale
// per block.
Encoding check_encoding(const at::Tensor &x, int64_t block_size, int vector_size,
                        const std::optional<at::Tensor> &rows_out,
                        const std::optional<at::Tensor> &scales_out) {
  TORCH_CHECK(rows_out.has_value() == scales_out.has_value(),
              "rows_out and scales_out must be given together");
  if (!rows_out.has_value())
    return {};
  const at::Tensor &r = *rows_out, &s = *scales_out;
  TORCH_CHECK(r.is_cuda() && r.is_contiguous() && r.scalar_type() == at::kInt &&
                  r.device() == x.device() && r.numel() == x.numel() / vector_size,
              "rows_out must be contiguous int32 with one entry per vector, on x's device");
  TORCH_CHECK(s.is_cuda() && s.is_contiguous() && s.scalar_type() == at::kFloat &&
                  s.device() == x.device() && s.numel() == x.numel() / block_size,
              "scales_out must be contiguous float32 with one entry per block, on x's device");
  return {r.data_ptr<int32_t>(), s.data_ptr<float>()};
}

} // namespace

at::Tensor prq_fake_quant_exhaustive(at::Tensor x, int64_t block_size, at::Tensor values,
                                     double dmax, at::Tensor global_amax, bool sign_scale,
                                     std::optional<at::Tensor> rows_out,
                                     std::optional<at::Tensor> scales_out) {
  const Launch plan = check_and_plan(x, block_size, values, dmax, global_amax);
  const Encoding enc = check_encoding(x, block_size, plan.vector_size, rows_out, scales_out);
  const at::cuda::CUDAGuard guard(x.device());
  auto y = at::empty_like(x);
  if (x.numel() == 0)
    return y;
  const int entries = static_cast<int>(values.size(0));
  // Shared memory holds one float per element of the CTA's vectors, then a codebook tile.
  const int scratch = kCta * plan.vector_size / threads_per_vector(plan.vector_size);
  const int tile_size = std::min((kSmemFloats - scratch) / plan.vector_size, entries);
  const size_t smem_bytes = (scratch + tile_size * plan.vector_size) * sizeof(float);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  dispatch_dtype(x.scalar_type(), [&](auto tag) {
    using T = decltype(tag);
    dispatch_vs(plan.vector_size, [&](auto vs) {
      dispatch_bool(sign_scale, [&](auto sign) {
        dispatch_bool(enc.rows != nullptr, [&](auto encode) {
          auto kernel = prq_exhaustive_kernel<T, decltype(vs)::value, decltype(sign)::value,
                                              decltype(encode)::value>;
          kernel<<<plan.grid, kCta, smem_bytes, stream>>>(
              reinterpret_cast<T *>(y.data_ptr()), reinterpret_cast<const T *>(x.data_ptr()),
              x.numel() / plan.vector_size, static_cast<int>(block_size), entries,
              values.data_ptr<float>(), global_amax.data_ptr<float>(), plan.dmax, tile_size,
              enc.rows, enc.scales);
        });
      });
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
