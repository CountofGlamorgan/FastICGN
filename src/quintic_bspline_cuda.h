/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

// Quintic B-spline sampling of the target image (--interp quintic), shared by
// the first- and second-order CUDA solvers.
//
//   I(x, y) = sum_ij c_ij B5(x - i) B5(y - j)
//
// The cubic modes (lut, onthefly) evaluate OpenCorr's 4x4 kernel, which solves
// for spline coefficients inside each 4x4 window. Here the coefficients c are
// solved over the whole image, by filtering it with the inverse of the sampled
// B5, [1 26 66 26 1] / 120, and each sample reads 6x6 of them. That lowers the
// interpolation bias on fine speckle; docs/quality-checks.md has the numbers.

#pragma once

#ifndef OPENCORR_GPU_QUINTIC_BSPLINE_CUDA_H_
#define OPENCORR_GPU_QUINTIC_BSPLINE_CUDA_H_

#ifdef OPENCORR_GPU_MVP_USE_CUDA

#include <cstddef>

#include <cuda_runtime.h>

namespace opencorr_gpu
{

// The coefficient image has one mirrored pixel on every side. A sample at
// 1 <= x < width - 2 reads columns floor(x) - 2 .. floor(x) + 3, that is
// -1 .. width, so the interpolatable range, and with it the set of POIs
// rejected with zncc = -3, is the one of the cubic modes.
inline constexpr int kQuinticPad = 1;

inline size_t quinticCoefficientFloats(int width, int height) noexcept
{
  return static_cast<size_t>(width + 2 * kQuinticPad) * static_cast<size_t>(height + 2 * kQuinticPad);
}

// Size of the buffer prefilterQuintic() fills: the padded coefficient image,
// followed by a width x height scratch image.
inline size_t quinticBufferFloats(int width, int height) noexcept
{
  return quinticCoefficientFloats(width, height) + static_cast<size_t>(width) * static_cast<size_t>(height);
}

inline float* quinticScratch(float* buffer, int width, int height) noexcept
{
  return buffer + quinticCoefficientFloats(width, height);
}

// Address of coefficient (0, 0) inside the padded image: what the iteration
// kernels take as their target data.
inline const float* quinticOrigin(const float* buffer, int width) noexcept
{
  return buffer + static_cast<size_t>(kQuinticPad) * static_cast<size_t>(width + 2 * kQuinticPad) + kQuinticPad;
}

// Computes the coefficients of a row-major float32 image, asynchronously on
// `stream`. The image must not overlap the buffer; the scratch part may hold
// anything on entry.
void prefilterQuintic(const float* d_image, int width, int height, float* d_buffer, cudaStream_t stream);

#ifdef __CUDACC__

// The six B5 weights at offset 0 <= t < 1, times 120: integer coefficients,
// and one division for the whole 6x6 sum.
__device__ __forceinline__ void quinticWeights120(float t, float w[6])
{
  const float s = 1.0f - t;
  const float t2 = t * t;
  const float s2 = s * s;
  w[0] = s2 * s2 * s;
  w[1] = 1.0f + s * (5.0f + s * (10.0f + s * (10.0f + s * (5.0f - 5.0f * s))));
  w[2] = 66.0f + t2 * (-60.0f + t2 * (30.0f - 10.0f * t));
  w[3] = 66.0f + s2 * (-60.0f + s2 * (30.0f - 10.0f * s));
  w[4] = 1.0f + t * (5.0f + t * (10.0f + t * (10.0f + t * (5.0f - 5.0f * t))));
  w[5] = t2 * t2 * t;
}

// `coeff` is quinticOrigin(). The caller has checked the interpolatable range:
// 1 <= ix < width - 2 and 1 <= iy < height - 2.
__device__ __forceinline__ float interpolateQuintic(const float* __restrict__ coeff, int width,
                                                    int ix, int iy, float dx, float dy)
{
  float wx[6];
  float wy[6];
  quinticWeights120(dx, wx);
  quinticWeights120(dy, wy);
  const int stride = width + 2 * kQuinticPad;
  const float* row = coeff + ((iy - 2) * stride + (ix - 2));
  float value = 0.0f;
#pragma unroll
  for (int r = 0; r < 6; ++r)
  {
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < 6; ++c)
    {
      sum += wx[c] * __ldg(row + c);
    }
    value += wy[r] * sum;
    row += stride;
  }
  return value * (1.0f / 14400.0f);
}

#endif // __CUDACC__

} // namespace opencorr_gpu

#endif // OPENCORR_GPU_MVP_USE_CUDA

#endif // OPENCORR_GPU_QUINTIC_BSPLINE_CUDA_H_
