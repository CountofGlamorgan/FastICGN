/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include "quintic_bspline_cuda.h"

#ifdef OPENCORR_GPU_MVP_USE_CUDA

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace opencorr_gpu
{
namespace
{

// The inverse of the sampled B5 is a sum of two decaying exponentials,
//   h[k] = a1 z1^|k| + a2 z2^|k|,   z1 = -0.4306, z2 = -0.0431.
// The taps past this radius add up to 2.2e-7, below the rounding of a float32
// sum over the others, so cutting there costs nothing and lets every pixel be
// computed on its own instead of by a recursion along the row.
constexpr int kFilterRadius = 20;

struct InverseFilter
{
  float tap[kFilterRadius + 1];
};

InverseFilter makeInverseFilter()
{
  // Roots of z^4 + 26 z^3 + 66 z^2 + 26 z + 1 inside the unit circle.
  const double outer = std::sqrt(17745.0 / 4.0);
  const double inner = std::sqrt(105.0 / 4.0);
  const double z[2] = {std::sqrt(67.5 - outer) + inner - 6.5, std::sqrt(67.5 + outer) - inner - 6.5};
  // a1 and a2 from (h * b)[0] = 1 and (h * b)[1] = 0, b = [1 26 66 26 1] / 120.
  double at0[2];
  double at1[2];
  for (int i = 0; i < 2; ++i)
  {
    const auto power = [&](int k) { return std::pow(z[i], std::abs(k)); };
    at0[i] = (66.0 * power(0) + 26.0 * (power(-1) + power(1)) + (power(-2) + power(2))) / 120.0;
    at1[i] = (66.0 * power(1) + 26.0 * (power(0) + power(2)) + (power(-1) + power(3))) / 120.0;
  }
  const double det = at0[0] * at1[1] - at0[1] * at1[0];
  const double a[2] = {at1[1] / det, -at1[0] / det};
  InverseFilter filter;
  for (int k = 0; k <= kFilterRadius; ++k)
  {
    filter.tap[k] = static_cast<float>(a[0] * std::pow(z[0], k) + a[1] * std::pow(z[1], k));
  }
  return filter;
}

// Whole-sample mirror, ... 2 1 [0 1 ... n-1] n-2 n-3 ..., for any index.
__device__ __forceinline__ int mirrorIndex(int i, int n)
{
  if (i >= 0 && i < n)
  {
    return i;
  }
  if (n == 1)
  {
    return 0;
  }
  const int period = 2 * (n - 1);
  i = abs(i) % period;
  return i < n ? i : period - i;
}

__global__ void filterRowsKernel(const float* __restrict__ src, int width, int height,
                                 InverseFilter filter, float* __restrict__ dst)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
  {
    return;
  }
  const size_t row = static_cast<size_t>(y) * static_cast<size_t>(width);
  float sum = filter.tap[0] * src[row + x];
#pragma unroll
  for (int k = 1; k <= kFilterRadius; ++k)
  {
    sum += filter.tap[k] * (src[row + mirrorIndex(x - k, width)] + src[row + mirrorIndex(x + k, width)]);
  }
  dst[row + x] = sum;
}

// Runs over the padded image. A mirrored image has mirrored coefficients, so
// the pad is the coefficient of the mirrored pixel.
__global__ void filterColumnsKernel(const float* __restrict__ src, int width, int height,
                                    InverseFilter filter, float* __restrict__ dst)
{
  const int stride = width + 2 * kQuinticPad;
  const int px = blockIdx.x * blockDim.x + threadIdx.x;
  const int py = blockIdx.y * blockDim.y + threadIdx.y;
  if (px >= stride || py >= height + 2 * kQuinticPad)
  {
    return;
  }
  const int x = mirrorIndex(px - kQuinticPad, width);
  const int y = mirrorIndex(py - kQuinticPad, height);
  const auto at = [&](int row) {
    return src[static_cast<size_t>(mirrorIndex(row, height)) * static_cast<size_t>(width) + x];
  };
  float sum = filter.tap[0] * at(y);
#pragma unroll
  for (int k = 1; k <= kFilterRadius; ++k)
  {
    sum += filter.tap[k] * (at(y - k) + at(y + k));
  }
  dst[static_cast<size_t>(py) * static_cast<size_t>(stride) + px] = sum;
}

dim3 gridFor(int width, int height, const dim3& block)
{
  return dim3((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
}

} // namespace

void prefilterQuintic(const float* d_image, int width, int height, float* d_buffer, cudaStream_t stream)
{
  static const InverseFilter filter = makeInverseFilter();
  float* scratch = quinticScratch(d_buffer, width, height);
  const dim3 block(32, 8);
  filterRowsKernel<<<gridFor(width, height, block), block, 0, stream>>>(
      d_image, width, height, filter, scratch);
  filterColumnsKernel<<<gridFor(width + 2 * kQuinticPad, height + 2 * kQuinticPad, block), block, 0, stream>>>(
      scratch, width, height, filter, d_buffer);
  const cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess)
  {
    throw std::runtime_error(std::string("launch quintic prefilter: ") + cudaGetErrorString(status));
  }
}

} // namespace opencorr_gpu

#endif // OPENCORR_GPU_MVP_USE_CUDA
