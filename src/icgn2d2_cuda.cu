/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include "icgn2d2_cuda.h"

#ifdef OPENCORR_GPU_MVP_USE_CUDA

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace opencorr_gpu
{
namespace
{

constexpr int kParamCount = kSecondOrderParamCount;                 // 12
constexpr int kInvHessianSymCount = kSecondOrderInvHessianSymCount; // 78
constexpr int kWarpsPerBlock = 4;
constexpr int kWarpBlockSize = kWarpsPerBlock * 32; // 128 threads / block
constexpr int kWarpCacheSlots = 8;                  // 32 * 8 = 256 px (covers up to s15 in registers)
constexpr int kPrecomputeBlockSize = 64;            // 2 warps / POI
constexpr float kOobRejectZncc = -3.0f;

enum class WarpSampleCacheMode
{
  RegCache,
  SmemCache,
  NoCache
};

struct GpuPoi2D2Input
{
  float x;
  float y;
  float p[kParamCount]; // u, ux, uy, uxx, uxy, uyy, v, vx, vy, vxx, vxy, vyy
  float initial_zncc;
};

struct GpuPoi2D2Output
{
  float p[kParamCount];
  float zncc;
  float iteration;
  float convergence;
  float status;
};

void checkCuda(cudaError_t code, const char* context)
{
  if (code != cudaSuccess)
  {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(code));
  }
}

double wallSeconds()
{
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

InterpMode resolveInterpModeForDims(InterpMode requested, int width, int height) noexcept
{
  if (requested == InterpMode::Lut || requested == InterpMode::OnTheFly)
  {
    return requested;
  }
  const size_t pixels = static_cast<size_t>(std::max(0, width)) *
                        static_cast<size_t>(std::max(0, height));
  return (pixels > kAutoOnTheFlyPixelThreshold) ? InterpMode::OnTheFly : InterpMode::Lut;
}

// Symmetric upper-triangular index for a 12x12 matrix (78 elements total).
__device__ __forceinline__ int symUpperIdx12(int r, int c)
{
  const int lo = (r <= c) ? r : c;
  const int hi = (r <= c) ? c : r;
  return lo * 12 - ((lo * (lo - 1)) >> 1) + (hi - lo);
}

// Lookup entry (i, j) (0 <= i <= j < 6) of sum(w * phi * phi^T) from the 15 monomial moments.
__device__ __forceinline__ double momentValue6x6(const double* __restrict__ m, int i, int j)
{
  switch (i)
  {
    case 0:
      switch (j)
      {
        case 0: return m[0];
        case 1: return m[1];
        case 2: return m[2];
        case 3: return 0.5 * m[3];
        case 4: return m[4];
        default: return 0.5 * m[5];
      }
    case 1:
      switch (j)
      {
        case 1: return m[3];
        case 2: return m[4];
        case 3: return 0.5 * m[6];
        case 4: return m[7];
        default: return 0.5 * m[8];
      }
    case 2:
      switch (j)
      {
        case 2: return m[5];
        case 3: return 0.5 * m[7];
        case 4: return m[8];
        default: return 0.5 * m[9];
      }
    case 3:
      switch (j)
      {
        case 3: return 0.25 * m[10];
        case 4: return 0.5 * m[11];
        default: return 0.25 * m[12];
      }
    case 4:
      return (j == 4) ? m[12] : (0.5 * m[13]);
    default:
      return 0.25 * m[14];
  }
}

// Exact separable basis weights for OpenCorr BC_MATRIX (denominator 336 = 56 * 6).
__device__ __forceinline__ void evalOpenCorrSplineWeights(float t, float w[4])
{
  w[0] = t * ((-198.0f / 336.0f) + t * ((342.0f / 336.0f) + t * (-144.0f / 336.0f)));
  w[1] = 1.0f + t * ((-18.0f / 336.0f) + t * ((-702.0f / 336.0f) + t * (384.0f / 336.0f)));
  w[2] = t * ((270.0f / 336.0f) + t * ((450.0f / 336.0f) + t * (-384.0f / 336.0f)));
  w[3] = t * ((-54.0f / 336.0f) + t * ((-90.0f / 336.0f) + t * (144.0f / 336.0f)));
}

__device__ __forceinline__ float interpolateBicubicLut(const float* __restrict__ coeff,
                                                       float dx, float dy)
{
  float dx2 = dx * dx;
  float dx3 = dx2 * dx;
  float dy2 = dy * dy;
  float dy3 = dy2 * dy;
  float vx[4] = {1.0f, dx, dx2, dx3};
  float vy[4] = {1.0f, dy, dy2, dy3};

  float value = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r)
  {
    float row_sum = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c)
    {
      row_sum += coeff[r * 4 + c] * vx[c];
    }
    value += vy[r] * row_sum;
  }
  return value;
}

__device__ __forceinline__ float sampleTargetOnTheFly(const float* __restrict__ tar,
                                                      int width, int height,
                                                      int ix, int iy, float dx, float dy)
{
  if (ix < 1 || iy < 1 || ix >= width - 2 || iy >= height - 2)
  {
    return 0.0f;
  }
  float wx[4], wy[4];
  evalOpenCorrSplineWeights(dx, wx);
  evalOpenCorrSplineWeights(dy, wy);

  float value = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r)
  {
    const size_t row_base = static_cast<size_t>(iy - 1 + r) * static_cast<size_t>(width) +
                            static_cast<size_t>(ix - 1);
    float row_sum = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c)
    {
      row_sum += wx[c] * __ldg(tar + row_base + static_cast<size_t>(c));
    }
    value += wy[r] * row_sum;
  }
  return value;
}

template <bool UseOnTheFly>
__device__ __forceinline__ float sampleTarget2d2(
    const float* __restrict__ tar_data, int tar_width, int tar_height,
    float poi_x, float poi_y,
    float p0, float w00, float p2, float p3, float p4, float p5,
    float p6, float p7, float w11, float p9, float p10, float p11,
    int lx, int ly, bool& nan_seen, bool& oob_seen, bool& sampled)
{
  const float lxf = static_cast<float>(lx);
  const float lyf = static_cast<float>(ly);
  const float half_lx2 = 0.5f * (lxf * lxf);
  const float lx_ly = lxf * lyf;
  const float half_ly2 = 0.5f * (lyf * lyf);

  const float wx = p0 + w00 * lxf + p2 * lyf + p3 * half_lx2 + p4 * lx_ly + p5 * half_ly2;
  const float wy = p6 + p7 * lxf + w11 * lyf + p9 * half_lx2 + p10 * lx_ly + p11 * half_ly2;
  const float gx = poi_x + wx;
  const float gy = poi_y + wy;

  if (isnan(gx) || isnan(gy))
  {
    nan_seen = true;
    sampled = false;
    return 0.0f;
  }
  if (gx < 1.0f || gy < 1.0f || gx >= tar_width - 2.0f || gy >= tar_height - 2.0f)
  {
    oob_seen = true;
    sampled = false;
    return 0.0f;
  }

  const int ix = static_cast<int>(floorf(gx));
  const int iy = static_cast<int>(floorf(gy));
  const float dx = gx - static_cast<float>(ix);
  const float dy = gy - static_cast<float>(iy);
  sampled = true;

  if constexpr (UseOnTheFly)
  {
    return sampleTargetOnTheFly(tar_data, tar_width, tar_height, ix, iy, dx, dy);
  }
  else
  {
    const float* coeff =
        tar_data + (static_cast<size_t>(iy) * static_cast<size_t>(tar_width) + static_cast<size_t>(ix)) * 16ULL;
    return interpolateBicubicLut(coeff, dx, dy);
  }
}

// Bank-conflict-free 32x32 shared-memory transpose from contiguous column-major
// Eigen::MatrixXf (src[x * height + y]) to row-major float32 (dst[y * width + x]).
__global__ void transposeColToRow2d2Kernel(const float* __restrict__ src_col_major,
                                           float* __restrict__ dst_row_major,
                                           int width, int height)
{
  constexpr int kTile = 32;
  constexpr int kBlockRows = 8;
  __shared__ float tile[kTile][kTile + 1];

  const int x0 = blockIdx.x * kTile;
  const int y0 = blockIdx.y * kTile;

  const int ry = y0 + threadIdx.x;
  if (ry < height)
  {
#pragma unroll
    for (int off = 0; off < kTile; off += kBlockRows)
    {
      const int rx = x0 + threadIdx.y + off;
      if (rx < width)
      {
        tile[threadIdx.y + off][threadIdx.x] =
            src_col_major[static_cast<size_t>(rx) * static_cast<size_t>(height) + static_cast<size_t>(ry)];
      }
    }
  }
  __syncthreads();

  const int wx = x0 + threadIdx.x;
  if (wx < width)
  {
#pragma unroll
    for (int off = 0; off < kTile; off += kBlockRows)
    {
      const int wy = y0 + threadIdx.y + off;
      if (wy < height)
      {
        dst_row_major[static_cast<size_t>(wy) * static_cast<size_t>(width) + static_cast<size_t>(wx)] =
            tile[threadIdx.x][threadIdx.y + off];
      }
    }
  }
}

__global__ void precomputeBMatrix2d2Kernel(const float* __restrict__ tar, int width, int height,
                                           float* __restrict__ out_b)
{
  constexpr float bc[4][4] = {
      {-144.0f / 336.0f, 384.0f / 336.0f, -384.0f / 336.0f, 144.0f / 336.0f},
      {342.0f / 336.0f, -702.0f / 336.0f, 450.0f / 336.0f, -90.0f / 336.0f},
      {-198.0f / 336.0f, -18.0f / 336.0f, 270.0f / 336.0f, -54.0f / 336.0f},
      {0.0f, 1.0f, 0.0f, 0.0f}};

  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
  {
    return;
  }

  float* dst = out_b + (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 16ULL;
#pragma unroll
  for (int i = 0; i < 16; ++i)
  {
    dst[i] = 0.0f;
  }
  if (x < 1 || y < 1 || x >= width - 2 || y >= height - 2)
  {
    return;
  }

  float q[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
  {
    const size_t row_base = static_cast<size_t>(y - 1 + r) * static_cast<size_t>(width) +
                            static_cast<size_t>(x - 1);
#pragma unroll
    for (int c = 0; c < 4; ++c)
    {
      q[r][c] = tar[row_base + static_cast<size_t>(c)];
    }
  }

  float p[4][4] = {};
#pragma unroll
  for (int k = 0; k < 4; ++k)
  {
#pragma unroll
    for (int l = 0; l < 4; ++l)
    {
      float acc = 0.0f;
#pragma unroll
      for (int m = 0; m < 4; ++m)
      {
#pragma unroll
        for (int n = 0; n < 4; ++n)
        {
          acc += bc[l][m] * bc[k][n] * q[n][m];
        }
      }
      p[k][l] = acc;
    }
  }

#pragma unroll
  for (int k = 0; k < 4; ++k)
  {
#pragma unroll
    for (int l = 0; l < 4; ++l)
    {
      dst[(3 - k) * 4 + (3 - l)] = p[k][l];
    }
  }
}

__global__ void gradient2d2Kernel(const float* __restrict__ ref, int width, int height,
                                  float* __restrict__ grad_x, float* __restrict__ grad_y)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
  {
    return;
  }

  float gx = 0.0f;
  float gy = 0.0f;
  const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
  if (x >= 2 && x < width - 2)
  {
    gx = (1.0f / 12.0f) * ref[idx - 2]
       - (2.0f / 3.0f) * ref[idx - 1]
       + (2.0f / 3.0f) * ref[idx + 1]
       - (1.0f / 12.0f) * ref[idx + 2];
  }
  if (y >= 2 && y < height - 2)
  {
    const size_t w = static_cast<size_t>(width);
    gy = (1.0f / 12.0f) * ref[idx - 2 * w]
       - (2.0f / 3.0f) * ref[idx - w]
       + (2.0f / 3.0f) * ref[idx + w]
       - (1.0f / 12.0f) * ref[idx + 2 * w];
  }
  grad_x[idx] = gx;
  grad_y[idx] = gy;
}

// Reference precomputation kernel for 12-parameter 2nd-order ICGN2D2:
// - 1 block (64 threads) per POI
// - Exploits H = [gx, gy]^T [gx, gy] (x) (phi * phi^T) to accumulate 45 exact
//   FP64 polynomial moments in shared memory (zero local memory spills).
// - Inverts the 12x12 Hessian in FP64 with partial-pivoting Gauss-Jordan and
//   packs the 78 symmetric upper-triangular entries as float32 (312 B/POI).
__global__ void precomputePoi2d2Kernel(const float* __restrict__ ref,
                                       const float* __restrict__ grad_x,
                                       const float* __restrict__ grad_y,
                                       int width, int height,
                                       const GpuPoi2D2Input* __restrict__ poi_in,
                                       int subset_radius_x, int subset_radius_y, int subset_size,
                                       float* __restrict__ ref_mean,
                                       float* __restrict__ ref_norm,
                                       float* __restrict__ inv_hessian,
                                       GpuPoi2D2Output* __restrict__ poi_precompute)
{
  const int poi_idx = blockIdx.x;
  const int tid = threadIdx.x;
  const GpuPoi2D2Input poi = poi_in[poi_idx];

  const int center_x = static_cast<int>(poi.x);
  const int center_y = static_cast<int>(poi.y);

  if (center_x - subset_radius_x < 2 || center_y - subset_radius_y < 2 ||
      center_x + subset_radius_x >= width - 2 || center_y + subset_radius_y >= height - 2)
  {
    if (tid == 0)
    {
      for (int i = 0; i < kParamCount; ++i)
      {
        poi_precompute[poi_idx].p[i] = poi.p[i];
      }
      poi_precompute[poi_idx].zncc = -3.0f;
      poi_precompute[poi_idx].iteration = 0.0f;
      poi_precompute[poi_idx].convergence = 0.0f;
      poi_precompute[poi_idx].status = -3.0f;
      ref_mean[poi_idx] = 0.0f;
      ref_norm[poi_idx] = 1.0f;
    }
    return;
  }

  __shared__ union
  {
    double mom[45][kPrecomputeBlockSize + 1]; // 23,400 B (padded for bank-conflict-free access)
    double aug[12][24];                       //  2,304 B
  } s_work;
  __shared__ double s_m45[45];
  __shared__ float s_raw[kPrecomputeBlockSize];
  __shared__ float s_sq[kPrecomputeBlockSize];
  __shared__ float s_mis[kPrecomputeBlockSize];
  __shared__ int s_pivot_row;
  __shared__ double s_pivot_val;
  __shared__ int s_invert_ok;
  __shared__ int s_all_finite;

  for (int k = 0; k < 45; ++k)
  {
    s_work.mom[k][tid] = 0.0;
  }
  s_raw[tid] = 0.0f;
  s_sq[tid] = 0.0f;
  s_mis[tid] = 0.0f;
  __syncthreads();

  const int subset_width = 2 * subset_radius_x + 1;
  const float first_sample =
      ref[static_cast<size_t>(center_y - subset_radius_y) * static_cast<size_t>(width) +
          static_cast<size_t>(center_x - subset_radius_x)];

  float raw_acc = 0.0f;
  float mis_acc = 0.0f;
  for (int idx = tid; idx < subset_size; idx += kPrecomputeBlockSize)
  {
    const int lx = (idx % subset_width) - subset_radius_x;
    const int ly = (idx / subset_width) - subset_radius_y;
    const size_t off = static_cast<size_t>(center_y + ly) * static_cast<size_t>(width) +
                       static_cast<size_t>(center_x + lx);
    const float value = ref[off];
    raw_acc += value;
    if (value != first_sample)
    {
      mis_acc += 1.0f;
    }

    const double gxd = static_cast<double>(grad_x[off]);
    const double gyd = static_cast<double>(grad_y[off]);
    const double w0 = gxd * gxd;
    const double w1 = gxd * gyd;
    const double w2 = gyd * gyd;

    const double x1 = static_cast<double>(lx);
    const double y1 = static_cast<double>(ly);
    const double x2 = x1 * x1;
    const double xy = x1 * y1;
    const double y2 = y1 * y1;
    const double x3 = x2 * x1;
    const double x2y = x2 * y1;
    const double xy2 = x1 * y2;
    const double y3 = y2 * y1;
    const double x4 = x2 * x2;
    const double x3y = x3 * y1;
    const double x2y2 = x2 * y2;
    const double xy3 = x1 * y3;
    const double y4 = y2 * y2;

    s_work.mom[0][tid] += w0;
    s_work.mom[1][tid] += w0 * x1;
    s_work.mom[2][tid] += w0 * y1;
    s_work.mom[3][tid] += w0 * x2;
    s_work.mom[4][tid] += w0 * xy;
    s_work.mom[5][tid] += w0 * y2;
    s_work.mom[6][tid] += w0 * x3;
    s_work.mom[7][tid] += w0 * x2y;
    s_work.mom[8][tid] += w0 * xy2;
    s_work.mom[9][tid] += w0 * y3;
    s_work.mom[10][tid] += w0 * x4;
    s_work.mom[11][tid] += w0 * x3y;
    s_work.mom[12][tid] += w0 * x2y2;
    s_work.mom[13][tid] += w0 * xy3;
    s_work.mom[14][tid] += w0 * y4;

    s_work.mom[15][tid] += w1;
    s_work.mom[16][tid] += w1 * x1;
    s_work.mom[17][tid] += w1 * y1;
    s_work.mom[18][tid] += w1 * x2;
    s_work.mom[19][tid] += w1 * xy;
    s_work.mom[20][tid] += w1 * y2;
    s_work.mom[21][tid] += w1 * x3;
    s_work.mom[22][tid] += w1 * x2y;
    s_work.mom[23][tid] += w1 * xy2;
    s_work.mom[24][tid] += w1 * y3;
    s_work.mom[25][tid] += w1 * x4;
    s_work.mom[26][tid] += w1 * x3y;
    s_work.mom[27][tid] += w1 * x2y2;
    s_work.mom[28][tid] += w1 * xy3;
    s_work.mom[29][tid] += w1 * y4;

    s_work.mom[30][tid] += w2;
    s_work.mom[31][tid] += w2 * x1;
    s_work.mom[32][tid] += w2 * y1;
    s_work.mom[33][tid] += w2 * x2;
    s_work.mom[34][tid] += w2 * xy;
    s_work.mom[35][tid] += w2 * y2;
    s_work.mom[36][tid] += w2 * x3;
    s_work.mom[37][tid] += w2 * x2y;
    s_work.mom[38][tid] += w2 * xy2;
    s_work.mom[39][tid] += w2 * y3;
    s_work.mom[40][tid] += w2 * x4;
    s_work.mom[41][tid] += w2 * x3y;
    s_work.mom[42][tid] += w2 * x2y2;
    s_work.mom[43][tid] += w2 * xy3;
    s_work.mom[44][tid] += w2 * y4;
  }

  s_raw[tid] = raw_acc;
  s_mis[tid] = mis_acc;
  __syncthreads();

  // Reduce 45 moments cleanly (threads 0..44 each sum one moment across 64 lanes).
  if (tid < 45)
  {
    double sum = 0.0;
    for (int t = 0; t < kPrecomputeBlockSize; ++t)
    {
      sum += s_work.mom[tid][t];
    }
    s_m45[tid] = sum;
  }
  // Reduce raw_sum and mismatch across 64 threads.
  if (tid < 32)
  {
    s_raw[tid] += s_raw[tid + 32];
    s_mis[tid] += s_mis[tid + 32];
  }
  __syncthreads();
  if (tid == 0)
  {
    float rsum = 0.0f;
    float msum = 0.0f;
    for (int t = 0; t < 32; ++t)
    {
      rsum += s_raw[t];
      msum += s_mis[t];
    }
    s_raw[0] = rsum;
    s_mis[0] = msum;
  }
  __syncthreads();

  const float mean = s_raw[0] / static_cast<float>(subset_size);
  float sq_acc = 0.0f;
  for (int idx = tid; idx < subset_size; idx += kPrecomputeBlockSize)
  {
    const int lx = (idx % subset_width) - subset_radius_x;
    const int ly = (idx / subset_width) - subset_radius_y;
    const size_t off = static_cast<size_t>(center_y + ly) * static_cast<size_t>(width) +
                       static_cast<size_t>(center_x + lx);
    const float zm = ref[off] - mean;
    sq_acc += zm * zm;
  }
  s_sq[tid] = sq_acc;
  __syncthreads();

  if (tid < 32)
  {
    s_sq[tid] += s_sq[tid + 32];
  }
  __syncthreads();
  if (tid == 0)
  {
    float sq_total = 0.0f;
    for (int t = 0; t < 32; ++t)
    {
      sq_total += s_sq[t];
    }
    ref_mean[poi_idx] = mean;
    ref_norm[poi_idx] = sqrtf(fmaxf(sq_total, 1.0e-12f));
    s_invert_ok = (s_mis[0] > 0.0f) ? 1 : 0;
    s_all_finite = 1;
  }
  __syncthreads();

  // Populate 12x24 augmented matrix [H | I] in shared memory.
  if (s_invert_ok && tid < 12)
  {
    const int r = tid;
    const int bi = (r < 6) ? r : (r - 6);
    for (int c = 0; c < 12; ++c)
    {
      const int bj = (c < 6) ? c : (c - 6);
      const double* m_ptr = (r < 6 && c < 6)
                                ? (s_m45 + 0)
                                : ((r >= 6 && c >= 6) ? (s_m45 + 30) : (s_m45 + 15));
      const int lo = (bi <= bj) ? bi : bj;
      const int hi = (bi <= bj) ? bj : bi;
      s_work.aug[r][c] = momentValue6x6(m_ptr, lo, hi);
      s_work.aug[r][12 + c] = (r == c) ? 1.0 : 0.0;
    }
  }
  __syncthreads();

  // FP64 partial-pivoting Gauss-Jordan inversion of 12x12 Hessian.
  if (s_invert_ok)
  {
    for (int col = 0; col < 12; ++col)
    {
      if (tid == 0)
      {
        int piv = col;
        double piv_abs = fabs(s_work.aug[col][col]);
        for (int r = col + 1; r < 12; ++r)
        {
          const double cand = fabs(s_work.aug[r][col]);
          if (cand > piv_abs)
          {
            piv = r;
            piv_abs = cand;
          }
        }
        if (!(piv_abs >= 1.0e-18) || !isfinite(piv_abs))
        {
          s_invert_ok = 0;
        }
        else
        {
          s_pivot_row = piv;
          s_pivot_val = s_work.aug[piv][col];
        }
      }
      __syncthreads();

      if (!s_invert_ok)
      {
        break;
      }

      if (s_pivot_row != col && tid < 24)
      {
        const double tmp = s_work.aug[col][tid];
        s_work.aug[col][tid] = s_work.aug[s_pivot_row][tid];
        s_work.aug[s_pivot_row][tid] = tmp;
      }
      __syncthreads();

      if (tid < 24)
      {
        s_work.aug[col][tid] /= s_pivot_val;
      }
      __syncthreads();

      if (tid < 12 && tid != col)
      {
        const double factor = s_work.aug[tid][col];
        for (int c = 0; c < 24; ++c)
        {
          s_work.aug[tid][c] -= factor * s_work.aug[col][c];
        }
      }
      __syncthreads();
    }
  }

  // Write compressed 78 upper-triangular float32 entries of H^{-1}.
  float* dst_invh = inv_hessian + static_cast<size_t>(poi_idx) * static_cast<size_t>(kInvHessianSymCount);
  if (s_invert_ok)
  {
    if (tid < 12)
    {
      const int r = tid;
      for (int c = r; c < 12; ++c)
      {
        const float val = static_cast<float>(0.5 * (s_work.aug[r][12 + c] + s_work.aug[c][12 + r]));
        if (!isfinite(val))
        {
          atomicExch(&s_all_finite, 0);
        }
        dst_invh[symUpperIdx12(r, c)] = val;
      }
    }
  }
  else
  {
    for (int i = tid; i < kInvHessianSymCount; i += kPrecomputeBlockSize)
    {
      dst_invh[i] = 0.0f;
    }
  }
  __syncthreads();

  if (tid == 0)
  {
    const bool ok = (s_invert_ok != 0) && (s_all_finite != 0);
    for (int i = 0; i < kParamCount; ++i)
    {
      poi_precompute[poi_idx].p[i] = poi.p[i];
    }
    poi_precompute[poi_idx].zncc = ok ? 0.0f : -3.0f;
    poi_precompute[poi_idx].iteration = 0.0f;
    poi_precompute[poi_idx].convergence = 0.0f;
    poi_precompute[poi_idx].status = ok ? 0.0f : -3.0f;
  }
}

// Compile-time unrolled single column step of 6-lane warp-cooperative partial-pivoting
// Gauss-Jordan inversion on [A | B] where lane r (0..5) holds row r in scalar registers.
// All 32 lanes execute every __shfl_sync uniformly (0 sync hazards, 0 local memory spills).
template <int Col>
__device__ __forceinline__ void gaussJordanStep6(int lane, float a[6], float b[6],
                                                 bool& solve_failed)
{
  constexpr unsigned kFullWarp = 0xffffffffu;

  // All lanes find the same pivot row in [Col..5] via uniform shuffles.
  int piv_row = Col;
  float piv_abs = -1.0f;
#pragma unroll
  for (int r = Col; r < 6; ++r)
  {
    const float val = __shfl_sync(kFullWarp, a[Col], r);
    const float av = fabsf(val);
    if (r == Col || av > piv_abs)
    {
      piv_abs = av;
      piv_row = r;
    }
  }

  if (!(piv_abs >= 1.0e-12f) || !isfinite(piv_abs))
  {
    solve_failed = true;
    return;
  }

  // Uniform row swap between Col and piv_row across all 12 columns.
  if (piv_row != Col)
  {
#pragma unroll
    for (int j = 0; j < 6; ++j)
    {
      const float a_col = __shfl_sync(kFullWarp, a[j], Col);
      const float a_piv = __shfl_sync(kFullWarp, a[j], piv_row);
      const float b_col = __shfl_sync(kFullWarp, b[j], Col);
      const float b_piv = __shfl_sync(kFullWarp, b[j], piv_row);
      if (lane == Col)
      {
        a[j] = a_piv;
        b[j] = b_piv;
      }
      else if (lane == piv_row)
      {
        a[j] = a_col;
        b[j] = b_col;
      }
    }
  }

  // Normalize pivot row Col.
  const float diag = __shfl_sync(kFullWarp, a[Col], Col);
  const float inv_diag = 1.0f / diag;
  if (lane == Col)
  {
#pragma unroll
    for (int j = 0; j < 6; ++j)
    {
      a[j] *= inv_diag;
      b[j] *= inv_diag;
    }
  }

  // Eliminate column Col from every other row r in [0..5] \ {Col}.
  const float factor = (lane < 6 && lane != Col) ? a[Col] : 0.0f;
#pragma unroll
  for (int j = 0; j < 6; ++j)
  {
    const float piv_aj = __shfl_sync(kFullWarp, a[j], Col);
    const float piv_bj = __shfl_sync(kFullWarp, b[j], Col);
    if (lane < 6 && lane != Col)
    {
      a[j] -= factor * piv_aj;
      b[j] -= factor * piv_bj;
    }
  }
}

// Warp-per-POI 12-parameter 2nd-order IC-GN iteration kernel (4 warps = 128 threads / block).
// Static SMEM: s_invh[4][78] (1,248 B) + s_params[4][12] (192 B) + s_dp[4][12] (192 B) = 1,632 B.
template <WarpSampleCacheMode CacheMode, bool UseOnTheFly>
__global__ void __launch_bounds__(kWarpBlockSize, 5)
icgn2d2IterationKernelWarp(const float* __restrict__ tar_data, int tar_width, int tar_height,
                           const float* __restrict__ ref_grad_x, const float* __restrict__ ref_grad_y,
                           int ref_width,
                           const GpuPoi2D2Input* __restrict__ poi_in,
                           int subset_radius_x, int subset_radius_y, int subset_size,
                           float conv_criterion, int stop_condition,
                           const float* __restrict__ ref,
                           const float* __restrict__ ref_mean,
                           const float* __restrict__ ref_norm,
                           const float* __restrict__ inv_hessian,
                           const GpuPoi2D2Output* __restrict__ poi_precompute,
                           GpuPoi2D2Output* __restrict__ poi_out,
                           int poi_count)
{
  constexpr unsigned kFullWarp = 0xffffffffu;
  __shared__ float s_invh[kWarpsPerBlock][kInvHessianSymCount];
  __shared__ float s_params[kWarpsPerBlock][kParamCount];
  __shared__ float s_dp[kWarpsPerBlock][kParamCount];
  extern __shared__ float s_warp_tar[];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int poi_idx = blockIdx.x * kWarpsPerBlock + warp_id;
  if (poi_idx >= poi_count)
  {
    return;
  }

  const GpuPoi2D2Input* poi = poi_in + poi_idx;
  const float poi_x = poi->x;
  const float poi_y = poi->y;
  const float init_zncc = poi->initial_zncc;
  const float precompute_status = poi_precompute[poi_idx].status;

  if (init_zncc < 0.0f)
  {
    if (lane == 0)
    {
      for (int i = 0; i < kParamCount; ++i)
      {
        poi_out[poi_idx].p[i] = poi->p[i];
      }
      poi_out[poi_idx].zncc = init_zncc;
      poi_out[poi_idx].iteration = 0.0f;
      poi_out[poi_idx].convergence = 0.0f;
      poi_out[poi_idx].status = init_zncc;
    }
    return;
  }

  const float init_u = poi->p[0];
  const float init_v = poi->p[6];
  if (precompute_status < 0.0f ||
      fabsf(init_u) >= static_cast<float>(tar_width) ||
      fabsf(init_v) >= static_cast<float>(tar_height) ||
      !isfinite(init_u) || !isfinite(init_v))
  {
    if (lane == 0)
    {
      for (int i = 0; i < kParamCount; ++i)
      {
        poi_out[poi_idx].p[i] = poi->p[i];
      }
      poi_out[poi_idx].zncc = -3.0f;
      poi_out[poi_idx].iteration = 0.0f;
      poi_out[poi_idx].convergence = 0.0f;
      poi_out[poi_idx].status = -3.0f;
    }
    return;
  }

  // Cooperatively load the 78 upper-triangular inverse Hessian entries into SMEM.
  const float* poi_inv_hessian =
      inv_hessian + static_cast<size_t>(poi_idx) * static_cast<size_t>(kInvHessianSymCount);
  for (int i = lane; i < kInvHessianSymCount; i += 32)
  {
    s_invh[warp_id][i] = __ldg(poi_inv_hessian + i);
  }
  if (lane < kParamCount)
  {
    s_params[warp_id][lane] = poi->p[lane];
  }
  __syncwarp(kFullWarp);

  const float poi_ref_mean = ref_mean[poi_idx];
  const float poi_ref_norm = ref_norm[poi_idx];
  const int subset_width = 2 * subset_radius_x + 1;
  const int center_x = static_cast<int>(poi_x);
  const int center_y = static_cast<int>(poi_y);
  const size_t center_idx =
      static_cast<size_t>(center_y) * static_cast<size_t>(ref_width) + static_cast<size_t>(center_x);

  const int lane_x0 = lane % subset_width;
  const int lane_y0 = lane / subset_width;
  const int step_x = 32 % subset_width;
  const int step_y = 32 / subset_width;

  float final_znssd = 4.0f;
  float final_conv = 0.0f;
  int iteration = 0;
  bool failed = false;
  bool oob_rejected = false;

  float tar_cache[CacheMode == WarpSampleCacheMode::RegCache ? kWarpCacheSlots : 1] = {};
  float* warp_tar_cache = (CacheMode == WarpSampleCacheMode::SmemCache)
                              ? (s_warp_tar + warp_id * subset_size)
                              : nullptr;

  while (iteration < stop_condition)
  {
    ++iteration;
    bool nan_seen = false;
    bool oob_seen = false;

    // Pass 1: Sample warped target subset and sum for mean.
    float first_sample = 0.0f;
    float sum_local = 0.0f;
    {
    const float p0 = s_params[warp_id][0];
    const float w00 = 1.0f + s_params[warp_id][1];
    const float p2 = s_params[warp_id][2];
    const float p3 = s_params[warp_id][3];
    const float p4 = s_params[warp_id][4];
    const float p5 = s_params[warp_id][5];
    const float p6 = s_params[warp_id][6];
    const float p7 = s_params[warp_id][7];
    const float w11 = 1.0f + s_params[warp_id][8];
    const float p9 = s_params[warp_id][9];
    const float p10 = s_params[warp_id][10];
    const float p11 = s_params[warp_id][11];
    if constexpr (CacheMode == WarpSampleCacheMode::RegCache)
    {
      int cur_x = lane_x0;
      int cur_y = lane_y0;
#pragma unroll
      for (int s = 0; s < kWarpCacheSlots; ++s)
      {
        const int idx = lane + s * 32;
        if (idx < subset_size)
        {
          const int lx = cur_x - subset_radius_x;
          const int ly = cur_y - subset_radius_y;
          bool sampled = false;
          const float value = sampleTarget2d2<UseOnTheFly>(
              tar_data, tar_width, tar_height, poi_x, poi_y,
              p0, w00, p2, p3, p4, p5, p6, p7, w11, p9, p10, p11,
              lx, ly, nan_seen, oob_seen, sampled);
          tar_cache[s] = value;
          if (sampled)
          {
            sum_local += value;
          }
          cur_x += step_x;
          cur_y += step_y;
          if (cur_x >= subset_width)
          {
            cur_x -= subset_width;
            cur_y += 1;
          }
        }
      }
    }
    else if constexpr (CacheMode == WarpSampleCacheMode::SmemCache)
    {
      int cur_x = lane_x0;
      int cur_y = lane_y0;
      for (int idx = lane; idx < subset_size; idx += 32)
      {
        const int lx = cur_x - subset_radius_x;
        const int ly = cur_y - subset_radius_y;
        bool sampled = false;
        const float value = sampleTarget2d2<UseOnTheFly>(
            tar_data, tar_width, tar_height, poi_x, poi_y,
            p0, w00, p2, p3, p4, p5, p6, p7, w11, p9, p10, p11,
            lx, ly, nan_seen, oob_seen, sampled);
        warp_tar_cache[idx] = value;
        if (idx == 0)
        {
          first_sample = value;
        }
        if (sampled)
        {
          sum_local += value;
        }
        cur_x += step_x;
        cur_y += step_y;
        if (cur_x >= subset_width)
        {
          cur_x -= subset_width;
          cur_y += 1;
        }
      }
    }
    else
    {
      int cur_x = lane_x0;
      int cur_y = lane_y0;
      for (int idx = lane; idx < subset_size; idx += 32)
      {
        const int lx = cur_x - subset_radius_x;
        const int ly = cur_y - subset_radius_y;
        bool sampled = false;
        const float value = sampleTarget2d2<UseOnTheFly>(
            tar_data, tar_width, tar_height, poi_x, poi_y,
            p0, w00, p2, p3, p4, p5, p6, p7, w11, p9, p10, p11,
            lx, ly, nan_seen, oob_seen, sampled);
        if (idx == 0)
        {
          first_sample = value;
        }
        if (sampled)
        {
          sum_local += value;
        }
        cur_x += step_x;
        cur_y += step_y;
        if (cur_x >= subset_width)
        {
          cur_x -= subset_width;
          cur_y += 1;
        }
      }
    }

    }

    // OOB tested before NaN, matching OpenCorr & ICGN2D1CudaMvp.
    if (__any_sync(kFullWarp, nan_seen || oob_seen))
    {
      if (__any_sync(kFullWarp, oob_seen))
      {
        oob_rejected = true;
        break;
      }
      failed = true;
    }

    for (int offset = 16; offset > 0; offset >>= 1)
    {
      sum_local += __shfl_down_sync(kFullWarp, sum_local, offset);
    }
    const float tar_mean = __shfl_sync(kFullWarp, sum_local, 0) / static_cast<float>(subset_size);
    const float target_first = __shfl_sync(
        kFullWarp, (CacheMode == WarpSampleCacheMode::RegCache) ? tar_cache[0] : first_sample, 0);

    // Pass 2: Target zero-texture check & zero-mean L2 norm.
    bool varies = false;
    float norm_local = 0.0f;
    if constexpr (CacheMode == WarpSampleCacheMode::RegCache)
    {
#pragma unroll
      for (int s = 0; s < kWarpCacheSlots; ++s)
      {
        if (lane + s * 32 < subset_size)
        {
          varies |= (tar_cache[s] != target_first);
          tar_cache[s] -= tar_mean;
          norm_local += tar_cache[s] * tar_cache[s];
        }
      }
    }
    else if constexpr (CacheMode == WarpSampleCacheMode::SmemCache)
    {
      for (int idx = lane; idx < subset_size; idx += 32)
      {
        const float raw = warp_tar_cache[idx];
        varies |= (raw != target_first);
        const float centered = raw - tar_mean;
        warp_tar_cache[idx] = centered;
        norm_local += centered * centered;
      }
    }
    else
    {
      const float p0 = s_params[warp_id][0];
      const float w00 = 1.0f + s_params[warp_id][1];
      const float p2 = s_params[warp_id][2];
      const float p3 = s_params[warp_id][3];
      const float p4 = s_params[warp_id][4];
      const float p5 = s_params[warp_id][5];
      const float p6 = s_params[warp_id][6];
      const float p7 = s_params[warp_id][7];
      const float w11 = 1.0f + s_params[warp_id][8];
      const float p9 = s_params[warp_id][9];
      const float p10 = s_params[warp_id][10];
      const float p11 = s_params[warp_id][11];
      int cur_x = lane_x0;
      int cur_y = lane_y0;
      for (int idx = lane; idx < subset_size; idx += 32)
      {
        const int lx = cur_x - subset_radius_x;
        const int ly = cur_y - subset_radius_y;
        bool sampled = false;
        const float value = sampleTarget2d2<UseOnTheFly>(
            tar_data, tar_width, tar_height, poi_x, poi_y,
            p0, w00, p2, p3, p4, p5, p6, p7, w11, p9, p10, p11,
            lx, ly, nan_seen, oob_seen, sampled);
        varies |= (value != target_first);
        const float centered = value - tar_mean;
        norm_local += centered * centered;
        cur_x += step_x;
        cur_y += step_y;
        if (cur_x >= subset_width)
        {
          cur_x -= subset_width;
          cur_y += 1;
        }
      }
    }

    if (!__any_sync(kFullWarp, varies))
    {
      failed = true;
    }

    for (int offset = 16; offset > 0; offset >>= 1)
    {
      norm_local += __shfl_down_sync(kFullWarp, norm_local, offset);
    }
    const float tar_norm = sqrtf(fmaxf(__shfl_sync(kFullWarp, norm_local, 0), 1.0e-12f));
    const float norm_scale = poi_ref_norm / tar_norm;

    // Pass 3: Error & factorized steepest-descent numerator accumulation.
    float err_local = 0.0f;
    float num_local[kParamCount] = {};
    if constexpr (CacheMode == WarpSampleCacheMode::RegCache)
    {
      int cur_x = lane_x0;
      int cur_y = lane_y0;
#pragma unroll
      for (int s = 0; s < kWarpCacheSlots; ++s)
      {
        if (lane + s * 32 < subset_size)
        {
          const int lx = cur_x - subset_radius_x;
          const int ly = cur_y - subset_radius_y;
          const ptrdiff_t ref_off =
              static_cast<ptrdiff_t>(center_idx) +
              static_cast<ptrdiff_t>(ly) * static_cast<ptrdiff_t>(ref_width) +
              static_cast<ptrdiff_t>(lx);
          const float ref_zm = ref[ref_off] - poi_ref_mean;
          const float error = tar_cache[s] * norm_scale - ref_zm;
          err_local += error * error;

          const float egx = error * ref_grad_x[ref_off];
          const float egy = error * ref_grad_y[ref_off];
          const float lxf = static_cast<float>(lx);
          const float lyf = static_cast<float>(ly);
          const float phi3 = 0.5f * lxf * lxf;
          const float phi4 = lxf * lyf;
          const float phi5 = 0.5f * lyf * lyf;

          num_local[0] += egx;
          num_local[1] += egx * lxf;
          num_local[2] += egx * lyf;
          num_local[3] += egx * phi3;
          num_local[4] += egx * phi4;
          num_local[5] += egx * phi5;

          num_local[6] += egy;
          num_local[7] += egy * lxf;
          num_local[8] += egy * lyf;
          num_local[9] += egy * phi3;
          num_local[10] += egy * phi4;
          num_local[11] += egy * phi5;

          cur_x += step_x;
          cur_y += step_y;
          if (cur_x >= subset_width)
          {
            cur_x -= subset_width;
            cur_y += 1;
          }
        }
      }
    }
    else if constexpr (CacheMode == WarpSampleCacheMode::SmemCache)
    {
      int cur_x = lane_x0;
      int cur_y = lane_y0;
      for (int idx = lane; idx < subset_size; idx += 32)
      {
        const int lx = cur_x - subset_radius_x;
        const int ly = cur_y - subset_radius_y;
        const ptrdiff_t ref_off =
            static_cast<ptrdiff_t>(center_idx) +
            static_cast<ptrdiff_t>(ly) * static_cast<ptrdiff_t>(ref_width) +
            static_cast<ptrdiff_t>(lx);
        const float ref_zm = ref[ref_off] - poi_ref_mean;
        const float error = warp_tar_cache[idx] * norm_scale - ref_zm;
        err_local += error * error;

        const float egx = error * ref_grad_x[ref_off];
        const float egy = error * ref_grad_y[ref_off];
        const float lxf = static_cast<float>(lx);
        const float lyf = static_cast<float>(ly);
        const float phi3 = 0.5f * lxf * lxf;
        const float phi4 = lxf * lyf;
        const float phi5 = 0.5f * lyf * lyf;

        num_local[0] += egx;
        num_local[1] += egx * lxf;
        num_local[2] += egx * lyf;
        num_local[3] += egx * phi3;
        num_local[4] += egx * phi4;
        num_local[5] += egx * phi5;

        num_local[6] += egy;
        num_local[7] += egy * lxf;
        num_local[8] += egy * lyf;
        num_local[9] += egy * phi3;
        num_local[10] += egy * phi4;
        num_local[11] += egy * phi5;

        cur_x += step_x;
        cur_y += step_y;
        if (cur_x >= subset_width)
        {
          cur_x -= subset_width;
          cur_y += 1;
        }
      }
    }
    else
    {
      const float p0 = s_params[warp_id][0];
      const float w00 = 1.0f + s_params[warp_id][1];
      const float p2 = s_params[warp_id][2];
      const float p3 = s_params[warp_id][3];
      const float p4 = s_params[warp_id][4];
      const float p5 = s_params[warp_id][5];
      const float p6 = s_params[warp_id][6];
      const float p7 = s_params[warp_id][7];
      const float w11 = 1.0f + s_params[warp_id][8];
      const float p9 = s_params[warp_id][9];
      const float p10 = s_params[warp_id][10];
      const float p11 = s_params[warp_id][11];
      int cur_x = lane_x0;
      int cur_y = lane_y0;
      for (int idx = lane; idx < subset_size; idx += 32)
      {
        const int lx = cur_x - subset_radius_x;
        const int ly = cur_y - subset_radius_y;
        bool sampled = false;
        const float value = sampleTarget2d2<UseOnTheFly>(
            tar_data, tar_width, tar_height, poi_x, poi_y,
            p0, w00, p2, p3, p4, p5, p6, p7, w11, p9, p10, p11,
            lx, ly, nan_seen, oob_seen, sampled);
        const float centered = value - tar_mean;
        const ptrdiff_t ref_off =
            static_cast<ptrdiff_t>(center_idx) +
            static_cast<ptrdiff_t>(ly) * static_cast<ptrdiff_t>(ref_width) +
            static_cast<ptrdiff_t>(lx);
        const float ref_zm = ref[ref_off] - poi_ref_mean;
        const float error = centered * norm_scale - ref_zm;
        err_local += error * error;

        const float egx = error * ref_grad_x[ref_off];
        const float egy = error * ref_grad_y[ref_off];
        const float lxf = static_cast<float>(lx);
        const float lyf = static_cast<float>(ly);
        const float phi3 = 0.5f * lxf * lxf;
        const float phi4 = lxf * lyf;
        const float phi5 = 0.5f * lyf * lyf;

        num_local[0] += egx;
        num_local[1] += egx * lxf;
        num_local[2] += egx * lyf;
        num_local[3] += egx * phi3;
        num_local[4] += egx * phi4;
        num_local[5] += egx * phi5;

        num_local[6] += egy;
        num_local[7] += egy * lxf;
        num_local[8] += egy * lyf;
        num_local[9] += egy * phi3;
        num_local[10] += egy * phi4;
        num_local[11] += egy * phi5;

        cur_x += step_x;
        cur_y += step_y;
        if (cur_x >= subset_width)
        {
          cur_x -= subset_width;
          cur_y += 1;
        }
      }
    }

    // 5-step warp butterfly reduction of err_local and 12-dim numerator.
    for (int offset = 16; offset > 0; offset >>= 1)
    {
      err_local += __shfl_down_sync(kFullWarp, err_local, offset);
#pragma unroll
      for (int i = 0; i < kParamCount; ++i)
      {
        num_local[i] += __shfl_down_sync(kFullWarp, num_local[i], offset);
      }
    }
#pragma unroll
    for (int i = 0; i < kParamCount; ++i)
    {
      num_local[i] = __shfl_sync(kFullWarp, num_local[i], 0);
    }

    // 12-lane parallel matvec: dp[lane] = sum_c H^{-1}[lane, c] * num[c] in FP64.
    // Note: error = T_norm - R_norm (OpenCorr sign convention), so dp = +H^{-1} b
    // and W(p) <- W(p) * W(dp)^{-1} applies the negative compositional update.
    if (lane < kParamCount)
    {
      double dp_d = 0.0;
#pragma unroll
      for (int c = 0; c < kParamCount; ++c)
      {
        dp_d += static_cast<double>(s_invh[warp_id][symUpperIdx12(lane, c)]) *
                static_cast<double>(num_local[c]);
      }
      s_dp[warp_id][lane] = static_cast<float>(dp_d);
    }
    __syncwarp(kFullWarp);

    // 6-lane cooperative 6x6 inverse compositional update:
    //   W_6(p) <- W_6(p) * W_6(dp)^{-1}
    // Lanes 0..5 each hold 1 row of [W_6(dp) | I_6] in 12 FP32 scalar registers
    // (matches upstream Eigen::Matrix6f::inverse() with 0 local memory spills).
    float a[6];
    float b[6];
    if (lane < 6)
    {
      const float du = s_dp[warp_id][0];
      const float dux = s_dp[warp_id][1];
      const float duy = s_dp[warp_id][2];
      const float duxx = s_dp[warp_id][3];
      const float duxy = s_dp[warp_id][4];
      const float duyy = s_dp[warp_id][5];
      const float dv = s_dp[warp_id][6];
      const float dvx = s_dp[warp_id][7];
      const float dvy = s_dp[warp_id][8];
      const float dvxx = s_dp[warp_id][9];
      const float dvxy = s_dp[warp_id][10];
      const float dvyy = s_dp[warp_id][11];

      if (lane == 0)
      {
        // oc_deformation.cpp:304-309
        a[0] = 1.0f + 2.0f * dux + dux * dux + du * duxx;
        a[1] = 2.0f * du * duxy + 2.0f * (1.0f + dux) * duy;
        a[2] = duy * duy + du * duyy;
        a[3] = 2.0f * du * (1.0f + dux);
        a[4] = 2.0f * du * duy;
        a[5] = du * du;
      }
      else if (lane == 1)
      {
        // oc_deformation.cpp:312-317
        a[0] = 0.5f * (dv * duxx + 2.0f * (1.0f + dux) * dvx + du * dvxx);
        a[1] = 1.0f + duy * dvx + dux * dvy + dv * duxy + du * dvxy + dvy + dux;
        a[2] = 0.5f * (dv * duyy + 2.0f * duy * (1.0f + dvy) + du * dvyy);
        a[3] = dv + dv * dux + du * dvx;
        a[4] = du + dv * duy + du * dvy;
        a[5] = du * dv;
      }
      else if (lane == 2)
      {
        // oc_deformation.cpp:320-325
        a[0] = dvx * dvx + dv * dvxx;
        a[1] = 2.0f * dv * dvxy + 2.0f * dvx * (1.0f + dvy);
        a[2] = 1.0f + 2.0f * dvy + dvy * dvy + dv * dvyy;
        a[3] = 2.0f * dv * dvx;
        a[4] = 2.0f * dv * (1.0f + dvy);
        a[5] = dv * dv;
      }
      else if (lane == 3)
      {
        // oc_deformation.cpp:328-333
        a[0] = 0.5f * duxx;
        a[1] = duxy;
        a[2] = 0.5f * duyy;
        a[3] = 1.0f + dux;
        a[4] = duy;
        a[5] = du;
      }
      else if (lane == 4)
      {
        // oc_deformation.cpp:336-341
        a[0] = 0.5f * dvxx;
        a[1] = dvxy;
        a[2] = 0.5f * dvyy;
        a[3] = dvx;
        a[4] = 1.0f + dvy;
        a[5] = dv;
      }
      else
      {
        // oc_deformation.cpp:344-349
        a[0] = 0.0f;
        a[1] = 0.0f;
        a[2] = 0.0f;
        a[3] = 0.0f;
        a[4] = 0.0f;
        a[5] = 1.0f;
      }

#pragma unroll
      for (int j = 0; j < 6; ++j)
      {
        b[j] = (lane == j) ? 1.0f : 0.0f;
      }
    }
    else
    {
#pragma unroll
      for (int j = 0; j < 6; ++j)
      {
        a[j] = 0.0f;
        b[j] = 0.0f;
      }
    }

    bool solve_failed = false;
    gaussJordanStep6<0>(lane, a, b, solve_failed);
    if (!solve_failed) gaussJordanStep6<1>(lane, a, b, solve_failed);
    if (!solve_failed) gaussJordanStep6<2>(lane, a, b, solve_failed);
    if (!solve_failed) gaussJordanStep6<3>(lane, a, b, solve_failed);
    if (!solve_failed) gaussJordanStep6<4>(lane, a, b, solve_failed);
    if (!solve_failed) gaussJordanStep6<5>(lane, a, b, solve_failed);

    // Rows 3 & 4 of current W_6(p): lane k (0..5) holds column k of row 3 and row 4.
    float w3_k = 0.0f;
    float w4_k = 0.0f;
    if (lane == 0)
    {
      w3_k = 0.5f * s_params[warp_id][3];
      w4_k = 0.5f * s_params[warp_id][9];
    }
    else if (lane == 1)
    {
      w3_k = s_params[warp_id][4];
      w4_k = s_params[warp_id][10];
    }
    else if (lane == 2)
    {
      w3_k = 0.5f * s_params[warp_id][5];
      w4_k = 0.5f * s_params[warp_id][11];
    }
    else if (lane == 3)
    {
      w3_k = 1.0f + s_params[warp_id][1];
      w4_k = s_params[warp_id][7];
    }
    else if (lane == 4)
    {
      w3_k = s_params[warp_id][2];
      w4_k = 1.0f + s_params[warp_id][8];
    }
    else if (lane == 5)
    {
      w3_k = s_params[warp_id][0];
      w4_k = s_params[warp_id][6];
    }

    // All lanes have finished reading old s_params into w3_k/w4_k.
    __syncwarp(kFullWarp);

    // Evaluate convergence norm and dp sanity on lane 0 before streaming updated params.
    if (lane == 0)
    {
      bool dp_bad = false;
#pragma unroll
      for (int i = 0; i < kParamCount; ++i)
      {
        if (!isfinite(s_dp[warp_id][i]))
        {
          dp_bad = true;
        }
      }

      const float dp0 = s_dp[warp_id][0];
      const float dp1 = s_dp[warp_id][1];
      const float dp2 = s_dp[warp_id][2];
      const float dp3 = s_dp[warp_id][3];
      const float dp4 = s_dp[warp_id][4];
      const float dp5 = s_dp[warp_id][5];
      const float dp6 = s_dp[warp_id][6];
      const float dp7 = s_dp[warp_id][7];
      const float dp8 = s_dp[warp_id][8];
      const float dp9 = s_dp[warp_id][9];
      const float dp10 = s_dp[warp_id][10];
      const float dp11 = s_dp[warp_id][11];

      // Radius-weighted convergence norm matching oc_icgn.cpp:927-946.
      const float rx2 = static_cast<float>(subset_radius_x) * static_cast<float>(subset_radius_x);
      const float ry2 = static_cast<float>(subset_radius_y) * static_cast<float>(subset_radius_y);
      const float rxy2 = rx2 * ry2;
      const float rx4 = 0.25f * rx2 * rx2;
      const float ry4 = 0.25f * ry2 * ry2;

      final_conv = sqrtf(dp0 * dp0
                       + dp1 * dp1 * rx2
                       + dp2 * dp2 * ry2
                       + dp3 * dp3 * rx4
                       + dp4 * dp4 * rxy2
                       + dp5 * dp5 * ry4
                       + dp6 * dp6
                       + dp7 * dp7 * rx2
                       + dp8 * dp8 * ry2
                       + dp9 * dp9 * rx4
                       + dp10 * dp10 * rxy2
                       + dp11 * dp11 * ry4);

      if (dp_bad || !isfinite(final_conv) || fabsf(dp0) > 100.0f || fabsf(dp6) > 100.0f)
      {
        solve_failed = true;
      }

      final_znssd = err_local / fmaxf(poi_ref_norm * poi_ref_norm, 1.0e-12f);
      failed = failed || solve_failed;
    }

    // Stream rows 3 & 4 of W_next = W_6(p) * W_6(dp)^{-1} straight into s_params
    // (eliminates 12 registers for next_w3/next_w4; matches oc_deformation.cpp:286-298).
    const bool update_params = (__shfl_sync(kFullWarp, solve_failed ? 1 : 0, 0) == 0);
#pragma unroll
    for (int c = 0; c < 6; ++c)
    {
      float t3 = (lane < 6) ? (w3_k * b[c]) : 0.0f;
      float t4 = (lane < 6) ? (w4_k * b[c]) : 0.0f;
      t3 += __shfl_down_sync(kFullWarp, t3, 4);
      t4 += __shfl_down_sync(kFullWarp, t4, 4);
      t3 += __shfl_down_sync(kFullWarp, t3, 2);
      t4 += __shfl_down_sync(kFullWarp, t4, 2);
      t3 += __shfl_down_sync(kFullWarp, t3, 1);
      t4 += __shfl_down_sync(kFullWarp, t4, 1);
      if (lane == 0 && update_params)
      {
        if (c == 0)
        {
          s_params[warp_id][3] = t3 * 2.0f;
          s_params[warp_id][9] = t4 * 2.0f;
        }
        else if (c == 1)
        {
          s_params[warp_id][4] = t3;
          s_params[warp_id][10] = t4;
        }
        else if (c == 2)
        {
          s_params[warp_id][5] = t3 * 2.0f;
          s_params[warp_id][11] = t4 * 2.0f;
        }
        else if (c == 3)
        {
          s_params[warp_id][1] = t3 - 1.0f;
          s_params[warp_id][7] = t4;
        }
        else if (c == 4)
        {
          s_params[warp_id][2] = t3;
          s_params[warp_id][8] = t4 - 1.0f;
        }
        else
        {
          s_params[warp_id][0] = t3;
          s_params[warp_id][6] = t4;
        }
      }
    }

    final_conv = __shfl_sync(kFullWarp, final_conv, 0);
    int failed_flag = failed ? 1 : 0;
    failed_flag = __shfl_sync(kFullWarp, failed_flag, 0);
    failed = (failed_flag != 0);
    __syncwarp(kFullWarp);

    if (failed || final_conv < conv_criterion)
    {
      break;
    }
  }

  if (lane == 0)
  {
    if (oob_rejected)
    {
      for (int i = 0; i < kParamCount; ++i)
      {
        poi_out[poi_idx].p[i] = poi->p[i];
      }
      poi_out[poi_idx].zncc = kOobRejectZncc;
      poi_out[poi_idx].status = kOobRejectZncc;
      poi_out[poi_idx].iteration = 0.0f;
      poi_out[poi_idx].convergence = 0.0f;
      return;
    }

    bool any_non_finite = !isfinite(final_znssd);
    for (int i = 0; i < kParamCount; ++i)
    {
      const float val = s_params[warp_id][i];
      poi_out[poi_idx].p[i] = val;
      if (!isfinite(val))
      {
        any_non_finite = true;
      }
    }
    poi_out[poi_idx].iteration = static_cast<float>(iteration);
    poi_out[poi_idx].convergence = final_conv;

    if (failed || any_non_finite)
    {
      for (int i = 0; i < kParamCount; ++i)
      {
        poi_out[poi_idx].p[i] = poi->p[i];
      }
      poi_out[poi_idx].zncc = -5.0f;
      poi_out[poi_idx].status = -5.0f;
    }
    else
    {
      poi_out[poi_idx].zncc = 0.5f * (2.0f - final_znssd);
      const bool unconverged = (final_conv >= conv_criterion && iteration >= stop_condition);
      poi_out[poi_idx].status = unconverged ? -4.0f : 1.0f;
      if (unconverged)
      {
        poi_out[poi_idx].zncc = -4.0f;
      }
    }
  }
}

__global__ void seedSequence2d2Kernel(const GpuPoi2D2Input* __restrict__ init_in,
                                      const GpuPoi2D2Output* __restrict__ prev_out,
                                      const float* __restrict__ ext_uv_seeds,
                                      GpuPoi2D2Input* __restrict__ cur_in,
                                      int poi_count,
                                      int use_prev_warm_start,
                                      float warm_zncc_threshold)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= poi_count)
  {
    return;
  }

  GpuPoi2D2Input dst = init_in[idx];
  dst.initial_zncc = 0.0f;

  bool seeded_from_prev = false;
  if (use_prev_warm_start && prev_out != nullptr)
  {
    const GpuPoi2D2Output& prev = prev_out[idx];
    if (prev.status >= 0.0f && isfinite(prev.zncc) && prev.zncc >= warm_zncc_threshold)
    {
#pragma unroll
      for (int i = 0; i < kParamCount; ++i)
      {
        dst.p[i] = prev.p[i];
      }
      seeded_from_prev = true;
    }
  }

  if (!seeded_from_prev && ext_uv_seeds != nullptr)
  {
#pragma unroll
    for (int i = 0; i < kParamCount; ++i)
    {
      dst.p[i] = 0.0f;
    }
    dst.p[0] = ext_uv_seeds[static_cast<size_t>(idx) * 2ULL];
    dst.p[6] = ext_uv_seeds[static_cast<size_t>(idx) * 2ULL + 1ULL];
  }

  cur_in[idx] = dst;
}

__global__ void packSecondOrder52Kernel(const GpuPoi2D2Output* __restrict__ poi_out,
                                        SecondOrder52Record* __restrict__ packed,
                                        uint32_t* __restrict__ valid_count,
                                        int poi_count)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  bool is_valid = false;
  if (idx < poi_count)
  {
    const GpuPoi2D2Output& src = poi_out[idx];
    SecondOrder52Record rec;
#pragma unroll
    for (int i = 0; i < kParamCount; ++i)
    {
      rec.p[i] = src.p[i];
    }
    rec.zncc = src.zncc;
    packed[idx] = rec;
    is_valid = isfinite(src.zncc) && (src.zncc >= 0.0f);
  }

  const unsigned mask = __ballot_sync(0xffffffffu, is_valid);
  if ((threadIdx.x & 31) == 0 && mask != 0u)
  {
    atomicAdd(valid_count, static_cast<uint32_t>(__popc(mask)));
  }
}

void launchIterationKernel(const float* tar_data, int tar_width, int tar_height,
                           InterpMode resolved_mode,
                           const float* d_ref_grad_x, const float* d_ref_grad_y,
                           int ref_width,
                           const GpuPoi2D2Input* d_poi_in,
                           int rx, int ry, int subset_size,
                           float conv_criterion, int stop_condition,
                           const float* d_ref,
                           const float* d_ref_mean,
                           const float* d_ref_norm,
                           const float* d_inv_hessian,
                           const GpuPoi2D2Output* d_poi_precompute,
                           GpuPoi2D2Output* d_poi_out,
                           int poi_count,
                           int max_optin_smem,
                           cudaStream_t stream)
{
  if (poi_count <= 0)
  {
    return;
  }
  const int grid = (poi_count + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const bool use_onthefly = (resolved_mode == InterpMode::OnTheFly);

  if (subset_size <= 32 * kWarpCacheSlots)
  {
    if (use_onthefly)
    {
      icgn2d2IterationKernelWarp<WarpSampleCacheMode::RegCache, true>
          <<<grid, kWarpBlockSize, 0, stream>>>(
              tar_data, tar_width, tar_height, d_ref_grad_x, d_ref_grad_y, ref_width,
              d_poi_in, rx, ry, subset_size, conv_criterion, stop_condition,
              d_ref, d_ref_mean, d_ref_norm, d_inv_hessian, d_poi_precompute, d_poi_out, poi_count);
    }
    else
    {
      icgn2d2IterationKernelWarp<WarpSampleCacheMode::RegCache, false>
          <<<grid, kWarpBlockSize, 0, stream>>>(
              tar_data, tar_width, tar_height, d_ref_grad_x, d_ref_grad_y, ref_width,
              d_poi_in, rx, ry, subset_size, conv_criterion, stop_condition,
              d_ref, d_ref_mean, d_ref_norm, d_inv_hessian, d_poi_precompute, d_poi_out, poi_count);
    }
    return;
  }

  const size_t dyn_smem =
      static_cast<size_t>(kWarpsPerBlock) * static_cast<size_t>(subset_size) * sizeof(float);
  constexpr size_t kStaticSmemMargin = 2048ULL;
  if (max_optin_smem > static_cast<int>(kStaticSmemMargin) &&
      dyn_smem <= static_cast<size_t>(max_optin_smem) - kStaticSmemMargin)
  {
    if (use_onthefly)
    {
      if (dyn_smem > 46080ULL)
      {
        checkCuda(cudaFuncSetAttribute(
                      icgn2d2IterationKernelWarp<WarpSampleCacheMode::SmemCache, true>,
                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                      static_cast<int>(dyn_smem)),
                  "cudaFuncSetAttribute(SmemCache, OnTheFly)");
      }
      icgn2d2IterationKernelWarp<WarpSampleCacheMode::SmemCache, true>
          <<<grid, kWarpBlockSize, dyn_smem, stream>>>(
              tar_data, tar_width, tar_height, d_ref_grad_x, d_ref_grad_y, ref_width,
              d_poi_in, rx, ry, subset_size, conv_criterion, stop_condition,
              d_ref, d_ref_mean, d_ref_norm, d_inv_hessian, d_poi_precompute, d_poi_out, poi_count);
    }
    else
    {
      if (dyn_smem > 46080ULL)
      {
        checkCuda(cudaFuncSetAttribute(
                      icgn2d2IterationKernelWarp<WarpSampleCacheMode::SmemCache, false>,
                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                      static_cast<int>(dyn_smem)),
                  "cudaFuncSetAttribute(SmemCache, Lut)");
      }
      icgn2d2IterationKernelWarp<WarpSampleCacheMode::SmemCache, false>
          <<<grid, kWarpBlockSize, dyn_smem, stream>>>(
              tar_data, tar_width, tar_height, d_ref_grad_x, d_ref_grad_y, ref_width,
              d_poi_in, rx, ry, subset_size, conv_criterion, stop_condition,
              d_ref, d_ref_mean, d_ref_norm, d_inv_hessian, d_poi_precompute, d_poi_out, poi_count);
    }
    return;
  }

  if (use_onthefly)
  {
    icgn2d2IterationKernelWarp<WarpSampleCacheMode::NoCache, true>
        <<<grid, kWarpBlockSize, 0, stream>>>(
            tar_data, tar_width, tar_height, d_ref_grad_x, d_ref_grad_y, ref_width,
            d_poi_in, rx, ry, subset_size, conv_criterion, stop_condition,
            d_ref, d_ref_mean, d_ref_norm, d_inv_hessian, d_poi_precompute, d_poi_out, poi_count);
  }
  else
  {
    icgn2d2IterationKernelWarp<WarpSampleCacheMode::NoCache, false>
        <<<grid, kWarpBlockSize, 0, stream>>>(
            tar_data, tar_width, tar_height, d_ref_grad_x, d_ref_grad_y, ref_width,
            d_poi_in, rx, ry, subset_size, conv_criterion, stop_condition,
            d_ref, d_ref_mean, d_ref_norm, d_inv_hessian, d_poi_precompute, d_poi_out, poi_count);
  }
}

} // namespace

struct ICGN2D2CudaBackend
{
  int subset_radius_x = 7;
  int subset_radius_y = 7;
  float conv_criterion = 0.001f;
  int stop_condition = 10;
  int device_id = 0;
  int max_optin_smem = 49152;
  InterpMode interp_mode = InterpMode::Auto;
  InterpMode resolved_interp_mode = InterpMode::Lut;

  const opencorr::Image2D* ref_img = nullptr;
  const opencorr::Image2D* tar_img = nullptr;
  bool ref_ready = false;
  bool tar_ready = false;
  bool poi_layout_ready = false;

  // External borrowed target device view (row-major float32).
  const float* borrowed_d_tar = nullptr;
  int borrowed_tar_w = 0;
  int borrowed_tar_h = 0;

  cudaStream_t stream = nullptr;

  // Reference image & gradients on device.
  float* d_ref_col_tmp = nullptr;
  size_t d_ref_col_cap = 0;
  float* d_ref = nullptr;
  float* d_ref_grad_x = nullptr;
  float* d_ref_grad_y = nullptr;
  size_t ref_pixel_cap = 0;
  int ref_width = 0;
  int ref_height = 0;

  // Target image & optional 64 B/px LUT on device.
  float* d_tar_col_tmp = nullptr;
  size_t d_tar_col_cap = 0;
  float* d_tar_owned = nullptr;
  size_t tar_pixel_cap = 0;
  float* d_tar_b = nullptr;
  size_t tar_b_pixel_cap = 0;
  int tar_width = 0;
  int tar_height = 0;

  // Per-POI precomputed reference data & compute/sequence buffers.
  size_t poi_cap = 0;
  size_t poi_count = 0;
  std::vector<float> prepared_poi_xy; // 2 * poi_count

  float* d_ref_mean = nullptr;
  float* d_ref_norm = nullptr;
  float* d_inv_hessian = nullptr; // poi_cap * 78 floats
  GpuPoi2D2Output* d_poi_precompute = nullptr;

  GpuPoi2D2Input* d_poi_in = nullptr;
  GpuPoi2D2Output* d_poi_out = nullptr;
  GpuPoi2D2Input* d_seq_init = nullptr;
  GpuPoi2D2Output* d_seq_prev = nullptr;
  SecondOrder52Record* d_pack_buf = nullptr;
  uint32_t* d_valid_count = nullptr;
  uint32_t* h_valid_count_pinned = nullptr;
  bool has_prev_frame = false;
  bool has_packed_output = false;

  // Pinned host staging buffers for compute(std::vector<POI2D>&).
  GpuPoi2D2Input* h_poi_in_pinned = nullptr;
  GpuPoi2D2Output* h_poi_out_pinned = nullptr;
  size_t h_poi_pinned_cap = 0;

  ICGN2D2ProfileStats profile_stats;

  ICGN2D2CudaBackend(int rx, int ry, float conv, int max_iter, int dev_id, InterpMode mode)
      : subset_radius_x(rx),
        subset_radius_y(ry),
        conv_criterion(conv),
        stop_condition(max_iter),
        device_id(dev_id),
        interp_mode(mode)
  {
    checkCuda(cudaSetDevice(device_id), "cudaSetDevice");
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id) ==
            cudaSuccess &&
        optin > 0)
    {
      max_optin_smem = optin;
    }
    checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    checkCuda(cudaMalloc(&d_valid_count, sizeof(uint32_t)), "cudaMalloc(d_valid_count)");
    checkCuda(cudaMallocHost(&h_valid_count_pinned, sizeof(uint32_t)),
              "cudaMallocHost(h_valid_count_pinned)");
  }

  ~ICGN2D2CudaBackend() noexcept
  {
    const cudaError_t set_err = cudaSetDevice(device_id);
    if (set_err != cudaSuccess)
    {
      return;
    }
    if (stream != nullptr)
    {
      (void)cudaStreamSynchronize(stream);
      (void)cudaStreamDestroy(stream);
    }
    auto freeDev = [](auto*& ptr) {
      if (ptr != nullptr)
      {
        (void)cudaFree(ptr);
        ptr = nullptr;
      }
    };
    auto freeHost = [](auto*& ptr) {
      if (ptr != nullptr)
      {
        (void)cudaFreeHost(ptr);
        ptr = nullptr;
      }
    };
    freeDev(d_ref_col_tmp);
    freeDev(d_ref);
    freeDev(d_ref_grad_x);
    freeDev(d_ref_grad_y);
    freeDev(d_tar_col_tmp);
    freeDev(d_tar_owned);
    freeDev(d_tar_b);
    freeDev(d_ref_mean);
    freeDev(d_ref_norm);
    freeDev(d_inv_hessian);
    freeDev(d_poi_precompute);
    freeDev(d_poi_in);
    freeDev(d_poi_out);
    freeDev(d_seq_init);
    freeDev(d_seq_prev);
    freeDev(d_pack_buf);
    freeDev(d_valid_count);
    freeHost(h_valid_count_pinned);
    freeHost(h_poi_in_pinned);
    freeHost(h_poi_out_pinned);
  }

  void ensureRefBuffers(size_t pixels)
  {
    if (pixels <= ref_pixel_cap)
    {
      return;
    }
    if (d_ref_col_tmp) cudaFree(d_ref_col_tmp);
    if (d_ref) cudaFree(d_ref);
    if (d_ref_grad_x) cudaFree(d_ref_grad_x);
    if (d_ref_grad_y) cudaFree(d_ref_grad_y);
    d_ref_col_tmp = d_ref = d_ref_grad_x = d_ref_grad_y = nullptr;
    ref_pixel_cap = 0;

    const size_t bytes = pixels * sizeof(float);
    checkCuda(cudaMalloc(&d_ref_col_tmp, bytes), "cudaMalloc(d_ref_col_tmp)");
    checkCuda(cudaMalloc(&d_ref, bytes), "cudaMalloc(d_ref)");
    checkCuda(cudaMalloc(&d_ref_grad_x, bytes), "cudaMalloc(d_ref_grad_x)");
    checkCuda(cudaMalloc(&d_ref_grad_y, bytes), "cudaMalloc(d_ref_grad_y)");
    ref_pixel_cap = pixels;
    d_ref_col_cap = pixels;
  }

  void ensureTarOwnedBuffers(size_t pixels)
  {
    if (pixels <= tar_pixel_cap)
    {
      return;
    }
    if (d_tar_col_tmp) cudaFree(d_tar_col_tmp);
    if (d_tar_owned) cudaFree(d_tar_owned);
    d_tar_col_tmp = d_tar_owned = nullptr;
    tar_pixel_cap = 0;

    const size_t bytes = pixels * sizeof(float);
    checkCuda(cudaMalloc(&d_tar_col_tmp, bytes), "cudaMalloc(d_tar_col_tmp)");
    checkCuda(cudaMalloc(&d_tar_owned, bytes), "cudaMalloc(d_tar_owned)");
    tar_pixel_cap = pixels;
    d_tar_col_cap = pixels;
  }

  void ensureTarLutBuffer(size_t pixels)
  {
    if (pixels <= tar_b_pixel_cap && d_tar_b != nullptr)
    {
      return;
    }
    if (d_tar_b)
    {
      cudaFree(d_tar_b);
      d_tar_b = nullptr;
      tar_b_pixel_cap = 0;
    }
    checkCuda(cudaMalloc(&d_tar_b, pixels * 16ULL * sizeof(float)), "cudaMalloc(d_tar_b)");
    tar_b_pixel_cap = pixels;
  }

  void releaseTarLutBuffer() noexcept
  {
    if (d_tar_b != nullptr)
    {
      (void)cudaFree(d_tar_b);
      d_tar_b = nullptr;
      tar_b_pixel_cap = 0;
    }
  }

  void ensurePoiBuffers(size_t count)
  {
    if (count <= poi_cap)
    {
      return;
    }
    auto freeDev = [](auto*& ptr) {
      if (ptr != nullptr)
      {
        cudaFree(ptr);
        ptr = nullptr;
      }
    };
    freeDev(d_ref_mean);
    freeDev(d_ref_norm);
    freeDev(d_inv_hessian);
    freeDev(d_poi_precompute);
    freeDev(d_poi_in);
    freeDev(d_poi_out);
    freeDev(d_seq_init);
    freeDev(d_seq_prev);
    freeDev(d_pack_buf);
    poi_cap = 0;

    checkCuda(cudaMalloc(&d_ref_mean, count * sizeof(float)), "cudaMalloc(d_ref_mean)");
    checkCuda(cudaMalloc(&d_ref_norm, count * sizeof(float)), "cudaMalloc(d_ref_norm)");
    checkCuda(cudaMalloc(&d_inv_hessian, count * static_cast<size_t>(kInvHessianSymCount) * sizeof(float)),
              "cudaMalloc(d_inv_hessian)");
    checkCuda(cudaMalloc(&d_poi_precompute, count * sizeof(GpuPoi2D2Output)),
              "cudaMalloc(d_poi_precompute)");
    checkCuda(cudaMalloc(&d_poi_in, count * sizeof(GpuPoi2D2Input)), "cudaMalloc(d_poi_in)");
    checkCuda(cudaMalloc(&d_poi_out, count * sizeof(GpuPoi2D2Output)), "cudaMalloc(d_poi_out)");
    checkCuda(cudaMalloc(&d_seq_init, count * sizeof(GpuPoi2D2Input)), "cudaMalloc(d_seq_init)");
    checkCuda(cudaMalloc(&d_seq_prev, count * sizeof(GpuPoi2D2Output)), "cudaMalloc(d_seq_prev)");
    checkCuda(cudaMalloc(&d_pack_buf, count * sizeof(SecondOrder52Record)),
              "cudaMalloc(d_pack_buf)");
    poi_cap = count;
  }

  void ensureHostPinnedPoiBuffers(size_t count)
  {
    if (count <= h_poi_pinned_cap)
    {
      return;
    }
    if (h_poi_in_pinned) cudaFreeHost(h_poi_in_pinned);
    if (h_poi_out_pinned) cudaFreeHost(h_poi_out_pinned);
    h_poi_in_pinned = nullptr;
    h_poi_out_pinned = nullptr;
    h_poi_pinned_cap = 0;

    checkCuda(cudaMallocHost(&h_poi_in_pinned, count * sizeof(GpuPoi2D2Input)),
              "cudaMallocHost(h_poi_in_pinned)");
    checkCuda(cudaMallocHost(&h_poi_out_pinned, count * sizeof(GpuPoi2D2Output)),
              "cudaMallocHost(h_poi_out_pinned)");
    h_poi_pinned_cap = count;
  }

  bool layoutMatches(const std::vector<opencorr::POI2D>& pois) const noexcept
  {
    if (!poi_layout_ready || pois.size() != poi_count)
    {
      return false;
    }
    for (size_t i = 0; i < poi_count; ++i)
    {
      if (prepared_poi_xy[2 * i] != pois[i].x || prepared_poi_xy[2 * i + 1] != pois[i].y)
      {
        return false;
      }
    }
    return true;
  }

  const float* activeTarDataForKernel() const noexcept
  {
    if (resolved_interp_mode == InterpMode::OnTheFly)
    {
      return (borrowed_d_tar != nullptr) ? borrowed_d_tar : d_tar_owned;
    }
    return d_tar_b;
  }
};

ICGN2D2CudaBackend* icgn2d2CudaCreateBackend(int rx, int ry, float conv, int max_iter,
                                             int device_id, InterpMode interp_mode)
{
  return new ICGN2D2CudaBackend(rx, ry, conv, max_iter, device_id, interp_mode);
}

void icgn2d2CudaDestroyBackend(ICGN2D2CudaBackend* backend) noexcept
{
  delete backend;
}

void icgn2d2CudaSetInterpMode(ICGN2D2CudaBackend& backend, InterpMode mode)
{
  if (backend.interp_mode != mode)
  {
    backend.interp_mode = mode;
    backend.tar_ready = false;
  }
}

InterpMode icgn2d2CudaGetInterpMode(const ICGN2D2CudaBackend& backend) noexcept
{
  return backend.interp_mode;
}

InterpMode icgn2d2CudaGetResolvedInterpMode(const ICGN2D2CudaBackend& backend) noexcept
{
  return backend.resolved_interp_mode;
}

void icgn2d2CudaSetRefImage(ICGN2D2CudaBackend& backend, const opencorr::Image2D& ref_img)
{
  backend.ref_img = &ref_img;
  backend.ref_ready = false;
  backend.poi_layout_ready = false;
  backend.has_prev_frame = false;
  backend.has_packed_output = false;
}

void icgn2d2CudaSetTarImage(ICGN2D2CudaBackend& backend, const opencorr::Image2D& tar_img)
{
  backend.tar_img = &tar_img;
  backend.borrowed_d_tar = nullptr;
  backend.borrowed_tar_w = 0;
  backend.borrowed_tar_h = 0;
  backend.tar_ready = false;
}

void icgn2d2CudaSetTarDeviceView(ICGN2D2CudaBackend& backend, const float* d_tar, int w, int h)
{
  if (d_tar == nullptr || w <= 0 || h <= 0)
  {
    throw std::invalid_argument("ICGN2D2Cuda::setTarDeviceView requires valid device pointer and dimensions");
  }
  backend.tar_img = nullptr;
  backend.borrowed_d_tar = d_tar;
  backend.borrowed_tar_w = w;
  backend.borrowed_tar_h = h;
  backend.tar_ready = false;
}

bool icgn2d2CudaHasPreparedReference(const ICGN2D2CudaBackend& backend,
                                     const opencorr::Image2D& ref) noexcept
{
  return backend.ref_img == &ref && backend.ref_ready && backend.poi_layout_ready;
}

void icgn2d2CudaPrepareRef(ICGN2D2CudaBackend& backend)
{
  if (backend.ref_img == nullptr)
  {
    throw std::invalid_argument("ICGN2D2Cuda::prepareRef requires a reference image");
  }
  const int w = backend.ref_img->width;
  const int h = backend.ref_img->height;
  if (w <= 4 || h <= 4 || backend.ref_img->eg_mat.cols() != w || backend.ref_img->eg_mat.rows() != h)
  {
    throw std::invalid_argument("ICGN2D2Cuda::prepareRef received invalid reference image dimensions");
  }

  const double t0 = wallSeconds();
  checkCuda(cudaSetDevice(backend.device_id), "cudaSetDevice(prepareRef)");
  const size_t pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
  backend.ensureRefBuffers(pixels);

  // Eigen::MatrixXf is column-major (height rows x width cols). Upload once and transpose on GPU.
  checkCuda(cudaMemcpyAsync(backend.d_ref_col_tmp, backend.ref_img->eg_mat.data(),
                            pixels * sizeof(float), cudaMemcpyHostToDevice, backend.stream),
            "cudaMemcpyAsync(ref)");

  const dim3 trans_block(32, 8);
  const dim3 trans_grid((w + 31) / 32, (h + 31) / 32);
  transposeColToRow2d2Kernel<<<trans_grid, trans_block, 0, backend.stream>>>(
      backend.d_ref_col_tmp, backend.d_ref, w, h);

  const dim3 grad_block(16, 16);
  const dim3 grad_grid((w + 15) / 16, (h + 15) / 16);
  gradient2d2Kernel<<<grad_grid, grad_block, 0, backend.stream>>>(
      backend.d_ref, w, h, backend.d_ref_grad_x, backend.d_ref_grad_y);

  checkCuda(cudaGetLastError(), "prepareRef kernels");
  checkCuda(cudaStreamSynchronize(backend.stream), "cudaStreamSynchronize(prepareRef)");

  backend.ref_width = w;
  backend.ref_height = h;
  backend.ref_ready = true;
  backend.poi_layout_ready = false;
  backend.profile_stats.prepare_ref_calls += 1;
  backend.profile_stats.prepare_ref_total_sec += wallSeconds() - t0;
}

void icgn2d2CudaPrepareRefPois(ICGN2D2CudaBackend& backend,
                               const std::vector<opencorr::POI2D>& poi_queue)
{
  if (!backend.ref_ready)
  {
    icgn2d2CudaPrepareRef(backend);
  }
  const double t0 = wallSeconds();
  checkCuda(cudaSetDevice(backend.device_id), "cudaSetDevice(prepareRefPois)");

  const size_t n = poi_queue.size();
  backend.poi_count = n;
  backend.prepared_poi_xy.resize(n * 2);
  backend.has_prev_frame = false;
  backend.has_packed_output = false;

  if (n == 0)
  {
    backend.poi_layout_ready = true;
    return;
  }

  backend.ensurePoiBuffers(n);
  backend.ensureHostPinnedPoiBuffers(n);

  for (size_t i = 0; i < n; ++i)
  {
    const auto& src = poi_queue[i];
    backend.prepared_poi_xy[2 * i] = src.x;
    backend.prepared_poi_xy[2 * i + 1] = src.y;
    GpuPoi2D2Input& dst = backend.h_poi_in_pinned[i];
    dst.x = src.x;
    dst.y = src.y;
    std::memcpy(dst.p, src.deformation.p, sizeof(dst.p));
    dst.initial_zncc = src.result.zncc;
  }

  checkCuda(cudaMemcpyAsync(backend.d_seq_init, backend.h_poi_in_pinned,
                            n * sizeof(GpuPoi2D2Input), cudaMemcpyHostToDevice, backend.stream),
            "cudaMemcpyAsync(d_seq_init)");

  const int subset_size = (2 * backend.subset_radius_x + 1) * (2 * backend.subset_radius_y + 1);
  precomputePoi2d2Kernel<<<static_cast<unsigned int>(n), kPrecomputeBlockSize, 0, backend.stream>>>(
      backend.d_ref, backend.d_ref_grad_x, backend.d_ref_grad_y,
      backend.ref_width, backend.ref_height,
      backend.d_seq_init,
      backend.subset_radius_x, backend.subset_radius_y, subset_size,
      backend.d_ref_mean, backend.d_ref_norm, backend.d_inv_hessian, backend.d_poi_precompute);
  checkCuda(cudaGetLastError(), "precomputePoi2d2Kernel");
  checkCuda(cudaStreamSynchronize(backend.stream), "cudaStreamSynchronize(precomputePoi2d2)");

  backend.poi_layout_ready = true;
  backend.profile_stats.prepare_ref_total_sec += wallSeconds() - t0;
}

void icgn2d2CudaPrepareTar(ICGN2D2CudaBackend& backend)
{
  const bool from_device = (backend.borrowed_d_tar != nullptr);
  if (!from_device && backend.tar_img == nullptr)
  {
    throw std::invalid_argument("ICGN2D2Cuda::prepareTar requires a target image or device view");
  }

  const int w = from_device ? backend.borrowed_tar_w : backend.tar_img->width;
  const int h = from_device ? backend.borrowed_tar_h : backend.tar_img->height;
  if (w <= 4 || h <= 4)
  {
    throw std::invalid_argument("ICGN2D2Cuda::prepareTar received invalid target dimensions");
  }
  if (!from_device && (backend.tar_img->eg_mat.cols() != w || backend.tar_img->eg_mat.rows() != h))
  {
    throw std::invalid_argument("ICGN2D2Cuda::prepareTar target Eigen matrix shape mismatch");
  }

  const double t0 = wallSeconds();
  checkCuda(cudaSetDevice(backend.device_id), "cudaSetDevice(prepareTar)");

  const size_t pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
  const InterpMode resolved = resolveInterpModeForDims(backend.interp_mode, w, h);
  backend.resolved_interp_mode = resolved;
  backend.profile_stats.last_resolved_interp_mode = resolved;

  const float* d_tar_src = backend.borrowed_d_tar;
  if (!from_device)
  {
    backend.ensureTarOwnedBuffers(pixels);
    checkCuda(cudaMemcpyAsync(backend.d_tar_col_tmp, backend.tar_img->eg_mat.data(),
                              pixels * sizeof(float), cudaMemcpyHostToDevice, backend.stream),
              "cudaMemcpyAsync(tar)");
    const dim3 trans_block(32, 8);
    const dim3 trans_grid((w + 31) / 32, (h + 31) / 32);
    transposeColToRow2d2Kernel<<<trans_grid, trans_block, 0, backend.stream>>>(
        backend.d_tar_col_tmp, backend.d_tar_owned, w, h);
    d_tar_src = backend.d_tar_owned;
  }

  if (resolved == InterpMode::Lut)
  {
    backend.ensureTarLutBuffer(pixels);
    const dim3 b_block(16, 16);
    const dim3 b_grid((w + 15) / 16, (h + 15) / 16);
    precomputeBMatrix2d2Kernel<<<b_grid, b_block, 0, backend.stream>>>(
        d_tar_src, w, h, backend.d_tar_b);
  }
  else
  {
    // OnTheFly mode: drop any previously allocated 64 B/px LUT immediately.
    backend.releaseTarLutBuffer();
  }

  if (!from_device || resolved == InterpMode::Lut)
  {
    checkCuda(cudaGetLastError(), "prepareTar kernels");
    checkCuda(cudaStreamSynchronize(backend.stream), "cudaStreamSynchronize(prepareTar)");
  }

  backend.tar_width = w;
  backend.tar_height = h;
  backend.tar_ready = true;
  backend.profile_stats.prepare_tar_calls += 1;
  backend.profile_stats.prepare_tar_total_sec += wallSeconds() - t0;
}

void icgn2d2CudaCompute(ICGN2D2CudaBackend& backend, std::vector<opencorr::POI2D>& poi_queue)
{
  const double t0 = wallSeconds();
  if (!backend.ref_ready)
  {
    icgn2d2CudaPrepareRef(backend);
  }
  if (!backend.tar_ready)
  {
    icgn2d2CudaPrepareTar(backend);
  }
  const size_t n = poi_queue.size();
  if (n == 0)
  {
    return;
  }

  if (!backend.layoutMatches(poi_queue))
  {
    icgn2d2CudaPrepareRefPois(backend, poi_queue);
  }

  checkCuda(cudaSetDevice(backend.device_id), "cudaSetDevice(compute)");
  backend.ensurePoiBuffers(n);
  backend.ensureHostPinnedPoiBuffers(n);

  for (size_t i = 0; i < n; ++i)
  {
    const auto& src = poi_queue[i];
    GpuPoi2D2Input& dst = backend.h_poi_in_pinned[i];
    dst.x = src.x;
    dst.y = src.y;
    std::memcpy(dst.p, src.deformation.p, sizeof(dst.p));
    dst.initial_zncc = src.result.zncc;
  }

  checkCuda(cudaMemcpyAsync(backend.d_poi_in, backend.h_poi_in_pinned,
                            n * sizeof(GpuPoi2D2Input), cudaMemcpyHostToDevice, backend.stream),
            "cudaMemcpyAsync(d_poi_in)");

  const double tk0 = wallSeconds();
  const int subset_size = (2 * backend.subset_radius_x + 1) * (2 * backend.subset_radius_y + 1);
  launchIterationKernel(backend.activeTarDataForKernel(), backend.tar_width, backend.tar_height,
                        backend.resolved_interp_mode,
                        backend.d_ref_grad_x, backend.d_ref_grad_y, backend.ref_width,
                        backend.d_poi_in,
                        backend.subset_radius_x, backend.subset_radius_y, subset_size,
                        backend.conv_criterion, backend.stop_condition,
                        backend.d_ref, backend.d_ref_mean, backend.d_ref_norm,
                        backend.d_inv_hessian, backend.d_poi_precompute,
                        backend.d_poi_out, static_cast<int>(n),
                        backend.max_optin_smem, backend.stream);
  checkCuda(cudaGetLastError(), "icgn2d2IterationKernelWarp");

  checkCuda(cudaMemcpyAsync(backend.h_poi_out_pinned, backend.d_poi_out,
                            n * sizeof(GpuPoi2D2Output), cudaMemcpyDeviceToHost, backend.stream),
            "cudaMemcpyAsync(d_poi_out)");
  checkCuda(cudaStreamSynchronize(backend.stream), "cudaStreamSynchronize(compute)");
  const double tk1 = wallSeconds();

  for (size_t i = 0; i < n; ++i)
  {
    auto& dst = poi_queue[i];
    const GpuPoi2D2Output& out = backend.h_poi_out_pinned[i];
    const float u0 = dst.deformation.u;
    const float v0 = dst.deformation.v;
    std::memcpy(dst.deformation.p, out.p, sizeof(out.p));
    dst.result.u0 = u0;
    dst.result.v0 = v0;
    dst.result.zncc = out.zncc;
    dst.result.iteration = out.iteration;
    dst.result.convergence = out.convergence;
    dst.subset_radius.x = backend.subset_radius_x;
    dst.subset_radius.y = backend.subset_radius_y;
  }

  backend.profile_stats.compute_calls += 1;
  backend.profile_stats.compute_kernel_sec += (tk1 - tk0);
  backend.profile_stats.compute_total_sec += wallSeconds() - t0;
}

void icgn2d2CudaResetSequenceState(ICGN2D2CudaBackend& backend)
{
  backend.has_prev_frame = false;
  backend.has_packed_output = false;
}

uint32_t icgn2d2CudaStepSequenceFrame(ICGN2D2CudaBackend& backend,
                                      const opencorr::Image2D* host_tar_or_null,
                                      const float* d_tar_row_major_or_null,
                                      int w, int h,
                                      const float* d_external_uv_seeds_or_null,
                                      bool use_prev_warm_start,
                                      float* pinned_dst_or_null,
                                      size_t dst_bytes_capacity)
{
  if (!backend.ref_ready || !backend.poi_layout_ready)
  {
    throw std::logic_error("ICGN2D2Cuda::stepSequenceFrame requires prepareRef(poi_queue) first");
  }
  if (host_tar_or_null != nullptr && d_tar_row_major_or_null != nullptr)
  {
    throw std::invalid_argument(
        "ICGN2D2Cuda::stepSequenceFrame accepts either host_tar or d_tar, not both");
  }

  const double t0 = wallSeconds();
  if (d_tar_row_major_or_null != nullptr)
  {
    icgn2d2CudaSetTarDeviceView(backend, d_tar_row_major_or_null, w, h);
    icgn2d2CudaPrepareTar(backend);
  }
  else if (host_tar_or_null != nullptr)
  {
    icgn2d2CudaSetTarImage(backend, *host_tar_or_null);
    icgn2d2CudaPrepareTar(backend);
  }
  else if (!backend.tar_ready)
  {
    throw std::invalid_argument("ICGN2D2Cuda::stepSequenceFrame requires a prepared target image");
  }

  const size_t n = backend.poi_count;
  const size_t required_bytes = n * kSecondOrder52Bytes;
  if (pinned_dst_or_null != nullptr && dst_bytes_capacity < required_bytes)
  {
    throw std::invalid_argument("ICGN2D2Cuda::stepSequenceFrame destination buffer too small");
  }
  if (n == 0)
  {
    backend.has_packed_output = true;
    return 0u;
  }

  checkCuda(cudaSetDevice(backend.device_id), "cudaSetDevice(stepSequenceFrame)");

  const int seed_threads = 256;
  const int seed_blocks = static_cast<int>((n + static_cast<size_t>(seed_threads) - 1) /
                                           static_cast<size_t>(seed_threads));
  seedSequence2d2Kernel<<<seed_blocks, seed_threads, 0, backend.stream>>>(
      backend.d_seq_init,
      backend.has_prev_frame ? backend.d_seq_prev : nullptr,
      d_external_uv_seeds_or_null,
      backend.d_poi_in,
      static_cast<int>(n),
      (use_prev_warm_start && backend.has_prev_frame) ? 1 : 0,
      0.8f);

  const double tk0 = wallSeconds();
  const int subset_size = (2 * backend.subset_radius_x + 1) * (2 * backend.subset_radius_y + 1);
  launchIterationKernel(backend.activeTarDataForKernel(), backend.tar_width, backend.tar_height,
                        backend.resolved_interp_mode,
                        backend.d_ref_grad_x, backend.d_ref_grad_y, backend.ref_width,
                        backend.d_poi_in,
                        backend.subset_radius_x, backend.subset_radius_y, subset_size,
                        backend.conv_criterion, backend.stop_condition,
                        backend.d_ref, backend.d_ref_mean, backend.d_ref_norm,
                        backend.d_inv_hessian, backend.d_poi_precompute,
                        backend.d_poi_out, static_cast<int>(n),
                        backend.max_optin_smem, backend.stream);

  const double tp0 = wallSeconds();
  checkCuda(cudaMemsetAsync(backend.d_valid_count, 0, sizeof(uint32_t), backend.stream),
            "cudaMemsetAsync(d_valid_count)");
  packSecondOrder52Kernel<<<seed_blocks, seed_threads, 0, backend.stream>>>(
      backend.d_poi_out, backend.d_pack_buf, backend.d_valid_count, static_cast<int>(n));

  checkCuda(cudaMemcpyAsync(backend.h_valid_count_pinned, backend.d_valid_count,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, backend.stream),
            "cudaMemcpyAsync(valid_count)");
  if (pinned_dst_or_null != nullptr)
  {
    checkCuda(cudaMemcpyAsync(pinned_dst_or_null, backend.d_pack_buf, required_bytes,
                              cudaMemcpyDeviceToHost, backend.stream),
              "cudaMemcpyAsync(pack_buf)");
  }
  checkCuda(cudaGetLastError(), "stepSequenceFrame kernels");
  checkCuda(cudaStreamSynchronize(backend.stream), "cudaStreamSynchronize(stepSequenceFrame)");
  const double tp1 = wallSeconds();

  // Swap d_poi_out and d_seq_prev in O(1) for next-frame warm-start.
  std::swap(backend.d_poi_out, backend.d_seq_prev);
  backend.has_prev_frame = true;
  backend.has_packed_output = true;

  backend.profile_stats.compute_calls += 1;
  backend.profile_stats.compute_kernel_sec += (tp0 - tk0);
  backend.profile_stats.pack_d2h_sec += (tp1 - tp0);
  backend.profile_stats.compute_total_sec += wallSeconds() - t0;

  return *backend.h_valid_count_pinned;
}

const float* icgn2d2CudaLastPackedDeviceFloats(const ICGN2D2CudaBackend& backend) noexcept
{
  if (!backend.has_packed_output || backend.d_pack_buf == nullptr)
  {
    return nullptr;
  }
  return reinterpret_cast<const float*>(backend.d_pack_buf);
}

size_t icgn2d2CudaPreparedPoiCount(const ICGN2D2CudaBackend& backend) noexcept
{
  return backend.poi_count;
}

const ICGN2D2ProfileStats& icgn2d2CudaProfileStats(const ICGN2D2CudaBackend& backend) noexcept
{
  return backend.profile_stats;
}

void icgn2d2CudaResetProfileStats(ICGN2D2CudaBackend& backend) noexcept
{
  backend.profile_stats = ICGN2D2ProfileStats{};
}

void* icgn2d2CudaAllocPinnedBytes(size_t bytes)
{
  void* ptr = nullptr;
  checkCuda(cudaMallocHost(&ptr, bytes > 0 ? bytes : 1), "cudaMallocHost");
  return ptr;
}

void icgn2d2CudaFreePinnedBytes(void* ptr) noexcept
{
  if (ptr != nullptr)
  {
    (void)cudaFreeHost(ptr);
  }
}

} // namespace opencorr_gpu

#endif // OPENCORR_GPU_MVP_USE_CUDA
