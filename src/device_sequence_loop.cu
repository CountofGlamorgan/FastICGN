/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include "device_sequence_loop.h"

#ifdef OPENCORR_GPU_MVP_USE_CUDA

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "fftcc2d_cuda.h"

namespace opencorr
{
namespace
{

constexpr int kParamCount = 6;
constexpr int kScanBlockSize = 256;
constexpr int kScanWarpsPerBlock = kScanBlockSize / 32;
constexpr float kTemporalSeedMinStepPx = 0.05f;

// Must match GpuPoiInput / GpuPoiOutput ABI in src/icgn2d1_cuda_mvp.cu exactly.
struct DevicePoiInput
{
  float x;
  float y;
  float p[kParamCount];
};
static_assert(sizeof(DevicePoiInput) == 32, "DevicePoiInput ABI mismatch");
static_assert(offsetof(DevicePoiInput, x) == 0, "DevicePoiInput.x offset mismatch");
static_assert(offsetof(DevicePoiInput, y) == 4, "DevicePoiInput.y offset mismatch");
static_assert(offsetof(DevicePoiInput, p) == 8, "DevicePoiInput.p offset mismatch");

struct DevicePoiOutput
{
  float p[kParamCount];
  float zncc;
  float iteration;
  float convergence;
  float status;
};
static_assert(sizeof(DevicePoiOutput) == 40, "DevicePoiOutput ABI mismatch");
static_assert(offsetof(DevicePoiOutput, p) == 0, "DevicePoiOutput.p offset mismatch");
static_assert(offsetof(DevicePoiOutput, zncc) == 24, "DevicePoiOutput.zncc offset mismatch");
static_assert(offsetof(DevicePoiOutput, iteration) == 28, "DevicePoiOutput.iteration offset mismatch");
static_assert(offsetof(DevicePoiOutput, convergence) == 32, "DevicePoiOutput.convergence offset mismatch");
static_assert(offsetof(DevicePoiOutput, status) == 36, "DevicePoiOutput.status offset mismatch");

// Exact opencorr-gpu-raw-v1 36-byte record layout: {int32 x, y; float32 u, v, ux, uy, vx, vy, zncc}
struct Raw36Record
{
  int32_t x;
  int32_t y;
  float u;
  float v;
  float ux;
  float uy;
  float vx;
  float vy;
  float zncc;
};
static_assert(sizeof(Raw36Record) == 36, "Raw36Record size must be 36 bytes");

// Exact opencorr-gpu-raw-pack-v1 28-byte record layout (bytes [8..35] of Raw36Record)
struct RawPack28Record
{
  float u;
  float v;
  float ux;
  float uy;
  float vx;
  float vy;
  float zncc;
};
static_assert(sizeof(RawPack28Record) == 28, "RawPack28Record size must be 28 bytes");

// Exact opencorr-gpu-raw-pack-v1 schema 1 44-byte record layout:
// RawPack28 + {sigma_u, sigma_v, sigma_uy, cov_u_uy}
struct RawPack44Record
{
  float u;
  float v;
  float ux;
  float uy;
  float vx;
  float vy;
  float zncc;
  float sigma_u;
  float sigma_v;
  float sigma_uy;
  float cov_u_uy;
};
static_assert(sizeof(RawPack44Record) == 44, "RawPack44Record size must be 44 bytes");
static_assert(sizeof(PoiUncertainty2D1) == 16, "PoiUncertainty2D1 ABI mismatch");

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

template <typename T>
void freeDev(T*& ptr)
{
  if (ptr != nullptr)
  {
    cudaFree(ptr);
    ptr = nullptr;
  }
}

__device__ __forceinline__ bool devIsBadPoi(float zncc, float zncc_threshold)
{
  return zncc != -3.0f && (!isfinite(zncc) || zncc < zncc_threshold);
}

__device__ __forceinline__ bool devIsValidPoi(float zncc)
{
  return isfinite(zncc) && zncc >= 0.0f;
}

__device__ __forceinline__ bool devIsEligibleTemporal(const DevicePoiOutput& o, float zncc_threshold)
{
  return isfinite(o.p[0]) && isfinite(o.p[3]) && isfinite(o.zncc) && o.zncc >= zncc_threshold;
}

// Mirrors shouldReplacePoiWithFallback (opencorr_cli_cuda_mvp.cpp:525-536)
__device__ __forceinline__ bool devShouldReplaceWithFallback(float current_zncc, float fallback_zncc)
{
  if (!isfinite(fallback_zncc) || fallback_zncc == -3.0f)
  {
    return false;
  }
  if (!isfinite(current_zncc))
  {
    return true;
  }
  return fallback_zncc >= current_zncc;
}

// Mirrors shouldTakeFrameFallbackResult (opencorr_cli_cuda_mvp.cpp:546-558, per-poi-merge-v1)
__device__ __forceinline__ bool devShouldTakeFrameFallback(float skip_zncc, float scratch_zncc,
                                                           float zncc_threshold)
{
  if (skip_zncc == -3.0f)
  {
    return isfinite(scratch_zncc) && scratch_zncc != -3.0f && scratch_zncc >= zncc_threshold;
  }
  if (devIsBadPoi(skip_zncc, zncc_threshold))
  {
    return devShouldReplaceWithFallback(skip_zncc, scratch_zncc);
  }
  return false;
}

// Mirrors isPoiLevelFallbackCandidate (opencorr_cli_cuda_mvp.cpp:560-577)
__device__ __forceinline__ bool devIsPoiFallbackCandidate(float curr_zncc, bool has_prev,
                                                          float prev_zncc, bool current_is_bad,
                                                          float zncc_threshold)
{
  if (!current_is_bad)
  {
    return false;
  }
  if (!isfinite(curr_zncc) || curr_zncc < 0.0f)
  {
    return true;
  }
  if (!has_prev || !isfinite(prev_zncc))
  {
    return true;
  }
  return prev_zncc >= zncc_threshold;
}

__global__ void buildPoiInputFromFftccSeedsKernel(const float* __restrict__ poi_xy,
                                                  const int* __restrict__ indices,
                                                  const float* __restrict__ uv_seeds,
                                                  int count,
                                                  DevicePoiInput* __restrict__ out_in)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
  {
    return;
  }
  const int src_idx = (indices != nullptr) ? indices[i] : i;
  DevicePoiInput in;
  in.x = poi_xy[static_cast<size_t>(src_idx) * 2];
  in.y = poi_xy[static_cast<size_t>(src_idx) * 2 + 1];
  in.p[0] = uv_seeds[static_cast<size_t>(i) * 2];
  in.p[1] = 0.0f;
  in.p[2] = 0.0f;
  in.p[3] = uv_seeds[static_cast<size_t>(i) * 2 + 1];
  in.p[4] = 0.0f;
  in.p[5] = 0.0f;
  out_in[i] = in;
}

// Mirrors seedPoiQueueFromPrevious / stagePoiInputFromPrevious bit-for-bit on GPU.
__global__ void seedNextFrameDeviceKernel(const float* __restrict__ poi_xy,
                                          const DevicePoiOutput* __restrict__ state_prev,
                                          const DevicePoiOutput* __restrict__ state_prev2,
                                          int count,
                                          bool enable_temporal,
                                          bool has_prev2,
                                          float max_temporal_delta,
                                          float zncc_threshold,
                                          DevicePoiInput* __restrict__ poi_in,
                                          FrameDeviceSummary* __restrict__ summary)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t local_temporal = 0;

  if (i < count)
  {
    const DevicePoiOutput prev = state_prev[i];
    DevicePoiInput in;
    in.x = poi_xy[static_cast<size_t>(i) * 2];
    in.y = poi_xy[static_cast<size_t>(i) * 2 + 1];
    if (!isfinite(prev.zncc) || prev.zncc < 0.0f)
    {
      in.p[0] = 0.0f;
      in.p[1] = 0.0f;
      in.p[2] = 0.0f;
      in.p[3] = 0.0f;
      in.p[4] = 0.0f;
      in.p[5] = 0.0f;
    }
    else
    {
#pragma unroll
      for (int k = 0; k < kParamCount; ++k)
      {
        in.p[k] = prev.p[k];
      }
      if (enable_temporal && has_prev2)
      {
        const DevicePoiOutput prev2 = state_prev2[i];
        if (devIsEligibleTemporal(prev, zncc_threshold)
            && devIsEligibleTemporal(prev2, zncc_threshold))
        {
          const float du = prev.p[0] - prev2.p[0];
          const float dv = prev.p[3] - prev2.p[3];
          const float predicted_u = prev.p[0] + du;
          const float predicted_v = prev.p[3] + dv;
          const float step_sq = du * du + dv * dv;
          if (isfinite(predicted_u) && isfinite(predicted_v)
              && step_sq >= kTemporalSeedMinStepPx * kTemporalSeedMinStepPx
              && fabsf(du) <= max_temporal_delta && fabsf(dv) <= max_temporal_delta)
          {
            in.p[0] = predicted_u;
            in.p[3] = predicted_v;
            local_temporal = 1u;
          }
        }
      }
    }
    poi_in[i] = in;
  }

  if (enable_temporal && has_prev2)
  {
    const unsigned mask = __ballot_sync(0xffffffffu, local_temporal != 0u);
    if ((threadIdx.x & 31) == 0 && mask != 0u)
    {
      atomicAdd(&summary->temporal_seed_count, static_cast<uint32_t>(__popc(mask)));
    }
  }
}

// Pass 1 of deterministic 2-pass stream compaction + block-reduced QA counters.
__global__ void scanAndCountFailedKernel(const DevicePoiOutput* __restrict__ state_curr,
                                         const DevicePoiOutput* __restrict__ state_prev,
                                         int count,
                                         bool has_prev,
                                         bool collect_candidates,
                                         bool enable_backoff,
                                         float zncc_threshold,
                                         uint16_t* __restrict__ fail_streak,
                                         uint16_t* __restrict__ cooldown,
                                         uint8_t* __restrict__ cand_flags,
                                         uint32_t* __restrict__ block_cand_counts,
                                         FrameDeviceSummary* __restrict__ summary)
{
  constexpr unsigned kFullWarp = 0xffffffffu;
  __shared__ uint32_t s_bad[kScanWarpsPerBlock];
  __shared__ uint32_t s_valid[kScanWarpsPerBlock];
  __shared__ uint32_t s_fin_iter[kScanWarpsPerBlock];
  __shared__ uint32_t s_iter_max[kScanWarpsPerBlock];
  __shared__ uint64_t s_iter_sum[kScanWarpsPerBlock];
  __shared__ uint32_t s_cand[kScanWarpsPerBlock];
  __shared__ uint32_t s_backoff_skip[kScanWarpsPerBlock];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int i = blockIdx.x * kScanBlockSize + tid;

  uint32_t bad = 0;
  uint32_t valid = 0;
  uint32_t fin_iter = 0;
  uint32_t iter_max = 0;
  uint64_t iter_sum = 0;
  uint32_t emit = 0;
  uint32_t backoff_skip = 0;

  if (i < count)
  {
    const DevicePoiOutput curr = state_curr[i];
    const float zncc = curr.zncc;
    const bool is_bad = devIsBadPoi(zncc, zncc_threshold);
    bad = is_bad ? 1u : 0u;
    valid = devIsValidPoi(zncc) ? 1u : 0u;
    if (isfinite(curr.iteration))
    {
      fin_iter = 1u;
      const long long it_ll = static_cast<long long>(curr.iteration);
      iter_sum = (it_ll > 0) ? static_cast<uint64_t>(it_ll) : 0ull;
      const int rounded = static_cast<int>(curr.iteration + 0.5f);
      iter_max = (rounded > 0) ? static_cast<uint32_t>(rounded) : 0u;
    }

    if (collect_candidates)
    {
      if (!is_bad)
      {
        if (enable_backoff)
        {
          fail_streak[i] = 0;
          cooldown[i] = 0;
        }
      }
      else
      {
        const float prev_zncc = has_prev ? state_prev[i].zncc : -5.0f;
        const bool raw_cand = devIsPoiFallbackCandidate(zncc, has_prev, prev_zncc, true, zncc_threshold);
        if (raw_cand)
        {
          if (!enable_backoff)
          {
            emit = 1u;
          }
          else
          {
            const uint16_t cd = cooldown[i];
            if (cd > 0)
            {
              cooldown[i] = static_cast<uint16_t>(cd - 1);
              backoff_skip = 1u;
            }
            else
            {
              emit = 1u;
            }
          }
        }
      }
      cand_flags[i] = static_cast<uint8_t>(emit);
    }
  }

  // Warp-level reductions
  const uint32_t w_bad = static_cast<uint32_t>(__popc(__ballot_sync(kFullWarp, bad != 0u)));
  const uint32_t w_valid = static_cast<uint32_t>(__popc(__ballot_sync(kFullWarp, valid != 0u)));
  const uint32_t w_fin = static_cast<uint32_t>(__popc(__ballot_sync(kFullWarp, fin_iter != 0u)));
  const uint32_t w_cand = static_cast<uint32_t>(__popc(__ballot_sync(kFullWarp, emit != 0u)));
  const uint32_t w_bskip = static_cast<uint32_t>(__popc(__ballot_sync(kFullWarp, backoff_skip != 0u)));

  for (int offset = 16; offset > 0; offset /= 2)
  {
    const uint32_t other_max = __shfl_down_sync(kFullWarp, iter_max, offset);
    if (other_max > iter_max) iter_max = other_max;
    iter_sum += __shfl_down_sync(kFullWarp, iter_sum, offset);
  }

  if (lane == 0)
  {
    s_bad[warp_id] = w_bad;
    s_valid[warp_id] = w_valid;
    s_fin_iter[warp_id] = w_fin;
    s_iter_max[warp_id] = iter_max;
    s_iter_sum[warp_id] = iter_sum;
    s_cand[warp_id] = w_cand;
    s_backoff_skip[warp_id] = w_bskip;
  }
  __syncthreads();

  if (tid == 0)
  {
    uint32_t b_bad = 0, b_valid = 0, b_fin = 0, b_max = 0, b_cand = 0, b_bskip = 0;
    uint64_t b_sum = 0;
#pragma unroll
    for (int w = 0; w < kScanWarpsPerBlock; ++w)
    {
      b_bad += s_bad[w];
      b_valid += s_valid[w];
      b_fin += s_fin_iter[w];
      if (s_iter_max[w] > b_max) b_max = s_iter_max[w];
      b_sum += s_iter_sum[w];
      b_cand += s_cand[w];
      b_bskip += s_backoff_skip[w];
    }
    if (collect_candidates)
    {
      block_cand_counts[blockIdx.x] = b_cand;
    }
    if (b_bad) atomicAdd(&summary->bad_count_pre_repair, b_bad);
    if (b_valid) atomicAdd(&summary->valid_count, b_valid);
    if (b_fin) atomicAdd(&summary->finite_iter_count, b_fin);
    if (b_max) atomicMax(&summary->iter_max, b_max);
    if (b_sum) atomicAdd(reinterpret_cast<unsigned long long*>(&summary->iter_sum),
                         static_cast<unsigned long long>(b_sum));
    if (b_bskip) atomicAdd(&summary->backoff_skipped_count, b_bskip);
  }
}

// Exclusive prefix sum over per-block candidate counts (handles arbitrary num_blocks).
__global__ void prefixSumBlockCountsKernel(const uint32_t* __restrict__ counts,
                                           uint32_t* __restrict__ offsets,
                                           int num_blocks,
                                           FrameDeviceSummary* __restrict__ summary)
{
  constexpr int kChunk = 512;
  __shared__ uint32_t s_data[kChunk];
  const int tid = threadIdx.x;

  uint32_t carry = 0;
  for (int base = 0; base < num_blocks; base += kChunk)
  {
    const int idx = base + tid;
    const uint32_t val = (idx < num_blocks) ? counts[idx] : 0u;
    s_data[tid] = val;
    __syncthreads();

    // Hillis-Steele inclusive scan inside 512-thread chunk
    for (int step = 1; step < kChunk; step <<= 1)
    {
      uint32_t add = (tid >= step) ? s_data[tid - step] : 0u;
      __syncthreads();
      s_data[tid] += add;
      __syncthreads();
    }

    const uint32_t excl = carry + (s_data[tid] - val);
    if (idx < num_blocks)
    {
      offsets[idx] = excl;
    }
    carry += s_data[kChunk - 1];
    __syncthreads();
  }

  if (tid == 0)
  {
    summary->candidate_count = carry;
  }
}

// Pass 3 of deterministic compaction: writes candidate indices in strictly ascending order.
__global__ void compactCandidateIndicesKernel(const uint8_t* __restrict__ cand_flags,
                                              const uint32_t* __restrict__ block_offsets,
                                              int count,
                                              int* __restrict__ out_indices)
{
  constexpr unsigned kFullWarp = 0xffffffffu;
  __shared__ uint32_t s_warp_totals[kScanWarpsPerBlock];
  __shared__ uint32_t s_warp_offsets[kScanWarpsPerBlock];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int i = blockIdx.x * kScanBlockSize + tid;

  const bool active = (i < count) && (cand_flags[i] != 0u);
  const unsigned ballot = __ballot_sync(kFullWarp, active);
  const unsigned lower_mask = (1u << lane) - 1u;
  const uint32_t lane_rank = static_cast<uint32_t>(__popc(ballot & lower_mask));

  if (lane == 0)
  {
    s_warp_totals[warp_id] = static_cast<uint32_t>(__popc(ballot));
  }
  __syncthreads();

  if (tid == 0)
  {
    uint32_t acc = 0;
#pragma unroll
    for (int w = 0; w < kScanWarpsPerBlock; ++w)
    {
      s_warp_offsets[w] = acc;
      acc += s_warp_totals[w];
    }
  }
  __syncthreads();

  if (active)
  {
    const uint32_t dst = block_offsets[blockIdx.x] + s_warp_offsets[warp_id] + lane_rank;
    out_indices[dst] = i;
  }
}

// Whole-frame fallback merge (exact per-poi-merge-v1). Resets backoff state on whole-frame fallback.
__global__ void mergeWholeFrameFallbackDeviceKernel(DevicePoiOutput* __restrict__ state_curr,
                                                    const DevicePoiOutput* __restrict__ state_scratch,
                                                    PoiUncertainty2D1* __restrict__ uncert_curr,
                                                    const PoiUncertainty2D1* __restrict__ uncert_scratch,
                                                    int count,
                                                    float zncc_threshold,
                                                    bool enable_backoff,
                                                    uint16_t* __restrict__ fail_streak,
                                                    uint16_t* __restrict__ cooldown)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
  {
    return;
  }
  if (devShouldTakeFrameFallback(state_curr[i].zncc, state_scratch[i].zncc, zncc_threshold))
  {
    state_curr[i] = state_scratch[i];
    if (uncert_curr != nullptr && uncert_scratch != nullptr)
    {
      uncert_curr[i] = uncert_scratch[i];
    }
  }
  if (enable_backoff)
  {
    fail_streak[i] = 0;
    cooldown[i] = 0;
  }
}

// POI-level fallback merge + optional 3-frame grace / 4->8->16 exponential backoff state update.
__global__ void mergePoiFallbackDeviceKernel(DevicePoiOutput* __restrict__ state_curr,
                                             const DevicePoiOutput* __restrict__ fb_out,
                                             PoiUncertainty2D1* __restrict__ uncert_curr,
                                             const PoiUncertainty2D1* __restrict__ fb_uncert,
                                             const int* __restrict__ fb_indices,
                                             int fb_count,
                                             float zncc_threshold,
                                             bool enable_backoff,
                                             uint16_t backoff_grace_frames,
                                             uint16_t backoff_max_gap,
                                             uint16_t* __restrict__ fail_streak,
                                             uint16_t* __restrict__ cooldown,
                                             FrameDeviceSummary* __restrict__ summary)
{
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  bool recovered = false;

  if (k < fb_count)
  {
    const int poi_idx = fb_indices[k];
    const DevicePoiOutput curr = state_curr[poi_idx];
    const DevicePoiOutput fb = fb_out[k];
    const bool replace = devShouldReplaceWithFallback(curr.zncc, fb.zncc);
    if (replace)
    {
      state_curr[poi_idx] = fb;
      if (uncert_curr != nullptr && fb_uncert != nullptr)
      {
        uncert_curr[poi_idx] = fb_uncert[k];
      }
      recovered = !devIsBadPoi(fb.zncc, zncc_threshold);
    }

    if (enable_backoff)
    {
      if (recovered)
      {
        fail_streak[poi_idx] = 0;
        cooldown[poi_idx] = 0;
      }
      else
      {
        const uint16_t streak = static_cast<uint16_t>(fail_streak[poi_idx] + 1u);
        fail_streak[poi_idx] = streak;
        if (streak < backoff_grace_frames)
        {
          cooldown[poi_idx] = 0;
        }
        else
        {
          const uint32_t shift = static_cast<uint32_t>(streak - backoff_grace_frames);
          uint32_t gap = 4u << (shift < 4u ? shift : 4u);
          if (gap > backoff_max_gap)
          {
            gap = backoff_max_gap;
          }
          cooldown[poi_idx] = (gap > 1u) ? static_cast<uint16_t>(gap - 1u) : 0u;
        }
      }
    }
  }

  const unsigned mask = __ballot_sync(0xffffffffu, recovered);
  if ((threadIdx.x & 31) == 0 && mask != 0u)
  {
    atomicAdd(&summary->recovered_count, static_cast<uint32_t>(__popc(mask)));
  }
}

// Exact post-repair QA reduction over d_state_curr (~5 us for 171k POIs).
__global__ void reducePostRepairQaKernel(const DevicePoiOutput* __restrict__ state_curr,
                                         int count,
                                         float zncc_threshold,
                                         FrameDeviceSummary* __restrict__ summary)
{
  constexpr unsigned kFullWarp = 0xffffffffu;
  __shared__ uint32_t s_bad[kScanWarpsPerBlock];
  __shared__ uint32_t s_valid[kScanWarpsPerBlock];
  __shared__ uint32_t s_fin_iter[kScanWarpsPerBlock];
  __shared__ uint32_t s_iter_max[kScanWarpsPerBlock];
  __shared__ uint64_t s_iter_sum[kScanWarpsPerBlock];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int i = blockIdx.x * kScanBlockSize + tid;

  uint32_t bad = 0, valid = 0, fin_iter = 0, iter_max = 0;
  uint64_t iter_sum = 0;

  if (i < count)
  {
    const DevicePoiOutput curr = state_curr[i];
    bad = devIsBadPoi(curr.zncc, zncc_threshold) ? 1u : 0u;
    valid = devIsValidPoi(curr.zncc) ? 1u : 0u;
    if (isfinite(curr.iteration))
    {
      fin_iter = 1u;
      const long long it_ll = static_cast<long long>(curr.iteration);
      iter_sum = (it_ll > 0) ? static_cast<uint64_t>(it_ll) : 0ull;
      const int rounded = static_cast<int>(curr.iteration + 0.5f);
      iter_max = (rounded > 0) ? static_cast<uint32_t>(rounded) : 0u;
    }
  }

  const uint32_t w_bad = static_cast<uint32_t>(__popc(__ballot_sync(kFullWarp, bad != 0u)));
  const uint32_t w_valid = static_cast<uint32_t>(__popc(__ballot_sync(kFullWarp, valid != 0u)));
  const uint32_t w_fin = static_cast<uint32_t>(__popc(__ballot_sync(kFullWarp, fin_iter != 0u)));
  for (int offset = 16; offset > 0; offset /= 2)
  {
    const uint32_t other_max = __shfl_down_sync(kFullWarp, iter_max, offset);
    if (other_max > iter_max) iter_max = other_max;
    iter_sum += __shfl_down_sync(kFullWarp, iter_sum, offset);
  }
  if (lane == 0)
  {
    s_bad[warp_id] = w_bad;
    s_valid[warp_id] = w_valid;
    s_fin_iter[warp_id] = w_fin;
    s_iter_max[warp_id] = iter_max;
    s_iter_sum[warp_id] = iter_sum;
  }
  __syncthreads();

  if (tid == 0)
  {
    uint32_t b_bad = 0, b_valid = 0, b_fin = 0, b_max = 0;
    uint64_t b_sum = 0;
#pragma unroll
    for (int w = 0; w < kScanWarpsPerBlock; ++w)
    {
      b_bad += s_bad[w];
      b_valid += s_valid[w];
      b_fin += s_fin_iter[w];
      if (s_iter_max[w] > b_max) b_max = s_iter_max[w];
      b_sum += s_iter_sum[w];
    }
    if (b_bad) atomicAdd(&summary->bad_count_post_repair, b_bad);
    if (b_valid) atomicAdd(&summary->valid_count, b_valid);
    if (b_fin) atomicAdd(&summary->finite_iter_count, b_fin);
    if (b_max) atomicMax(&summary->iter_max, b_max);
    if (b_sum) atomicAdd(reinterpret_cast<unsigned long long*>(&summary->iter_sum),
                         static_cast<unsigned long long>(b_sum));
  }
}

__global__ void packRaw36Kernel(const int32_t* __restrict__ poi_xy_i32,
                                const DevicePoiOutput* __restrict__ state_curr,
                                const int* __restrict__ output_indices,
                                int out_count,
                                Raw36Record* __restrict__ out_records)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= out_count)
  {
    return;
  }
  const int src = (output_indices != nullptr) ? output_indices[i] : i;
  const DevicePoiOutput o = state_curr[src];
  Raw36Record rec;
  rec.x = poi_xy_i32[static_cast<size_t>(src) * 2];
  rec.y = poi_xy_i32[static_cast<size_t>(src) * 2 + 1];
  rec.u = o.p[0];
  rec.v = o.p[3];
  rec.ux = o.p[1];
  rec.uy = o.p[2];
  rec.vx = o.p[4];
  rec.vy = o.p[5];
  rec.zncc = o.zncc;
  out_records[i] = rec;
}

__global__ void packRawPack28Kernel(const DevicePoiOutput* __restrict__ state_curr,
                                    const int* __restrict__ output_indices,
                                    int out_count,
                                    RawPack28Record* __restrict__ out_records)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= out_count)
  {
    return;
  }
  const int src = (output_indices != nullptr) ? output_indices[i] : i;
  const DevicePoiOutput o = state_curr[src];
  RawPack28Record rec;
  rec.u = o.p[0];
  rec.v = o.p[3];
  rec.ux = o.p[1];
  rec.uy = o.p[2];
  rec.vx = o.p[4];
  rec.vy = o.p[5];
  rec.zncc = o.zncc;
  out_records[i] = rec;
}

__global__ void packRawPack44Kernel(const DevicePoiOutput* __restrict__ state_curr,
                                    const PoiUncertainty2D1* __restrict__ uncert_curr,
                                    const int* __restrict__ output_indices,
                                    int out_count,
                                    RawPack44Record* __restrict__ out_records)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= out_count)
  {
    return;
  }
  const int src = (output_indices != nullptr) ? output_indices[i] : i;
  const DevicePoiOutput o = state_curr[src];
  RawPack44Record rec;
  rec.u = o.p[0];
  rec.v = o.p[3];
  rec.ux = o.p[1];
  rec.uy = o.p[2];
  rec.vx = o.p[4];
  rec.vy = o.p[5];
  rec.zncc = o.zncc;
  if (uncert_curr != nullptr && isfinite(o.zncc) && o.zncc >= 0.0f)
  {
    const PoiUncertainty2D1 u = uncert_curr[src];
    rec.sigma_u = u.sigma_u;
    rec.sigma_v = u.sigma_v;
    rec.sigma_uy = u.sigma_uy;
    rec.cov_u_uy = u.cov_u_uy;
  }
  else
  {
    const float qnan = __int_as_float(0x7fc00000);
    rec.sigma_u = qnan;
    rec.sigma_v = qnan;
    rec.sigma_uy = qnan;
    rec.cov_u_uy = qnan;
  }
  out_records[i] = rec;
}

} // namespace

struct DeviceSequenceRunner::Impl
{
  DeviceSequenceOptions opts;
  int ref_width = 0;
  int ref_height = 0;
  int total_pois = 0;
  int output_pois = 0;
  bool use_output_indices = false;
  bool has_prev = false;
  bool has_prev2 = false;

  std::unique_ptr<ICGN2D1CudaMvp> icgn;
  std::unique_ptr<FFTCC2DCuda> fftcc;

  cudaStream_t stream = nullptr;

  float* d_poi_xy = nullptr;             // [2 * total_pois] float
  int32_t* d_poi_xy_i32 = nullptr;       // [2 * total_pois] int32
  int* d_output_indices = nullptr;       // [output_pois] optional

  DevicePoiInput* d_poi_in = nullptr;    // [total_pois]
  DevicePoiOutput* d_state_curr = nullptr;
  DevicePoiOutput* d_state_prev = nullptr;
  DevicePoiOutput* d_state_prev2 = nullptr;
  DevicePoiOutput* d_state_scratch = nullptr; // used for whole-frame fallback & POI fallback output
  PoiUncertainty2D1* d_uncert_curr = nullptr;    // [total_pois] allocated when uncertainty enabled or RawPack44 used
  PoiUncertainty2D1* d_uncert_scratch = nullptr; // [total_pois] fallback uncertainty scratch
  float* d_uv_seeds = nullptr;           // [2 * total_pois]

  uint8_t* d_cand_flags = nullptr;       // [total_pois]
  uint32_t* d_block_cand_counts = nullptr;
  uint32_t* d_block_cand_offsets = nullptr;
  int* d_fallback_indices = nullptr;     // [total_pois]
  uint16_t* d_fail_streak = nullptr;     // [total_pois]
  uint16_t* d_cooldown = nullptr;        // [total_pois]

  void* d_pack_buf = nullptr;            // max(44, 36, 28) * output_pois bytes
  size_t pack_buf_bytes = 0;

  void ensureUncertBuffers()
  {
    if (total_pois <= 0 || d_uncert_curr != nullptr)
    {
      return;
    }
    checkCuda(cudaMalloc(&d_uncert_curr,
                         sizeof(PoiUncertainty2D1) * static_cast<size_t>(total_pois)),
              "cudaMalloc d_uncert_curr");
    checkCuda(cudaMalloc(&d_uncert_scratch,
                         sizeof(PoiUncertainty2D1) * static_cast<size_t>(total_pois)),
              "cudaMalloc d_uncert_scratch");
  }

  DeviceStepResult executePreparedTarStep(double total_start,
                                          double prepare_tar_sec,
                                          bool force_full_fftcc,
                                          float frame_fallback_bad_ratio_threshold,
                                          DevicePackFormat pack_format,
                                          void* dst_bytes,
                                          size_t dst_capacity_bytes);

  FrameDeviceSummary* d_summary = nullptr;
  FrameDeviceSummary* h_summary = nullptr;

  ~Impl()
  {
    if (stream != nullptr)
    {
      cudaSetDevice(opts.device_id);
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    cudaSetDevice(opts.device_id);
    freeDev(d_poi_xy);
    freeDev(d_poi_xy_i32);
    freeDev(d_output_indices);
    freeDev(d_poi_in);
    freeDev(d_state_curr);
    freeDev(d_state_prev);
    freeDev(d_state_prev2);
    freeDev(d_state_scratch);
    freeDev(d_uncert_curr);
    freeDev(d_uncert_scratch);
    freeDev(d_uv_seeds);
    freeDev(d_cand_flags);
    freeDev(d_block_cand_counts);
    freeDev(d_block_cand_offsets);
    freeDev(d_fallback_indices);
    freeDev(d_fail_streak);
    freeDev(d_cooldown);
    freeDev(d_pack_buf);
    freeDev(d_summary);
    if (h_summary != nullptr)
    {
      cudaFreeHost(h_summary);
      h_summary = nullptr;
    }
  }
};

DeviceSequenceRunner::DeviceSequenceRunner(const Image2D& ref_img,
                                           const std::vector<POI2D>& poi_template,
                                           const DeviceSequenceOptions& options,
                                           const std::vector<int>& output_indices)
    : impl_(std::make_unique<Impl>())
{
  impl_->opts = options;
  impl_->ref_width = ref_img.width;
  impl_->ref_height = ref_img.height;
  impl_->total_pois = static_cast<int>(poi_template.size());

  if (output_indices.empty())
  {
    impl_->use_output_indices = false;
    impl_->output_pois = impl_->total_pois;
  }
  else
  {
    for (int idx : output_indices)
    {
      if (idx < 0 || idx >= impl_->total_pois)
      {
        throw std::invalid_argument("DeviceSequenceRunner: output_indices out of range");
      }
    }
    impl_->use_output_indices = true;
    impl_->output_pois = static_cast<int>(output_indices.size());
  }

  checkCuda(cudaSetDevice(options.device_id), "cudaSetDevice");
  checkCuda(cudaStreamCreate(&impl_->stream), "cudaStreamCreate DeviceSequenceRunner");

  // Prepare reference state once in both engines (FFTCC shares d_tar per frame).
  impl_->icgn = std::make_unique<ICGN2D1CudaMvp>(
      options.subset_radius_x, options.subset_radius_y,
      options.conv_criterion, options.max_iteration,
      options.device_id, /*dual_gpu=*/false);
  impl_->icgn->setIterationKernelMode(options.kernel_mode);
  impl_->icgn->setInterpMode(options.interp_mode);
  impl_->icgn->setUncertaintyEnabled(options.enable_uncertainty);
  impl_->icgn->setRefImage(ref_img);
  impl_->icgn->prepareRef(poi_template);

  impl_->fftcc = std::make_unique<FFTCC2DCuda>(
      options.subset_radius_x, options.subset_radius_y, options.device_id);
  impl_->fftcc->setRefImage(ref_img);
  impl_->fftcc->prepareRef(poi_template);

  const int n = impl_->total_pois;
  const int scan_blocks = std::max(1, (n + kScanBlockSize - 1) / kScanBlockSize);

  checkCuda(cudaMalloc(&impl_->d_summary, sizeof(FrameDeviceSummary)), "cudaMalloc d_summary");
  checkCuda(cudaHostAlloc(&impl_->h_summary, sizeof(FrameDeviceSummary), cudaHostAllocDefault),
            "cudaHostAlloc h_summary");

  if (n > 0)
  {
    std::vector<float> h_xy(static_cast<size_t>(n) * 2);
    std::vector<int32_t> h_xy_i32(static_cast<size_t>(n) * 2);
    for (int i = 0; i < n; ++i)
    {
      h_xy[static_cast<size_t>(i) * 2] = poi_template[i].x;
      h_xy[static_cast<size_t>(i) * 2 + 1] = poi_template[i].y;
      h_xy_i32[static_cast<size_t>(i) * 2] = static_cast<int32_t>(poi_template[i].x);
      h_xy_i32[static_cast<size_t>(i) * 2 + 1] = static_cast<int32_t>(poi_template[i].y);
    }

    checkCuda(cudaMalloc(&impl_->d_poi_xy, sizeof(float) * static_cast<size_t>(n) * 2), "d_poi_xy");
    checkCuda(cudaMalloc(&impl_->d_poi_xy_i32, sizeof(int32_t) * static_cast<size_t>(n) * 2), "d_poi_xy_i32");
    checkCuda(cudaMemcpy(impl_->d_poi_xy, h_xy.data(),
                         sizeof(float) * static_cast<size_t>(n) * 2, cudaMemcpyHostToDevice),
              "copy d_poi_xy");
    checkCuda(cudaMemcpy(impl_->d_poi_xy_i32, h_xy_i32.data(),
                         sizeof(int32_t) * static_cast<size_t>(n) * 2, cudaMemcpyHostToDevice),
              "copy d_poi_xy_i32");

    checkCuda(cudaMalloc(&impl_->d_poi_in, sizeof(DevicePoiInput) * static_cast<size_t>(n)), "d_poi_in");
    checkCuda(cudaMalloc(&impl_->d_state_curr, sizeof(DevicePoiOutput) * static_cast<size_t>(n)), "d_state_curr");
    checkCuda(cudaMalloc(&impl_->d_state_prev, sizeof(DevicePoiOutput) * static_cast<size_t>(n)), "d_state_prev");
    if (options.enable_temporal_extrapolation)
    {
      checkCuda(cudaMalloc(&impl_->d_state_prev2, sizeof(DevicePoiOutput) * static_cast<size_t>(n)), "d_state_prev2");
    }
    checkCuda(cudaMalloc(&impl_->d_state_scratch, sizeof(DevicePoiOutput) * static_cast<size_t>(n)), "d_state_scratch");
    checkCuda(cudaMalloc(&impl_->d_uv_seeds, sizeof(float) * static_cast<size_t>(n) * 2), "d_uv_seeds");

    checkCuda(cudaMalloc(&impl_->d_cand_flags, sizeof(uint8_t) * static_cast<size_t>(n)), "d_cand_flags");
    checkCuda(cudaMalloc(&impl_->d_block_cand_counts, sizeof(uint32_t) * static_cast<size_t>(scan_blocks)), "d_block_cand_counts");
    checkCuda(cudaMalloc(&impl_->d_block_cand_offsets, sizeof(uint32_t) * static_cast<size_t>(scan_blocks)), "d_block_cand_offsets");
    checkCuda(cudaMalloc(&impl_->d_fallback_indices, sizeof(int) * static_cast<size_t>(n)), "d_fallback_indices");
    checkCuda(cudaMalloc(&impl_->d_fail_streak, sizeof(uint16_t) * static_cast<size_t>(n)), "d_fail_streak");
    checkCuda(cudaMalloc(&impl_->d_cooldown, sizeof(uint16_t) * static_cast<size_t>(n)), "d_cooldown");
    checkCuda(cudaMemset(impl_->d_fail_streak, 0, sizeof(uint16_t) * static_cast<size_t>(n)), "zero d_fail_streak");
    checkCuda(cudaMemset(impl_->d_cooldown, 0, sizeof(uint16_t) * static_cast<size_t>(n)), "zero d_cooldown");
  }

  if (impl_->use_output_indices && impl_->output_pois > 0)
  {
    checkCuda(cudaMalloc(&impl_->d_output_indices,
                         sizeof(int) * static_cast<size_t>(impl_->output_pois)),
              "d_output_indices");
    checkCuda(cudaMemcpy(impl_->d_output_indices, output_indices.data(),
                         sizeof(int) * static_cast<size_t>(impl_->output_pois),
                         cudaMemcpyHostToDevice),
              "copy d_output_indices");
  }

  if (options.enable_uncertainty && impl_->total_pois > 0)
  {
    impl_->ensureUncertBuffers();
  }

  if (impl_->output_pois > 0)
  {
    impl_->pack_buf_bytes = static_cast<size_t>(impl_->output_pois) * sizeof(RawPack44Record);
    checkCuda(cudaMalloc(&impl_->d_pack_buf, impl_->pack_buf_bytes), "cudaMalloc d_pack_buf");
  }
}

DeviceSequenceRunner::~DeviceSequenceRunner() = default;

void DeviceSequenceRunner::resetHistory()
{
  impl_->has_prev = false;
  impl_->has_prev2 = false;
  if (impl_->total_pois > 0)
  {
    checkCuda(cudaSetDevice(impl_->opts.device_id), "cudaSetDevice");
    checkCuda(cudaMemsetAsync(impl_->d_fail_streak, 0,
                              sizeof(uint16_t) * static_cast<size_t>(impl_->total_pois),
                              impl_->stream),
              "reset d_fail_streak");
    checkCuda(cudaMemsetAsync(impl_->d_cooldown, 0,
                              sizeof(uint16_t) * static_cast<size_t>(impl_->total_pois),
                              impl_->stream),
              "reset d_cooldown");
    checkCuda(cudaStreamSynchronize(impl_->stream), "sync resetHistory");
  }
}

DeviceStepResult DeviceSequenceRunner::stepFrame(const Image2D& tar_img,
                                                 bool force_full_fftcc,
                                                 float frame_fallback_bad_ratio_threshold,
                                                 DevicePackFormat pack_format,
                                                 void* dst_bytes,
                                                 size_t dst_capacity_bytes)
{
  const double total_start = wallSeconds();
  if (tar_img.width != impl_->ref_width || tar_img.height != impl_->ref_height)
  {
    throw std::invalid_argument("DeviceSequenceRunner::stepFrame: reference and target image sizes must match");
  }
  const size_t needed_bytes = static_cast<size_t>(impl_->output_pois) * recordBytes(pack_format);
  const bool allow_device_only =
      (pack_format == DevicePackFormat::RawPack28 || pack_format == DevicePackFormat::RawPack44);
  if (needed_bytes > 0)
  {
    if (dst_bytes == nullptr)
    {
      if (!allow_device_only)
      {
        throw std::invalid_argument("DeviceSequenceRunner::stepFrame: destination buffer is null for Raw36");
      }
    }
    else if (dst_capacity_bytes < needed_bytes)
    {
      throw std::invalid_argument("DeviceSequenceRunner::stepFrame: destination buffer too small");
    }
  }
  if (impl_->total_pois == 0)
  {
    DeviceStepResult res;
    res.output_bytes = needed_bytes;
    res.timings.total_sec = wallSeconds() - total_start;
    return res;
  }

  checkCuda(cudaSetDevice(impl_->opts.device_id), "cudaSetDevice");

  // 1. Single target upload + B-spline precompute (skipped in OnTheFly mode); share d_tar zero-copy with FFTCC.
  const double prep_start = wallSeconds();
  impl_->icgn->setTarImage(tar_img);
  impl_->icgn->prepareTar();
  const CudaDeviceImageView tar_view = impl_->icgn->preparedTarDeviceView();
  if (tar_view.d_data == nullptr)
  {
    throw std::runtime_error("DeviceSequenceRunner: prepared target device view unavailable");
  }
  impl_->fftcc->setTarDeviceView(tar_view.d_data, tar_view.width, tar_view.height);
  const double prepare_tar_sec = wallSeconds() - prep_start;

  return impl_->executePreparedTarStep(total_start, prepare_tar_sec, force_full_fftcc,
                                       frame_fallback_bad_ratio_threshold, pack_format,
                                       dst_bytes, dst_capacity_bytes);
}

DeviceStepResult DeviceSequenceRunner::stepFrameDevice(const float* d_tar_row_major,
                                                       int width,
                                                       int height,
                                                       bool force_full_fftcc,
                                                       float frame_fallback_bad_ratio_threshold,
                                                       DevicePackFormat pack_format,
                                                       void* dst_bytes,
                                                       size_t dst_capacity_bytes)
{
  const double total_start = wallSeconds();
  if (width != impl_->ref_width || height != impl_->ref_height)
  {
    throw std::invalid_argument("DeviceSequenceRunner::stepFrameDevice: reference and target image sizes must match");
  }
  const size_t needed_bytes = static_cast<size_t>(impl_->output_pois) * recordBytes(pack_format);
  const bool allow_device_only =
      (pack_format == DevicePackFormat::RawPack28 || pack_format == DevicePackFormat::RawPack44);
  if (needed_bytes > 0)
  {
    if (dst_bytes == nullptr)
    {
      if (!allow_device_only)
      {
        throw std::invalid_argument("DeviceSequenceRunner::stepFrameDevice: destination buffer is null for Raw36");
      }
    }
    else if (dst_capacity_bytes < needed_bytes)
    {
      throw std::invalid_argument("DeviceSequenceRunner::stepFrameDevice: destination buffer too small");
    }
  }
  if (impl_->total_pois == 0)
  {
    DeviceStepResult res;
    res.output_bytes = needed_bytes;
    res.timings.total_sec = wallSeconds() - total_start;
    return res;
  }
  if (d_tar_row_major == nullptr)
  {
    throw std::invalid_argument("DeviceSequenceRunner::stepFrameDevice: d_tar_row_major is null");
  }

  checkCuda(cudaSetDevice(impl_->opts.device_id), "cudaSetDevice");

  // 1. Bind caller-owned device target buffer directly (zero H2D copy).
  const double prep_start = wallSeconds();
  impl_->icgn->setTarDeviceView(d_tar_row_major, width, height, impl_->stream);
  const CudaDeviceImageView tar_view = impl_->icgn->preparedTarDeviceView();
  if (tar_view.d_data == nullptr)
  {
    throw std::runtime_error("DeviceSequenceRunner: prepared target device view unavailable");
  }
  impl_->fftcc->setTarDeviceView(tar_view.d_data, tar_view.width, tar_view.height);
  const double prepare_tar_sec = wallSeconds() - prep_start;

  return impl_->executePreparedTarStep(total_start, prepare_tar_sec, force_full_fftcc,
                                       frame_fallback_bad_ratio_threshold, pack_format,
                                       dst_bytes, dst_capacity_bytes);
}

DeviceStepResult DeviceSequenceRunner::Impl::executePreparedTarStep(
    double total_start,
    double prepare_tar_sec,
    bool force_full_fftcc,
    float frame_fallback_bad_ratio_threshold,
    DevicePackFormat pack_format,
    void* dst_bytes,
    size_t /*dst_capacity_bytes*/)
{
  auto* const impl_ = this;
  DeviceStepResult res;
  const int n = impl_->total_pois;
  const int out_n = impl_->output_pois;
  const size_t needed_bytes = static_cast<size_t>(out_n) * recordBytes(pack_format);
  res.output_bytes = needed_bytes;
  res.timings.prepare_tar_sec = prepare_tar_sec;

  cudaStream_t stream = impl_->stream;
  const bool need_uncert =
      impl_->opts.enable_uncertainty || (pack_format == DevicePackFormat::RawPack44);
  if (need_uncert)
  {
    impl_->ensureUncertBuffers();
  }
  PoiUncertainty2D1* const d_u_curr = need_uncert ? impl_->d_uncert_curr : nullptr;
  PoiUncertainty2D1* const d_u_scratch = need_uncert ? impl_->d_uncert_scratch : nullptr;

  const bool use_skip_fftcc = impl_->opts.skip_fftcc && impl_->has_prev && !force_full_fftcc;
  const int blocks_n = (n + kScanBlockSize - 1) / kScanBlockSize;
  const float zncc_thr = impl_->opts.fallback_zncc_threshold;

  // Zero device summary
  checkCuda(cudaMemsetAsync(impl_->d_summary, 0, sizeof(FrameDeviceSummary), stream),
            "zero d_summary");

  if (use_skip_fftcc)
  {
    // 2A. Device-resident temporal seeding
    const double seed_start = wallSeconds();
    seedNextFrameDeviceKernel<<<blocks_n, kScanBlockSize, 0, stream>>>(
        impl_->d_poi_xy, impl_->d_state_prev, impl_->d_state_prev2, n,
        impl_->opts.enable_temporal_extrapolation, impl_->has_prev2,
        impl_->opts.temporal_seed_max_delta, zncc_thr,
        impl_->d_poi_in, impl_->d_summary);
    checkCuda(cudaGetLastError(), "launch seedNextFrameDeviceKernel");
    res.timings.seed_sec = wallSeconds() - seed_start;

    // 2B. Main ICGN iteration on GPU
    const double icgn_start = wallSeconds();
    impl_->icgn->launchDeviceResidentIteration(
        impl_->d_poi_in, impl_->d_state_curr, nullptr, n, stream, d_u_curr);

    // 2C. Device bad-scan, QA counts & deterministic 2-pass ascending candidate compaction
    const bool collect_cands = impl_->opts.enable_poi_fallback;
    scanAndCountFailedKernel<<<blocks_n, kScanBlockSize, 0, stream>>>(
        impl_->d_state_curr, impl_->d_state_prev, n, /*has_prev=*/true,
        collect_cands, impl_->opts.enable_poi_fallback_backoff, zncc_thr,
        impl_->d_fail_streak, impl_->d_cooldown,
        impl_->d_cand_flags, impl_->d_block_cand_counts, impl_->d_summary);
    checkCuda(cudaGetLastError(), "launch scanAndCountFailedKernel");

    if (collect_cands)
    {
      prefixSumBlockCountsKernel<<<1, 512, 0, stream>>>(
          impl_->d_block_cand_counts, impl_->d_block_cand_offsets, blocks_n, impl_->d_summary);
      checkCuda(cudaGetLastError(), "launch prefixSumBlockCountsKernel");
    }

    // Copy ONLY the 64-byte summary to pinned host memory and synchronize
    checkCuda(cudaMemcpyAsync(impl_->h_summary, impl_->d_summary,
                              sizeof(FrameDeviceSummary), cudaMemcpyDeviceToHost, stream),
              "copy 64B FrameDeviceSummary");
    checkCuda(cudaStreamSynchronize(stream), "sync main ICGN + scan summary");
    res.timings.icgn_sec = wallSeconds() - icgn_start;

    FrameDeviceSummary sum = *impl_->h_summary;
    sum.total_pois = static_cast<uint32_t>(n);
    sum.output_pois = static_cast<uint32_t>(out_n);
    sum.used_skip_fftcc = 1u;

    const float pre_bad_ratio = static_cast<float>(sum.bad_count_pre_repair) / static_cast<float>(n);
    res.pre_repair_bad_ratio = pre_bad_ratio;
    res.frame_fallback_trigger_bad_ratio = pre_bad_ratio;

    if (pre_bad_ratio > frame_fallback_bad_ratio_threshold)
    {
      // 3A. Whole-frame fallback (per-poi-merge-v1), 100% GPU resident
      const double fft_start = wallSeconds();
      impl_->fftcc->computeDeviceSeeds(impl_->d_poi_xy, n, nullptr, n, impl_->d_uv_seeds, stream);
      buildPoiInputFromFftccSeedsKernel<<<blocks_n, kScanBlockSize, 0, stream>>>(
          impl_->d_poi_xy, nullptr, impl_->d_uv_seeds, n, impl_->d_poi_in);
      checkCuda(cudaGetLastError(), "launch buildPoiInputFromFftccSeedsKernel whole-frame");
      checkCuda(cudaStreamSynchronize(stream), "sync whole-frame FFTCC");
      res.timings.fftcc_sec += wallSeconds() - fft_start;

      const double fb_icgn_start = wallSeconds();
      impl_->icgn->launchDeviceResidentIteration(
          impl_->d_poi_in, impl_->d_state_scratch, nullptr, n, stream, d_u_scratch);
      mergeWholeFrameFallbackDeviceKernel<<<blocks_n, kScanBlockSize, 0, stream>>>(
          impl_->d_state_curr, impl_->d_state_scratch, d_u_curr, d_u_scratch, n, zncc_thr,
          impl_->opts.enable_poi_fallback_backoff, impl_->d_fail_streak, impl_->d_cooldown);
      checkCuda(cudaGetLastError(), "launch mergeWholeFrameFallbackDeviceKernel");

      // Recompute exact post-repair QA on GPU
      checkCuda(cudaMemsetAsync(impl_->d_summary, 0, sizeof(FrameDeviceSummary), stream),
                "zero d_summary post whole-frame");
      reducePostRepairQaKernel<<<blocks_n, kScanBlockSize, 0, stream>>>(
          impl_->d_state_curr, n, zncc_thr, impl_->d_summary);
      checkCuda(cudaGetLastError(), "launch reducePostRepairQaKernel whole-frame");
      checkCuda(cudaMemcpyAsync(impl_->h_summary, impl_->d_summary,
                                sizeof(FrameDeviceSummary), cudaMemcpyDeviceToHost, stream),
                "copy post-repair summary");
      checkCuda(cudaStreamSynchronize(stream), "sync whole-frame fallback");
      res.timings.icgn_sec += wallSeconds() - fb_icgn_start;

      const FrameDeviceSummary post = *impl_->h_summary;
      sum.bad_count_post_repair = post.bad_count_post_repair;
      sum.valid_count = post.valid_count;
      sum.finite_iter_count = post.finite_iter_count;
      sum.iter_sum = post.iter_sum;
      sum.iter_max = post.iter_max;
      sum.candidate_count = 0u;
      sum.recovered_count = 0u;
      sum.used_frame_fallback = 1u;
      sum.used_poi_fallback = 0u;
    }
    else if (collect_cands && sum.candidate_count > 0u)
    {
      // 3B. Device-resident POI-level fallback (zero host queue, zero gather, zero 2nd ICGN instance!)
      const int fb_count = static_cast<int>(sum.candidate_count);
      const int fb_blocks = (fb_count + kScanBlockSize - 1) / kScanBlockSize;

      const double scan_compact_start = wallSeconds();
      compactCandidateIndicesKernel<<<blocks_n, kScanBlockSize, 0, stream>>>(
          impl_->d_cand_flags, impl_->d_block_cand_offsets, n, impl_->d_fallback_indices);
      checkCuda(cudaGetLastError(), "launch compactCandidateIndicesKernel");
      res.timings.scan_sec += wallSeconds() - scan_compact_start;

      const double fft_start = wallSeconds();
      impl_->fftcc->computeDeviceSeeds(impl_->d_poi_xy, n, impl_->d_fallback_indices, fb_count,
                                       impl_->d_uv_seeds, stream);
      buildPoiInputFromFftccSeedsKernel<<<fb_blocks, kScanBlockSize, 0, stream>>>(
          impl_->d_poi_xy, impl_->d_fallback_indices, impl_->d_uv_seeds, fb_count, impl_->d_poi_in);
      checkCuda(cudaGetLastError(), "launch buildPoiInputFromFftccSeedsKernel poi-fb");
      checkCuda(cudaStreamSynchronize(stream), "sync poi-fb FFTCC");
      res.timings.fftcc_sec += wallSeconds() - fft_start;

      const double fb_icgn_start = wallSeconds();
      impl_->icgn->launchDeviceResidentIteration(
          impl_->d_poi_in, impl_->d_state_scratch, impl_->d_fallback_indices, fb_count, stream, d_u_scratch);

      // Zero summary for post-repair QA + recovered count
      checkCuda(cudaMemsetAsync(impl_->d_summary, 0, sizeof(FrameDeviceSummary), stream),
                "zero d_summary post poi-fb");
      mergePoiFallbackDeviceKernel<<<fb_blocks, kScanBlockSize, 0, stream>>>(
          impl_->d_state_curr, impl_->d_state_scratch, d_u_curr, d_u_scratch,
          impl_->d_fallback_indices, fb_count,
          zncc_thr, impl_->opts.enable_poi_fallback_backoff,
          impl_->opts.backoff_grace_frames, impl_->opts.backoff_max_gap,
          impl_->d_fail_streak, impl_->d_cooldown, impl_->d_summary);
      checkCuda(cudaGetLastError(), "launch mergePoiFallbackDeviceKernel");

      reducePostRepairQaKernel<<<blocks_n, kScanBlockSize, 0, stream>>>(
          impl_->d_state_curr, n, zncc_thr, impl_->d_summary);
      checkCuda(cudaGetLastError(), "launch reducePostRepairQaKernel poi-fb");
      checkCuda(cudaMemcpyAsync(impl_->h_summary, impl_->d_summary,
                                sizeof(FrameDeviceSummary), cudaMemcpyDeviceToHost, stream),
                "copy post poi-fb summary");
      checkCuda(cudaStreamSynchronize(stream), "sync poi-fb ICGN + merge");
      res.timings.icgn_sec += wallSeconds() - fb_icgn_start;

      const FrameDeviceSummary post = *impl_->h_summary;
      sum.bad_count_post_repair = post.bad_count_post_repair;
      sum.valid_count = post.valid_count;
      sum.finite_iter_count = post.finite_iter_count;
      sum.iter_sum = post.iter_sum;
      sum.iter_max = post.iter_max;
      sum.recovered_count = post.recovered_count;
      sum.used_poi_fallback = 1u;
    }
    else
    {
      sum.bad_count_post_repair = sum.bad_count_pre_repair;
      sum.recovered_count = 0u;
      sum.used_poi_fallback = 0u;
    }

    res.summary = sum;
  }
  else
  {
    // First frame (or force_full_fftcc): full GPU FFTCC -> main GPU ICGN -> QA
    const double fft_start = wallSeconds();
    impl_->fftcc->computeDeviceSeeds(impl_->d_poi_xy, n, nullptr, n, impl_->d_uv_seeds, stream);
    buildPoiInputFromFftccSeedsKernel<<<blocks_n, kScanBlockSize, 0, stream>>>(
        impl_->d_poi_xy, nullptr, impl_->d_uv_seeds, n, impl_->d_poi_in);
    checkCuda(cudaGetLastError(), "launch buildPoiInputFromFftccSeedsKernel full");
    checkCuda(cudaStreamSynchronize(stream), "sync full FFTCC");
    res.timings.fftcc_sec = wallSeconds() - fft_start;

    const double icgn_start = wallSeconds();
    impl_->icgn->launchDeviceResidentIteration(
        impl_->d_poi_in, impl_->d_state_curr, nullptr, n, stream, d_u_curr);
    reducePostRepairQaKernel<<<blocks_n, kScanBlockSize, 0, stream>>>(
        impl_->d_state_curr, n, zncc_thr, impl_->d_summary);
    checkCuda(cudaGetLastError(), "launch reducePostRepairQaKernel full");
    checkCuda(cudaMemcpyAsync(impl_->h_summary, impl_->d_summary,
                              sizeof(FrameDeviceSummary), cudaMemcpyDeviceToHost, stream),
              "copy full-frame summary");
    checkCuda(cudaStreamSynchronize(stream), "sync full-frame ICGN");
    res.timings.icgn_sec = wallSeconds() - icgn_start;

    FrameDeviceSummary sum = *impl_->h_summary;
    sum.total_pois = static_cast<uint32_t>(n);
    sum.output_pois = static_cast<uint32_t>(out_n);
    sum.bad_count_pre_repair = sum.bad_count_post_repair;
    sum.used_skip_fftcc = 0u;
    sum.used_frame_fallback = 0u;
    sum.used_poi_fallback = 0u;
    res.summary = sum;
    res.pre_repair_bad_ratio = static_cast<float>(sum.bad_count_post_repair) / static_cast<float>(n);
    res.frame_fallback_trigger_bad_ratio = res.pre_repair_bad_ratio;
  }

  // 4. Pack compact Raw36, RawPack28, or RawPack44 on GPU and perform ONE async D2H into dst_bytes
  //    (or skip D2H when dst_bytes == nullptr for RawPack28/RawPack44 device-only mode, still syncing stream).
  const double pack_start = wallSeconds();
  if (out_n > 0)
  {
    const int out_blocks = (out_n + kScanBlockSize - 1) / kScanBlockSize;
    const int* out_idx = impl_->use_output_indices ? impl_->d_output_indices : nullptr;
    if (pack_format == DevicePackFormat::Raw36)
    {
      packRaw36Kernel<<<out_blocks, kScanBlockSize, 0, stream>>>(
          impl_->d_poi_xy_i32, impl_->d_state_curr, out_idx, out_n,
          static_cast<Raw36Record*>(impl_->d_pack_buf));
      checkCuda(cudaGetLastError(), "launch packRaw36Kernel");
    }
    else if (pack_format == DevicePackFormat::RawPack44)
    {
      packRawPack44Kernel<<<out_blocks, kScanBlockSize, 0, stream>>>(
          impl_->d_state_curr, d_u_curr, out_idx, out_n,
          static_cast<RawPack44Record*>(impl_->d_pack_buf));
      checkCuda(cudaGetLastError(), "launch packRawPack44Kernel");
    }
    else
    {
      packRawPack28Kernel<<<out_blocks, kScanBlockSize, 0, stream>>>(
          impl_->d_state_curr, out_idx, out_n,
          static_cast<RawPack28Record*>(impl_->d_pack_buf));
      checkCuda(cudaGetLastError(), "launch packRawPack28Kernel");
    }
    if (dst_bytes != nullptr)
    {
      checkCuda(cudaMemcpyAsync(dst_bytes, impl_->d_pack_buf, needed_bytes,
                                cudaMemcpyDeviceToHost, stream),
                "copy packed frame payload D2H");
      checkCuda(cudaStreamSynchronize(stream), "sync packed payload D2H");
    }
    else
    {
      checkCuda(cudaStreamSynchronize(stream), "sync packed payload device-only");
    }
  }
  res.timings.pack_d2h_sec = wallSeconds() - pack_start;

  // 5. O(1) persistent device history pointer rotation
  if (impl_->opts.enable_temporal_extrapolation)
  {
    DevicePoiOutput* oldest = impl_->d_state_prev2;
    impl_->d_state_prev2 = impl_->d_state_prev;
    impl_->d_state_prev = impl_->d_state_curr;
    impl_->d_state_curr = oldest;
    impl_->has_prev2 = impl_->has_prev;
    impl_->has_prev = true;
  }
  else
  {
    std::swap(impl_->d_state_prev, impl_->d_state_curr);
    impl_->has_prev = true;
  }

  // Fill convenience scalar QA fields matching CLI semantics
  res.bad_ratio = static_cast<float>(res.summary.bad_count_post_repair) / static_cast<float>(n);
  res.valid_ratio = static_cast<float>(res.summary.valid_count) / static_cast<float>(n);
  res.iteration_mean = (res.summary.finite_iter_count > 0u)
      ? (static_cast<double>(res.summary.iter_sum) / static_cast<double>(res.summary.finite_iter_count))
      : 0.0;
  res.iteration_max = static_cast<int>(res.summary.iter_max);
  res.timings.total_sec = wallSeconds() - total_start;
  return res;
}

ICGN2D1CudaMvpProfileStats DeviceSequenceRunner::icgnProfileStats() const
{
  return impl_->icgn->profileStats();
}

size_t DeviceSequenceRunner::computePoiCount() const noexcept
{
  return static_cast<size_t>(impl_->total_pois);
}

size_t DeviceSequenceRunner::outputPoiCount() const noexcept
{
  return static_cast<size_t>(impl_->output_pois);
}

const float* DeviceSequenceRunner::lastPackedDeviceFloats() const noexcept
{
  return (impl_->output_pois > 0) ? static_cast<const float*>(impl_->d_pack_buf) : nullptr;
}

int DeviceSequenceRunner::deviceId() const noexcept
{
  return impl_->opts.device_id;
}

void* DeviceSequenceRunner::allocPinnedBytes(size_t bytes)
{
  if (bytes == 0)
  {
    return nullptr;
  }
  void* ptr = nullptr;
  checkCuda(cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault), "cudaHostAlloc pinned bytes");
  return ptr;
}

void DeviceSequenceRunner::freePinnedBytes(void* ptr) noexcept
{
  if (ptr != nullptr)
  {
    cudaFreeHost(ptr);
  }
}

} // namespace opencorr

#endif
