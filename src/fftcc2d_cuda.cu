/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include "fftcc2d_cuda.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cufft.h>

// review-2026-09-02 §4: batched-cuFFT FFTCC2D.  See fftcc2d_cuda.h for the
// semantic contract with the FFTW path.  Determinism: every reduction here is
// a serial per-POI loop or a plain elementwise kernel — no atomics — and each
// batched cuFFT execution is deterministic for a fixed plan on a fixed GPU,
// so one binary on one GPU reproduces outputs byte for byte.
//
// Scratch is processed in chunks of chunk_capacity POIs so queue length is
// bounded by host memory, not device memory.  cuFFT plans are cached per
// batch size; queues smaller than kSmallBatchQuantumThreshold round their
// batch up to a multiple of kSmallBatchQuantum so the small, ever-changing
// POI-fallback queue sizes reuse a bounded set of plans (padded slots carry
// stale scratch and their outputs are never downloaded — batched transforms
// are independent across batch elements, so real outputs are unaffected).
//
// Coordinate convention (mirrors src/oc_fftcc.cpp exactly for integral POI
// coordinates, which is what the CLI generates): the reference subset is
// centered at (int(x), int(y)), the target subset at (int(x+u0), int(y+v0)),
// both truncated toward zero.  The upstream compute(POI2D*) per-pixel access
// int(((x + c) - rx) + u0) coincides with int(x+u0) + c - rx whenever x and
// u0 are integer-valued; for fractional inputs the two can differ by one
// pixel near sign flips, which is documented but not exercised by the CLI.

namespace opencorr
{
namespace
{

constexpr std::size_t kMaxChunkScratchBytes = std::size_t{1} << 30; // 1 GiB
constexpr int kMinChunkPois = 4096;
constexpr int kMaxChunkPois = 1 << 20;
constexpr int kSmallBatchQuantumThreshold = 4096;
constexpr int kSmallBatchQuantum = 256;
constexpr int kLargeBatchQuantum = 1024;
constexpr std::size_t kMaxCachedPlans = 32;
constexpr int kThreadsPerBlock = 256;
constexpr int kArgmaxWarpBlockSize = 128;
constexpr int kArgmaxWarpsPerBlock = kArgmaxWarpBlockSize / 32;

struct FftccPoiGeom
{
  float x;
  float y;
  float u0;
  float v0;
};

struct FftccPoiOut
{
  float u;
  float v;
  float u0;
  float v0;
  float zncc;
  int computed;
};

struct CudaBuffers
{
  int ref_width = 0;
  int ref_height = 0;
  int tar_width = 0;
  int tar_height = 0;
  int subset_width = 0;
  int subset_height = 0;
  int subset_size = 0;
  int freq_len = 0;

  float* d_ref = nullptr;
  std::size_t ref_capacity_pixels = 0;
  float* d_tar = nullptr;
  std::size_t tar_capacity_pixels = 0;
  const float* d_tar_borrowed = nullptr;
  bool tar_is_borrowed = false;

  // Prepared-reference cache (persistent between prepareRef calls).
  cufftComplex* d_ref_freq = nullptr;
  float* d_ref_norm = nullptr;
  int* d_ref_valid = nullptr;
  std::size_t prepared_capacity = 0; // slots; count padded so a padded final chunk fits
  std::size_t prepared_count = 0;

  // Chunk scratch.
  int chunk_capacity = 0;
  FftccPoiGeom* d_geom = nullptr;
  int* d_slots = nullptr;
  float* d_subset_a = nullptr;
  float* d_subset_b = nullptr;
  cufftComplex* d_freq_a = nullptr;
  cufftComplex* d_freq_b = nullptr;
  float* d_norm_a = nullptr;
  float* d_norm_b = nullptr;
  int* d_valid_a = nullptr;
  int* d_valid_b = nullptr;
  FftccPoiOut* d_out = nullptr;
  FftccPoiGeom* h_geom = nullptr;
  int* h_slots = nullptr;
  FftccPoiOut* h_out = nullptr;

  struct CachedPlan
  {
    cufftHandle handle = 0;
    std::uint64_t last_used = 0;
  };
  std::map<int, CachedPlan> r2c_plans;
  std::map<int, CachedPlan> c2r_plans;
  std::uint64_t plan_lru_clock = 0;
  std::vector<float> h_img_staging;
};

struct RegistryEntry
{
  FFTCC2DCuda::Impl* impl = nullptr;
  CudaBuffers* buffers = nullptr;
};

// review-2026-10-03 S1-7: the registry is process-wide state shared by every
// FFTCC2DCuda instance, so each lookup, insertion and removal holds
// registryMutex().  The mutex is never held across a CUDA or cuFFT call:
// callers take the CudaBuffers pointer out under the lock and work on it
// unlocked, which is safe because one instance is used from one host thread at
// a time (docs/library-contracts.md, "Thread ownership").
std::mutex& registryMutex()
{
  static std::mutex mutex;
  return mutex;
}

// Caller holds registryMutex().
std::vector<RegistryEntry>& bufferRegistry()
{
  static std::vector<RegistryEntry> registry;
  return registry;
}

// Returns the pointer by value, never a reference into the registry vector: an
// insertion by another instance may reallocate the vector at any time, while
// the heap-allocated CudaBuffers itself stays put.
CudaBuffers* cudaBuffers(FFTCC2DCuda::Impl& impl)
{
  std::lock_guard<std::mutex> lock(registryMutex());
  auto& registry = bufferRegistry();
  for (auto& entry : registry)
  {
    if (entry.impl == &impl)
    {
      return entry.buffers;
    }
  }
  registry.push_back({&impl, new CudaBuffers()});
  return registry.back().buffers;
}

void checkCuda(cudaError_t code, const char* context)
{
  if (code != cudaSuccess)
  {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(code));
  }
}

void checkCufft(cufftResult code, const char* context)
{
  if (code != CUFFT_SUCCESS)
  {
    throw std::runtime_error(std::string(context) + ": cuFFT error " + std::to_string(static_cast<int>(code)));
  }
}

template <typename T>
void freeBuffer(T*& ptr)
{
  if (ptr != nullptr)
  {
    cudaFree(ptr);
    ptr = nullptr;
  }
}

// Extract zero-mean subsets for one batch of POIs using one warp per POI so
// global writes to subsets[] are fully coalesced (32 consecutive floats per
// warp transaction).  Subsets with subset_size <= 256 (e.g., 14x14 = 196)
// hold their samples in per-lane registers and write subsets[] only once.
__global__ void fftccExtractSubsetKernel(const float* __restrict__ img, int img_width,
                                         int check_width, int check_height,
                                         const FftccPoiGeom* __restrict__ geom, int count,
                                         int rx, int ry, int sw, int sh,
                                         int use_initial_guess,
                                         float* __restrict__ subsets,
                                         float* __restrict__ norms,
                                         int* __restrict__ valid)
{
  constexpr unsigned kFullWarp = 0xffffffffu;
  constexpr int kRegSlots = 8;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x * kArgmaxWarpsPerBlock + warp_id;
  if (b >= count)
  {
    return;
  }

  const FftccPoiGeom poi = geom[b];
  const int cx = use_initial_guess != 0 ? static_cast<int>(poi.x + poi.u0) : static_cast<int>(poi.x);
  const int cy = use_initial_guess != 0 ? static_cast<int>(poi.y + poi.v0) : static_cast<int>(poi.y);
  const int subset_size = sw * sh;
  float* subset = subsets + static_cast<std::size_t>(b) * subset_size;

  if (cx < rx || cx >= check_width - rx || cy < ry || cy >= check_height - ry)
  {
    for (int i = lane; i < subset_size; i += 32)
    {
      subset[i] = 0.f;
    }
    if (lane == 0)
    {
      norms[b] = 0.f;
      valid[b] = 0;
    }
    return;
  }

  const int base_x = cx - rx;
  const int base_y = cy - ry;
  const int lane_x0 = lane % sw;
  const int lane_y0 = lane / sw;
  const int step_x = 32 % sw;
  const int step_y = 32 / sw;

  float sum_local = 0.f;
  if (subset_size <= 32 * kRegSlots)
  {
    float vals[kRegSlots];
    int cur_x = lane_x0;
    int cur_y = lane_y0;
#pragma unroll
    for (int s = 0; s < kRegSlots; ++s)
    {
      const int idx = lane + s * 32;
      if (idx < subset_size)
      {
        const float value = img[static_cast<std::size_t>(base_y + cur_y) * img_width + (base_x + cur_x)];
        vals[s] = value;
        sum_local += value;
        cur_x += step_x;
        cur_y += step_y;
        if (cur_x >= sw)
        {
          cur_x -= sw;
          cur_y += 1;
        }
      }
    }
    for (int offset = 16; offset > 0; offset /= 2)
    {
      sum_local += __shfl_down_sync(kFullWarp, sum_local, offset);
    }
    const float mean = __shfl_sync(kFullWarp, sum_local, 0) / static_cast<float>(subset_size);

    float norm_local = 0.f;
#pragma unroll
    for (int s = 0; s < kRegSlots; ++s)
    {
      const int idx = lane + s * 32;
      if (idx < subset_size)
      {
        const float centered = vals[s] - mean;
        subset[idx] = centered;
        norm_local += centered * centered;
      }
    }
    for (int offset = 16; offset > 0; offset /= 2)
    {
      norm_local += __shfl_down_sync(kFullWarp, norm_local, offset);
    }
    if (lane == 0)
    {
      norms[b] = norm_local;
      valid[b] = 1;
    }
  }
  else
  {
    int cur_x = lane_x0;
    int cur_y = lane_y0;
    for (int idx = lane; idx < subset_size; idx += 32)
    {
      const float value = img[static_cast<std::size_t>(base_y + cur_y) * img_width + (base_x + cur_x)];
      subset[idx] = value;
      sum_local += value;
      cur_x += step_x;
      cur_y += step_y;
      if (cur_x >= sw)
      {
        cur_x -= sw;
        cur_y += 1;
      }
    }
    for (int offset = 16; offset > 0; offset /= 2)
    {
      sum_local += __shfl_down_sync(kFullWarp, sum_local, offset);
    }
    const float mean = __shfl_sync(kFullWarp, sum_local, 0) / static_cast<float>(subset_size);

    float norm_local = 0.f;
    for (int idx = lane; idx < subset_size; idx += 32)
    {
      const float centered = subset[idx] - mean;
      subset[idx] = centered;
      norm_local += centered * centered;
    }
    for (int offset = 16; offset > 0; offset /= 2)
    {
      norm_local += __shfl_down_sync(kFullWarp, norm_local, offset);
    }
    if (lane == 0)
    {
      norms[b] = norm_local;
      valid[b] = 1;
    }
  }
}

// zncc_freq = conj(ref_freq) * tar_freq, written back over tar_freq.  The ref
// slot of POI b is slots[b] when an index mapping is given, otherwise
// slot_base + b (identity mapping over the prepared cache, or the per-chunk
// scratch spectra of the uncached path with slot_base = 0).  The persistent
// prepared cache is only ever read here.
__global__ void fftccConjMultiplyKernel(const cufftComplex* __restrict__ ref_freq,
                                        const int* __restrict__ slots, int slot_base,
                                        int freq_len, cufftComplex* __restrict__ tar_freq)
{
  const int b = blockIdx.x;
  const int slot = slots != nullptr ? slots[b] : slot_base + b;
  const cufftComplex* ref = ref_freq + static_cast<std::size_t>(slot) * freq_len;
  cufftComplex* tar = tar_freq + static_cast<std::size_t>(b) * freq_len;
  for (int k = threadIdx.x; k < freq_len; k += blockDim.x)
  {
    const cufftComplex r = ref[k];
    const cufftComplex t = tar[k];
    cufftComplex z;
    z.x = r.x * t.x + r.y * t.y;
    z.y = r.x * t.y - r.y * t.x;
    tar[k] = z;
  }
}

// Argmax with the CPU path's exact tie semantics: strict '>' with lowest
// linear index winning ties; initial sentinel -2 matches the CPU class.
// One warp per POI reads zncc_map coalesced and reduces (value, index) via
// warp shuffles with an associative/commutative lowest-index tie-breaker,
// producing bit-identical results to the serial scan for all floats and NaNs.
__global__ void fftccArgmaxKernel(const float* __restrict__ zncc_map,
                                  const FftccPoiGeom* __restrict__ geom, int count,
                                  int rx, int ry, int sw, int sh,
                                  const float* __restrict__ ref_norms,
                                  const int* __restrict__ ref_valids,
                                  const int* __restrict__ slots, int slot_base,
                                  const float* __restrict__ tar_norms,
                                  const int* __restrict__ tar_valids,
                                  FftccPoiOut* __restrict__ out)
{
  constexpr unsigned kFullWarp = 0xffffffffu;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x * kArgmaxWarpsPerBlock + warp_id;
  if (b >= count)
  {
    return;
  }

  const int slot = slots != nullptr ? slots[b] : slot_base + b;
  if (ref_valids[slot] == 0 || tar_valids[b] == 0)
  {
    if (lane == 0)
    {
      FftccPoiOut result;
      result.u = 0.f;
      result.v = 0.f;
      result.u0 = 0.f;
      result.v0 = 0.f;
      result.zncc = 0.f;
      result.computed = 0;
      out[b] = result;
    }
    return;
  }

  const int subset_size = sw * sh;
  const float* zncc = zncc_map + static_cast<std::size_t>(b) * subset_size;
  float best_val = -2.f;
  int best_idx = 0;
  for (int i = lane; i < subset_size; i += 32)
  {
    const float v = zncc[i];
    if (v > best_val)
    {
      best_val = v;
      best_idx = i;
    }
  }

  for (int offset = 16; offset > 0; offset /= 2)
  {
    const float other_val = __shfl_down_sync(kFullWarp, best_val, offset);
    const int other_idx = __shfl_down_sync(kFullWarp, best_idx, offset);
    if (other_val > best_val || (other_val == best_val && other_idx < best_idx))
    {
      best_val = other_val;
      best_idx = other_idx;
    }
  }

  if (lane == 0)
  {
    int local_u = best_idx % sw;
    int local_v = best_idx / sw;
    if (local_u > rx)
    {
      local_u -= sw;
    }
    if (local_v > ry)
    {
      local_v -= sh;
    }

    const FftccPoiGeom poi = geom[b];
    FftccPoiOut result;
    result.u = static_cast<float>(local_u) + poi.u0;
    result.v = static_cast<float>(local_v) + poi.v0;
    result.u0 = poi.u0;
    result.v0 = poi.v0;
    result.zncc = best_val / (sqrtf(ref_norms[slot] * tar_norms[b]) * subset_size);
    result.computed = 1;
    out[b] = result;
  }
}

__global__ void fftccBuildGeomFromDeviceKernel(const float* __restrict__ poi_xy,
                                               const int* __restrict__ indices,
                                               int chunk_start, int chunk_count,
                                               FftccPoiGeom* __restrict__ geom_out)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= chunk_count)
  {
    return;
  }
  const int idx = (indices != nullptr) ? indices[chunk_start + i] : (chunk_start + i);
  geom_out[i] = FftccPoiGeom{poi_xy[static_cast<std::size_t>(idx) * 2],
                             poi_xy[static_cast<std::size_t>(idx) * 2 + 1],
                             0.f, 0.f};
}

__global__ void fftccWriteUvSeedsKernel(const FftccPoiOut* __restrict__ out,
                                        int chunk_count,
                                        float* __restrict__ uv_out)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= chunk_count)
  {
    return;
  }
  const FftccPoiOut r = out[i];
  uv_out[static_cast<std::size_t>(i) * 2] = (r.computed != 0) ? r.u : 0.f;
  uv_out[static_cast<std::size_t>(i) * 2 + 1] = (r.computed != 0) ? r.v : 0.f;
}

int fftBatchFor(int count)
{
  if (count <= 0)
  {
    return kSmallBatchQuantum;
  }
  if (count <= kSmallBatchQuantumThreshold)
  {
    return ((count + kSmallBatchQuantum - 1) / kSmallBatchQuantum) * kSmallBatchQuantum;
  }
  return ((count + kLargeBatchQuantum - 1) / kLargeBatchQuantum) * kLargeBatchQuantum;
}

cufftHandle getPlan(CudaBuffers& buffers, int batch, bool r2c)
{
  auto& plans = r2c ? buffers.r2c_plans : buffers.c2r_plans;
  auto it = plans.find(batch);
  if (it != plans.end())
  {
    it->second.last_used = ++buffers.plan_lru_clock;
    return it->second.handle;
  }
  if (plans.size() >= kMaxCachedPlans)
  {
    auto victim = plans.begin();
    for (auto cur = plans.begin(); cur != plans.end(); ++cur)
    {
      if (cur->second.last_used < victim->second.last_used)
      {
        victim = cur;
      }
    }
    cufftDestroy(victim->second.handle);
    plans.erase(victim);
  }

  cufftHandle plan;
  // Row-major H x W subsets: n[0] is the slowest-varying (row) dimension.
  const int n[2] = {buffers.subset_height, buffers.subset_width};
  checkCufft(cufftPlanMany(&plan, 2, const_cast<int*>(n), nullptr, 1, 0, nullptr, 1, 0,
                           r2c ? CUFFT_R2C : CUFFT_C2R, batch),
             r2c ? "cufftPlanMany R2C" : "cufftPlanMany C2R");
  plans.emplace(batch, CudaBuffers::CachedPlan{plan, ++buffers.plan_lru_clock});
  return plan;
}

void uploadImage(CudaBuffers& buffers, const Image2D& img, float*& d_img, std::size_t& capacity_pixels)
{
  const std::size_t pixels = static_cast<std::size_t>(img.width) * img.height;
  if (pixels > capacity_pixels)
  {
    freeBuffer(d_img);
    checkCuda(cudaMalloc(&d_img, sizeof(float) * pixels), "cudaMalloc fftcc image");
    capacity_pixels = pixels;
  }

  // Eigen storage is column-major; stage into a reusable row-major host buffer.
  if (buffers.h_img_staging.size() < pixels)
  {
    buffers.h_img_staging.resize(pixels);
  }
  float* host = buffers.h_img_staging.data();
  for (int y = 0; y < img.height; ++y)
  {
    for (int x = 0; x < img.width; ++x)
    {
      host[static_cast<std::size_t>(y) * img.width + x] = img.eg_mat(y, x);
    }
  }
  checkCuda(cudaMemcpy(d_img, host, sizeof(float) * pixels, cudaMemcpyHostToDevice),
            "copy fftcc image");
}

void freeChunkScratch(CudaBuffers& buffers)
{
  freeBuffer(buffers.d_geom);
  freeBuffer(buffers.d_slots);
  freeBuffer(buffers.d_subset_a);
  freeBuffer(buffers.d_subset_b);
  freeBuffer(buffers.d_freq_a);
  freeBuffer(buffers.d_freq_b);
  freeBuffer(buffers.d_norm_a);
  freeBuffer(buffers.d_norm_b);
  freeBuffer(buffers.d_valid_a);
  freeBuffer(buffers.d_valid_b);
  freeBuffer(buffers.d_out);
  if (buffers.h_geom != nullptr)
  {
    cudaFreeHost(buffers.h_geom);
    buffers.h_geom = nullptr;
  }
  if (buffers.h_slots != nullptr)
  {
    cudaFreeHost(buffers.h_slots);
    buffers.h_slots = nullptr;
  }
  if (buffers.h_out != nullptr)
  {
    cudaFreeHost(buffers.h_out);
    buffers.h_out = nullptr;
  }
  buffers.chunk_capacity = 0;
}

void ensureChunkScratch(CudaBuffers& buffers, int subset_width, int subset_height,
                        std::size_t requested_count)
{
  const bool shape_changed =
      (buffers.subset_width != subset_width || buffers.subset_height != subset_height);
  if (shape_changed)
  {
    freeChunkScratch(buffers);
    buffers.subset_width = subset_width;
    buffers.subset_height = subset_height;
    buffers.subset_size = subset_width * subset_height;
    buffers.freq_len = subset_height * (subset_width / 2 + 1);
  }

  const std::size_t per_poi = 2 * sizeof(float) * buffers.subset_size
                              + 2 * sizeof(cufftComplex) * buffers.freq_len
                              + sizeof(FftccPoiGeom) + sizeof(FftccPoiOut) + 3 * sizeof(int)
                              + 2 * sizeof(float);
  std::size_t max_capacity = kMaxChunkScratchBytes / per_poi;
  max_capacity = std::max<std::size_t>(max_capacity, kMinChunkPois);
  max_capacity = std::min<std::size_t>(max_capacity, kMaxChunkPois);
  // Keep max_capacity a multiple of kLargeBatchQuantum so fftBatchFor(chunk_count)
  // never exceeds chunk_capacity for any chunk_count <= chunk_capacity.
  if (max_capacity >= static_cast<std::size_t>(kLargeBatchQuantum))
  {
    max_capacity = (max_capacity / kLargeBatchQuantum) * kLargeBatchQuantum;
    max_capacity = std::max<std::size_t>(max_capacity, kMinChunkPois);
  }

  const std::size_t capped_req = std::min<std::size_t>(
      std::max<std::size_t>(requested_count, static_cast<std::size_t>(kMinChunkPois)),
      max_capacity);
  std::size_t needed = std::min<std::size_t>(
      static_cast<std::size_t>(fftBatchFor(static_cast<int>(capped_req))),
      max_capacity);

  if (buffers.chunk_capacity >= static_cast<int>(needed))
  {
    return;
  }

  std::size_t new_capacity = needed;
  if (buffers.chunk_capacity > 0)
  {
    const std::size_t grown = std::min<std::size_t>(
        static_cast<std::size_t>(buffers.chunk_capacity) * 2, max_capacity);
    new_capacity = std::max(new_capacity, grown);
    new_capacity = std::min<std::size_t>(
        static_cast<std::size_t>(fftBatchFor(static_cast<int>(new_capacity))),
        max_capacity);
  }

  freeChunkScratch(buffers);

  const std::size_t c = new_capacity;
  checkCuda(cudaMalloc(&buffers.d_geom, sizeof(FftccPoiGeom) * c), "cudaMalloc fftcc geom");
  checkCuda(cudaMalloc(&buffers.d_slots, sizeof(int) * c), "cudaMalloc fftcc slots");
  checkCuda(cudaMalloc(&buffers.d_subset_a, sizeof(float) * c * buffers.subset_size),
            "cudaMalloc fftcc subset_a");
  checkCuda(cudaMalloc(&buffers.d_subset_b, sizeof(float) * c * buffers.subset_size),
            "cudaMalloc fftcc subset_b");
  checkCuda(cudaMalloc(&buffers.d_freq_a, sizeof(cufftComplex) * c * buffers.freq_len),
            "cudaMalloc fftcc freq_a");
  checkCuda(cudaMalloc(&buffers.d_freq_b, sizeof(cufftComplex) * c * buffers.freq_len),
            "cudaMalloc fftcc freq_b");
  checkCuda(cudaMalloc(&buffers.d_norm_a, sizeof(float) * c), "cudaMalloc fftcc norm_a");
  checkCuda(cudaMalloc(&buffers.d_norm_b, sizeof(float) * c), "cudaMalloc fftcc norm_b");
  checkCuda(cudaMalloc(&buffers.d_valid_a, sizeof(int) * c), "cudaMalloc fftcc valid_a");
  checkCuda(cudaMalloc(&buffers.d_valid_b, sizeof(int) * c), "cudaMalloc fftcc valid_b");
  checkCuda(cudaMalloc(&buffers.d_out, sizeof(FftccPoiOut) * c), "cudaMalloc fftcc out");
  checkCuda(cudaMallocHost(&buffers.h_geom, sizeof(FftccPoiGeom) * c), "cudaMallocHost fftcc geom");
  checkCuda(cudaMallocHost(&buffers.h_slots, sizeof(int) * c), "cudaMallocHost fftcc slots");
  checkCuda(cudaMallocHost(&buffers.h_out, sizeof(FftccPoiOut) * c), "cudaMallocHost fftcc out");
  buffers.chunk_capacity = static_cast<int>(new_capacity);
}

void releaseBuffers(CudaBuffers& buffers)
{
  for (auto& entry : buffers.r2c_plans)
  {
    cufftDestroy(entry.second.handle);
  }
  for (auto& entry : buffers.c2r_plans)
  {
    cufftDestroy(entry.second.handle);
  }
  buffers.r2c_plans.clear();
  buffers.c2r_plans.clear();
  buffers.plan_lru_clock = 0;

  freeBuffer(buffers.d_ref);
  freeBuffer(buffers.d_tar);
  freeBuffer(buffers.d_ref_freq);
  freeBuffer(buffers.d_ref_norm);
  freeBuffer(buffers.d_ref_valid);
  freeBuffer(buffers.d_geom);
  freeBuffer(buffers.d_slots);
  freeBuffer(buffers.d_subset_a);
  freeBuffer(buffers.d_subset_b);
  freeBuffer(buffers.d_freq_a);
  freeBuffer(buffers.d_freq_b);
  freeBuffer(buffers.d_norm_a);
  freeBuffer(buffers.d_norm_b);
  freeBuffer(buffers.d_valid_a);
  freeBuffer(buffers.d_valid_b);
  freeBuffer(buffers.d_out);
  if (buffers.h_geom != nullptr)
  {
    cudaFreeHost(buffers.h_geom);
    buffers.h_geom = nullptr;
  }
  if (buffers.h_slots != nullptr)
  {
    cudaFreeHost(buffers.h_slots);
    buffers.h_slots = nullptr;
  }
  if (buffers.h_out != nullptr)
  {
    cudaFreeHost(buffers.h_out);
    buffers.h_out = nullptr;
  }
  buffers.d_tar_borrowed = nullptr;
  buffers.tar_is_borrowed = false;
  buffers.ref_capacity_pixels = 0;
  buffers.tar_capacity_pixels = 0;
  buffers.prepared_capacity = 0;
  buffers.prepared_count = 0;
  buffers.chunk_capacity = 0;
  buffers.h_img_staging.clear();
  buffers.h_img_staging.shrink_to_fit();
}

// One chunk of the compute pipeline shared by the cached and uncached paths.
// slot semantics: slots_dev != nullptr -> absolute cache slot per POI;
// otherwise slot = slot_base + b (identity over the prepared cache, or 0-based
// over the chunk-local scratch spectra of the uncached path).
void runComputeChunk(CudaBuffers& buffers, int count, bool use_cache,
                     const int* slots_dev, int slot_base, cudaStream_t stream = nullptr)
{
  const int batch = fftBatchFor(count);
  const int extract_blocks = (count + kArgmaxWarpsPerBlock - 1) / kArgmaxWarpsPerBlock;
  const float* active_tar = buffers.tar_is_borrowed ? buffers.d_tar_borrowed : buffers.d_tar;

  cufftHandle r2c_plan = getPlan(buffers, batch, true);
  checkCufft(cufftSetStream(r2c_plan, stream), "cufftSetStream R2C");

  if (!use_cache)
  {
    fftccExtractSubsetKernel<<<extract_blocks, kArgmaxWarpBlockSize, 0, stream>>>(
        buffers.d_ref, buffers.ref_width, buffers.ref_width, buffers.ref_height,
        buffers.d_geom, count, buffers.subset_width / 2, buffers.subset_height / 2,
        buffers.subset_width, buffers.subset_height, 0, buffers.d_subset_a,
        buffers.d_norm_a, buffers.d_valid_a);
    checkCuda(cudaGetLastError(), "launch fftcc ref extract");
    checkCufft(cufftExecR2C(r2c_plan, buffers.d_subset_a, buffers.d_freq_a),
               "cufftExecR2C ref");
  }

  fftccExtractSubsetKernel<<<extract_blocks, kArgmaxWarpBlockSize, 0, stream>>>(
      active_tar, buffers.tar_width, buffers.ref_width, buffers.ref_height,
      buffers.d_geom, count, buffers.subset_width / 2, buffers.subset_height / 2,
      buffers.subset_width, buffers.subset_height, 1, buffers.d_subset_b,
      buffers.d_norm_b, buffers.d_valid_b);
  checkCuda(cudaGetLastError(), "launch fftcc tar extract");
  checkCufft(cufftExecR2C(r2c_plan, buffers.d_subset_b, buffers.d_freq_b),
             "cufftExecR2C tar");

  const cufftComplex* ref_freq = use_cache ? buffers.d_ref_freq : buffers.d_freq_a;
  fftccConjMultiplyKernel<<<count, kThreadsPerBlock, 0, stream>>>(
      ref_freq, slots_dev, slot_base, buffers.freq_len, buffers.d_freq_b);
  checkCuda(cudaGetLastError(), "launch fftcc conj multiply");

  cufftHandle c2r_plan = getPlan(buffers, batch, false);
  checkCufft(cufftSetStream(c2r_plan, stream), "cufftSetStream C2R");
  checkCufft(cufftExecC2R(c2r_plan, buffers.d_freq_b, buffers.d_subset_a),
             "cufftExecC2R zncc");

  const int argmax_blocks = (count + kArgmaxWarpsPerBlock - 1) / kArgmaxWarpsPerBlock;
  fftccArgmaxKernel<<<argmax_blocks, kArgmaxWarpBlockSize, 0, stream>>>(
      buffers.d_subset_a, buffers.d_geom, count, buffers.subset_width / 2,
      buffers.subset_height / 2, buffers.subset_width, buffers.subset_height,
      use_cache ? buffers.d_ref_norm : buffers.d_norm_a,
      use_cache ? buffers.d_ref_valid : buffers.d_valid_a, slots_dev, slot_base,
      buffers.d_norm_b, buffers.d_valid_b, buffers.d_out);
  checkCuda(cudaGetLastError(), "launch fftcc argmax");
}

} // namespace

void fftcc2dCudaRelease(FFTCC2DCuda::Impl& impl)
{
  // Unregister under the lock, free outside it: once an entry has left the
  // registry no other thread can reach its buffers.
  for (;;)
  {
    CudaBuffers* buffers = nullptr;
    {
      std::lock_guard<std::mutex> lock(registryMutex());
      auto& registry = bufferRegistry();
      auto it = std::find_if(registry.begin(), registry.end(),
                             [&impl](const RegistryEntry& entry) { return entry.impl == &impl; });
      if (it == registry.end())
      {
        return;
      }
      buffers = it->buffers;
      registry.erase(it);
    }
    cudaSetDevice(impl.device_id);
    if (buffers != nullptr)
    {
      releaseBuffers(*buffers);
      delete buffers;
    }
  }
}

void fftcc2dCudaEnsureRefImage(FFTCC2DCuda::Impl& impl)
{
  if (impl.ref_img == nullptr)
  {
    throw std::runtime_error("FFTCC2DCuda: reference image is not set");
  }
  checkCuda(cudaSetDevice(impl.device_id), "cudaSetDevice");
  CudaBuffers* buffers = cudaBuffers(impl);
  uploadImage(*buffers, *impl.ref_img, buffers->d_ref, buffers->ref_capacity_pixels);
  buffers->ref_width = impl.ref_img->width;
  buffers->ref_height = impl.ref_img->height;
  impl.ref_ready = true;
}

void fftcc2dCudaPrepareTar(FFTCC2DCuda::Impl& impl)
{
  if (impl.tar_img == nullptr)
  {
    throw std::runtime_error("FFTCC2DCuda: target image is not set");
  }
  checkCuda(cudaSetDevice(impl.device_id), "cudaSetDevice");
  CudaBuffers* buffers = cudaBuffers(impl);
  buffers->d_tar_borrowed = nullptr;
  buffers->tar_is_borrowed = false;
  uploadImage(*buffers, *impl.tar_img, buffers->d_tar, buffers->tar_capacity_pixels);
  buffers->tar_width = impl.tar_img->width;
  buffers->tar_height = impl.tar_img->height;
  impl.tar_ready = true;
}

void fftcc2dCudaSetTarDeviceView(FFTCC2DCuda::Impl& impl, const float* d_tar, int width, int height)
{
  if (d_tar == nullptr || width <= 0 || height <= 0)
  {
    throw std::invalid_argument("FFTCC2DCuda::setTarDeviceView: invalid device image view");
  }
  checkCuda(cudaSetDevice(impl.device_id), "cudaSetDevice");
  CudaBuffers* buffers = cudaBuffers(impl);
  buffers->d_tar_borrowed = d_tar;
  buffers->tar_is_borrowed = true;
  buffers->tar_width = width;
  buffers->tar_height = height;
  impl.tar_img = nullptr;
  impl.tar_ready = true;
}

void fftcc2dCudaDetachTarDeviceView(FFTCC2DCuda::Impl& impl)
{
  CudaBuffers* buffers = nullptr;
  {
    std::lock_guard<std::mutex> lock(registryMutex());
    auto& registry = bufferRegistry();
    for (auto& entry : registry)
    {
      if (entry.impl == &impl)
      {
        buffers = entry.buffers;
        break;
      }
    }
  }
  if (buffers != nullptr)
  {
    buffers->d_tar_borrowed = nullptr;
    buffers->tar_is_borrowed = false;
  }
}

void fftcc2dCudaPrepareRef(FFTCC2DCuda::Impl& impl, const std::vector<POI2D>& poi_queue)
{
  checkCuda(cudaSetDevice(impl.device_id), "cudaSetDevice");
  if (!impl.ref_ready)
  {
    fftcc2dCudaEnsureRefImage(impl);
  }
  CudaBuffers* buffers = cudaBuffers(impl);

  const std::size_t count = poi_queue.size();
  const int subset_width = 2 * impl.subset_radius_x;
  const int subset_height = 2 * impl.subset_radius_y;
  if (count > 0)
  {
    ensureChunkScratch(*buffers, subset_width, subset_height, count);
  }
  buffers->prepared_count = count;
  if (count == 0)
  {
    return;
  }

  // The final chunk may round its batch up to the small-queue threshold;
  // pad the cache allocation so those padded FFT outputs stay in bounds.
  const std::size_t capacity = count + static_cast<std::size_t>(std::max(kSmallBatchQuantumThreshold, kLargeBatchQuantum));
  if (capacity > buffers->prepared_capacity)
  {
    freeBuffer(buffers->d_ref_freq);
    freeBuffer(buffers->d_ref_norm);
    freeBuffer(buffers->d_ref_valid);
    checkCuda(cudaMalloc(&buffers->d_ref_freq, sizeof(cufftComplex) * capacity * buffers->freq_len),
              "cudaMalloc fftcc ref_freq cache");
    checkCuda(cudaMalloc(&buffers->d_ref_norm, sizeof(float) * capacity),
              "cudaMalloc fftcc ref_norm cache");
    checkCuda(cudaMalloc(&buffers->d_ref_valid, sizeof(int) * capacity),
              "cudaMalloc fftcc ref_valid cache");
    buffers->prepared_capacity = capacity;
  }

  for (std::size_t chunk_start = 0; chunk_start < count; chunk_start += buffers->chunk_capacity)
  {
    const int chunk_count = static_cast<int>(std::min<std::size_t>(
        buffers->chunk_capacity, count - chunk_start));
    const int batch = fftBatchFor(chunk_count);

    for (int i = 0; i < chunk_count; ++i)
    {
      const POI2D& poi = poi_queue[chunk_start + i];
      buffers->h_geom[i] = FftccPoiGeom{poi.x, poi.y, poi.deformation.u, poi.deformation.v};
    }
    checkCuda(cudaMemcpy(buffers->d_geom, buffers->h_geom, sizeof(FftccPoiGeom) * chunk_count,
                         cudaMemcpyHostToDevice),
              "copy fftcc prepareRef geom");

    // Cover exactly the real POIs; padded slots keep stale scratch and their
    // spectra (written into the padded cache tail) are never consumed.
    const int extract_blocks = (chunk_count + kArgmaxWarpsPerBlock - 1) / kArgmaxWarpsPerBlock;
    fftccExtractSubsetKernel<<<extract_blocks, kArgmaxWarpBlockSize>>>(
        buffers->d_ref, buffers->ref_width, buffers->ref_width, buffers->ref_height,
        buffers->d_geom, chunk_count, impl.subset_radius_x, impl.subset_radius_y,
        subset_width, subset_height, 0, buffers->d_subset_a, buffers->d_norm_a,
        buffers->d_valid_a);
    checkCuda(cudaGetLastError(), "launch fftcc prepareRef extract");

    cufftComplex* cache_out = buffers->d_ref_freq
                              + chunk_start * static_cast<std::size_t>(buffers->freq_len);
    cufftHandle prep_plan = getPlan(*buffers, batch, true);
    checkCufft(cufftSetStream(prep_plan, nullptr), "cufftSetStream prepareRef");
    checkCufft(cufftExecR2C(prep_plan, buffers->d_subset_a, cache_out),
               "cufftExecR2C prepareRef");
    checkCuda(cudaMemcpy(buffers->d_ref_norm + chunk_start, buffers->d_norm_a,
                         sizeof(float) * chunk_count, cudaMemcpyDeviceToDevice),
              "copy fftcc ref norms");
    checkCuda(cudaMemcpy(buffers->d_ref_valid + chunk_start, buffers->d_valid_a,
                         sizeof(int) * chunk_count, cudaMemcpyDeviceToDevice),
              "copy fftcc ref valids");
  }
  checkCuda(cudaDeviceSynchronize(), "sync fftcc prepareRef");
}

void fftcc2dCudaCompute(FFTCC2DCuda::Impl& impl, std::vector<POI2D>& poi_queue, bool use_cache,
                        const size_t* cache_slots)
{
  checkCuda(cudaSetDevice(impl.device_id), "cudaSetDevice");
  CudaBuffers* buffers = cudaBuffers(impl);
  if (!impl.ref_ready || !impl.tar_ready)
  {
    throw std::runtime_error("FFTCC2DCuda: images must be uploaded before compute()");
  }
  if (use_cache && buffers->prepared_count == 0)
  {
    throw std::runtime_error("FFTCC2DCuda: cached compute requires a prepared reference");
  }
  // review-2026-10-03 (fftcc F3): the target extraction below is bounds-checked
  // against the reference size and strides by the target width, so a target of
  // another size was read out of bounds.  Every compute overload ends up here,
  // and these are the sizes actually uploaded to the device.
  if (buffers->tar_width != buffers->ref_width || buffers->tar_height != buffers->ref_height)
  {
    throw std::invalid_argument(
        "FFTCC2DCuda::compute: reference image is " + std::to_string(buffers->ref_width) + "x"
        + std::to_string(buffers->ref_height) + " but target image is "
        + std::to_string(buffers->tar_width) + "x" + std::to_string(buffers->tar_height)
        + "; reference and target sizes must match");
  }

  const std::size_t count = poi_queue.size();
  if (count == 0)
  {
    return;
  }
  const int subset_width = 2 * impl.subset_radius_x;
  const int subset_height = 2 * impl.subset_radius_y;
  ensureChunkScratch(*buffers, subset_width, subset_height, count);
  for (std::size_t chunk_start = 0; chunk_start < count; chunk_start += buffers->chunk_capacity)
  {
    const int chunk_count = static_cast<int>(std::min<std::size_t>(
        buffers->chunk_capacity, count - chunk_start));

    for (int i = 0; i < chunk_count; ++i)
    {
      const POI2D& poi = poi_queue[chunk_start + i];
      buffers->h_geom[i] = FftccPoiGeom{poi.x, poi.y, poi.deformation.u, poi.deformation.v};
    }
    checkCuda(cudaMemcpy(buffers->d_geom, buffers->h_geom, sizeof(FftccPoiGeom) * chunk_count,
                         cudaMemcpyHostToDevice),
              "copy fftcc geom");

    const int* slots_dev = nullptr;
    int slot_base = 0;
    if (use_cache)
    {
      if (cache_slots != nullptr)
      {
        for (int i = 0; i < chunk_count; ++i)
        {
          buffers->h_slots[i] = static_cast<int>(cache_slots[chunk_start + i]);
        }
        checkCuda(cudaMemcpy(buffers->d_slots, buffers->h_slots, sizeof(int) * chunk_count,
                             cudaMemcpyHostToDevice),
                  "copy fftcc cache slots");
        slots_dev = buffers->d_slots;
      }
      else
      {
        slot_base = static_cast<int>(chunk_start);
      }
    }

    runComputeChunk(*buffers, chunk_count, use_cache, slots_dev, slot_base);

    checkCuda(cudaMemcpy(buffers->h_out, buffers->d_out, sizeof(FftccPoiOut) * chunk_count,
                         cudaMemcpyDeviceToHost),
              "copy fftcc results");

    for (int i = 0; i < chunk_count; ++i)
    {
      const FftccPoiOut& result = buffers->h_out[i];
      if (result.computed == 0)
      {
        continue;
      }
      POI2D& poi = poi_queue[chunk_start + i];
      poi.deformation.u = result.u;
      poi.deformation.v = result.v;
      poi.result.u0 = result.u0;
      poi.result.v0 = result.v0;
      poi.result.zncc = result.zncc;
    }
  }
  checkCuda(cudaDeviceSynchronize(), "sync fftcc compute");
}

void fftcc2dCudaComputeDeviceSeeds(FFTCC2DCuda::Impl& impl, const float* d_poi_xy, int total_pois,
                                   const int* d_indices, int count, float* d_out_uv,
                                   void* cuda_stream)
{
  if (count <= 0)
  {
    return;
  }
  checkCuda(cudaSetDevice(impl.device_id), "cudaSetDevice");
  CudaBuffers* buffers = cudaBuffers(impl);
  if (!impl.ref_ready || !impl.tar_ready)
  {
    throw std::runtime_error("FFTCC2DCuda::computeDeviceSeeds: images must be prepared before compute");
  }
  if (buffers->prepared_count != static_cast<std::size_t>(total_pois) || buffers->prepared_count == 0)
  {
    throw std::runtime_error("FFTCC2DCuda::computeDeviceSeeds: prepared reference count mismatch");
  }
  if (buffers->tar_width != buffers->ref_width || buffers->tar_height != buffers->ref_height)
  {
    throw std::invalid_argument("FFTCC2DCuda::computeDeviceSeeds: reference and target sizes must match");
  }

  const int subset_width = 2 * impl.subset_radius_x;
  const int subset_height = 2 * impl.subset_radius_y;
  ensureChunkScratch(*buffers, subset_width, subset_height, static_cast<std::size_t>(count));

  cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
  for (int chunk_start = 0; chunk_start < count; chunk_start += buffers->chunk_capacity)
  {
    const int chunk_count = std::min(buffers->chunk_capacity, count - chunk_start);
    const int blocks = (chunk_count + kThreadsPerBlock - 1) / kThreadsPerBlock;
    fftccBuildGeomFromDeviceKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        d_poi_xy, d_indices, chunk_start, chunk_count, buffers->d_geom);
    checkCuda(cudaGetLastError(), "launch fftccBuildGeomFromDeviceKernel");

    const int* slots_dev = (d_indices != nullptr) ? (d_indices + chunk_start) : nullptr;
    const int slot_base = (d_indices != nullptr) ? 0 : chunk_start;
    runComputeChunk(*buffers, chunk_count, /*use_cache=*/true, slots_dev, slot_base, stream);

    fftccWriteUvSeedsKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        buffers->d_out, chunk_count, d_out_uv + static_cast<std::size_t>(chunk_start) * 2);
    checkCuda(cudaGetLastError(), "launch fftccWriteUvSeedsKernel");
  }
}

} // namespace opencorr
