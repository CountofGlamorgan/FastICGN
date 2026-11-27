/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#pragma once

#ifndef OPENCORR_DEVICE_SEQUENCE_LOOP_H_
#define OPENCORR_DEVICE_SEQUENCE_LOOP_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "icgn2d1_cuda_mvp.h"
#include "oc_image.h"
#include "oc_poi.h"

namespace opencorr
{

enum class DevicePackFormat
{
  Raw36 = 0,     // 36 B/POI: int32 x, y; float32 u, v, ux, uy, vx, vy, zncc
  RawPack28 = 1, // 28 B/POI: float32 u, v, ux, uy, vx, vy, zncc (schema 0)
  RawPack44 = 2  // 44 B/POI: RawPack28 + float32 sigma_u, sigma_v, sigma_uy, cov_u_uy (schema 1)
};

struct DeviceSequenceOptions
{
  int subset_radius_x = 7;
  int subset_radius_y = 7;
  float conv_criterion = 0.001f;
  int max_iteration = 10;
  int device_id = 0;
  ICGN2D1IterationKernelMode kernel_mode = ICGN2D1IterationKernelMode::Warp;
  CudaInterpMode interp_mode = CudaInterpMode::Auto;
  bool enable_uncertainty = false;
  bool skip_fftcc = true;
  bool enable_poi_fallback = true;
  bool enable_poi_fallback_backoff = false;  // default OFF -> 6/6 production anchors 100% MATCH
  uint16_t backoff_grace_frames = 3;         // 3 consecutive failed retries before cooldown
  uint16_t backoff_max_gap = 16;             // 4 -> 8 -> 16 exponential cooldown schedule
  bool enable_temporal_extrapolation = false;
  float temporal_seed_max_delta = 1.0e30f;
  float fallback_zncc_threshold = 0.8f;
  float frame_fallback_bad_ratio_margin = 0.03f;
};

// Compact 64-byte-aligned per-frame summary returned from GPU (replaces 17.1 MB host POI2D scan).
struct alignas(64) FrameDeviceSummary
{
  uint32_t total_pois = 0;
  uint32_t output_pois = 0;
  uint32_t bad_count_pre_repair = 0;
  uint32_t bad_count_post_repair = 0;
  uint32_t candidate_count = 0;       // POIs submitted to POI-level fallback
  uint32_t backoff_skipped_count = 0; // candidates suppressed by exponential backoff cooldown
  uint32_t recovered_count = 0;
  uint32_t valid_count = 0;
  uint32_t finite_iter_count = 0;
  uint32_t iter_max = 0;
  uint64_t iter_sum = 0;
  uint32_t temporal_seed_count = 0;
  uint32_t used_skip_fftcc = 0;
  uint32_t used_frame_fallback = 0;
  uint32_t used_poi_fallback = 0;
};

struct DeviceFrameTimings
{
  double prepare_tar_sec = 0.0;
  double fftcc_sec = 0.0;
  double icgn_sec = 0.0;
  double seed_sec = 0.0;
  double scan_sec = 0.0;
  double pack_d2h_sec = 0.0;
  double total_sec = 0.0;
};

struct DeviceStepResult
{
  FrameDeviceSummary summary{};
  DeviceFrameTimings timings{};
  float bad_ratio = 0.0f;
  float pre_repair_bad_ratio = 0.0f;
  float frame_fallback_trigger_bad_ratio = 0.0f;
  float valid_ratio = 0.0f;
  double iteration_mean = 0.0;
  int iteration_max = 0;
  size_t output_bytes = 0;
};

#ifdef OPENCORR_GPU_MVP_USE_CUDA

class DeviceSequenceRunner
{
public:
  // `poi_template`: active compute-domain POIs (e.g., filtered by sequence_domain).
  // `output_indices`: optional indices into `poi_template` specifying which POIs
  //   to pack into output records (empty => identity [0..poi_template.size()-1]).
  DeviceSequenceRunner(const Image2D& ref_img,
                       const std::vector<POI2D>& poi_template,
                       const DeviceSequenceOptions& options,
                       const std::vector<int>& output_indices = {});
  ~DeviceSequenceRunner();

  DeviceSequenceRunner(const DeviceSequenceRunner&) = delete;
  DeviceSequenceRunner& operator=(const DeviceSequenceRunner&) = delete;

  // Reset cross-frame temporal history and backoff state.
  void resetHistory();

  // Execute one target frame fully on GPU:
  //  - Uploads tar_img once via ICGN2D1CudaMvp::prepareTar() and shares d_tar with FFTCC2DCuda
  //  - Runs GPU seeding (or full FFTCC on first frame / force_full_fftcc)
  //  - Runs main ICGN on GPU
  //  - Scans bad POIs, QA counts, and compacts fallback candidates on GPU (64B D2H summary)
  //  - Runs whole-frame fallback (per-poi-merge-v1) or device-indexed POI fallback + merge
  //    (with optional exponential backoff)
  //  - Packs compact Raw36 or RawPack28 records on GPU and copies into `dst_bytes`
  //    (synchronizes the copy stream before returning so caller can hash/pwrite safely)
  //  - Swaps persistent device history buffers in O(1).
  // When pack_format is RawPack28 or RawPack44 and dst_bytes == nullptr,
  // packs on GPU into d_pack_buf and synchronizes the stream without D2H
  // (zero-copy device view available via lastPackedDeviceFloats()).
  DeviceStepResult stepFrame(const Image2D& tar_img,
                             bool force_full_fftcc,
                             float frame_fallback_bad_ratio_threshold,
                             DevicePackFormat pack_format,
                             void* dst_bytes,
                             size_t dst_capacity_bytes);

  // Execute one target frame from a caller-owned row-major float32 GPU image
  // (zero host copy; shares d_tar_row_major directly with FFTCC & ICGN).
  DeviceStepResult stepFrameDevice(const float* d_tar_row_major,
                                   int width,
                                   int height,
                                   bool force_full_fftcc,
                                   float frame_fallback_bad_ratio_threshold,
                                   DevicePackFormat pack_format,
                                   void* dst_bytes,
                                   size_t dst_capacity_bytes);

  const float* lastPackedDeviceFloats() const noexcept;
  int deviceId() const noexcept;

  ICGN2D1CudaMvpProfileStats icgnProfileStats() const;

  size_t computePoiCount() const noexcept;
  size_t outputPoiCount() const noexcept;
  static size_t recordBytes(DevicePackFormat fmt) noexcept
  {
    if (fmt == DevicePackFormat::RawPack28) return 28u;
    if (fmt == DevicePackFormat::RawPack44) return 44u;
    return 36u;
  }

  // Page-aligned pinned host memory helpers for zero-copy D2H writer slots.
  static void* allocPinnedBytes(size_t bytes);
  static void freePinnedBytes(void* ptr) noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif // OPENCORR_GPU_MVP_USE_CUDA

} // namespace opencorr

#endif
