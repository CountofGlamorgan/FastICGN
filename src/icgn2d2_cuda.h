/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#pragma once

#ifndef OPENCORR_GPU_ICGN2D2_CUDA_H_
#define OPENCORR_GPU_ICGN2D2_CUDA_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "oc_image.h"
#include "oc_poi.h"

namespace opencorr_gpu
{

// Target interpolation strategy. Numeric values and meaning match
// opencorr::CudaInterpMode: Quintic is another interpolant than the cubic
// Lut/OnTheFly pair, needs a CUDA build, and Auto never selects it.
enum class InterpMode : uint8_t
{
  Auto = 0,
  Lut = 1,
  OnTheFly = 2,
  Quintic = 3
};

// Auto switches from precomputed 64 B/px LUT to on-the-fly separable OpenCorr
// cardinal cubic spline above 4,194,304 pixels (2048 x 2048).
inline constexpr size_t kAutoOnTheFlyPixelThreshold = 4194304ULL;
inline constexpr int kSecondOrderParamCount = 12;
inline constexpr int kSecondOrderInvHessianSymCount = 78;
inline constexpr size_t kSecondOrder52Bytes = 52ULL;

// Compact 52-byte record matching frames.ocraw Schema 2 (SecondOrder52) and
// opencorr::POI2D::deformation.p[0..11] + zncc.
struct alignas(4) SecondOrder52Record
{
  float p[12]; // u, ux, uy, uxx, uxy, uyy, v, vx, vy, vxx, vxy, vyy
  float zncc;
};
static_assert(sizeof(SecondOrder52Record) == kSecondOrder52Bytes,
              "SecondOrder52Record must be 52 bytes");

struct ICGN2D2ProfileStats
{
  long long prepare_ref_calls = 0;
  double prepare_ref_total_sec = 0.0;
  long long prepare_tar_calls = 0;
  double prepare_tar_total_sec = 0.0;
  long long compute_calls = 0;
  double compute_total_sec = 0.0;
  double compute_kernel_sec = 0.0;
  double pack_d2h_sec = 0.0;
  InterpMode last_resolved_interp_mode = InterpMode::Lut;
};

class ICGN2D2Cuda
{
public:
  ICGN2D2Cuda(int rx, int ry, float conv = 0.001f, int max_iter = 10, int device_id = 0);
  ~ICGN2D2Cuda();

  ICGN2D2Cuda(const ICGN2D2Cuda&) = delete;
  ICGN2D2Cuda& operator=(const ICGN2D2Cuda&) = delete;
  ICGN2D2Cuda(ICGN2D2Cuda&&) noexcept;
  ICGN2D2Cuda& operator=(ICGN2D2Cuda&&) noexcept;

  // Throws std::invalid_argument for Quintic in a CPU-only build.
  void setInterpMode(InterpMode mode);
  InterpMode interpMode() const noexcept;
  InterpMode resolvedInterpMode() const noexcept;

  void setImages(const opencorr::Image2D& ref_img, const opencorr::Image2D& tar_img);
  void setRefImage(const opencorr::Image2D& ref_img);
  void setTarImage(const opencorr::Image2D& tar_img);

  // Borrow an external row-major float32 target image already resident on device_id.
  // In OnTheFly mode this avoids both target H2D upload and the 64 B/px d_tar_b LUT.
  void setTarDeviceView(const float* d_tar, int w, int h);

  bool hasPreparedReference(const opencorr::Image2D& ref) const noexcept;
  void prepare();
  void prepareRef();
  void prepareRef(const std::vector<opencorr::POI2D>& poi_queue);
  void prepareTar();

  void compute(std::vector<opencorr::POI2D>& poi_queue);

  // Device-resident multi-frame sequence interface (CLI --shape-order 2 & C API).
  void resetSequenceState();
  // Executes one frame on the prepared POI layout, packs N x 52 B SecondOrder52
  // records into an internal device buffer (readable via lastPackedDeviceFloats()),
  // optionally copies them to pinned_dst_or_null, and returns valid_count.
  // Exactly one of host_tar_or_null or d_tar_row_major_or_null may be provided;
  // if both are null, uses the currently prepared target image.
  // d_external_uv_seeds_or_null, when non-null, points to 2*N device floats
  // laid out as interleaved [u0, v0, u1, v1, ...].
  uint32_t stepSequenceFrame(const opencorr::Image2D* host_tar_or_null,
                             const float* d_tar_row_major_or_null,
                             int w, int h,
                             const float* d_external_uv_seeds_or_null,
                             bool use_prev_warm_start,
                             float* pinned_dst_or_null,
                             size_t dst_bytes_capacity);

  // Device pointer to N * 13 float32 values (SecondOrder52) from the latest
  // stepSequenceFrame() call; nullptr before first step or in CPU-only builds.
  const float* lastPackedDeviceFloats() const noexcept;

  size_t preparedPoiCount() const noexcept;
  int deviceId() const noexcept;
  int subsetRadiusX() const noexcept;
  int subsetRadiusY() const noexcept;

  const ICGN2D2ProfileStats& profileStats() const noexcept;
  void resetProfileStats() noexcept;

  static void* allocPinnedBytes(size_t bytes);
  static void freePinnedBytes(void* ptr) noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace opencorr_gpu

namespace opencorr
{
using opencorr_gpu::ICGN2D2Cuda;
} // namespace opencorr

#endif // OPENCORR_GPU_ICGN2D2_CUDA_H_
