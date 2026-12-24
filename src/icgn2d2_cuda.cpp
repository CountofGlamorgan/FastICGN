/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include "icgn2d2_cuda.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

#ifndef OPENCORR_GPU_MVP_USE_CUDA
#include <omp.h>
#include "oc_icgn.h"
#endif

namespace opencorr_gpu
{

#ifdef OPENCORR_GPU_MVP_USE_CUDA
struct ICGN2D2CudaBackend;
ICGN2D2CudaBackend* icgn2d2CudaCreateBackend(int rx, int ry, float conv, int max_iter,
                                             int device_id, InterpMode interp_mode);
void icgn2d2CudaDestroyBackend(ICGN2D2CudaBackend* backend) noexcept;
void icgn2d2CudaSetInterpMode(ICGN2D2CudaBackend& backend, InterpMode mode);
InterpMode icgn2d2CudaGetInterpMode(const ICGN2D2CudaBackend& backend) noexcept;
InterpMode icgn2d2CudaGetResolvedInterpMode(const ICGN2D2CudaBackend& backend) noexcept;
void icgn2d2CudaSetRefImage(ICGN2D2CudaBackend& backend, const opencorr::Image2D& ref_img);
void icgn2d2CudaSetTarImage(ICGN2D2CudaBackend& backend, const opencorr::Image2D& tar_img);
void icgn2d2CudaSetTarDeviceView(ICGN2D2CudaBackend& backend, const float* d_tar, int w, int h);
bool icgn2d2CudaHasPreparedReference(const ICGN2D2CudaBackend& backend,
                                     const opencorr::Image2D& ref) noexcept;
void icgn2d2CudaPrepareRef(ICGN2D2CudaBackend& backend);
void icgn2d2CudaPrepareRefPois(ICGN2D2CudaBackend& backend,
                               const std::vector<opencorr::POI2D>& poi_queue);
void icgn2d2CudaPrepareTar(ICGN2D2CudaBackend& backend);
void icgn2d2CudaCompute(ICGN2D2CudaBackend& backend, std::vector<opencorr::POI2D>& poi_queue);
void icgn2d2CudaResetSequenceState(ICGN2D2CudaBackend& backend);
uint32_t icgn2d2CudaStepSequenceFrame(ICGN2D2CudaBackend& backend,
                                      const opencorr::Image2D* host_tar_or_null,
                                      const float* d_tar_row_major_or_null,
                                      int w, int h,
                                      const float* d_external_uv_seeds_or_null,
                                      bool use_prev_warm_start,
                                      float* pinned_dst_or_null,
                                      size_t dst_bytes_capacity);
const float* icgn2d2CudaLastPackedDeviceFloats(const ICGN2D2CudaBackend& backend) noexcept;
size_t icgn2d2CudaPreparedPoiCount(const ICGN2D2CudaBackend& backend) noexcept;
const ICGN2D2ProfileStats& icgn2d2CudaProfileStats(const ICGN2D2CudaBackend& backend) noexcept;
void icgn2d2CudaResetProfileStats(ICGN2D2CudaBackend& backend) noexcept;
void* icgn2d2CudaAllocPinnedBytes(size_t bytes);
void icgn2d2CudaFreePinnedBytes(void* ptr) noexcept;
#endif

struct ICGN2D2Cuda::Impl
{
  int subset_radius_x = 7;
  int subset_radius_y = 7;
  float conv_criterion = 0.001f;
  int stop_condition = 10;
  int device_id = 0;

#ifdef OPENCORR_GPU_MVP_USE_CUDA
  ICGN2D2CudaBackend* backend = nullptr;

  Impl(int rx, int ry, float conv, int max_iter, int dev_id)
      : subset_radius_x(rx),
        subset_radius_y(ry),
        conv_criterion(conv),
        stop_condition(max_iter),
        device_id(dev_id),
        backend(icgn2d2CudaCreateBackend(rx, ry, conv, max_iter, dev_id, InterpMode::Auto))
  {
  }

  ~Impl()
  {
    icgn2d2CudaDestroyBackend(backend);
    backend = nullptr;
  }
#else
  InterpMode interp_mode = InterpMode::Auto;
  const opencorr::Image2D* ref_img = nullptr;
  const opencorr::Image2D* tar_img = nullptr;
  bool ref_ready = false;
  bool tar_ready = false;
  std::unique_ptr<opencorr::ICGN2D2> cpu_fallback;
  std::vector<opencorr::POI2D> seq_init_pois;
  std::vector<opencorr::POI2D> seq_prev_pois;
  bool has_prev_frame = false;
  ICGN2D2ProfileStats profile_stats;

  Impl(int rx, int ry, float conv, int max_iter, int dev_id)
      : subset_radius_x(rx),
        subset_radius_y(ry),
        conv_criterion(conv),
        stop_condition(max_iter),
        device_id(dev_id)
  {
  }

  void ensureCpuFallback()
  {
    const int threads = omp_get_max_threads();
    if (!cpu_fallback || cpu_fallback->thread_number != threads)
    {
      cpu_fallback = std::make_unique<opencorr::ICGN2D2>(
          subset_radius_x, subset_radius_y, conv_criterion, stop_condition, threads);
      ref_ready = false;
      tar_ready = false;
    }
    cpu_fallback->ref_img = const_cast<opencorr::Image2D*>(ref_img);
    cpu_fallback->tar_img = const_cast<opencorr::Image2D*>(tar_img);
  }
#endif
};

ICGN2D2Cuda::ICGN2D2Cuda(int rx, int ry, float conv, int max_iter, int device_id)
{
  if (rx < 1 || ry < 1)
  {
    throw std::invalid_argument("ICGN2D2Cuda requires subset radii >= 1");
  }
  if (max_iter < 1)
  {
    throw std::invalid_argument("ICGN2D2Cuda requires max_iter >= 1");
  }
  if (!(conv > 0.0f) || !std::isfinite(conv))
  {
    throw std::invalid_argument("ICGN2D2Cuda requires a positive finite convergence criterion");
  }
  impl_ = std::make_unique<Impl>(rx, ry, conv, max_iter, device_id);
}

ICGN2D2Cuda::~ICGN2D2Cuda() = default;
ICGN2D2Cuda::ICGN2D2Cuda(ICGN2D2Cuda&&) noexcept = default;
ICGN2D2Cuda& ICGN2D2Cuda::operator=(ICGN2D2Cuda&&) noexcept = default;

void ICGN2D2Cuda::setInterpMode(InterpMode mode)
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaSetInterpMode(*impl_->backend, mode);
#else
  if (mode == InterpMode::Quintic)
  {
    throw std::invalid_argument("ICGN2D2Cuda: quintic interpolation requires a CUDA build");
  }
  impl_->interp_mode = mode;
#endif
}

InterpMode ICGN2D2Cuda::interpMode() const noexcept
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  return icgn2d2CudaGetInterpMode(*impl_->backend);
#else
  return impl_->interp_mode;
#endif
}

InterpMode ICGN2D2Cuda::resolvedInterpMode() const noexcept
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  return icgn2d2CudaGetResolvedInterpMode(*impl_->backend);
#else
  return InterpMode::Lut;
#endif
}

void ICGN2D2Cuda::setImages(const opencorr::Image2D& ref_img, const opencorr::Image2D& tar_img)
{
  setRefImage(ref_img);
  setTarImage(tar_img);
}

void ICGN2D2Cuda::setRefImage(const opencorr::Image2D& ref_img)
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaSetRefImage(*impl_->backend, ref_img);
#else
  impl_->ref_img = &ref_img;
  impl_->ref_ready = false;
#endif
}

void ICGN2D2Cuda::setTarImage(const opencorr::Image2D& tar_img)
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaSetTarImage(*impl_->backend, tar_img);
#else
  impl_->tar_img = &tar_img;
  impl_->tar_ready = false;
#endif
}

void ICGN2D2Cuda::setTarDeviceView(const float* d_tar, int w, int h)
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaSetTarDeviceView(*impl_->backend, d_tar, w, h);
#else
  (void)d_tar;
  (void)w;
  (void)h;
  throw std::runtime_error("ICGN2D2Cuda::setTarDeviceView requires a CUDA build");
#endif
}

bool ICGN2D2Cuda::hasPreparedReference(const opencorr::Image2D& ref) const noexcept
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  return icgn2d2CudaHasPreparedReference(*impl_->backend, ref);
#else
  return impl_->ref_img == &ref && impl_->ref_ready;
#endif
}

void ICGN2D2Cuda::prepare()
{
  prepareRef();
  prepareTar();
}

void ICGN2D2Cuda::prepareRef()
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaPrepareRef(*impl_->backend);
#else
  if (impl_->ref_img == nullptr)
  {
    throw std::invalid_argument("ICGN2D2Cuda::prepareRef requires a reference image");
  }
  impl_->ensureCpuFallback();
  impl_->cpu_fallback->prepareRef();
  impl_->ref_ready = true;
#endif
}

void ICGN2D2Cuda::prepareRef(const std::vector<opencorr::POI2D>& poi_queue)
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaPrepareRefPois(*impl_->backend, poi_queue);
#else
  prepareRef();
  impl_->seq_init_pois = poi_queue;
  impl_->seq_prev_pois.clear();
  impl_->has_prev_frame = false;
#endif
}

void ICGN2D2Cuda::prepareTar()
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaPrepareTar(*impl_->backend);
#else
  if (impl_->tar_img == nullptr)
  {
    throw std::invalid_argument("ICGN2D2Cuda::prepareTar requires a target image");
  }
  impl_->ensureCpuFallback();
  impl_->cpu_fallback->prepareTar();
  impl_->tar_ready = true;
#endif
}

void ICGN2D2Cuda::compute(std::vector<opencorr::POI2D>& poi_queue)
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaCompute(*impl_->backend, poi_queue);
#else
  // First: a changed OpenMP thread count rebuilds the solver and clears both flags.
  impl_->ensureCpuFallback();
  if (!impl_->ref_ready)
  {
    prepareRef();
  }
  if (!impl_->tar_ready)
  {
    prepareTar();
  }
  impl_->cpu_fallback->compute(poi_queue);
#endif
}

void ICGN2D2Cuda::resetSequenceState()
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaResetSequenceState(*impl_->backend);
#else
  impl_->seq_prev_pois.clear();
  impl_->has_prev_frame = false;
#endif
}

uint32_t ICGN2D2Cuda::stepSequenceFrame(const opencorr::Image2D* host_tar_or_null,
                                        const float* d_tar_row_major_or_null,
                                        int w, int h,
                                        const float* d_external_uv_seeds_or_null,
                                        bool use_prev_warm_start,
                                        float* pinned_dst_or_null,
                                        size_t dst_bytes_capacity)
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  return icgn2d2CudaStepSequenceFrame(*impl_->backend, host_tar_or_null,
                                      d_tar_row_major_or_null, w, h,
                                      d_external_uv_seeds_or_null,
                                      use_prev_warm_start,
                                      pinned_dst_or_null, dst_bytes_capacity);
#else
  if (d_tar_row_major_or_null != nullptr || d_external_uv_seeds_or_null != nullptr)
  {
    throw std::runtime_error("Device pointers require a CUDA build");
  }
  (void)w;
  (void)h;
  if (host_tar_or_null != nullptr)
  {
    setTarImage(*host_tar_or_null);
    prepareTar();
  }
  std::vector<opencorr::POI2D> frame_pois = impl_->seq_init_pois;
  if (use_prev_warm_start && impl_->has_prev_frame &&
      impl_->seq_prev_pois.size() == frame_pois.size())
  {
    for (size_t i = 0; i < frame_pois.size(); ++i)
    {
      const float z = impl_->seq_prev_pois[i].result.zncc;
      if (std::isfinite(z) && z >= 0.8f)
      {
        frame_pois[i].deformation = impl_->seq_prev_pois[i].deformation;
        frame_pois[i].result.zncc = 0.0f;
      }
    }
  }
  compute(frame_pois);
  const size_t required = frame_pois.size() * kSecondOrder52Bytes;
  if (pinned_dst_or_null != nullptr)
  {
    if (dst_bytes_capacity < required)
    {
      throw std::invalid_argument("Destination buffer too small for SecondOrder52 records");
    }
    auto* dst = reinterpret_cast<SecondOrder52Record*>(pinned_dst_or_null);
    for (size_t i = 0; i < frame_pois.size(); ++i)
    {
      std::memcpy(dst[i].p, frame_pois[i].deformation.p, sizeof(dst[i].p));
      dst[i].zncc = frame_pois[i].result.zncc;
    }
  }
  uint32_t valid_count = 0;
  for (const auto& poi : frame_pois)
  {
    if (std::isfinite(poi.result.zncc) && poi.result.zncc >= 0.0f)
    {
      ++valid_count;
    }
  }
  impl_->seq_prev_pois = std::move(frame_pois);
  impl_->has_prev_frame = true;
  return valid_count;
#endif
}

const float* ICGN2D2Cuda::lastPackedDeviceFloats() const noexcept
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  return icgn2d2CudaLastPackedDeviceFloats(*impl_->backend);
#else
  return nullptr;
#endif
}

size_t ICGN2D2Cuda::preparedPoiCount() const noexcept
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  return icgn2d2CudaPreparedPoiCount(*impl_->backend);
#else
  return impl_->seq_init_pois.size();
#endif
}

int ICGN2D2Cuda::deviceId() const noexcept
{
  return impl_->device_id;
}

int ICGN2D2Cuda::subsetRadiusX() const noexcept
{
  return impl_->subset_radius_x;
}

int ICGN2D2Cuda::subsetRadiusY() const noexcept
{
  return impl_->subset_radius_y;
}

const ICGN2D2ProfileStats& ICGN2D2Cuda::profileStats() const noexcept
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  return icgn2d2CudaProfileStats(*impl_->backend);
#else
  return impl_->profile_stats;
#endif
}

void ICGN2D2Cuda::resetProfileStats() noexcept
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaResetProfileStats(*impl_->backend);
#else
  impl_->profile_stats = ICGN2D2ProfileStats{};
#endif
}

void* ICGN2D2Cuda::allocPinnedBytes(size_t bytes)
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  return icgn2d2CudaAllocPinnedBytes(bytes);
#else
  return std::malloc(bytes > 0 ? bytes : 1);
#endif
}

void ICGN2D2Cuda::freePinnedBytes(void* ptr) noexcept
{
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  icgn2d2CudaFreePinnedBytes(ptr);
#else
  std::free(ptr);
#endif
}

} // namespace opencorr_gpu
