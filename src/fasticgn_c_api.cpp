/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#define FASTICGN_CAPI_EXPORTS
#include "opencorr-gpu/fasticgn_c_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <omp.h>

#include "icgn2d1_cuda_mvp.h"
#include "oc_icgn.h"
#include "oc_image.h"
#include "oc_poi.h"
#include "sequence_domain.h"

#ifdef OPENCORR_GPU_MVP_USE_CUDA
#include <cuda_runtime.h>
#include "device_sequence_loop.h"
#include "fftcc2d_cuda.h"
#endif

#if defined(OPENCORR_GPU_MVP_USE_CUDA) && defined(OPENCORR_HAS_ICGN2D2_CUDA)
#include "icgn2d2_cuda.h"
#endif

#if defined(OPENCORR_HAS_FFTW)
#include "oc_fftcc.h"
#endif
#if defined(OPENCORR_HAS_FFTCC2D_RECT_CPU)
#include "fftcc2d_rect_cpu.h"
#endif

namespace {

thread_local std::string g_last_error;

int setError(const std::string& msg) {
  g_last_error = msg;
  return -1;
}

void clearError() {
  g_last_error.clear();
}

bool fillImage2DFromHost(const void* pixels,
                         int width,
                         int height,
                         int row_stride_bytes,
                         int input_dtype,
                         int input_depth_bits,
                         int input_align_left,
                         opencorr::Image2D& out,
                         std::string& error) {
  if (pixels == nullptr) {
    error = "null pixel pointer";
    return false;
  }
  if (width <= 0 || height <= 0) {
    error = "width and height must be positive";
    return false;
  }
  int elem_bytes = 1;
  if (input_dtype == FASTICGN_DTYPE_UINT8) elem_bytes = 1;
  else if (input_dtype == FASTICGN_DTYPE_UINT16) elem_bytes = 2;
  else if (input_dtype == FASTICGN_DTYPE_FLOAT32) elem_bytes = 4;
  else {
    error = "unsupported input_dtype: " + std::to_string(input_dtype);
    return false;
  }
  const int min_stride = width * elem_bytes;
  const int stride = (row_stride_bytes > 0) ? row_stride_bytes : min_stride;
  if (stride < min_stride) {
    error = "row_stride_bytes smaller than width * element_size";
    return false;
  }

  if (out.width != width || out.height != height
      || out.eg_mat.rows() != height || out.eg_mat.cols() != width) {
    out.width = width;
    out.height = height;
    out.eg_mat.resize(height, width);
  }
  float scale = 1.0f;
  if (input_dtype == FASTICGN_DTYPE_UINT16 && input_depth_bits == 12 && input_align_left != 0) {
    scale = 1.0f / 16.0f;
  }

  const uint8_t* base = static_cast<const uint8_t*>(pixels);
  float* dst = out.eg_mat.data();
  if (input_dtype == FASTICGN_DTYPE_UINT8) {
    for (int y = 0; y < height; ++y) {
      const uint8_t* row = base + static_cast<size_t>(y) * static_cast<size_t>(stride);
      for (int x = 0; x < width; ++x) {
        dst[static_cast<size_t>(x) * static_cast<size_t>(height) + static_cast<size_t>(y)] =
            static_cast<float>(row[x]);
      }
    }
  } else if (input_dtype == FASTICGN_DTYPE_UINT16) {
    for (int y = 0; y < height; ++y) {
      const uint16_t* row = reinterpret_cast<const uint16_t*>(
          base + static_cast<size_t>(y) * static_cast<size_t>(stride));
      for (int x = 0; x < width; ++x) {
        dst[static_cast<size_t>(x) * static_cast<size_t>(height) + static_cast<size_t>(y)] =
            static_cast<float>(row[x]) * scale;
      }
    }
  } else {
    for (int y = 0; y < height; ++y) {
      const float* row = reinterpret_cast<const float*>(
          base + static_cast<size_t>(y) * static_cast<size_t>(stride));
      for (int x = 0; x < width; ++x) {
        dst[static_cast<size_t>(x) * static_cast<size_t>(height) + static_cast<size_t>(y)] = row[x];
      }
    }
  }
  return true;
}

#ifdef OPENCORR_GPU_MVP_USE_CUDA
bool fillImage2DFromDeviceF32(const float* d_row_major,
                              int width,
                              int height,
                              int device_id,
                              opencorr::Image2D& out,
                              std::string& error) {
  if (d_row_major == nullptr) {
    error = "null device float32 pointer";
    return false;
  }
  if (width <= 0 || height <= 0) {
    error = "width and height must be positive";
    return false;
  }
  cudaError_t err = cudaSetDevice(device_id);
  if (err != cudaSuccess) {
    error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
    return false;
  }
  std::vector<float> host_row_major(static_cast<size_t>(width) * static_cast<size_t>(height));
  err = cudaMemcpy(host_row_major.data(), d_row_major,
                   host_row_major.size() * sizeof(float), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) {
    error = std::string("cudaMemcpy D2H for reference image failed: ") + cudaGetErrorString(err);
    return false;
  }
  return fillImage2DFromHost(host_row_major.data(), width, height,
                             width * static_cast<int>(sizeof(float)),
                             FASTICGN_DTYPE_FLOAT32, 32, 0, out, error);
}
#endif

struct RefData {
  FastIcgnRefConfig cfg{};
  opencorr::Image2D ref_img{1, 1};
  std::vector<opencorr::POI2D> pois;
  std::vector<int32_t> grid_xy_2n;
};

struct DlPackContext {
  int64_t shape[2] = {0, 0};
  int64_t strides[2] = {0, 1};
  std::shared_ptr<void> storage;  // owner of the exported buffer
};

void dlpackDeleter(DLManagedTensor* self) {
  if (self == nullptr) return;
  delete static_cast<DlPackContext*>(self->manager_ctx);
  delete self;
}

// Freeing CUDA memory selects its device. A thread of its own does that, because any
// thread may release the last tensor: it keeps the device it works on, and one that
// never used CUDA does not start it.
template <typename Release>
void releaseOnOwnThread(Release release) {
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  try {
    std::thread(release).join();
    return;
  } catch (const std::system_error&) { // no thread to be had
  }
#endif
  release();
}

} // namespace

struct FastIcgnRefOpaque {
  std::shared_ptr<RefData> data;
};

struct FastIcgnRunnerOpaque {
  // The C handle's own reference; fasticgn_runner_destroy drops it. An exported
  // device tensor holds another one, because the solvers own the device buffer.
  std::shared_ptr<FastIcgnRunnerOpaque> handle_ref;
  std::shared_ptr<RefData> ref;
  FastIcgnRunnerConfig cfg{};
  int32_t schema_id = FASTICGN_SCHEMA_FIRST28;
  int32_t num_channels = 7;
  size_t frame_bytes = 0;

  opencorr::Image2D tar_img{1, 1};
  bool has_stepped = false;
  bool baseline_ready = false;
  float baseline_bad_ratio = 0.0f;
  bool host_valid = false;
  bool device_valid = false;

  float* host_pinned_f32 = nullptr;
  bool host_is_cuda_pinned = false;
  std::shared_ptr<float> host_storage;  // owns host_pinned_f32, together with exported host tensors
  const float* device_f32_view = nullptr;
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  float* d_shadow_f32 = nullptr;
  std::unique_ptr<opencorr::DeviceSequenceRunner> dev_runner;
#if defined(OPENCORR_HAS_ICGN2D2_CUDA)
  std::unique_ptr<opencorr::FFTCC2DCuda> fftcc_for_2d2;
  std::unique_ptr<opencorr_gpu::ICGN2D2Cuda> icgn2_cuda;
  float* d_2d2_seeds = nullptr;
#endif
#endif
  std::vector<opencorr::POI2D> prev_pois;
  std::vector<opencorr::POI2D> curr_pois;

  ~FastIcgnRunnerOpaque() {
#ifdef OPENCORR_GPU_MVP_USE_CUDA
    if (d_shadow_f32 != nullptr) {
      cudaSetDevice(ref ? ref->cfg.device_id : 0);
      cudaFree(d_shadow_f32);
      d_shadow_f32 = nullptr;
    }
#if defined(OPENCORR_HAS_ICGN2D2_CUDA)
    if (d_2d2_seeds != nullptr) {
      cudaSetDevice(ref ? ref->cfg.device_id : 0);
      cudaFree(d_2d2_seeds);
      d_2d2_seeds = nullptr;
    }
#endif
#endif
  }

  bool ensureOutputBuffers(std::string& error) {
    const size_t n = ref->pois.size();
    frame_bytes = n * static_cast<size_t>(num_channels) * sizeof(float);
    if (frame_bytes == 0) {
      error = "reference state has 0 POIs";
      return false;
    }
#ifdef OPENCORR_GPU_MVP_USE_CUDA
    cudaError_t err = cudaSetDevice(ref->cfg.device_id);
    if (err != cudaSuccess) {
      error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
      return false;
    }
    if (host_pinned_f32 == nullptr) {
      err = cudaHostAlloc(reinterpret_cast<void**>(&host_pinned_f32), frame_bytes, cudaHostAllocDefault);
      if (err != cudaSuccess) {
        error = std::string("cudaHostAlloc failed: ") + cudaGetErrorString(err);
        return false;
      }
      const int device_id = ref->cfg.device_id;
      host_storage.reset(host_pinned_f32, [device_id](float* p) {
        releaseOnOwnThread([device_id, p] {
          cudaSetDevice(device_id);
          cudaFreeHost(p);
        });
      });
      host_is_cuda_pinned = true;
    }
    if (d_shadow_f32 == nullptr) {
      err = cudaMalloc(reinterpret_cast<void**>(&d_shadow_f32), frame_bytes);
      if (err != cudaSuccess) {
        error = std::string("cudaMalloc output buffer failed: ") + cudaGetErrorString(err);
        return false;
      }
    }
#else
    host_storage.reset(new float[n * static_cast<size_t>(num_channels)](), std::default_delete<float[]>());
    host_pinned_f32 = host_storage.get();
    host_is_cuda_pinned = false;
#endif
    return true;
  }
};

namespace {

bool buildRefInternal(opencorr::Image2D&& img,
                      const FastIcgnRefConfig& cfg,
                      fasticgn_ref_handle* out_ref) {
  if (out_ref == nullptr) {
    setError("out_ref is null");
    return false;
  }
  if (cfg.subset_rx < 1 || cfg.subset_ry < 1) {
    setError("subset_rx and subset_ry must be >= 1");
    return false;
  }
  if (cfg.step < 1) {
    setError("step must be >= 1");
    return false;
  }
  if (cfg.shape_order != 1 && cfg.shape_order != 2) {
    setError("shape_order must be 1 or 2");
    return false;
  }
  if (cfg.interp_mode < FASTICGN_INTERP_AUTO || cfg.interp_mode > FASTICGN_INTERP_QUINTIC) {
    setError("interp_mode must be 0 (AUTO), 1 (LUT), 2 (ONTHEFLY), or 3 (QUINTIC)");
    return false;
  }
#ifndef OPENCORR_GPU_MVP_USE_CUDA
  if (cfg.interp_mode == FASTICGN_INTERP_QUINTIC) {
    setError("interp_mode 3 (QUINTIC) requires a CUDA build");
    return false;
  }
#endif

  opencorr_domain::ComputeRoi roi;
  roi.enabled = (cfg.roi_enabled != 0);
  roi.x0 = cfg.roi_x0;
  roi.x1 = cfg.roi_x1;
  roi.y0 = cfg.roi_y0;
  roi.y1 = cfg.roi_y1;
  if (roi.enabled && (roi.x0 < 0 || roi.y0 < 0 || roi.x0 > roi.x1 || roi.y0 > roi.y1)) {
    setError("invalid compute ROI bounds");
    return false;
  }

  std::vector<int> line_ys;
  if (cfg.num_line_ys > 0) {
    if (cfg.line_ys == nullptr) {
      setError("num_line_ys > 0 but line_ys is null");
      return false;
    }
    line_ys.assign(cfg.line_ys, cfg.line_ys + cfg.num_line_ys);
  }

  opencorr_domain::DomainBuildResult dom;
  std::string dom_err;
  const opencorr_domain::MaskPolicy policy =
      (cfg.mask_policy_center != 0) ? opencorr_domain::MaskPolicy::Center
                                    : opencorr_domain::MaskPolicy::Subset;
  if (!opencorr_domain::buildDomainPoiQueueFromMemoryMask(
          img.width, img.height, cfg.subset_rx, cfg.subset_ry, cfg.step,
          line_ys, roi, cfg.mask_u8, policy, dom, dom_err, nullptr)) {
    setError(dom_err);
    return false;
  }
  if (dom.pois.empty()) {
    setError("no POIs generated for given reference configuration");
    return false;
  }

  auto data = std::make_shared<RefData>();
  data->cfg = cfg;
  data->cfg.mask_u8 = nullptr;
  data->cfg.line_ys = nullptr;
  data->ref_img = std::move(img);
  data->pois = std::move(dom.pois);
  data->grid_xy_2n.resize(data->pois.size() * 2);
  for (size_t i = 0; i < data->pois.size(); ++i) {
    data->grid_xy_2n[i * 2 + 0] = static_cast<int32_t>(data->pois[i].x);
    data->grid_xy_2n[i * 2 + 1] = static_cast<int32_t>(data->pois[i].y);
  }

  auto* handle = new FastIcgnRefOpaque{std::move(data)};
  *out_ref = handle;
  clearError();
  return true;
}

void packPoiQueueToHost(const std::vector<opencorr::POI2D>& pois,
                        int32_t schema_id,
                        float* dst) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  if (schema_id == FASTICGN_SCHEMA_FIRST28) {
    for (size_t i = 0; i < pois.size(); ++i) {
      float* row = dst + i * 7;
      row[0] = pois[i].deformation.u;
      row[1] = pois[i].deformation.v;
      row[2] = pois[i].deformation.ux;
      row[3] = pois[i].deformation.uy;
      row[4] = pois[i].deformation.vx;
      row[5] = pois[i].deformation.vy;
      row[6] = pois[i].result.zncc;
    }
  } else if (schema_id == FASTICGN_SCHEMA_FIRST_UNCERT44) {
    for (size_t i = 0; i < pois.size(); ++i) {
      float* row = dst + i * 11;
      row[0] = pois[i].deformation.u;
      row[1] = pois[i].deformation.v;
      row[2] = pois[i].deformation.ux;
      row[3] = pois[i].deformation.uy;
      row[4] = pois[i].deformation.vx;
      row[5] = pois[i].deformation.vy;
      row[6] = pois[i].result.zncc;
      row[7] = qnan;
      row[8] = qnan;
      row[9] = qnan;
      row[10] = qnan;
    }
  } else {
    for (size_t i = 0; i < pois.size(); ++i) {
      float* row = dst + i * 13;
      for (int k = 0; k < 12; ++k) row[k] = pois[i].deformation.p[k];
      row[12] = pois[i].result.zncc;
    }
  }
}

void runCpuFallbackFrame(FastIcgnRunnerOpaque& r,
                         opencorr::Image2D& tar,
                         FastIcgnStepInfo& info) {
  const auto t0 = std::chrono::steady_clock::now();
  const int rx = r.ref->cfg.subset_rx;
  const int ry = r.ref->cfg.subset_ry;
  const int threads = std::max(1, omp_get_max_threads());

  r.curr_pois = r.ref->pois;
  const bool use_prev = (r.cfg.skip_fftcc != 0) && r.has_stepped && (r.prev_pois.size() == r.curr_pois.size());
  if (use_prev) {
    for (size_t i = 0; i < r.curr_pois.size(); ++i) {
      r.curr_pois[i].deformation = r.prev_pois[i].deformation;
    }
  } else {
    if (rx != ry) {
#if defined(OPENCORR_HAS_FFTCC2D_RECT_CPU)
      opencorr::FFTCC2DRectCpu fftcc(rx, ry, threads);
      fftcc.setImages(r.ref->ref_img, tar);
      fftcc.compute(r.curr_pois);
#elif defined(OPENCORR_GPU_MVP_USE_CUDA)
      opencorr::FFTCC2DCuda fftcc(rx, ry, r.ref->cfg.device_id);
      fftcc.setImages(r.ref->ref_img, tar);
      fftcc.prepareRef(r.curr_pois);
      fftcc.prepareTar();
      fftcc.compute(r.curr_pois);
#endif
    } else {
#if defined(OPENCORR_HAS_FFTW)
      opencorr::FFTCC2D fftcc(rx, ry, threads);
      fftcc.setImages(r.ref->ref_img, tar);
      fftcc.compute(r.curr_pois);
#elif defined(OPENCORR_GPU_MVP_USE_CUDA)
      opencorr::FFTCC2DCuda fftcc(rx, ry, r.ref->cfg.device_id);
      fftcc.setImages(r.ref->ref_img, tar);
      fftcc.prepareRef(r.curr_pois);
      fftcc.prepareTar();
      fftcc.compute(r.curr_pois);
#endif
    }
  }

  if (r.ref->cfg.shape_order == 2) {
    opencorr::ICGN2D2 icgn2(rx, ry, r.cfg.conv_threshold, r.cfg.max_iteration, threads);
    icgn2.setImages(r.ref->ref_img, tar);
    icgn2.prepare();
    icgn2.compute(r.curr_pois);
  } else {
    opencorr::ICGN2D1 icgn1(rx, ry, r.cfg.conv_threshold, r.cfg.max_iteration, threads);
    icgn1.setImages(r.ref->ref_img, tar);
    icgn1.prepare();
    icgn1.compute(r.curr_pois);
  }

  packPoiQueueToHost(r.curr_pois, r.schema_id, r.host_pinned_f32);
  uint32_t valid_count = 0;
  uint32_t bad_count = 0;
  for (const auto& poi : r.curr_pois) {
    if (std::isfinite(poi.result.zncc) && poi.result.zncc >= 0.0f) {
      ++valid_count;
      if (poi.result.zncc < 0.8f) ++bad_count;
    } else if (poi.result.zncc != -3.0f) {
      ++bad_count;
    }
  }
  r.prev_pois = r.curr_pois;
  r.has_stepped = true;
  r.host_valid = true;

#ifdef OPENCORR_GPU_MVP_USE_CUDA
  cudaSetDevice(r.ref->cfg.device_id);
  cudaMemcpy(r.d_shadow_f32, r.host_pinned_f32, r.frame_bytes, cudaMemcpyHostToDevice);
  r.device_f32_view = r.d_shadow_f32;
  r.device_valid = true;
#else
  r.device_f32_view = nullptr;
  r.device_valid = false;
#endif

  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  info = FastIcgnStepInfo{};
  info.poi_count = static_cast<int32_t>(r.ref->pois.size());
  info.num_channels = r.num_channels;
  info.schema_id = r.schema_id;
  info.device_id = r.ref->cfg.device_id;
  info.valid_count = valid_count;
  info.bad_count = bad_count;
  info.gpu_sec = elapsed;
  info.host_pinned_f32 = r.host_pinned_f32;
  info.device_f32 = r.device_f32_view;
}

int stepRunnerInternal(FastIcgnRunnerOpaque& r,
                       opencorr::Image2D* host_tar,
                       const float* d_tar_row_major,
                       int32_t device_only,
                       FastIcgnStepInfo* out_info) {
  if (out_info == nullptr) return setError("out_info is null");
#ifndef OPENCORR_GPU_MVP_USE_CUDA
  if (device_only != 0) return setError("device_only=1 requires a CUDA build");
#endif
  try {
    FastIcgnStepInfo info{};
#ifdef OPENCORR_GPU_MVP_USE_CUDA
    if (r.dev_runner) {
      const bool force_full_fftcc = !(r.cfg.skip_fftcc != 0 && r.baseline_ready && r.has_stepped);
      const float fb_thresh = r.baseline_ready
          ? (r.baseline_bad_ratio + 0.03f)
          : std::numeric_limits<float>::infinity();

#if defined(OPENCORR_HAS_M3_CUDA1)
      const opencorr::DevicePackFormat fmt = (r.schema_id == FASTICGN_SCHEMA_FIRST_UNCERT44)
          ? opencorr::DevicePackFormat::RawPack44
          : opencorr::DevicePackFormat::RawPack28;
      void* dst_ptr = (device_only != 0) ? nullptr : static_cast<void*>(r.host_pinned_f32);
      const size_t dst_cap = (device_only != 0) ? 0u : r.frame_bytes;
      opencorr::DeviceStepResult step = (d_tar_row_major != nullptr)
          ? r.dev_runner->stepFrameDevice(d_tar_row_major, r.ref->cfg.width, r.ref->cfg.height,
                                          force_full_fftcc, fb_thresh, fmt, dst_ptr, dst_cap)
          : r.dev_runner->stepFrame(*host_tar, force_full_fftcc, fb_thresh, fmt, dst_ptr, dst_cap);
      r.device_f32_view = r.dev_runner->lastPackedDeviceFloats();
      r.device_valid = (r.device_f32_view != nullptr);
      r.host_valid = (device_only == 0);
#else
      opencorr::Image2D local_tar(1, 1);
      opencorr::Image2D* tar_ptr = host_tar;
      if (tar_ptr == nullptr) {
        std::string err;
        if (!fillImage2DFromDeviceF32(d_tar_row_major, r.ref->cfg.width, r.ref->cfg.height,
                                      r.ref->cfg.device_id, local_tar, err)) {
          return setError(err);
        }
        tar_ptr = &local_tar;
      }
      const size_t raw28_bytes = r.ref->pois.size() * 28u;
      std::vector<float> tmp28;
      void* dst_ptr = r.host_pinned_f32;
      size_t dst_cap = r.frame_bytes;
      if (r.schema_id == FASTICGN_SCHEMA_FIRST_UNCERT44) {
        tmp28.resize(r.ref->pois.size() * 7u);
        dst_ptr = tmp28.data();
        dst_cap = raw28_bytes;
      }
      opencorr::DeviceStepResult step = r.dev_runner->stepFrame(
          *tar_ptr, force_full_fftcc, fb_thresh, opencorr::DevicePackFormat::RawPack28, dst_ptr, dst_cap);
      if (r.schema_id == FASTICGN_SCHEMA_FIRST_UNCERT44) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (size_t i = 0; i < r.ref->pois.size(); ++i) {
          std::memcpy(r.host_pinned_f32 + i * 11, tmp28.data() + i * 7, 7 * sizeof(float));
          r.host_pinned_f32[i * 11 + 7] = qnan;
          r.host_pinned_f32[i * 11 + 8] = qnan;
          r.host_pinned_f32[i * 11 + 9] = qnan;
          r.host_pinned_f32[i * 11 + 10] = qnan;
        }
      }
      cudaSetDevice(r.ref->cfg.device_id);
      cudaMemcpy(r.d_shadow_f32, r.host_pinned_f32, r.frame_bytes, cudaMemcpyHostToDevice);
      r.device_f32_view = r.d_shadow_f32;
      r.device_valid = true;
      r.host_valid = true;
#endif
      if (r.cfg.skip_fftcc != 0 && !r.baseline_ready && force_full_fftcc) {
        r.baseline_bad_ratio = step.bad_ratio;
        r.baseline_ready = true;
      }
      r.has_stepped = true;

      info.poi_count = static_cast<int32_t>(r.ref->pois.size());
      info.num_channels = r.num_channels;
      info.schema_id = r.schema_id;
      info.device_id = r.ref->cfg.device_id;
      info.valid_count = step.summary.valid_count;
      info.bad_count = step.summary.bad_count_post_repair;
      info.fallback_submitted = step.summary.candidate_count;
      info.fallback_recovered = step.summary.recovered_count;
      info.used_frame_fallback = step.summary.used_frame_fallback;
      info.gpu_sec = step.timings.total_sec;
      info.host_pinned_f32 = r.host_valid ? r.host_pinned_f32 : nullptr;
      info.device_f32 = r.device_f32_view;
      *out_info = info;
      clearError();
      return 0;
    }
#if defined(OPENCORR_HAS_ICGN2D2_CUDA)
    if (r.icgn2_cuda) {
      const auto t0 = std::chrono::steady_clock::now();
      const bool use_warm = (r.cfg.skip_fftcc != 0) && r.has_stepped;
      const float* ext_seeds = nullptr;
      if (!use_warm && r.fftcc_for_2d2) {
        std::vector<opencorr::POI2D> seed_pois = r.ref->pois;
        opencorr::Image2D tmp_seed_tar(1, 1);
        if (d_tar_row_major != nullptr) {
#if defined(OPENCORR_HAS_M3_CUDA1)
          r.fftcc_for_2d2->setTarDeviceView(d_tar_row_major, r.ref->cfg.width, r.ref->cfg.height);
#else
          std::string derr;
          if (!fillImage2DFromDeviceF32(d_tar_row_major, r.ref->cfg.width, r.ref->cfg.height,
                                        r.ref->cfg.device_id, tmp_seed_tar, derr)) {
            return setError(derr);
          }
          r.fftcc_for_2d2->setTarImage(tmp_seed_tar);
          r.fftcc_for_2d2->prepareTar();
#endif
        } else {
          r.fftcc_for_2d2->setTarImage(*host_tar);
          r.fftcc_for_2d2->prepareTar();
        }
        r.fftcc_for_2d2->compute(seed_pois);
        std::vector<float> uv(seed_pois.size() * 2);
        for (size_t i = 0; i < seed_pois.size(); ++i) {
          uv[i * 2 + 0] = seed_pois[i].deformation.u;
          uv[i * 2 + 1] = seed_pois[i].deformation.v;
        }
        cudaSetDevice(r.ref->cfg.device_id);
        cudaMemcpy(r.d_2d2_seeds, uv.data(), uv.size() * sizeof(float), cudaMemcpyHostToDevice);
        ext_seeds = r.d_2d2_seeds;
      }
      float* dst_host = (device_only != 0) ? nullptr : r.host_pinned_f32;
      const size_t dst_cap = (device_only != 0) ? 0u : r.frame_bytes;
      const uint32_t valid_count = r.icgn2_cuda->stepSequenceFrame(
          host_tar, d_tar_row_major, r.ref->cfg.width, r.ref->cfg.height,
          ext_seeds, use_warm, dst_host, dst_cap);
      r.device_f32_view = r.icgn2_cuda->lastPackedDeviceFloats();
      r.device_valid = (r.device_f32_view != nullptr);
      r.host_valid = (device_only == 0);
      r.has_stepped = true;

      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      info.poi_count = static_cast<int32_t>(r.ref->pois.size());
      info.num_channels = r.num_channels;
      info.schema_id = r.schema_id;
      info.device_id = r.ref->cfg.device_id;
      info.valid_count = valid_count;
      info.bad_count = static_cast<uint32_t>(r.ref->pois.size()) - valid_count;
      info.gpu_sec = elapsed;
      info.host_pinned_f32 = r.host_valid ? r.host_pinned_f32 : nullptr;
      info.device_f32 = r.device_f32_view;
      *out_info = info;
      clearError();
      return 0;
    }
#endif
#endif
    opencorr::Image2D local_tar(1, 1);
    opencorr::Image2D* tar_ptr = host_tar;
#ifdef OPENCORR_GPU_MVP_USE_CUDA
    if (tar_ptr == nullptr) {
      std::string err;
      if (!fillImage2DFromDeviceF32(d_tar_row_major, r.ref->cfg.width, r.ref->cfg.height,
                                    r.ref->cfg.device_id, local_tar, err)) {
        return setError(err);
      }
      tar_ptr = &local_tar;
    }
#else
    if (tar_ptr == nullptr) {
      return setError("device float32 input requires a CUDA build");
    }
#endif
    runCpuFallbackFrame(r, *tar_ptr, info);
    *out_info = info;
    clearError();
    return 0;
  } catch (const std::exception& ex) {
    return setError(ex.what());
  } catch (const std::string& ex) {
    return setError(ex);
  } catch (...) {
    return setError("unknown C++ exception in fasticgn_runner_step");
  }
}

} // namespace

extern "C" {

const char* fasticgn_last_error(void) {
  return g_last_error.c_str();
}

int fasticgn_ref_create_host(const void* ref_pixels,
                             const FastIcgnRefConfig* cfg,
                             fasticgn_ref_handle* out_ref) {
  if (cfg == nullptr) return setError("cfg is null");
  try {
    opencorr::Image2D img(1, 1);
    std::string err;
    if (!fillImage2DFromHost(ref_pixels, cfg->width, cfg->height, cfg->row_stride_bytes,
                             cfg->input_dtype, cfg->input_depth_bits, cfg->input_align_left,
                             img, err)) {
      return setError(err);
    }
    return buildRefInternal(std::move(img), *cfg, out_ref) ? 0 : -1;
  } catch (const std::exception& ex) {
    return setError(ex.what());
  }
}

int fasticgn_ref_create_device_f32(const float* d_ref_row_major,
                                   const FastIcgnRefConfig* cfg,
                                   fasticgn_ref_handle* out_ref) {
  if (cfg == nullptr) return setError("cfg is null");
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  try {
    opencorr::Image2D img(1, 1);
    std::string err;
    if (!fillImage2DFromDeviceF32(d_ref_row_major, cfg->width, cfg->height,
                                  cfg->device_id, img, err)) {
      return setError(err);
    }
    return buildRefInternal(std::move(img), *cfg, out_ref) ? 0 : -1;
  } catch (const std::exception& ex) {
    return setError(ex.what());
  }
#else
  (void)d_ref_row_major;
  (void)out_ref;
  return setError("fasticgn_ref_create_device_f32 requires a CUDA build");
#endif
}

int fasticgn_ref_poi_count(fasticgn_ref_handle ref, int32_t* out_n) {
  if (ref == nullptr || !ref->data || out_n == nullptr) {
    return setError("invalid handle or null out_n");
  }
  *out_n = static_cast<int32_t>(ref->data->pois.size());
  clearError();
  return 0;
}

int fasticgn_ref_grid_xy(fasticgn_ref_handle ref, const int32_t** out_xy_2n) {
  if (ref == nullptr || !ref->data || out_xy_2n == nullptr) {
    return setError("invalid handle or null out_xy_2n");
  }
  *out_xy_2n = ref->data->grid_xy_2n.data();
  clearError();
  return 0;
}

void fasticgn_ref_destroy(fasticgn_ref_handle ref) {
  delete ref;
}

int fasticgn_runner_create(fasticgn_ref_handle ref,
                           const FastIcgnRunnerConfig* cfg,
                           fasticgn_runner_handle* out_runner) {
  if (ref == nullptr || !ref->data || cfg == nullptr || out_runner == nullptr) {
    return setError("invalid ref handle, cfg, or out_runner");
  }
  if (cfg->enable_uncertainty != 0) {
    if (ref->data->cfg.shape_order != 1) {
      return setError("enable_uncertainty is only available with shape_order 1");
    }
#if !(defined(OPENCORR_GPU_MVP_USE_CUDA) && defined(OPENCORR_HAS_M3_CUDA1))
    return setError("enable_uncertainty requires a CUDA build");
#endif
  }
  try {
    const std::shared_ptr<FastIcgnRunnerOpaque> runner(new FastIcgnRunnerOpaque, [](FastIcgnRunnerOpaque* r) {
      releaseOnOwnThread([r] { delete r; });
    });
    runner->ref = ref->data;
    runner->cfg = *cfg;
    if (runner->cfg.conv_threshold <= 0.0f) runner->cfg.conv_threshold = 0.001f;
    if (runner->cfg.max_iteration <= 0) runner->cfg.max_iteration = 10;

    if (ref->data->cfg.shape_order == 2) {
      runner->schema_id = FASTICGN_SCHEMA_SECOND52;
      runner->num_channels = 13;
    } else if (cfg->enable_uncertainty != 0) {
      runner->schema_id = FASTICGN_SCHEMA_FIRST_UNCERT44;
      runner->num_channels = 11;
    } else {
      runner->schema_id = FASTICGN_SCHEMA_FIRST28;
      runner->num_channels = 7;
    }

    std::string err;
    if (!runner->ensureOutputBuffers(err)) {
      return setError(err);
    }

#ifdef OPENCORR_GPU_MVP_USE_CUDA
    if (ref->data->cfg.shape_order == 1) {
      opencorr::DeviceSequenceOptions dopt;
      dopt.subset_radius_x = ref->data->cfg.subset_rx;
      dopt.subset_radius_y = ref->data->cfg.subset_ry;
      dopt.conv_criterion = runner->cfg.conv_threshold;
      dopt.max_iteration = runner->cfg.max_iteration;
      dopt.device_id = ref->data->cfg.device_id;
      dopt.kernel_mode = opencorr::ICGN2D1IterationKernelMode::Warp;
      dopt.skip_fftcc = (runner->cfg.skip_fftcc != 0);
      dopt.enable_poi_fallback = (runner->cfg.poi_fallback_mode != FASTICGN_FALLBACK_NONE);
      dopt.enable_poi_fallback_backoff = (runner->cfg.poi_fallback_mode == FASTICGN_FALLBACK_BACKOFF);
      dopt.enable_temporal_extrapolation = (runner->cfg.temporal_extrapolation != 0);
      dopt.temporal_seed_max_delta = static_cast<float>(std::max(dopt.subset_radius_x, dopt.subset_radius_y));
#if defined(OPENCORR_HAS_M3_CUDA1)
      dopt.interp_mode = static_cast<opencorr::CudaInterpMode>(ref->data->cfg.interp_mode);
      dopt.enable_uncertainty = (runner->cfg.enable_uncertainty != 0);
#endif
      runner->dev_runner = std::make_unique<opencorr::DeviceSequenceRunner>(
          ref->data->ref_img, ref->data->pois, dopt);
    }
#if defined(OPENCORR_HAS_ICGN2D2_CUDA)
    else if (ref->data->cfg.shape_order == 2) {
      runner->fftcc_for_2d2 = std::make_unique<opencorr::FFTCC2DCuda>(
          ref->data->cfg.subset_rx, ref->data->cfg.subset_ry, ref->data->cfg.device_id);
      runner->fftcc_for_2d2->setRefImage(ref->data->ref_img);
      runner->fftcc_for_2d2->prepareRef(ref->data->pois);

      runner->icgn2_cuda = std::make_unique<opencorr_gpu::ICGN2D2Cuda>(
          ref->data->cfg.subset_rx, ref->data->cfg.subset_ry,
          runner->cfg.conv_threshold, runner->cfg.max_iteration, ref->data->cfg.device_id);
      runner->icgn2_cuda->setInterpMode(
          static_cast<opencorr_gpu::InterpMode>(ref->data->cfg.interp_mode));
      runner->icgn2_cuda->setRefImage(ref->data->ref_img);
      runner->icgn2_cuda->prepareRef(ref->data->pois);
      cudaSetDevice(ref->data->cfg.device_id);
      cudaMalloc(reinterpret_cast<void**>(&runner->d_2d2_seeds),
                 ref->data->pois.size() * 2 * sizeof(float));
    }
#endif
#endif

    runner->handle_ref = runner;
    *out_runner = runner.get();
    clearError();
    return 0;
  } catch (const std::exception& ex) {
    return setError(ex.what());
  } catch (const std::string& ex) {
    return setError(ex);
  }
}

int fasticgn_runner_reset(fasticgn_runner_handle runner) {
  if (runner == nullptr) return setError("runner is null");
  runner->has_stepped = false;
  runner->baseline_ready = false;
  runner->baseline_bad_ratio = 0.0f;
  runner->host_valid = false;
  runner->device_valid = false;
  runner->prev_pois.clear();
#ifdef OPENCORR_GPU_MVP_USE_CUDA
  if (runner->dev_runner) runner->dev_runner->resetHistory();
#if defined(OPENCORR_HAS_ICGN2D2_CUDA)
  if (runner->icgn2_cuda) runner->icgn2_cuda->resetSequenceState();
#endif
#endif
  clearError();
  return 0;
}

int fasticgn_runner_step_host(fasticgn_runner_handle runner,
                              const void* tar_pixels,
                              int32_t row_stride_bytes,
                              int32_t input_dtype,
                              int32_t device_only,
                              FastIcgnStepInfo* out_info) {
  if (runner == nullptr) return setError("runner is null");
  std::string err;
  if (!fillImage2DFromHost(tar_pixels, runner->ref->cfg.width, runner->ref->cfg.height,
                           row_stride_bytes, input_dtype,
                           runner->ref->cfg.input_depth_bits, runner->ref->cfg.input_align_left,
                           runner->tar_img, err)) {
    return setError(err);
  }
  return stepRunnerInternal(*runner, &runner->tar_img, nullptr, device_only, out_info);
}

int fasticgn_runner_step_device_f32(fasticgn_runner_handle runner,
                                    const float* d_tar_row_major,
                                    int32_t device_only,
                                    FastIcgnStepInfo* out_info) {
  if (runner == nullptr) return setError("runner is null");
  if (d_tar_row_major == nullptr) return setError("d_tar_row_major is null");
  return stepRunnerInternal(*runner, nullptr, d_tar_row_major, device_only, out_info);
}

int fasticgn_runner_export_dlpack(fasticgn_runner_handle runner,
                                  int32_t device_tensor,
                                  DLManagedTensor** out_dlpack) {
  if (runner == nullptr || out_dlpack == nullptr) {
    return setError("runner or out_dlpack is null");
  }
  if (!runner->has_stepped) {
    return setError("no frame has been stepped yet");
  }

  void* data_ptr = nullptr;
  DLDevice dev{};
  if (device_tensor != 0) {
#ifdef OPENCORR_GPU_MVP_USE_CUDA
    if (!runner->device_valid || runner->device_f32_view == nullptr) {
      return setError("device output buffer is not available");
    }
    data_ptr = const_cast<float*>(runner->device_f32_view);
    dev.device_type = kDLCUDA;
    dev.device_id = runner->ref->cfg.device_id;
#else
    return setError("device_tensor=1 requires a CUDA build");
#endif
  } else {
#ifdef OPENCORR_GPU_MVP_USE_CUDA
    if (!runner->host_valid && runner->device_valid && runner->device_f32_view != nullptr) {
      cudaError_t err = cudaSetDevice(runner->ref->cfg.device_id);
      if (err == cudaSuccess) {
        err = cudaMemcpy(runner->host_pinned_f32, runner->device_f32_view,
                         runner->frame_bytes, cudaMemcpyDeviceToHost);
      }
      if (err != cudaSuccess) {
        return setError(std::string("on-demand D2H for DLPack host export failed: ")
                        + cudaGetErrorString(err));
      }
      runner->host_valid = true;
    }
#endif
    if (!runner->host_valid || runner->host_pinned_f32 == nullptr) {
      return setError("host output buffer is not available");
    }
    data_ptr = runner->host_pinned_f32;
    dev.device_type = runner->host_is_cuda_pinned ? kDLCUDAHost : kDLCPU;
    dev.device_id = runner->host_is_cuda_pinned ? runner->ref->cfg.device_id : 0;
  }

  auto ctx = std::make_unique<DlPackContext>();
  if (device_tensor != 0) ctx->storage = runner->handle_ref;
  else ctx->storage = runner->host_storage;
  ctx->shape[0] = static_cast<int64_t>(runner->ref->pois.size());
  ctx->shape[1] = static_cast<int64_t>(runner->num_channels);
  ctx->strides[0] = static_cast<int64_t>(runner->num_channels);
  ctx->strides[1] = 1;

  auto* managed = new DLManagedTensor();
  managed->dl_tensor.data = data_ptr;
  managed->dl_tensor.device = dev;
  managed->dl_tensor.ndim = 2;
  managed->dl_tensor.dtype.code = static_cast<uint8_t>(kDLFloat);
  managed->dl_tensor.dtype.bits = 32;
  managed->dl_tensor.dtype.lanes = 1;
  managed->dl_tensor.shape = ctx->shape;
  managed->dl_tensor.strides = ctx->strides;
  managed->dl_tensor.byte_offset = 0;
  managed->manager_ctx = ctx.release();
  managed->deleter = &dlpackDeleter;

  *out_dlpack = managed;
  clearError();
  return 0;
}

void fasticgn_runner_destroy(fasticgn_runner_handle runner) {
  if (runner == nullptr) return;
  const std::shared_ptr<FastIcgnRunnerOpaque> last = std::move(runner->handle_ref);
}

} // extern "C"
