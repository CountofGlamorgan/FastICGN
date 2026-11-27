/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include "fftcc2d_rect_cpu.h"

#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

#ifdef OPENCORR_HAS_FFTW
#include <fftw3.h>
#include "oc_fftcc.h"
#endif

namespace opencorr
{

#ifdef OPENCORR_HAS_FFTW
namespace
{

std::mutex& fftwPlannerMutex()
{
  static std::mutex m;
  return m;
}

struct RectFftwWorkspace
{
  int subset_width = 0;
  int subset_height = 0;
  int subset_size = 0;
  int freq_len = 0;
  float* ref_subset = nullptr;
  float* tar_subset = nullptr;
  float* zncc = nullptr;
  fftwf_complex* ref_freq = nullptr;
  fftwf_complex* tar_freq = nullptr;
  fftwf_complex* zncc_freq = nullptr;
  fftwf_plan ref_plan = nullptr;
  fftwf_plan tar_plan = nullptr;
  fftwf_plan zncc_plan = nullptr;

  RectFftwWorkspace(int rx, int ry)
      : subset_width(2 * rx),
        subset_height(2 * ry),
        subset_size(subset_width * subset_height),
        freq_len(subset_height * (rx + 1))
  {
    std::lock_guard<std::mutex> lock(fftwPlannerMutex());
    ref_subset = fftwf_alloc_real(static_cast<size_t>(subset_size));
    tar_subset = fftwf_alloc_real(static_cast<size_t>(subset_size));
    zncc = fftwf_alloc_real(static_cast<size_t>(subset_size));
    ref_freq = fftwf_alloc_complex(static_cast<size_t>(freq_len));
    tar_freq = fftwf_alloc_complex(static_cast<size_t>(freq_len));
    zncc_freq = fftwf_alloc_complex(static_cast<size_t>(freq_len));
    if (!ref_subset || !tar_subset || !zncc || !ref_freq || !tar_freq || !zncc_freq)
    {
      destroyUnlocked();
      throw std::bad_alloc();
    }
    // Row-major H x W: n0 = subset_height (outer), n1 = subset_width (inner contiguous).
    ref_plan = fftwf_plan_dft_r2c_2d(subset_height, subset_width, ref_subset, ref_freq, FFTW_ESTIMATE);
    tar_plan = fftwf_plan_dft_r2c_2d(subset_height, subset_width, tar_subset, tar_freq, FFTW_ESTIMATE);
    zncc_plan = fftwf_plan_dft_c2r_2d(subset_height, subset_width, zncc_freq, zncc, FFTW_ESTIMATE);
    if (!ref_plan || !tar_plan || !zncc_plan)
    {
      destroyUnlocked();
      throw std::runtime_error("FFTCC2DRectCpu: fftwf_plan_dft_*_2d failed");
    }
  }

  ~RectFftwWorkspace()
  {
    std::lock_guard<std::mutex> lock(fftwPlannerMutex());
    destroyUnlocked();
  }

  RectFftwWorkspace(const RectFftwWorkspace&) = delete;
  RectFftwWorkspace& operator=(const RectFftwWorkspace&) = delete;

private:
  void destroyUnlocked() noexcept
  {
    if (ref_plan) { fftwf_destroy_plan(ref_plan); ref_plan = nullptr; }
    if (tar_plan) { fftwf_destroy_plan(tar_plan); tar_plan = nullptr; }
    if (zncc_plan) { fftwf_destroy_plan(zncc_plan); zncc_plan = nullptr; }
    if (ref_subset) { fftwf_free(ref_subset); ref_subset = nullptr; }
    if (tar_subset) { fftwf_free(tar_subset); tar_subset = nullptr; }
    if (zncc) { fftwf_free(zncc); zncc = nullptr; }
    if (ref_freq) { fftwf_free(ref_freq); ref_freq = nullptr; }
    if (tar_freq) { fftwf_free(tar_freq); tar_freq = nullptr; }
    if (zncc_freq) { fftwf_free(zncc_freq); zncc_freq = nullptr; }
  }
};

struct PreparedRectRef
{
  int x = 0;
  int y = 0;
  float norm = 0.0f;
  bool valid = false;
  std::vector<float> ref_freq_re;
  std::vector<float> ref_freq_im;
};

} // namespace
#endif // OPENCORR_HAS_FFTW

struct FFTCC2DRectCpu::Impl
{
  int rx = 0;
  int ry = 0;
  int threads = 1;
  const Image2D* ref_img = nullptr;
  const Image2D* tar_img = nullptr;

#ifdef OPENCORR_HAS_FFTW
  std::unique_ptr<FFTCC2D> square_delegate;
  std::vector<std::unique_ptr<RectFftwWorkspace>> pool;
  std::vector<PreparedRectRef> prepared;
  bool prepared_ready = false;
#endif

  Impl(int rx_in, int ry_in, int threads_in)
      : rx(rx_in), ry(ry_in), threads(threads_in)
  {
    if (rx <= 0 || ry <= 0 || rx > 23170 || ry > 23170
        || static_cast<long long>(rx) * static_cast<long long>(ry) > 536870911LL)
    {
      throw std::invalid_argument("FFTCC2DRectCpu requires positive subset radii in 1..23170 without area overflow");
    }
    if (threads <= 0)
    {
      throw std::invalid_argument("FFTCC2DRectCpu requires thread_number >= 1");
    }
#ifdef OPENCORR_HAS_FFTW
    if (rx == ry)
    {
      square_delegate = std::make_unique<FFTCC2D>(rx, ry, threads);
    }
    else
    {
      pool.reserve(static_cast<size_t>(threads));
      for (int t = 0; t < threads; ++t)
      {
        pool.push_back(std::make_unique<RectFftwWorkspace>(rx, ry));
      }
    }
#else
    throw std::runtime_error("FFTCC2DRectCpu requires FFTW support (OPENCORR_HAS_FFTW)");
#endif
  }

#ifdef OPENCORR_HAS_FFTW
  void validateImages(bool need_tar) const
  {
    if (ref_img == nullptr)
    {
      throw std::invalid_argument("FFTCC2DRectCpu: reference image is not set");
    }
    if (need_tar)
    {
      if (tar_img == nullptr)
      {
        throw std::invalid_argument("FFTCC2DRectCpu: target image is not set");
      }
      if (ref_img->width != tar_img->width || ref_img->height != tar_img->height)
      {
        throw std::invalid_argument(
            "FFTCC2DRectCpu: image size mismatch ref=" + std::to_string(ref_img->width) + "x"
            + std::to_string(ref_img->height) + " tar=" + std::to_string(tar_img->width) + "x"
            + std::to_string(tar_img->height));
      }
    }
  }

  void computeOneDirect(POI2D& poi, RectFftwWorkspace& ws) const
  {
    const int px = static_cast<int>(poi.x);
    const int py = static_cast<int>(poi.y);
    const float init_u = poi.deformation.u;
    const float init_v = poi.deformation.v;
    const int tx_center = static_cast<int>(poi.x + init_u);
    const int ty_center = static_cast<int>(poi.y + init_v);

    if (px < rx || px >= ref_img->width - rx || py < ry || py >= ref_img->height - ry
        || tx_center < rx || tx_center >= tar_img->width - rx
        || ty_center < ry || ty_center >= tar_img->height - ry)
    {
      return;
    }

    const int sw = ws.subset_width;
    const int sh = ws.subset_height;
    const int sz = ws.subset_size;

    float ref_mean = 0.0f;
    float tar_mean = 0.0f;
    for (int r = 0; r < sh; ++r)
    {
      const int ref_y = py + r - ry;
      const int tar_y = static_cast<int>(poi.y + static_cast<float>(r - ry) + init_v);
      for (int c = 0; c < sw; ++c)
      {
        const int ref_x = px + c - rx;
        const int tar_x = static_cast<int>(poi.x + static_cast<float>(c - rx) + init_u);
        const float rv = ref_img->eg_mat(ref_y, ref_x);
        const float tv = tar_img->eg_mat(tar_y, tar_x);
        const int idx = r * sw + c;
        ws.ref_subset[idx] = rv;
        ws.tar_subset[idx] = tv;
        ref_mean += rv;
        tar_mean += tv;
      }
    }
    ref_mean /= static_cast<float>(sz);
    tar_mean /= static_cast<float>(sz);

    float ref_norm = 0.0f;
    float tar_norm = 0.0f;
    for (int i = 0; i < sz; ++i)
    {
      const float rd = ws.ref_subset[i] - ref_mean;
      const float td = ws.tar_subset[i] - tar_mean;
      ws.ref_subset[i] = rd;
      ws.tar_subset[i] = td;
      ref_norm += rd * rd;
      tar_norm += td * td;
    }

    fftwf_execute(ws.ref_plan);
    fftwf_execute(ws.tar_plan);

    for (int k = 0; k < ws.freq_len; ++k)
    {
      const float rr = ws.ref_freq[k][0];
      const float ri = ws.ref_freq[k][1];
      const float tr = ws.tar_freq[k][0];
      const float ti = ws.tar_freq[k][1];
      ws.zncc_freq[k][0] = rr * tr + ri * ti;
      ws.zncc_freq[k][1] = rr * ti - ri * tr;
    }

    fftwf_execute(ws.zncc_plan);
    finishArgmax(poi, ws, ref_norm, tar_norm, init_u, init_v);
  }

  void computeOnePrepared(POI2D& poi, const PreparedRectRef& prep, RectFftwWorkspace& ws) const
  {
    const float init_u = poi.deformation.u;
    const float init_v = poi.deformation.v;
    const int tx_center = static_cast<int>(poi.x + init_u);
    const int ty_center = static_cast<int>(poi.y + init_v);

    if (!prep.valid
        || tx_center < rx || tx_center >= tar_img->width - rx
        || ty_center < ry || ty_center >= tar_img->height - ry)
    {
      return;
    }

    const int sw = ws.subset_width;
    const int sh = ws.subset_height;
    const int sz = ws.subset_size;

    float tar_mean = 0.0f;
    for (int r = 0; r < sh; ++r)
    {
      const int tar_y = static_cast<int>(poi.y + static_cast<float>(r - ry) + init_v);
      for (int c = 0; c < sw; ++c)
      {
        const int tar_x = static_cast<int>(poi.x + static_cast<float>(c - rx) + init_u);
        const float tv = tar_img->eg_mat(tar_y, tar_x);
        ws.tar_subset[r * sw + c] = tv;
        tar_mean += tv;
      }
    }
    tar_mean /= static_cast<float>(sz);

    float tar_norm = 0.0f;
    for (int i = 0; i < sz; ++i)
    {
      const float td = ws.tar_subset[i] - tar_mean;
      ws.tar_subset[i] = td;
      tar_norm += td * td;
    }

    fftwf_execute(ws.tar_plan);

    for (int k = 0; k < ws.freq_len; ++k)
    {
      const float rr = prep.ref_freq_re[static_cast<size_t>(k)];
      const float ri = prep.ref_freq_im[static_cast<size_t>(k)];
      const float tr = ws.tar_freq[k][0];
      const float ti = ws.tar_freq[k][1];
      ws.zncc_freq[k][0] = rr * tr + ri * ti;
      ws.zncc_freq[k][1] = rr * ti - ri * tr;
    }

    fftwf_execute(ws.zncc_plan);
    finishArgmax(poi, ws, prep.norm, tar_norm, init_u, init_v);
  }

  void finishArgmax(POI2D& poi, const RectFftwWorkspace& ws,
                    float ref_norm, float tar_norm, float init_u, float init_v) const
  {
    const int sw = ws.subset_width;
    const int sh = ws.subset_height;
    const int sz = ws.subset_size;

    float max_zncc = -2.0f;
    int max_idx = 0;
    for (int i = 0; i < sz; ++i)
    {
      if (ws.zncc[i] > max_zncc)
      {
        max_zncc = ws.zncc[i];
        max_idx = i;
      }
    }

    int local_u = max_idx % sw;
    int local_v = max_idx / sw;
    if (local_u > rx) local_u -= sw;
    if (local_v > ry) local_v -= sh;

    poi.deformation.u = static_cast<float>(local_u) + init_u;
    poi.deformation.v = static_cast<float>(local_v) + init_v;
    poi.result.u0 = init_u;
    poi.result.v0 = init_v;
    poi.result.zncc = max_zncc / (std::sqrt(ref_norm * tar_norm) * static_cast<float>(sz));
  }
#endif // OPENCORR_HAS_FFTW
};

FFTCC2DRectCpu::FFTCC2DRectCpu(int subset_radius_x, int subset_radius_y, int thread_number)
    : impl_(std::make_unique<Impl>(subset_radius_x, subset_radius_y, thread_number))
{
}

FFTCC2DRectCpu::~FFTCC2DRectCpu() = default;

void FFTCC2DRectCpu::setImages(const Image2D& ref_img, const Image2D& tar_img)
{
  setRefImage(ref_img);
  setTarImage(tar_img);
}

void FFTCC2DRectCpu::setRefImage(const Image2D& ref_img)
{
  impl_->ref_img = &ref_img;
#ifdef OPENCORR_HAS_FFTW
  impl_->prepared_ready = false;
  if (impl_->square_delegate)
  {
    impl_->square_delegate->setRefImage(const_cast<Image2D&>(ref_img));
  }
#endif
}

void FFTCC2DRectCpu::setTarImage(const Image2D& tar_img)
{
  impl_->tar_img = &tar_img;
#ifdef OPENCORR_HAS_FFTW
  if (impl_->square_delegate)
  {
    impl_->square_delegate->setTarImage(const_cast<Image2D&>(tar_img));
  }
#endif
}

const Image2D* FFTCC2DRectCpu::refImage() const noexcept
{
  return impl_->ref_img;
}

bool FFTCC2DRectCpu::hasPreparedReference(const Image2D& ref) const noexcept
{
#ifdef OPENCORR_HAS_FFTW
  if (impl_->square_delegate)
  {
    return impl_->ref_img == &ref && impl_->prepared_ready;
  }
  return impl_->ref_img == &ref && impl_->prepared_ready;
#else
  (void)ref;
  return false;
#endif
}

void FFTCC2DRectCpu::prepareRef(const std::vector<POI2D>& poi_queue)
{
#ifdef OPENCORR_HAS_FFTW
  if (impl_->square_delegate)
  {
    impl_->square_delegate->prepareRef(poi_queue);
    impl_->prepared_ready = true;
    return;
  }
  impl_->validateImages(false);
  const int n = static_cast<int>(poi_queue.size());
  impl_->prepared.assign(static_cast<size_t>(n), PreparedRectRef{});

#pragma omp parallel for num_threads(impl_->threads)
  for (int i = 0; i < n; ++i)
  {
    RectFftwWorkspace& ws = *impl_->pool[static_cast<size_t>(omp_get_thread_num())];
    PreparedRectRef& prep = impl_->prepared[static_cast<size_t>(i)];
    prep.x = static_cast<int>(poi_queue[static_cast<size_t>(i)].x);
    prep.y = static_cast<int>(poi_queue[static_cast<size_t>(i)].y);
    prep.ref_freq_re.assign(static_cast<size_t>(ws.freq_len), 0.0f);
    prep.ref_freq_im.assign(static_cast<size_t>(ws.freq_len), 0.0f);

    if (prep.x < impl_->rx || prep.x >= impl_->ref_img->width - impl_->rx
        || prep.y < impl_->ry || prep.y >= impl_->ref_img->height - impl_->ry)
    {
      continue;
    }

    const int sw = ws.subset_width;
    const int sh = ws.subset_height;
    const int sz = ws.subset_size;

    float ref_mean = 0.0f;
    for (int r = 0; r < sh; ++r)
    {
      const int y = prep.y + r - impl_->ry;
      for (int c = 0; c < sw; ++c)
      {
        const int x = prep.x + c - impl_->rx;
        const float v = impl_->ref_img->eg_mat(y, x);
        ws.ref_subset[r * sw + c] = v;
        ref_mean += v;
      }
    }
    ref_mean /= static_cast<float>(sz);

    float ref_norm = 0.0f;
    for (int idx = 0; idx < sz; ++idx)
    {
      const float d = ws.ref_subset[idx] - ref_mean;
      ws.ref_subset[idx] = d;
      ref_norm += d * d;
    }

    fftwf_execute(ws.ref_plan);
    for (int k = 0; k < ws.freq_len; ++k)
    {
      prep.ref_freq_re[static_cast<size_t>(k)] = ws.ref_freq[k][0];
      prep.ref_freq_im[static_cast<size_t>(k)] = ws.ref_freq[k][1];
    }
    prep.norm = ref_norm;
    prep.valid = true;
  }
  impl_->prepared_ready = true;
#else
  (void)poi_queue;
  throw std::runtime_error("FFTCC2DRectCpu requires FFTW support (OPENCORR_HAS_FFTW)");
#endif
}

void FFTCC2DRectCpu::prepareTar()
{
#ifdef OPENCORR_HAS_FFTW
  if (impl_->square_delegate)
  {
    impl_->square_delegate->prepareTar();
    return;
  }
  impl_->validateImages(true);
#endif
}

void FFTCC2DRectCpu::compute(std::vector<POI2D>& poi_queue)
{
#ifdef OPENCORR_HAS_FFTW
  if (impl_->square_delegate)
  {
    impl_->square_delegate->compute(poi_queue);
    return;
  }
  impl_->validateImages(true);
  const int n = static_cast<int>(poi_queue.size());
  bool can_use_prep = impl_->prepared_ready && impl_->prepared.size() == poi_queue.size();
  if (can_use_prep)
  {
    for (size_t i = 0; i < poi_queue.size(); ++i)
    {
      if (impl_->prepared[i].x != static_cast<int>(poi_queue[i].x)
          || impl_->prepared[i].y != static_cast<int>(poi_queue[i].y))
      {
        can_use_prep = false;
        break;
      }
    }
  }

#pragma omp parallel for num_threads(impl_->threads)
  for (int i = 0; i < n; ++i)
  {
    RectFftwWorkspace& ws = *impl_->pool[static_cast<size_t>(omp_get_thread_num())];
    if (can_use_prep)
    {
      impl_->computeOnePrepared(poi_queue[static_cast<size_t>(i)], impl_->prepared[static_cast<size_t>(i)], ws);
    }
    else
    {
      impl_->computeOneDirect(poi_queue[static_cast<size_t>(i)], ws);
    }
  }
#else
  (void)poi_queue;
  throw std::runtime_error("FFTCC2DRectCpu requires FFTW support (OPENCORR_HAS_FFTW)");
#endif
}

void FFTCC2DRectCpu::compute(std::vector<POI2D>& poi_queue, const std::vector<size_t>& cache_indices)
{
#ifdef OPENCORR_HAS_FFTW
  if (impl_->square_delegate)
  {
    impl_->square_delegate->compute(poi_queue, cache_indices);
    return;
  }
  impl_->validateImages(true);
  if (!impl_->prepared_ready)
  {
    throw std::logic_error("FFTCC2DRectCpu::compute(queue, cache_indices) requires prepareRef() first");
  }
  if (cache_indices.size() != poi_queue.size())
  {
    throw std::invalid_argument("FFTCC2DRectCpu: cache_indices size mismatch");
  }
  for (size_t i = 0; i < poi_queue.size(); ++i)
  {
    const size_t slot = cache_indices[i];
    if (slot >= impl_->prepared.size())
    {
      throw std::out_of_range("FFTCC2DRectCpu: cache index out of range");
    }
    if (impl_->prepared[slot].x != static_cast<int>(poi_queue[i].x)
        || impl_->prepared[slot].y != static_cast<int>(poi_queue[i].y))
    {
      throw std::invalid_argument("FFTCC2DRectCpu: POI coordinates do not match prepared slot");
    }
  }

  const int n = static_cast<int>(poi_queue.size());
#pragma omp parallel for num_threads(impl_->threads)
  for (int i = 0; i < n; ++i)
  {
    RectFftwWorkspace& ws = *impl_->pool[static_cast<size_t>(omp_get_thread_num())];
    impl_->computeOnePrepared(poi_queue[static_cast<size_t>(i)], impl_->prepared[cache_indices[static_cast<size_t>(i)]], ws);
  }
#else
  (void)poi_queue;
  (void)cache_indices;
  throw std::runtime_error("FFTCC2DRectCpu requires FFTW support (OPENCORR_HAS_FFTW)");
#endif
}

} // namespace opencorr
