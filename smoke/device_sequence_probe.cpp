/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "device_sequence_loop.h"
#include "fftcc2d_cuda.h"
#include "icgn2d1_cuda_mvp.h"
#include "oc_image.h"
#include "oc_poi.h"

namespace
{

using opencorr::DevicePackFormat;
using opencorr::DeviceSequenceOptions;
using opencorr::DeviceSequenceRunner;
using opencorr::DeviceStepResult;
using opencorr::FFTCC2DCuda;
using opencorr::ICGN2D1CudaMvp;
using opencorr::ICGN2D1IterationKernelMode;
using opencorr::Image2D;
using opencorr::POI2D;
using opencorr::Point2D;

constexpr float kZnccThreshold = 0.8f;
constexpr float kBadRatioMargin = 0.03f;
constexpr float kTemporalMinStep = 0.05f;

struct Raw36Host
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
static_assert(sizeof(Raw36Host) == 36, "Raw36Host size mismatch");

void require(bool cond, const std::string& msg)
{
  if (!cond)
  {
    throw std::runtime_error("ASSERTION FAILED: " + msg);
  }
}

Image2D makeSpeckleImage(int width, int height, float shift_x, float shift_y,
                         bool occlude_transient = false,
                         bool occlude_persistent = false)
{
  Image2D img(width, height);
  for (int y = 0; y < height; ++y)
  {
    for (int x = 0; x < width; ++x)
    {
      const double sx = static_cast<double>(x) - static_cast<double>(shift_x);
      const double sy = static_cast<double>(y) - static_cast<double>(shift_y);
      double val = 128.0
          + 38.0 * std::sin(0.31 * sx + 0.17 * sy) * std::cos(0.23 * sx - 0.29 * sy)
          + 26.0 * std::sin(0.67 * sx - 0.43 * sy + 0.5)
          + 19.0 * std::cos(0.53 * sx + 0.71 * sy - 0.3)
          + 14.0 * std::sin(1.07 * sx + 0.89 * sy) * std::sin(0.41 * sx - 0.97 * sy)
          + 10.0 * std::cos(1.31 * sx - 1.13 * sy);
      if (occlude_transient && x >= 80 && x <= 100 && y >= 80 && y <= 100)
      {
        val = 12.0;
      }
      if (occlude_persistent && x >= 160 && x <= 180 && y >= 160 && y <= 180)
      {
        val = 240.0;
      }
      val = std::max(0.0, std::min(255.0, val));
      img.eg_mat(y, x) = static_cast<float>(val);
    }
  }
  return img;
}

std::vector<POI2D> buildGrid(const Image2D& ref, int subset_radius, int grid_space)
{
  std::vector<POI2D> pois;
  const int margin = subset_radius + 2;
  for (int y = margin; y < ref.height - margin; y += grid_space)
  {
    for (int x = margin; x < ref.width - margin; x += grid_space)
    {
      pois.emplace_back(Point2D(static_cast<float>(x), static_cast<float>(y)));
    }
  }
  return pois;
}

bool refIsBad(const POI2D& p)
{
  return p.result.zncc != -3.0f && (!std::isfinite(p.result.zncc) || p.result.zncc < kZnccThreshold);
}

bool refShouldReplace(const POI2D& cur, const POI2D& fb)
{
  if (!std::isfinite(fb.result.zncc) || fb.result.zncc == -3.0f) return false;
  if (!std::isfinite(cur.result.zncc)) return true;
  return fb.result.zncc >= cur.result.zncc;
}

bool refShouldTakeFrameFallback(const POI2D& skip, const POI2D& scratch)
{
  if (skip.result.zncc == -3.0f)
  {
    return std::isfinite(scratch.result.zncc) && scratch.result.zncc != -3.0f
           && scratch.result.zncc >= kZnccThreshold;
  }
  if (refIsBad(skip))
  {
    return refShouldReplace(skip, scratch);
  }
  return false;
}

bool refIsPoiFbCandidate(const POI2D& cur, const POI2D* prev)
{
  if (!refIsBad(cur)) return false;
  if (!std::isfinite(cur.result.zncc) || cur.result.zncc < 0.0f) return true;
  if (prev == nullptr || !std::isfinite(prev->result.zncc)) return true;
  return prev->result.zncc >= kZnccThreshold;
}

std::vector<uint8_t> packHostRaw36(const std::vector<POI2D>& q)
{
  std::vector<uint8_t> out(q.size() * sizeof(Raw36Host));
  for (size_t i = 0; i < q.size(); ++i)
  {
    Raw36Host rec;
    rec.x = static_cast<int32_t>(std::lround(q[i].x));
    rec.y = static_cast<int32_t>(std::lround(q[i].y));
    rec.u = q[i].deformation.u;
    rec.v = q[i].deformation.v;
    rec.ux = q[i].deformation.ux;
    rec.uy = q[i].deformation.uy;
    rec.vx = q[i].deformation.vx;
    rec.vy = q[i].deformation.vy;
    rec.zncc = q[i].result.zncc;
    std::memcpy(out.data() + i * sizeof(Raw36Host), &rec, sizeof(Raw36Host));
  }
  return out;
}

void testBorrowedTarAndDeviceSeeds(int device_id)
{
  std::cout << "[Test 1] Borrowed d_tar & FFTCC2DCuda::computeDeviceSeeds parity + lifetime..." << std::endl;
  Image2D ref = makeSpeckleImage(192, 192, 0.0f, 0.0f);
  Image2D tar = makeSpeckleImage(192, 192, 3.25f, -2.5f);
  std::vector<POI2D> pois = buildGrid(ref, 7, 6);
  const int n = static_cast<int>(pois.size());

  std::vector<POI2D> host_q = pois;
  FFTCC2DCuda ref_fft(7, 7, device_id);
  ref_fft.setImages(ref, tar);
  ref_fft.prepareRef(host_q);
  ref_fft.prepareTar();
  ref_fft.compute(host_q);

  ICGN2D1CudaMvp icgn(7, 7, 0.001f, 10, device_id);
  icgn.setImages(ref, tar);
  icgn.prepareRef();
  icgn.prepareTar();
  auto view = icgn.preparedTarDeviceView();
  require(view.d_data != nullptr && view.width == tar.width && view.height == tar.height,
          "preparedTarDeviceView invalid");

  std::vector<float> h_xy(static_cast<size_t>(n) * 2);
  std::vector<int> h_idx;
  for (int i = 0; i < n; ++i)
  {
    h_xy[2 * i] = pois[i].x;
    h_xy[2 * i + 1] = pois[i].y;
    if (i % 3 == 0) h_idx.push_back(i);
  }
  float* d_xy = nullptr;
  int* d_idx = nullptr;
  float* d_uv = nullptr;
  require(cudaMalloc(&d_xy, h_xy.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_xy");
  require(cudaMalloc(&d_idx, h_idx.size() * sizeof(int)) == cudaSuccess, "cudaMalloc d_idx");
  require(cudaMalloc(&d_uv, h_idx.size() * 2 * sizeof(float)) == cudaSuccess, "cudaMalloc d_uv");
  require(cudaMemcpy(d_xy, h_xy.data(), h_xy.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "copy xy");
  require(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess, "copy idx");

  {
    FFTCC2DCuda dev_fft(7, 7, device_id);
    dev_fft.setRefImage(ref);
    dev_fft.prepareRef(pois);
    dev_fft.setTarDeviceView(view.d_data, view.width, view.height);
    dev_fft.computeDeviceSeeds(d_xy, n, d_idx, static_cast<int>(h_idx.size()), d_uv, nullptr);
  }

  std::vector<float> h_uv(h_idx.size() * 2);
  require(cudaMemcpy(h_uv.data(), d_uv, h_uv.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "copy uv");
  for (size_t k = 0; k < h_idx.size(); ++k)
  {
    const int idx = h_idx[k];
    require(std::memcmp(&h_uv[2 * k], &host_q[idx].deformation.u, sizeof(float)) == 0,
            "computeDeviceSeeds u mismatch at idx=" + std::to_string(idx));
    require(std::memcmp(&h_uv[2 * k + 1], &host_q[idx].deformation.v, sizeof(float)) == 0,
            "computeDeviceSeeds v mismatch at idx=" + std::to_string(idx));
  }

  std::vector<POI2D> icgn_q = host_q;
  icgn.prepareRef(icgn_q);
  icgn.computePreparedLayout(icgn_q);
  require(icgn_q[icgn_q.size() / 2].result.zncc > 0.99f, "icgn d_tar corrupted after borrowed FFTCC destruction");

  cudaFree(d_xy);
  cudaFree(d_idx);
  cudaFree(d_uv);
  std::cout << "  PASS (0 mismatches across " << h_idx.size() << " indexed seeds; d_tar lifetime intact)" << std::endl;
}

void runParityCase(const std::string& label, int device_id, int radius, int grid_space,
                   ICGN2D1IterationKernelMode kmode, bool temporal_extrap)
{
  std::cout << "[Test 2] Parity case: " << label << "..." << std::endl;
  const int W = (radius > 10) ? 384 : 224, H = W;
  Image2D ref = makeSpeckleImage(W, H, 0.0f, 0.0f);
  std::vector<POI2D> pois = buildGrid(ref, radius, grid_space);
  const size_t n = pois.size();

  struct FrameSpec
  {
    float dx;
    float dy;
    bool occ_t;
    bool occ_p;
  };
  const std::vector<FrameSpec> specs = {
      {0.4f, -0.2f, false, false},
      {0.9f, -0.5f, false, false},
      {1.5f, -0.8f, true, false},
      {2.1f, -1.1f, true, true},
      {2.8f, -1.4f, false, true},
      {3.5f, -1.7f, false, true},
      {15.2f, 9.4f, false, false},
      {15.8f, 9.7f, false, false},
      {16.4f, 10.1f, false, true},
  };

  ICGN2D1CudaMvp ref_icgn(radius, radius, 0.001f, 10, device_id);
  ref_icgn.setIterationKernelMode(kmode);
  ref_icgn.setRefImage(ref);
  ref_icgn.prepareRef(pois);

  ICGN2D1CudaMvp ref_fb_icgn(radius, radius, 0.001f, 10, device_id);
  ref_fb_icgn.setIterationKernelMode(kmode);
  ref_fb_icgn.setRefImage(ref);
  ref_fb_icgn.prepareRef();

  FFTCC2DCuda ref_fft(radius, radius, device_id);
  ref_fft.setRefImage(ref);
  ref_fft.prepareRef(pois);

  DeviceSequenceOptions opts;
  opts.subset_radius_x = radius;
  opts.subset_radius_y = radius;
  opts.conv_criterion = 0.001f;
  opts.max_iteration = 10;
  opts.device_id = device_id;
  opts.kernel_mode = kmode;
  opts.skip_fftcc = true;
  opts.enable_poi_fallback = true;
  opts.enable_poi_fallback_backoff = false;
  opts.enable_temporal_extrapolation = temporal_extrap;
  opts.temporal_seed_max_delta = 25.0f;

  DeviceSequenceRunner runner(ref, pois, opts);
  void* pinned_raw36 = DeviceSequenceRunner::allocPinnedBytes(n * 36);

  std::vector<int> crop_idx;
  for (size_t i = 0; i < n; i += 5) crop_idx.push_back(static_cast<int>(i));
  DeviceSequenceRunner pack_runner(ref, pois, opts, crop_idx);
  void* pinned_pack28 = DeviceSequenceRunner::allocPinnedBytes(crop_idx.size() * 28);

  std::vector<POI2D> prev_q, prev2_q;
  bool has_prev = false, has_prev2 = false;
  float baseline_bad = 0.0f;
  int whole_frame_fb_seen = 0;
  int poi_fb_seen = 0;

  for (size_t fi = 0; fi < specs.size(); ++fi)
  {
    Image2D tar = makeSpeckleImage(W, H, specs[fi].dx, specs[fi].dy, specs[fi].occ_t, specs[fi].occ_p);

    std::vector<POI2D> cur_q = pois;
    ref_icgn.setTarImage(tar);
    ref_icgn.prepareTar();
    bool ref_used_frame_fb = false;
    uint32_t ref_cand_count = 0;
    uint32_t ref_recovered = 0;
    uint32_t ref_temp_seeds = 0;

    if (fi == 0)
    {
      ref_fft.setTarImage(tar);
      ref_fft.prepareTar();
      ref_fft.compute(cur_q);
      ref_icgn.computePreparedLayout(cur_q);
      uint32_t bad = 0;
      for (const auto& p : cur_q) if (refIsBad(p)) ++bad;
      baseline_bad = static_cast<float>(bad) / static_cast<float>(n);
    }
    else
    {
      for (size_t i = 0; i < n; ++i)
      {
        const auto& pr = prev_q[i];
        if (!std::isfinite(pr.result.zncc) || pr.result.zncc < 0.0f)
        {
          cur_q[i].deformation.u = cur_q[i].deformation.ux = cur_q[i].deformation.uy = 0.0f;
          cur_q[i].deformation.v = cur_q[i].deformation.vx = cur_q[i].deformation.vy = 0.0f;
        }
        else
        {
          cur_q[i].deformation = pr.deformation;
          if (temporal_extrap && has_prev2)
          {
            const auto& pr2 = prev2_q[i];
            if (std::isfinite(pr.deformation.u) && std::isfinite(pr.deformation.v)
                && std::isfinite(pr.result.zncc) && pr.result.zncc >= kZnccThreshold
                && std::isfinite(pr2.deformation.u) && std::isfinite(pr2.deformation.v)
                && std::isfinite(pr2.result.zncc) && pr2.result.zncc >= kZnccThreshold)
            {
              const float du = pr.deformation.u - pr2.deformation.u;
              const float dv = pr.deformation.v - pr2.deformation.v;
              if (du * du + dv * dv >= kTemporalMinStep * kTemporalMinStep
                  && std::fabs(du) <= opts.temporal_seed_max_delta
                  && std::fabs(dv) <= opts.temporal_seed_max_delta)
              {
                cur_q[i].deformation.u = pr.deformation.u + du;
                cur_q[i].deformation.v = pr.deformation.v + dv;
                ++ref_temp_seeds;
              }
            }
          }
        }
      }
      ref_icgn.computePreparedLayout(cur_q);
      uint32_t bad_pre = 0;
      std::vector<size_t> cands;
      for (size_t i = 0; i < n; ++i)
      {
        if (refIsBad(cur_q[i])) ++bad_pre;
        if (refIsPoiFbCandidate(cur_q[i], &prev_q[i])) cands.push_back(i);
      }
      const float pre_ratio = static_cast<float>(bad_pre) / static_cast<float>(n);
      if (pre_ratio > baseline_bad + kBadRatioMargin)
      {
        ref_used_frame_fb = true;
        ++whole_frame_fb_seen;
        std::vector<POI2D> scratch = pois;
        ref_fft.setTarImage(tar);
        ref_fft.prepareTar();
        ref_fft.compute(scratch);
        ref_icgn.computePreparedLayout(scratch);
        for (size_t i = 0; i < n; ++i)
        {
          if (refShouldTakeFrameFallback(cur_q[i], scratch[i]))
          {
            cur_q[i] = scratch[i];
          }
        }
      }
      else if (!cands.empty())
      {
        ++poi_fb_seen;
        ref_cand_count = static_cast<uint32_t>(cands.size());
        std::vector<POI2D> fb_q;
        std::vector<int> donors;
        fb_q.reserve(cands.size());
        donors.reserve(cands.size());
        for (size_t idx : cands)
        {
          fb_q.emplace_back(Point2D(pois[idx].x, pois[idx].y));
          donors.push_back(static_cast<int>(idx));
        }
        ref_fft.setTarImage(tar);
        ref_fft.prepareTar();
        ref_fft.compute(fb_q);
        ref_fb_icgn.setTarImage(tar);
        ref_fb_icgn.prepareTar();
        require(ref_fb_icgn.computeGathered(ref_icgn, donors, fb_q), "computeGathered failed");
        for (size_t k = 0; k < cands.size(); ++k)
        {
          const size_t idx = cands[k];
          if (refShouldReplace(cur_q[idx], fb_q[k]))
          {
            const bool was_bad = refIsBad(cur_q[idx]);
            cur_q[idx] = fb_q[k];
            if (was_bad && !refIsBad(cur_q[idx])) ++ref_recovered;
          }
        }
      }
    }

    const float fb_thr = (fi == 0) ? 1.0f : (baseline_bad + kBadRatioMargin);
    DeviceStepResult res = runner.stepFrame(tar, fi == 0, fb_thr, DevicePackFormat::Raw36,
                                            pinned_raw36, n * 36);
    DeviceStepResult pack_res = pack_runner.stepFrame(tar, fi == 0, fb_thr, DevicePackFormat::RawPack28,
                                                      pinned_pack28, crop_idx.size() * 28);

    std::vector<uint8_t> ref_bytes = packHostRaw36(cur_q);
    require(res.output_bytes == ref_bytes.size(), "Raw36 output_bytes mismatch");
    if (std::memcmp(pinned_raw36, ref_bytes.data(), ref_bytes.size()) != 0)
    {
      const auto* got = static_cast<const Raw36Host*>(pinned_raw36);
      const auto* exp = reinterpret_cast<const Raw36Host*>(ref_bytes.data());
      for (size_t i = 0; i < n; ++i)
      {
        if (std::memcmp(&got[i], &exp[i], sizeof(Raw36Host)) != 0)
        {
          std::cerr << "  First mismatch at frame " << fi << " poi " << i
                    << " (" << exp[i].x << "," << exp[i].y << ")"
                    << " got=(u=" << got[i].u << ",v=" << got[i].v << ",zncc=" << got[i].zncc << ")"
                    << " exp=(u=" << exp[i].u << ",v=" << exp[i].v << ",zncc=" << exp[i].zncc << ")"
                    << std::endl;
          break;
        }
      }
      require(false, label + " frame " + std::to_string(fi) + " Raw36 byte mismatch!");
    }

    require(res.summary.used_frame_fallback == (ref_used_frame_fb ? 1u : 0u),
            label + " used_frame_fallback mismatch on frame " + std::to_string(fi));
    require(res.summary.candidate_count == ref_cand_count,
            label + " candidate_count mismatch on frame " + std::to_string(fi));
    require(res.summary.recovered_count == ref_recovered,
            label + " recovered_count mismatch on frame " + std::to_string(fi));
    require(res.summary.temporal_seed_count == ref_temp_seeds,
            label + " temporal_seed_count mismatch on frame " + std::to_string(fi));

    require(pack_res.output_bytes == crop_idx.size() * 28, "RawPack28 byte size mismatch");
    const auto* got_pack = static_cast<const uint8_t*>(pinned_pack28);
    const auto* got_r36 = static_cast<const uint8_t*>(pinned_raw36);
    for (size_t k = 0; k < crop_idx.size(); ++k)
    {
      const size_t src_i = static_cast<size_t>(crop_idx[k]);
      require(std::memcmp(got_pack + k * 28, got_r36 + src_i * 36 + 8, 28) == 0,
              label + " RawPack28 crop mismatch at frame " + std::to_string(fi));
    }

    if (temporal_extrap)
    {
      prev2_q = std::move(prev_q);
      has_prev2 = has_prev;
    }
    prev_q = std::move(cur_q);
    has_prev = true;
  }

  require(whole_frame_fb_seen >= 1, label + " did not exercise whole-frame fallback!");
  require(poi_fb_seen >= 1, label + " did not exercise POI-level fallback!");

  DeviceSequenceRunner::freePinnedBytes(pinned_raw36);
  DeviceSequenceRunner::freePinnedBytes(pinned_pack28);
  std::cout << "  PASS (" << specs.size() << " frames, " << n
            << " POIs, whole_frame_fb=" << whole_frame_fb_seen
            << ", poi_fb=" << poi_fb_seen << ", 0 byte mismatches across Raw36 & cropped RawPack28)"
            << std::endl;
}

void testBackoffSchedule(int device_id)
{
  std::cout << "[Test 3] --poi-fallback-backoff (grace=3, 4->8->16) transient recovery & persistent cooldown..." << std::endl;
  const int W = 224, H = 224;
  Image2D ref = makeSpeckleImage(W, H, 0.0f, 0.0f);
  std::vector<POI2D> pois = buildGrid(ref, 7, 4);
  const size_t n = pois.size();

  DeviceSequenceOptions opt_off;
  opt_off.device_id = device_id;
  opt_off.enable_poi_fallback = true;
  opt_off.enable_poi_fallback_backoff = false;

  DeviceSequenceOptions opt_on = opt_off;
  opt_on.enable_poi_fallback_backoff = true;
  opt_on.backoff_grace_frames = 3;
  opt_on.backoff_max_gap = 16;

  DeviceSequenceRunner run_off(ref, pois, opt_off);
  DeviceSequenceRunner run_on(ref, pois, opt_on);
  void* buf_off = DeviceSequenceRunner::allocPinnedBytes(n * 36);
  void* buf_on = DeviceSequenceRunner::allocPinnedBytes(n * 36);

  int idx_transient = -1, idx_persistent = -1, idx_clean = -1;
  for (size_t i = 0; i < n; ++i)
  {
    const int x = static_cast<int>(pois[i].x);
    const int y = static_cast<int>(pois[i].y);
    if (idx_transient < 0 && x >= 88 && x <= 92 && y >= 88 && y <= 92) idx_transient = static_cast<int>(i);
    if (idx_persistent < 0 && x >= 168 && x <= 172 && y >= 168 && y <= 172) idx_persistent = static_cast<int>(i);
    if (idx_clean < 0 && x >= 28 && x <= 32 && y >= 28 && y <= 32) idx_clean = static_cast<int>(i);
  }
  require(idx_transient >= 0 && idx_persistent >= 0 && idx_clean >= 0, "failed to locate probe POIs");

  uint64_t total_cand_off = 0, total_cand_on = 0, total_skipped_on = 0;
  std::vector<int> persistent_submit_frames;

  for (int fi = 0; fi < 32; ++fi)
  {
    const float dx = 0.0f;
    const float dy = 0.0f;
    const bool occ_t = (fi == 2 || fi == 3);
    const bool occ_p = (fi >= 1);
    Image2D tar = makeSpeckleImage(W, H, dx, dy, occ_t, occ_p);

    DeviceStepResult r_off = run_off.stepFrame(tar, fi == 0, 0.5f, DevicePackFormat::Raw36, buf_off, n * 36);
    DeviceStepResult r_on = run_on.stepFrame(tar, fi == 0, 0.5f, DevicePackFormat::Raw36, buf_on, n * 36);

    total_cand_off += r_off.summary.candidate_count;
    total_cand_on += r_on.summary.candidate_count;
    total_skipped_on += r_on.summary.backoff_skipped_count;

    const auto* rec_off = static_cast<const Raw36Host*>(buf_off);
    const auto* rec_on = static_cast<const Raw36Host*>(buf_on);

    require(std::memcmp(&rec_off[idx_clean], &rec_on[idx_clean], sizeof(Raw36Host)) == 0,
            "clean POI diverged under backoff at frame " + std::to_string(fi));

    if (fi >= 4)
    {
      require(rec_on[idx_transient].zncc >= 0.95f,
              "transient POI failed to recover immediately at frame " + std::to_string(fi));
      require(std::memcmp(&rec_off[idx_transient], &rec_on[idx_transient], sizeof(Raw36Host)) == 0,
              "transient POI diverged after recovery at frame " + std::to_string(fi));
    }

    if (fi >= 1 && fi != 2 && fi != 3 && fi != 4)
    {
      if (r_on.summary.candidate_count > 0 && r_on.summary.backoff_skipped_count == 0)
      {
        persistent_submit_frames.push_back(fi);
      }
    }
    else if (fi == 1 || fi == 2 || fi == 3)
    {
      require(r_on.summary.backoff_skipped_count == 0,
              "backoff suppressed during grace frame " + std::to_string(fi));
      persistent_submit_frames.push_back(fi);
    }
  }

  const std::vector<int> expected_submits = {1, 2, 3, 7, 15, 31};
  if (persistent_submit_frames != expected_submits)
  {
    std::cerr << "  Observed persistent submit frames:";
    for (int f : persistent_submit_frames) std::cerr << " " << f;
    std::cerr << std::endl;
    require(false, "backoff submission schedule did not match 1,2,3 -> +4(7) -> +8(15) -> +16(31)");
  }

  const double reduction_pct = 100.0 * (1.0 - static_cast<double>(total_cand_on) / static_cast<double>(total_cand_off));
  require(reduction_pct > 70.0, "expected >70% candidate reduction under backoff");

  DeviceSequenceRunner::freePinnedBytes(buf_off);
  DeviceSequenceRunner::freePinnedBytes(buf_on);
  std::cout << "  PASS (schedule={1,2,3,7,15,31}, candidates " << total_cand_off << " -> " << total_cand_on
            << " [-" << std::fixed << std::setprecision(1) << reduction_pct << "%], skipped="
            << total_skipped_on << ", transient recovered immediately on frame 4, clean POIs byte-identical)"
            << std::endl;
}

struct TarEntry
{
  std::string tar_path;
  std::string bin_name;
};

std::vector<TarEntry> readTarList(const std::string& path)
{
  std::ifstream ifs(path);
  require(ifs.is_open(), "cannot open list file: " + path);
  std::vector<TarEntry> entries;
  std::string line;
  size_t idx = 0;
  while (std::getline(ifs, line))
  {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t'))
      line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    const size_t sp = line.find_first_of(" \t");
    TarEntry e;
    if (sp == std::string::npos)
    {
      e.tar_path = line;
      char buf[64];
      std::snprintf(buf, sizeof(buf), "frame_%06zu.bin", idx);
      e.bin_name = buf;
    }
    else
    {
      e.tar_path = line.substr(0, sp);
      size_t p2 = line.find_first_not_of(" \t", sp);
      std::string out_name = (p2 != std::string::npos) ? line.substr(p2) : "";
      if (out_name.size() >= 4 && out_name.substr(out_name.size() - 4) == ".csv")
      {
        out_name = out_name.substr(0, out_name.size() - 4) + ".bin";
      }
      e.bin_name = out_name;
    }
    entries.push_back(std::move(e));
    ++idx;
  }
  return entries;
}

void writeRawFrame(const std::filesystem::path& path, const void* data, size_t bytes)
{
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  require(ofs.is_open(), "cannot write " + path.string());
  ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  require(ofs.good(), "write failed: " + path.string());
}

void runLabCase(const std::string& name, const Image2D& ref, const std::vector<Image2D>& tars,
                const std::vector<std::string>& bin_names,
                const std::vector<POI2D>& pois, const DeviceSequenceOptions& opts,
                const std::filesystem::path& out_dir, bool write_bins,
                bool check_pack28 = false,
                std::vector<std::vector<Raw36Host>>* capture_dualline = nullptr)
{
  std::filesystem::create_directories(out_dir);
  const size_t n = pois.size();
  DeviceSequenceRunner runner(ref, pois, opts);
  void* pinned_r36 = DeviceSequenceRunner::allocPinnedBytes(n * 36);

  std::unique_ptr<DeviceSequenceRunner> pack_runner;
  void* pinned_p28 = nullptr;
  if (check_pack28)
  {
    pack_runner = std::make_unique<DeviceSequenceRunner>(ref, pois, opts);
    pinned_p28 = DeviceSequenceRunner::allocPinnedBytes(n * 28);
  }

  std::vector<size_t> dualline_idx;
  if (capture_dualline != nullptr)
  {
    capture_dualline->clear();
    capture_dualline->reserve(tars.size());
    for (size_t i = 0; i < n; ++i)
    {
      const int x = static_cast<int>(pois[i].x);
      const int y = static_cast<int>(pois[i].y);
      if ((y == 123 || y == 139) && x >= 72 && x <= 958)
      {
        dualline_idx.push_back(i);
      }
    }
  }

  double sum_total = 0.0, sum_tar = 0.0, sum_fft = 0.0, sum_icgn = 0.0, sum_seed = 0.0, sum_scan = 0.0, sum_pack = 0.0;
  uint64_t sum_cand = 0, sum_rec = 0, sum_skip = 0, sum_frame_fb = 0;
  float baseline_bad = 0.0f;

  for (size_t fi = 0; fi < tars.size(); ++fi)
  {
    const float thr = (fi == 0) ? 1.0f : (baseline_bad + kBadRatioMargin);
    DeviceStepResult res = runner.stepFrame(tars[fi], fi == 0, thr, DevicePackFormat::Raw36, pinned_r36, n * 36);
    if (fi == 0) baseline_bad = res.bad_ratio;

    sum_total += res.timings.total_sec;
    sum_tar += res.timings.prepare_tar_sec;
    sum_fft += res.timings.fftcc_sec;
    sum_icgn += res.timings.icgn_sec;
    sum_seed += res.timings.seed_sec;
    sum_scan += res.timings.scan_sec;
    sum_pack += res.timings.pack_d2h_sec;
    sum_cand += res.summary.candidate_count;
    sum_rec += res.summary.recovered_count;
    sum_skip += res.summary.backoff_skipped_count;
    sum_frame_fb += res.summary.used_frame_fallback;

    if (check_pack28)
    {
      DeviceStepResult pres = pack_runner->stepFrame(tars[fi], fi == 0, thr, DevicePackFormat::RawPack28, pinned_p28, n * 28);
      require(pres.output_bytes == n * 28, "pack28 bytes mismatch");
      const auto* b36 = static_cast<const uint8_t*>(pinned_r36);
      const auto* b28 = static_cast<const uint8_t*>(pinned_p28);
      for (size_t i = 0; i < n; ++i)
      {
        require(std::memcmp(b28 + i * 28, b36 + i * 36 + 8, 28) == 0,
                name + " RawPack28 mismatch at frame " + std::to_string(fi) + " poi " + std::to_string(i));
      }
    }

    if (capture_dualline != nullptr)
    {
      const auto* recs = static_cast<const Raw36Host*>(pinned_r36);
      std::vector<Raw36Host> row;
      row.reserve(dualline_idx.size());
      for (size_t idx : dualline_idx) row.push_back(recs[idx]);
      capture_dualline->push_back(std::move(row));
    }

    if (write_bins)
    {
      writeRawFrame(out_dir / bin_names[fi], pinned_r36, res.output_bytes);
    }
  }

  DeviceSequenceRunner::freePinnedBytes(pinned_r36);
  if (pinned_p28) DeviceSequenceRunner::freePinnedBytes(pinned_p28);

  std::cout << std::fixed << std::setprecision(4)
            << "  [" << name << "] frames=" << tars.size()
            << " compute_total=" << sum_total << "s"
            << " (tar=" << sum_tar << "s, fftcc=" << sum_fft << "s, icgn=" << sum_icgn
            << "s, seed=" << sum_seed << "s, scan=" << sum_scan << "s, pack_d2h=" << sum_pack << "s)"
            << " | cand=" << sum_cand << " rec=" << sum_rec << " backoff_skip=" << sum_skip
            << " frame_fb=" << sum_frame_fb << std::endl;
}

void runLabAnchors(const std::string& ref_path, const std::string& list60_path,
                   const std::string& list800_path, const std::string& out_root, int device_id)
{
  std::cout << "[Lab Anchors] Loading ref and target sequences..." << std::endl;
  Image2D ref(ref_path);
  std::vector<POI2D> pois = buildGrid(ref, 7, 1);
  std::cout << "  ref=" << ref.width << "x" << ref.height << ", pois=" << pois.size() << std::endl;

  auto entries60 = readTarList(list60_path);
  std::vector<Image2D> tars60;
  std::vector<std::string> names60;
  tars60.reserve(entries60.size());
  names60.reserve(entries60.size());
  for (const auto& e : entries60) { tars60.emplace_back(e.tar_path); names60.push_back(e.bin_name); }

  auto entries800 = readTarList(list800_path);
  std::vector<Image2D> tars800;
  std::vector<std::string> names800;
  tars800.reserve(entries800.size());
  names800.reserve(entries800.size());
  for (const auto& e : entries800) { tars800.emplace_back(e.tar_path); names800.push_back(e.bin_name); }

  const std::filesystem::path root(out_root);

  DeviceSequenceOptions base;
  base.subset_radius_x = 7;
  base.subset_radius_y = 7;
  base.conv_criterion = 0.001f;
  base.max_iteration = 10;
  base.device_id = device_id;
  base.kernel_mode = ICGN2D1IterationKernelMode::Warp;
  base.skip_fftcc = true;
  base.enable_poi_fallback = true;
  base.enable_poi_fallback_backoff = false;

  {
    DeviceSequenceRunner warm(ref, pois, base);
    void* wb = DeviceSequenceRunner::allocPinnedBytes(pois.size() * 36);
    warm.stepFrame(tars60[0], true, 1.0f, DevicePackFormat::Raw36, wb, pois.size() * 36);
    DeviceSequenceRunner::freePinnedBytes(wb);
  }

  runLabCase("a60_default", ref, tars60, names60, pois, base, root / "a60_default", true, true);

  DeviceSequenceOptions nofb = base;
  nofb.enable_poi_fallback = false;
  runLabCase("a60_nofb", ref, tars60, names60, pois, nofb, root / "a60_nofb", true);

  DeviceSequenceOptions leg = base;
  leg.kernel_mode = ICGN2D1IterationKernelMode::Legacy;
  runLabCase("a60_legacy", ref, tars60, names60, pois, leg, root / "a60_legacy", true);

  std::vector<std::vector<Raw36Host>> dl_off, dl_on;
  runLabCase("a800_default", ref, tars800, names800, pois, base, root / "a800_default", true, false, &dl_off);
  runLabCase("a800_legacy", ref, tars800, names800, pois, leg, root / "a800_legacy", true);

  DeviceSequenceOptions bo = base;
  bo.enable_poi_fallback_backoff = true;
  bo.backoff_grace_frames = 3;
  bo.backoff_max_gap = 16;
  runLabCase("a800_backoff", ref, tars800, names800, pois, bo, root / "a800_backoff", false, false, &dl_on);

  require(dl_off.size() == dl_on.size(), "dualline frame count mismatch");
  size_t dl_mismatches = 0;
  for (size_t fi = 0; fi < dl_off.size(); ++fi)
  {
    require(dl_off[fi].size() == dl_on[fi].size(), "dualline row count mismatch");
    for (size_t k = 0; k < dl_off[fi].size(); ++k)
    {
      if (std::memcmp(&dl_off[fi][k], &dl_on[fi][k], sizeof(Raw36Host)) != 0)
      {
        if (dl_mismatches < 5)
        {
          std::cerr << "  dualline diff f=" << fi << " (" << dl_off[fi][k].x << "," << dl_off[fi][k].y
                    << ") off_zncc=" << dl_off[fi][k].zncc << " on_zncc=" << dl_on[fi][k].zncc << std::endl;
        }
        ++dl_mismatches;
      }
    }
  }
  std::cout << "  [a800_backoff dual-line COD check] rows_per_frame="
            << (dl_off.empty() ? 0 : dl_off[0].size())
            << " total_records=" << (dl_off.size() * (dl_off.empty() ? 0 : dl_off[0].size()))
            << " byte_mismatches=" << dl_mismatches << std::endl;
}

} // namespace

int main(int argc, char** argv)
{
  try
  {
    if (argc >= 2 && std::string(argv[1]) == "--lab-anchors")
    {
      require(argc >= 6, "Usage: --lab-anchors <ref> <tar60> <tar800> <out_root> [gpu_device]");
      const int dev = (argc >= 7) ? std::atoi(argv[6]) : 0;
      runLabAnchors(argv[2], argv[3], argv[4], argv[5], dev);
      return 0;
    }

    const int dev = (argc >= 2) ? std::atoi(argv[1]) : 0;
    testBorrowedTarAndDeviceSeeds(dev);
    runParityCase("warp-s15", dev, 7, 4, ICGN2D1IterationKernelMode::Warp, false);
    runParityCase("warp-s15-temporal", dev, 7, 4, ICGN2D1IterationKernelMode::Warp, true);
    runParityCase("legacy-s15", dev, 7, 4, ICGN2D1IterationKernelMode::Legacy, false);
    runParityCase("warp-s41-smemcache", dev, 20, 8, ICGN2D1IterationKernelMode::Warp, false);
    testBackoffSchedule(dev);
    std::cout << "ALL DEVICE SEQUENCE PROBE TESTS PASSED" << std::endl;
    return 0;
  }
  catch (const std::exception& ex)
  {
    std::cerr << "ERROR: " << ex.what() << std::endl;
    return 1;
  }
}
