/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "oc_icgn.h"
#include "oc_image.h"
#include "oc_poi.h"

#ifdef OPENCORR_HAS_FFTW
#include "fftcc2d_rect_cpu.h"
#endif

#ifdef OPENCORR_GPU_MVP_USE_CUDA
#include <cuda_runtime.h>
#include "device_sequence_loop.h"
#include "fftcc2d_cuda.h"
#include "icgn2d1_cuda_mvp.h"
#endif

namespace
{

using opencorr::Image2D;
using opencorr::POI2D;

void check(bool cond, const std::string& msg)
{
  if (!cond)
  {
    throw std::runtime_error("CHECK FAILED: " + msg);
  }
}

// Smooth band-limited multi-frequency speckle field evaluable at arbitrary subpixel (x, y).
float evalSpeckle(double x, double y)
{
  // 8 incommensurate spatial frequencies with period ~4..25 px (rich texture, well-sampled for bicubic spline)
  static const double kx[8] = {0.31, -0.47, 0.73, -0.89, 0.53, -0.29, 1.07, -0.61};
  static const double ky[8] = {0.43,  0.37, -0.59, -0.41, 0.83, -0.97, 0.23,  0.71};
  static const double ph[8] = {0.1,   1.3,   2.7,   0.9,  4.1,   5.2,  3.4,   2.1};
  static const double amp[8] = {18.0, 16.0, 14.0, 13.0, 12.0, 11.0, 9.0, 10.0};
  double v = 128.0;
  for (int i = 0; i < 8; ++i)
  {
    v += amp[i] * std::sin(kx[i] * x + ky[i] * y + ph[i]);
  }
  return static_cast<float>(std::clamp(v, 5.0, 250.0));
}

Image2D makeShiftedSpeckle(int width, int height, double dx, double dy,
                           float noise_sigma = 0.0f, uint32_t seed = 42u,
                           bool add_zero_patch = false)
{
  Image2D img(width, height);
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, noise_sigma);
  for (int r = 0; r < height; ++r)
  {
    for (int c = 0; c < width; ++c)
    {
      float v = evalSpeckle(static_cast<double>(c) - dx, static_cast<double>(r) - dy);
      if (noise_sigma > 0.0f)
      {
        v = std::clamp(v + dist(rng), 0.0f, 255.0f);
      }
      if (add_zero_patch && r >= 20 && r < 55 && c >= 20 && c < 55)
      {
        v = 100.0f;
      }
      img.eg_mat(r, c) = v;
    }
  }
  return img;
}

std::vector<POI2D> makeGridPois(int x0, int x1, int y0, int y1, int step)
{
  std::vector<POI2D> pois;
  for (int y = y0; y <= y1; y += step)
  {
    for (int x = x0; x <= x1; x += step)
    {
      pois.emplace_back(x, y);
    }
  }
  return pois;
}

#ifdef OPENCORR_GPU_MVP_USE_CUDA

double medianOf(std::vector<double> vals)
{
  check(!vals.empty(), "medianOf empty");
  std::sort(vals.begin(), vals.end());
  const size_t n = vals.size();
  return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

struct RawPack44Host
{
  float u, v, ux, uy, vx, vy, zncc;
  float sigma_u, sigma_v, sigma_uy, cov_u_uy;
};
static_assert(sizeof(RawPack44Host) == 44, "RawPack44Host must be 44 bytes");

void testOnTheFlyAccuracyAndVram(int device_id)
{
  using opencorr::CudaInterpMode;
  using opencorr::ICGN2D1CudaMvp;
  using opencorr::ICGN2D1IterationKernelMode;

  const int W = 256, H = 256;
  const double dx = 2.37, dy = -1.63;
  Image2D ref = makeShiftedSpeckle(W, H, 0.0, 0.0, 0.0f, 101u, /*add_zero_patch=*/true);
  Image2D tar = makeShiftedSpeckle(W, H, dx, dy, 0.0f, 102u, /*add_zero_patch=*/true);

  for (int radius : {7, 20})
  {
    std::vector<POI2D> base_pois = makeGridPois(65, 195, 65, 195, 16);
    // Add one zero-texture POI (in flat patch) and one near-border OOB POI
    base_pois.emplace_back(36, 36);
    base_pois.emplace_back(radius + 1, radius + 1);
    for (auto& p : base_pois)
    {
      p.deformation.u = 2.0f;
      p.deformation.v = -2.0f;
    }

    for (auto kmode : {ICGN2D1IterationKernelMode::Warp, ICGN2D1IterationKernelMode::Legacy})
    {
      auto run_mode = [&](CudaInterpMode imode) {
        std::vector<POI2D> q = base_pois;
        ICGN2D1CudaMvp icgn(radius, radius, 0.001f, 30, device_id, false);
        icgn.setIterationKernelMode(kmode);
        icgn.setInterpMode(imode);
        icgn.setRefImage(ref);
        icgn.prepareRef(q);
        icgn.setTarImage(tar);
        icgn.prepareTar();
        icgn.compute(q);
        return q;
      };

      const auto q_lut = run_mode(CudaInterpMode::Lut);
      const auto q_otf = run_mode(CudaInterpMode::OnTheFly);
      const auto q_auto = run_mode(CudaInterpMode::Auto);

      double max_du = 0.0, max_dv = 0.0;
      int valid_cnt = 0;
      for (size_t i = 0; i < q_lut.size(); ++i)
      {
        // Auto on 256x256 (<= 4 Mpx) must be bit-identical to Lut
        check(q_auto[i].deformation.u == q_lut[i].deformation.u &&
              q_auto[i].deformation.v == q_lut[i].deformation.v &&
              q_auto[i].result.zncc == q_lut[i].result.zncc,
              "Auto mode on <=4Mpx must be bit-identical to Lut");

        const bool vl = (q_lut[i].result.zncc >= 0.0f);
        const bool vo = (q_otf[i].result.zncc >= 0.0f);
        check(vl == vo, "Lut vs OnTheFly validity mismatch at radius=" + std::to_string(radius));
        if (!vl)
        {
          check(q_lut[i].result.zncc == q_otf[i].result.zncc,
                "Lut vs OnTheFly negative zncc code mismatch");
          continue;
        }
        ++valid_cnt;
        max_du = std::max(max_du, static_cast<double>(std::fabs(q_lut[i].deformation.u - q_otf[i].deformation.u)));
        max_dv = std::max(max_dv, static_cast<double>(std::fabs(q_lut[i].deformation.v - q_otf[i].deformation.v)));
      }
      check(valid_cnt >= 60, "expected valid POIs in accuracy test");
      check(max_du < 5e-6 && max_dv < 5e-6,
            "Lut vs OnTheFly diff too large: du=" + std::to_string(max_du) + " dv=" + std::to_string(max_dv));
    }
  }

  // Slow-slip 14.85 Mpx frame (11264 x 1318): Auto must switch to OnTheFly and skip 950 MB LUT!
  {
    const int big_w = 11264;
    const int big_h = 1318;
    Image2D big_ref(big_w, big_h);
    Image2D big_tar(big_w, big_h);
    // Fill cheaply with deterministic smooth speckle in a strip around POIs + fast pattern elsewhere
    big_ref.eg_mat.setConstant(128.0f);
    big_tar.eg_mat.setConstant(128.0f);
    for (int r = 500; r < 820; ++r)
    {
      for (int c = 5000; c < 6200; ++c)
      {
        big_ref.eg_mat(r, c) = evalSpeckle(static_cast<double>(c), static_cast<double>(r));
        big_tar.eg_mat(r, c) = evalSpeckle(static_cast<double>(c) - 1.45, static_cast<double>(r) + 0.65);
      }
    }
    std::vector<POI2D> big_pois;
    for (int c = 5200; c <= 6000; c += 100)
    {
      POI2D p(c, 660);
      p.deformation.u = 1.0f;
      p.deformation.v = -1.0f;
      big_pois.push_back(p);
    }

    check(cudaSetDevice(device_id) == cudaSuccess, "cudaSetDevice");
    size_t free_before_all = 0, free_before_tar = 0, free_after_tar = 0, total_mem = 0;
    check(cudaMemGetInfo(&free_before_all, &total_mem) == cudaSuccess, "cudaMemGetInfo before");

    ICGN2D1CudaMvp icgn(15, 15, 0.001f, 30, device_id, false);
    icgn.setInterpMode(CudaInterpMode::Auto);
    icgn.setRefImage(big_ref);
    icgn.prepareRef(big_pois);
    check(cudaMemGetInfo(&free_before_tar, &total_mem) == cudaSuccess, "cudaMemGetInfo before tar");
    icgn.setTarImage(big_tar);
    icgn.prepareTar();
    check(cudaMemGetInfo(&free_after_tar, &total_mem) == cudaSuccess, "cudaMemGetInfo after tar");

    const double total_delta_mb = (free_before_all > free_after_tar)
        ? static_cast<double>(free_before_all - free_after_tar) / (1024.0 * 1024.0)
        : 0.0;
    const double tar_delta_mb = (free_before_tar > free_after_tar)
        ? static_cast<double>(free_before_tar - free_after_tar) / (1024.0 * 1024.0)
        : 0.0;
    icgn.compute(big_pois);

    double max_err = 0.0;
    for (const auto& p : big_pois)
    {
      check(p.result.zncc > 0.999f, "14.85Mpx Auto OnTheFly zncc failed");
      max_err = std::max(max_err, static_cast<double>(std::fabs(p.deformation.u - 1.45f)));
      max_err = std::max(max_err, static_cast<double>(std::fabs(p.deformation.v + 0.65f)));
    }
    // 64 B/px LUT alone would add ~906 MiB in prepareTar; OnTheFly adds only ~57 MiB (d_tar)
    check(tar_delta_mb < 100.0, "14.85Mpx Auto prepareTar VRAM delta too high (LUT allocated?): " + std::to_string(tar_delta_mb) + " MiB");
    check(total_delta_mb < 320.0, "14.85Mpx Auto total VRAM delta too high: " + std::to_string(total_delta_mb) + " MiB");
    check(max_err < 1e-2, "14.85Mpx Auto subpixel error too large: " + std::to_string(max_err));
    std::cout << "[PASS] OnTheFly accuracy (<5e-6 vs LUT) + 14.85Mpx Auto prepareTar VRAM="
              << tar_delta_mb << " MiB (total=" << total_delta_mb
              << " MiB, saved ~906 MiB LUT), max_err=" << max_err << " px\n";
  }
}

void testUncertaintyRawPack44AndDeviceZeroCopy(int device_id)
{
  using opencorr::CudaInterpMode;
  using opencorr::DevicePackFormat;
  using opencorr::DeviceSequenceOptions;
  using opencorr::DeviceSequenceRunner;
  using opencorr::ICGN2D1CudaMvp;

  const int W = 256, H = 256;
  const double dx = 1.85, dy = -1.25;
  Image2D ref = makeShiftedSpeckle(W, H, 0.0, 0.0, 0.0f, 201u, /*add_zero_patch=*/true);
  Image2D tar_lo = makeShiftedSpeckle(W, H, dx, dy, 2.0f, 202u, /*add_zero_patch=*/true);
  Image2D tar_hi = makeShiftedSpeckle(W, H, dx, dy, 6.0f, 202u, /*add_zero_patch=*/true);

  std::vector<POI2D> pois = makeGridPois(65, 195, 65, 195, 16);
  // Add one zero-texture POI and one OOB POI (shift pushes outside)
  pois.emplace_back(36, 36);
  pois.emplace_back(8, 8);
  const int n = static_cast<int>(pois.size());

  // 1. Compare single-frame ICGN2D1CudaMvp::lastUncertainties() vs DeviceSequenceRunner RawPack44 & RawPack28
  DeviceSequenceOptions opts;
  opts.subset_radius_x = 7;
  opts.subset_radius_y = 7;
  opts.conv_criterion = 0.001f;
  opts.max_iteration = 30;
  opts.device_id = device_id;
  opts.skip_fftcc = true;
  opts.enable_poi_fallback = true;
  opts.enable_uncertainty = true;
  opts.interp_mode = CudaInterpMode::OnTheFly;

  DeviceSequenceRunner runner44(ref, pois, opts);
  std::vector<RawPack44Host> pack44(static_cast<size_t>(n));
  const auto step44 = runner44.stepFrame(
      tar_lo, /*force_full_fftcc=*/true, 0.5f, DevicePackFormat::RawPack44,
      pack44.data(), pack44.size() * sizeof(RawPack44Host));
  check(step44.output_bytes == static_cast<size_t>(n) * 44u, "RawPack44 output_bytes");

  DeviceSequenceOptions opts28 = opts;
  opts28.enable_uncertainty = false;
  DeviceSequenceRunner runner28(ref, pois, opts28);
  std::vector<float> pack28(static_cast<size_t>(n) * 7u);
  runner28.stepFrame(tar_lo, true, 0.5f, DevicePackFormat::RawPack28,
                     pack28.data(), pack28.size() * sizeof(float));

  // Single-frame ICGN with exact same initial guesses (from FFTCC)
  opencorr::FFTCC2DCuda fft(7, 7, device_id);
  fft.setRefImage(ref);
  fft.prepareRef(pois);
  fft.setTarImage(tar_lo);
  fft.prepareTar();
  std::vector<POI2D> q_single = pois;
  fft.compute(q_single);

  ICGN2D1CudaMvp icgn_single(7, 7, 0.001f, 30, device_id, false);
  icgn_single.setInterpMode(CudaInterpMode::OnTheFly);
  icgn_single.setUncertaintyEnabled(true);
  icgn_single.setRefImage(ref);
  icgn_single.prepareRef(q_single);
  icgn_single.setTarImage(tar_lo);
  icgn_single.prepareTar();
  icgn_single.compute(q_single);
  const auto& u_single = icgn_single.lastUncertainties();
  check(u_single.size() == static_cast<size_t>(n), "lastUncertainties size");

  std::vector<double> sig_u_lo, sig_v_lo, sig_uy_lo;
  int invalid_seen = 0;
  for (int i = 0; i < n; ++i)
  {
    // First 28 bytes of RawPack44 must be bit-identical to RawPack28
    check(std::memcmp(&pack44[i], &pack28[static_cast<size_t>(i) * 7u], 28) == 0,
          "RawPack44 bytes [0..27] must match RawPack28 bit-for-bit");

    const bool valid = std::isfinite(pack44[i].zncc) && pack44[i].zncc >= 0.0f;
    if (valid)
    {
      check(pack44[i].sigma_u == u_single[i].sigma_u &&
            pack44[i].sigma_v == u_single[i].sigma_v &&
            pack44[i].sigma_uy == u_single[i].sigma_uy &&
            pack44[i].cov_u_uy == u_single[i].cov_u_uy,
            "RawPack44 uncertainty must match ICGN2D1CudaMvp::lastUncertainties() bit-for-bit");
      check(pack44[i].sigma_u > 0.0f && std::isfinite(pack44[i].sigma_u), "sigma_u positive finite");
      check(pack44[i].sigma_v > 0.0f && std::isfinite(pack44[i].sigma_v), "sigma_v positive finite");
      check(pack44[i].sigma_uy > 0.0f && std::isfinite(pack44[i].sigma_uy), "sigma_uy positive finite");
      check(std::isfinite(pack44[i].cov_u_uy), "cov_u_uy finite");
      // Propagated fill-boundary variance for dy = +/-8 must be non-negative (PSD 2x2 covariance)
      for (double d : {-8.0, 8.0})
      {
        const double var_fb = static_cast<double>(pack44[i].sigma_u) * pack44[i].sigma_u
                            + 2.0 * d * pack44[i].cov_u_uy
                            + d * d * static_cast<double>(pack44[i].sigma_uy) * pack44[i].sigma_uy;
        check(var_fb >= -1e-12, "propagated variance must be >= 0");
      }
      sig_u_lo.push_back(pack44[i].sigma_u);
      sig_v_lo.push_back(pack44[i].sigma_v);
      sig_uy_lo.push_back(pack44[i].sigma_uy);
    }
    else
    {
      ++invalid_seen;
      check(std::isnan(pack44[i].sigma_u) && std::isnan(pack44[i].sigma_v) &&
            std::isnan(pack44[i].sigma_uy) && std::isnan(pack44[i].cov_u_uy),
            "invalid POI uncertainty must be NaN in RawPack44");
      check(std::isnan(u_single[i].sigma_u) && std::isnan(u_single[i].sigma_v) &&
            std::isnan(u_single[i].sigma_uy) && std::isnan(u_single[i].cov_u_uy),
            "invalid POI uncertainty must be NaN in lastUncertainties");
    }
  }
  check(invalid_seen >= 1, "expected at least 1 invalid POI to test NaN uncertainty");

  // 2. Noise scaling test: 6.0 / 2.0 = 3.0x
  std::vector<RawPack44Host> pack44_hi(static_cast<size_t>(n));
  runner44.stepFrame(tar_hi, true, 0.5f, DevicePackFormat::RawPack44,
                     pack44_hi.data(), pack44_hi.size() * sizeof(RawPack44Host));
  std::vector<double> sig_u_hi, sig_v_hi, sig_uy_hi;
  for (int i = 0; i < n; ++i)
  {
    if (std::isfinite(pack44_hi[i].zncc) && pack44_hi[i].zncc >= 0.0f)
    {
      sig_u_hi.push_back(pack44_hi[i].sigma_u);
      sig_v_hi.push_back(pack44_hi[i].sigma_v);
      sig_uy_hi.push_back(pack44_hi[i].sigma_uy);
    }
  }
  const double ratio_u = medianOf(sig_u_hi) / medianOf(sig_u_lo);
  const double ratio_v = medianOf(sig_v_hi) / medianOf(sig_v_lo);
  const double ratio_uy = medianOf(sig_uy_hi) / medianOf(sig_uy_lo);
  check(ratio_u > 2.6 && ratio_u < 3.4, "sigma_u 3x noise scaling out of range: " + std::to_string(ratio_u));
  check(ratio_v > 2.6 && ratio_v < 3.4, "sigma_v 3x noise scaling out of range: " + std::to_string(ratio_v));
  check(ratio_uy > 2.6 && ratio_uy < 3.4, "sigma_uy 3x noise scaling out of range: " + std::to_string(ratio_uy));

  // 3. stepFrameDevice + device-only (dst_bytes == nullptr) bit-for-bit check
  {
    check(cudaSetDevice(device_id) == cudaSuccess, "cudaSetDevice");
    std::vector<float> h_row_major(static_cast<size_t>(W) * H);
    for (int r = 0; r < H; ++r)
    {
      for (int c = 0; c < W; ++c)
      {
        h_row_major[static_cast<size_t>(r) * W + c] = tar_lo.eg_mat(r, c);
      }
    }
    float* d_tar = nullptr;
    check(cudaMalloc(&d_tar, h_row_major.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_tar");
    check(cudaMemcpy(d_tar, h_row_major.data(), h_row_major.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "cudaMemcpy d_tar");

    DeviceSequenceRunner runner_dev(ref, pois, opts);
    check(runner_dev.deviceId() == device_id, "runner.deviceId()");
    const auto dev_res = runner_dev.stepFrameDevice(
        d_tar, W, H, /*force_full_fftcc=*/true, 0.5f,
        DevicePackFormat::RawPack44, /*dst_bytes=*/nullptr, 0);
    check(dev_res.output_bytes == static_cast<size_t>(n) * 44u, "stepFrameDevice output_bytes");
    const float* d_packed = runner_dev.lastPackedDeviceFloats();
    check(d_packed != nullptr, "lastPackedDeviceFloats non-null");

    std::vector<RawPack44Host> from_dev(static_cast<size_t>(n));
    check(cudaMemcpy(from_dev.data(), d_packed, from_dev.size() * sizeof(RawPack44Host), cudaMemcpyDeviceToHost) == cudaSuccess,
          "D2H lastPackedDeviceFloats");
    check(std::memcmp(from_dev.data(), pack44.data(), pack44.size() * sizeof(RawPack44Host)) == 0,
          "stepFrameDevice(dst=nullptr) must match host stepFrame bit-for-bit");

    // Also test RawPack28 device-only
    runner_dev.stepFrameDevice(d_tar, W, H, true, 0.5f, DevicePackFormat::RawPack28, nullptr, 0);
    std::vector<float> from_dev28(static_cast<size_t>(n) * 7u);
    check(cudaMemcpy(from_dev28.data(), runner_dev.lastPackedDeviceFloats(),
                     from_dev28.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "D2H RawPack28");
    check(std::memcmp(from_dev28.data(), pack28.data(), pack28.size() * sizeof(float)) == 0,
          "stepFrameDevice RawPack28 device-only must match host stepFrame bit-for-bit");
    cudaFree(d_tar);
  }

  // 4. Fallback uncertainty merge check (both whole-frame fallback & POI-level fallback)
  // Shift (5.4, -3.3) exceeds ICGN temporal basin from (0.5, 0.2) yet stays within r=7 FFTCC range (+/-7 px).
  {
    Image2D tar_f0 = makeShiftedSpeckle(W, H, 0.5, 0.2, 2.0f, 301u);
    Image2D tar_jump = makeShiftedSpeckle(W, H, 3.6, -2.4, 2.0f, 302u);
    std::vector<POI2D> interior = makeGridPois(65, 190, 65, 190, 20);
    const int m = static_cast<int>(interior.size());

    for (bool test_whole_frame : {true, false})
    {
      const float fb_thr = test_whole_frame ? 0.05f : 1.01f;
      DeviceSequenceRunner r_fb(ref, interior, opts);
      std::vector<RawPack44Host> tmp(static_cast<size_t>(m));
      r_fb.stepFrame(tar_f0, true, fb_thr, DevicePackFormat::RawPack44, tmp.data(), tmp.size() * sizeof(RawPack44Host));
      const auto fb_res = r_fb.stepFrame(
          tar_jump, /*force_full_fftcc=*/false, fb_thr,
          DevicePackFormat::RawPack44, tmp.data(), tmp.size() * sizeof(RawPack44Host));
      if (test_whole_frame)
      {
        check(fb_res.summary.used_frame_fallback == 1u, "expected whole-frame fallback on 5.4px jump");
      }
      else
      {
        check(fb_res.summary.used_poi_fallback == 1u, "expected POI-level fallback on 5.4px jump");
      }
      for (int i = 0; i < m; ++i)
      {
        check(tmp[i].zncc > 0.95f, "fallback recovered zncc (got=" + std::to_string(tmp[i].zncc) + " u=" + std::to_string(tmp[i].u) + " v=" + std::to_string(tmp[i].v) + " wf=" + std::to_string(test_whole_frame) + " i=" + std::to_string(i) + ")");
        check(tmp[i].sigma_u > 0.0f && std::isfinite(tmp[i].sigma_u) &&
              tmp[i].sigma_v > 0.0f && std::isfinite(tmp[i].sigma_v) &&
              tmp[i].sigma_uy > 0.0f && std::isfinite(tmp[i].sigma_uy) &&
              std::isfinite(tmp[i].cov_u_uy),
              "fallback merged uncertainty must be finite and positive");
      }
    }
  }

  std::cout << "[PASS] Uncertainty + RawPack44 + stepFrameDevice(device-only) + fallback merge "
            << "(3x noise ratios: u=" << ratio_u << ", v=" << ratio_v << ", uy=" << ratio_uy << ")\n";
}

#endif // OPENCORR_GPU_MVP_USE_CUDA

void testRectangularSubsets(int device_id)
{
  (void)device_id;
  const int W = 256, H = 256;
  Image2D ref = makeShiftedSpeckle(W, H, 0.0, 0.0, 0.0f, 401u);
  std::vector<POI2D> pois = makeGridPois(65, 190, 65, 190, 25);

  struct Shape { int rx; int ry; double dx; double dy; const char* tag; };
  const Shape shapes[] = {
    {15, 5,  2.35, -1.15, "wide 31x11"},
    {5, 15, -1.15,  2.35, "tall 11x31"},
    {7,  7,  2.35, -1.15, "square 15x15"}
  };

  for (const auto& s : shapes)
  {
    const double dx = s.dx;
    const double dy = s.dy;
    Image2D tar = makeShiftedSpeckle(W, H, dx, dy, 0.0f, 402u);
#ifdef OPENCORR_HAS_FFTW
    std::vector<POI2D> q_cpu_fft = pois;
    opencorr::FFTCC2DRectCpu fft_cpu(s.rx, s.ry, 4);
    fft_cpu.setRefImage(ref);
    fft_cpu.prepareRef(q_cpu_fft);
    fft_cpu.setTarImage(tar);
    fft_cpu.prepareTar();
    fft_cpu.compute(q_cpu_fft);

    for (const auto& p : q_cpu_fft)
    {
      check(std::fabs(p.deformation.u - static_cast<float>(dx)) <= 1.5f && std::fabs(p.deformation.v - static_cast<float>(dy)) <= 1.5f,
            std::string("CPU FFTCC2DRectCpu integer shift mismatch for ") + s.tag + " got=(" + std::to_string(p.deformation.u) + "," + std::to_string(p.deformation.v) + ")");
    }

    std::vector<POI2D> q_cpu_icgn = q_cpu_fft;
    opencorr::ICGN2D1 icgn_cpu(s.rx, s.ry, 0.001f, 30, 4);
    icgn_cpu.setImages(ref, tar);
    icgn_cpu.prepare();
    icgn_cpu.compute(q_cpu_icgn);
#endif

#ifdef OPENCORR_GPU_MVP_USE_CUDA
    std::vector<POI2D> q_gpu_fft = pois;
    opencorr::FFTCC2DCuda fft_gpu(s.rx, s.ry, device_id);
    fft_gpu.setRefImage(ref);
    fft_gpu.prepareRef(q_gpu_fft);
    fft_gpu.setTarImage(tar);
    fft_gpu.prepareTar();
    fft_gpu.compute(q_gpu_fft);

    for (size_t i = 0; i < q_gpu_fft.size(); ++i)
    {
      check(std::fabs(q_gpu_fft[i].deformation.u - static_cast<float>(dx)) <= 1.5f &&
            std::fabs(q_gpu_fft[i].deformation.v - static_cast<float>(dy)) <= 1.5f,
            std::string("GPU FFTCC2DCuda integer shift mismatch for ") + s.tag + " got=(" + std::to_string(q_gpu_fft[i].deformation.u) + "," + std::to_string(q_gpu_fft[i].deformation.v) + ")");
#ifdef OPENCORR_HAS_FFTW
      check(q_gpu_fft[i].deformation.u == q_cpu_fft[i].deformation.u &&
            q_gpu_fft[i].deformation.v == q_cpu_fft[i].deformation.v,
            std::string("FFTCC CPU vs GPU mismatch for ") + s.tag);
#endif
    }

    std::vector<POI2D> q_gpu_lut = q_gpu_fft;
    std::vector<POI2D> q_gpu_otf = q_gpu_fft;
    opencorr::ICGN2D1CudaMvp icgn_gpu(s.rx, s.ry, 0.001f, 30, device_id, false);
    icgn_gpu.setInterpMode(opencorr::CudaInterpMode::Lut);
    icgn_gpu.setRefImage(ref);
    icgn_gpu.prepareRef(q_gpu_lut);
    icgn_gpu.setTarImage(tar);
    icgn_gpu.prepareTar();
    icgn_gpu.compute(q_gpu_lut);

    icgn_gpu.setInterpMode(opencorr::CudaInterpMode::OnTheFly);
    icgn_gpu.prepareTar();
    icgn_gpu.compute(q_gpu_otf);

    double sq_err = 0.0;
    double max_otf = 0.0;
    for (size_t i = 0; i < q_gpu_lut.size(); ++i)
    {
      check(q_gpu_lut[i].result.zncc > 0.999f, std::string("GPU ICGN zncc failed for ") + s.tag);
      max_otf = std::max(max_otf, static_cast<double>(std::fabs(q_gpu_lut[i].deformation.u - q_gpu_otf[i].deformation.u)));
      max_otf = std::max(max_otf, static_cast<double>(std::fabs(q_gpu_lut[i].deformation.v - q_gpu_otf[i].deformation.v)));
#ifdef OPENCORR_HAS_FFTW
      const double du = q_gpu_lut[i].deformation.u - q_cpu_icgn[i].deformation.u;
      const double dv = q_gpu_lut[i].deformation.v - q_cpu_icgn[i].deformation.v;
      sq_err += du * du + dv * dv;
#endif
    }
    check(max_otf < 5e-6, std::string("Rect Lut vs OnTheFly mismatch for ") + s.tag);
#ifdef OPENCORR_HAS_FFTW
    const double rms = std::sqrt(sq_err / (2.0 * static_cast<double>(q_gpu_lut.size())));
    check(rms < 1e-5, std::string("Rect CPU-GPU RMS too large for ") + s.tag + ": " + std::to_string(rms));
    std::cout << "[PASS] Rectangular " << s.tag << " CPU-GPU parity RMS=" << rms
              << " px, Lut vs OnTheFly max=" << max_otf << " px\n";
#else
    std::cout << "[PASS] Rectangular " << s.tag << " GPU FFTCC+ICGN Lut vs OnTheFly max="
              << max_otf << " px\n";
#endif
#endif // OPENCORR_GPU_MVP_USE_CUDA
  }

#ifdef OPENCORR_GPU_MVP_USE_CUDA
  // Verify DeviceSequenceRunner end-to-end with 31x11 + RawPack44 + noise reduction vs 11x11
  {
    Image2D tar_noisy = makeShiftedSpeckle(W, H, 1.25, -0.45, 5.0f, 505u);
    std::vector<POI2D> grid = makeGridPois(60, 195, 60, 195, 10);

    auto measure_rmse = [&](int rx, int ry) {
      opencorr::DeviceSequenceOptions o;
      o.subset_radius_x = rx;
      o.subset_radius_y = ry;
      o.conv_criterion = 0.001f;
      o.max_iteration = 30;
      o.device_id = device_id;
      o.enable_uncertainty = true;
      o.interp_mode = opencorr::CudaInterpMode::OnTheFly;
      opencorr::DeviceSequenceRunner runner(ref, grid, o);
      std::vector<RawPack44Host> out(grid.size());
      runner.stepFrame(tar_noisy, true, 0.5f, opencorr::DevicePackFormat::RawPack44,
                       out.data(), out.size() * sizeof(RawPack44Host));
      double sse = 0.0;
      for (const auto& r : out)
      {
        check(r.zncc > 0.9f && std::isfinite(r.sigma_u) && r.sigma_u > 0.0f,
              "rect runner valid output");
        const double eu = r.u - 1.25;
        sse += eu * eu;
      }
      return std::sqrt(sse / static_cast<double>(out.size()));
    };

    const double rmse_11x11 = measure_rmse(5, 5);
    const double rmse_31x11 = measure_rmse(15, 5);
    const double gain = rmse_11x11 / rmse_31x11;
    check(gain > 1.35, "expected 31x11 noise reduction > 1.35x over 11x11, got " + std::to_string(gain));
    std::cout << "[PASS] Rectangular 31x11 vs 11x11 strike-slip u RMSE: "
              << rmse_31x11 << " vs " << rmse_11x11 << " px (" << gain << "x reduction)\n";
  }
#endif
}

} // namespace

int main(int argc, char** argv)
{
  int device_id = 0;
  for (int i = 1; i < argc; ++i)
  {
    if (std::string(argv[i]) == "--device" && i + 1 < argc)
    {
      device_id = std::stoi(argv[++i]);
    }
  }

  try
  {
#ifdef OPENCORR_GPU_MVP_USE_CUDA
    testOnTheFlyAccuracyAndVram(device_id);
    testUncertaintyRawPack44AndDeviceZeroCopy(device_id);
#endif
    testRectangularSubsets(device_id);
    std::cout << "ALL M3 PROBE CHECKS PASSED\n";
    return 0;
  }
  catch (const std::exception& e)
  {
    std::cerr << "M3 PROBE FAILED: " << e.what() << "\n";
    return 1;
  }
}
