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
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef OPENCORR_GPU_MVP_USE_CUDA
#include <cuda_runtime.h>
#endif

#include "icgn2d2_cuda.h"
#include "oc_icgn.h"
#include "oc_image.h"
#include "oc_poi.h"

namespace
{

constexpr double kPi = 3.14159265358979323846;

struct AnalyticSpeckle
{
  struct Blob
  {
    double x;
    double y;
    double amp;
  };
  static constexpr double kSigma = 1.5;
  static constexpr double kInv2Sigma2 = 1.0 / (2.0 * kSigma * kSigma);
  static constexpr int kCellSize = 8;
  static constexpr int kPad = 16;
  int nx = 0;
  int ny = 0;
  std::vector<std::vector<Blob>> cells;

  explicit AnalyticSpeckle(uint32_t seed, int max_w = 560, int max_h = 300)
  {
    nx = (max_w + 2 * kPad + kCellSize - 1) / kCellSize;
    ny = (max_h + 2 * kPad + kCellSize - 1) / kCellSize;
    cells.resize(static_cast<size_t>(nx) * static_cast<size_t>(ny));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> ux(-kPad, max_w + kPad);
    std::uniform_real_distribution<double> uy(-kPad, max_h + kPad);
    std::uniform_real_distribution<double> ua(0.6, 1.0);
    const int count = static_cast<int>(
        std::round(0.10 * static_cast<double>(max_w + 2 * kPad) *
                   static_cast<double>(max_h + 2 * kPad)));
    for (int i = 0; i < count; ++i)
    {
      const double x = ux(rng);
      const double y = uy(rng);
      const double sgn = (i & 1) ? 1.0 : -1.0;
      const int cx = std::clamp(static_cast<int>(std::floor((x + kPad) / kCellSize)), 0, nx - 1);
      const int cy = std::clamp(static_cast<int>(std::floor((y + kPad) / kCellSize)), 0, ny - 1);
      cells[static_cast<size_t>(cy) * static_cast<size_t>(nx) + static_cast<size_t>(cx)].push_back(
          {x, y, sgn * ua(rng)});
    }
  }

  float eval(double x, double y) const
  {
    const int cx = static_cast<int>(std::floor((x + kPad) / kCellSize));
    const int cy = static_cast<int>(std::floor((y + kPad) / kCellSize));
    double sum = 0.0;
    for (int gy = std::max(0, cy - 1); gy <= std::min(ny - 1, cy + 1); ++gy)
    {
      for (int gx = std::max(0, cx - 1); gx <= std::min(nx - 1, cx + 1); ++gx)
      {
        const auto& bucket =
            cells[static_cast<size_t>(gy) * static_cast<size_t>(nx) + static_cast<size_t>(gx)];
        for (const auto& b : bucket)
        {
          const double dx = x - b.x;
          const double dy = y - b.y;
          const double r2 = dx * dx + dy * dy;
          if (r2 < 56.0)
          {
            sum += b.amp * std::exp(-r2 * kInv2Sigma2);
          }
        }
      }
    }
    return static_cast<float>(128.0 + 28.0 * sum);
  }
};

// Exact quadratic forward displacement field:
//   x_tar = x_ref + u(x_ref, y_ref),  y_tar = y_ref + v(x_ref, y_ref)
// with non-zero 0th, 1st, and 2nd derivatives.
struct QuadraticField
{
  double cx = 0.0;
  double cy = 0.0;
  double u0 = 1.35, ux = 0.018, uy = -0.012, uxx = 1.4e-4, uxy = -1.1e-4, uyy = 1.2e-4;
  double v0 = -0.85, vx = 0.010, vy = 0.015, vxx = -1.3e-4, vxy = 0.9e-4, vyy = -1.5e-4;

  void eval(double x, double y, double& u, double& v) const
  {
    const double dx = x - cx;
    const double dy = y - cy;
    u = u0 + ux * dx + uy * dy + 0.5 * uxx * dx * dx + uxy * dx * dy + 0.5 * uyy * dy * dy;
    v = v0 + vx * dx + vy * dy + 0.5 * vxx * dx * dx + vxy * dx * dy + 0.5 * vyy * dy * dy;
  }

  void evalDerivs(double x, double y, double p[12]) const
  {
    const double dx = x - cx;
    const double dy = y - cy;
    eval(x, y, p[0], p[6]);
    p[1] = ux + uxx * dx + uxy * dy;
    p[2] = uy + uxy * dx + uyy * dy;
    p[3] = uxx;
    p[4] = uxy;
    p[5] = uyy;
    p[7] = vx + vxx * dx + vxy * dy;
    p[8] = vy + vxy * dx + vyy * dy;
    p[9] = vxx;
    p[10] = vxy;
    p[11] = vyy;
  }

  // Invert (x_tar, y_tar) = (x_ref + u(x_ref, y_ref), y_ref + v(x_ref, y_ref)) via Newton.
  void invert(double xt, double yt, double& xr, double& yr) const
  {
    xr = xt;
    yr = yt;
    for (int it = 0; it < 12; ++it)
    {
      double p[12];
      evalDerivs(xr, yr, p);
      const double fx = xr + p[0] - xt;
      const double fy = yr + p[6] - yt;
      if (std::fabs(fx) < 1e-13 && std::fabs(fy) < 1e-13)
      {
        break;
      }
      const double j00 = 1.0 + p[1];
      const double j01 = p[2];
      const double j10 = p[7];
      const double j11 = 1.0 + p[8];
      const double det = j00 * j11 - j01 * j10;
      xr -= (j11 * fx - j01 * fy) / det;
      yr -= (-j10 * fx + j00 * fy) / det;
    }
  }
};

opencorr::Image2D makeImage(int w, int h)
{
  opencorr::Image2D img(w, h);
  img.eg_mat.setZero();
  return img;
}

double wallSec()
{
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct ParitySummary
{
  int total = 0;
  int cpu_valid = 0;
  int gpu_valid = 0;
  int shared_valid = 0;
  double shared_rate = 0.0;
  double rms_du = 0.0;
  double rms_dv = 0.0;
  double max_du = 0.0;
  double max_dv = 0.0;
  double max_d2 = 0.0;
  double gt_rms_u = 0.0;
  double gt_rms_v = 0.0;
  double gt_rms_d2 = 0.0;
  double cpu_sec = 0.0;
  double gpu_sec = 0.0;
};

ParitySummary compareCpuGpuQuadratic(const opencorr::Image2D& ref_img,
                                     const opencorr::Image2D& tar_img,
                                     const QuadraticField& field,
                                     int rx, int ry,
                                     opencorr_gpu::InterpMode mode,
                                     int device_id)
{
  const int w = ref_img.width;
  const int h = ref_img.height;
  const int margin_x = rx + 6;
  const int margin_y = ry + 6;

  std::vector<opencorr::POI2D> base_pois;
  for (int y = margin_y; y <= h - 1 - margin_y; y += 6)
  {
    for (int x = margin_x; x <= w - 1 - margin_x; x += 6)
    {
      opencorr::POI2D poi(x, y);
      double u_gt = 0.0, v_gt = 0.0;
      field.eval(static_cast<double>(x), static_cast<double>(y), u_gt, v_gt);
      // Integer initial guess (mimics FFTCC output)
      poi.deformation.u = std::round(static_cast<float>(u_gt));
      poi.deformation.v = std::round(static_cast<float>(v_gt));
      poi.result.zncc = 0.0f;
      base_pois.push_back(poi);
    }
  }

  auto cpu_pois = base_pois;
  auto gpu_pois = base_pois;

  opencorr::ICGN2D2 cpu_solver(rx, ry, 0.001f, 20, 8);
  cpu_solver.setImages(const_cast<opencorr::Image2D&>(ref_img),
                       const_cast<opencorr::Image2D&>(tar_img));
  cpu_solver.prepare();
  const double tc0 = wallSec();
  cpu_solver.compute(cpu_pois);
  const double tc1 = wallSec();

  opencorr_gpu::ICGN2D2Cuda gpu_solver(rx, ry, 0.001f, 20, device_id);
  gpu_solver.setInterpMode(mode);
  gpu_solver.setImages(ref_img, tar_img);
  gpu_solver.prepareRef(gpu_pois);
  gpu_solver.prepareTar();
  const double tg0 = wallSec();
  gpu_solver.compute(gpu_pois);
  const double tg1 = wallSec();

  ParitySummary s;
  s.total = static_cast<int>(base_pois.size());
  s.cpu_sec = tc1 - tc0;
  s.gpu_sec = tg1 - tg0;

  double sum_du2 = 0.0, sum_dv2 = 0.0;
  double sum_gt_u2 = 0.0, sum_gt_v2 = 0.0, sum_gt_d2 = 0.0;
  for (size_t i = 0; i < base_pois.size(); ++i)
  {
    const bool cv = std::isfinite(cpu_pois[i].result.zncc) && cpu_pois[i].result.zncc >= 0.0f;
    const bool gv = std::isfinite(gpu_pois[i].result.zncc) && gpu_pois[i].result.zncc >= 0.0f;
    if (cv) ++s.cpu_valid;
    if (gv) ++s.gpu_valid;
    if (cv && gv)
    {
      ++s.shared_valid;
      const double du = static_cast<double>(gpu_pois[i].deformation.u) -
                        static_cast<double>(cpu_pois[i].deformation.u);
      const double dv = static_cast<double>(gpu_pois[i].deformation.v) -
                        static_cast<double>(cpu_pois[i].deformation.v);
      sum_du2 += du * du;
      sum_dv2 += dv * dv;
      s.max_du = std::max(s.max_du, std::fabs(du));
      s.max_dv = std::max(s.max_dv, std::fabs(dv));
      for (int k : {3, 4, 5, 9, 10, 11})
      {
        s.max_d2 = std::max(s.max_d2,
                            std::fabs(static_cast<double>(gpu_pois[i].deformation.p[k]) -
                                      static_cast<double>(cpu_pois[i].deformation.p[k])));
      }

      double gt[12];
      field.evalDerivs(base_pois[i].x, base_pois[i].y, gt);
      const double eu = static_cast<double>(gpu_pois[i].deformation.u) - gt[0];
      const double ev = static_cast<double>(gpu_pois[i].deformation.v) - gt[6];
      sum_gt_u2 += eu * eu;
      sum_gt_v2 += ev * ev;
      for (int k : {3, 4, 5, 9, 10, 11})
      {
        const double ed = static_cast<double>(gpu_pois[i].deformation.p[k]) - gt[k];
        sum_gt_d2 += ed * ed;
      }
    }
  }

  const int denom = std::max(1, s.cpu_valid);
  s.shared_rate = static_cast<double>(s.shared_valid) / static_cast<double>(denom);
  if (s.shared_valid > 0)
  {
    s.rms_du = std::sqrt(sum_du2 / s.shared_valid);
    s.rms_dv = std::sqrt(sum_dv2 / s.shared_valid);
    s.gt_rms_u = std::sqrt(sum_gt_u2 / s.shared_valid);
    s.gt_rms_v = std::sqrt(sum_gt_v2 / s.shared_valid);
    s.gt_rms_d2 = std::sqrt(sum_gt_d2 / (s.shared_valid * 6.0));
  }
  return s;
}

void runSinusoidStar1Test(int device_id, bool& all_ok)
{
  std::cout << "\n=== Test 2: High-Frequency Sinusoidal Wave (Star1NoNoise-style, A=0.5 px, s15) ===\n";
  const int w = 320;
  const int h = 160;
  const double amp = 0.5;
  const int rx = 7;
  const int ry = 7;
  AnalyticSpeckle speckle(20261127u);

  opencorr::Image2D ref_img = makeImage(w, h);
  for (int y = 0; y < h; ++y)
  {
    for (int x = 0; x < w; ++x)
    {
      ref_img.eg_mat(y, x) = speckle.eval(static_cast<double>(x), static_cast<double>(y));
    }
  }

  const std::vector<double> periods = {12.0, 16.0, 20.0, 30.0, 50.0, 100.0};
  std::printf("%6s | %10s | %10s | %10s | %10s | %9s | %11s | %11s | %8s\n",
              "T(px)", "ICGN1 RMSE", "ICGN2 RMSE", "Atten1(px)", "Atten2(px)", "AttenGain",
              "CPU-GPU LUT", "CPU-GPU OTF", "Shared%");
  std::printf("-------+------------+------------+------------+------------+-----------+-------------+-------------+---------\n");

  for (double T : periods)
  {
    const double omega = 2.0 * kPi / T;
    opencorr::Image2D tar_img = makeImage(w, h);
    for (int y = 0; y < h; ++y)
    {
      for (int x = 0; x < w; ++x)
      {
        const double yr = static_cast<double>(y) - amp * std::sin(omega * static_cast<double>(x));
        tar_img.eg_mat(y, x) = speckle.eval(static_cast<double>(x), yr);
      }
    }

    std::vector<opencorr::POI2D> base_pois;
    for (int y = ry + 6; y <= h - 1 - (ry + 6); y += 4)
    {
      for (int x = rx + 6; x <= w - 1 - (rx + 6); x += 4)
      {
        opencorr::POI2D poi(x, y);
        poi.deformation.u = 0.0f;
        poi.deformation.v = 0.0f;
        poi.result.zncc = 0.0f;
        base_pois.push_back(poi);
      }
    }

    auto o1_pois = base_pois;
    auto cpu2_pois = base_pois;
    auto gpu2_lut_pois = base_pois;
    auto gpu2_otf_pois = base_pois;

    opencorr::ICGN2D1 cpu1(rx, ry, 0.001f, 20, 8);
    cpu1.setImages(ref_img, tar_img);
    cpu1.prepare();
    cpu1.compute(o1_pois);

    opencorr::ICGN2D2 cpu2(rx, ry, 0.001f, 20, 8);
    cpu2.setImages(ref_img, tar_img);
    cpu2.prepare();
    cpu2.compute(cpu2_pois);

    opencorr_gpu::ICGN2D2Cuda gpu2(rx, ry, 0.001f, 20, device_id);
    gpu2.setImages(ref_img, tar_img);
    gpu2.prepareRef(gpu2_lut_pois);

    gpu2.setInterpMode(opencorr_gpu::InterpMode::Lut);
    gpu2.prepareTar();
    gpu2.compute(gpu2_lut_pois);

    gpu2.setInterpMode(opencorr_gpu::InterpMode::OnTheFly);
    gpu2.prepareTar();
    gpu2.compute(gpu2_otf_pois);

    double err1_sq = 0.0, err2_sq = 0.0;
    double proj1_num = 0.0, proj1_den = 0.0;
    double proj2_num = 0.0, proj2_den = 0.0;
    double diff_lut_sq = 0.0, diff_otf_sq = 0.0;
    int valid1 = 0, valid2_cpu = 0, shared_lut = 0, shared_otf = 0;

    for (size_t i = 0; i < base_pois.size(); ++i)
    {
      const double s = std::sin(omega * static_cast<double>(base_pois[i].x));
      const double v_gt = amp * s;
      if (std::isfinite(o1_pois[i].result.zncc) && o1_pois[i].result.zncc >= 0.0f)
      {
        const double v1 = static_cast<double>(o1_pois[i].deformation.v);
        const double e = v1 - v_gt;
        err1_sq += e * e;
        proj1_num += v1 * s;
        proj1_den += s * s;
        ++valid1;
      }
      const bool cv = std::isfinite(cpu2_pois[i].result.zncc) && cpu2_pois[i].result.zncc >= 0.0f;
      const bool glv = std::isfinite(gpu2_lut_pois[i].result.zncc) && gpu2_lut_pois[i].result.zncc >= 0.0f;
      const bool gov = std::isfinite(gpu2_otf_pois[i].result.zncc) && gpu2_otf_pois[i].result.zncc >= 0.0f;
      if (cv) ++valid2_cpu;
      if (cv && glv)
      {
        const double v2 = static_cast<double>(gpu2_lut_pois[i].deformation.v);
        const double d = v2 - static_cast<double>(cpu2_pois[i].deformation.v);
        diff_lut_sq += d * d;
        const double e2 = v2 - v_gt;
        err2_sq += e2 * e2;
        proj2_num += v2 * s;
        proj2_den += s * s;
        ++shared_lut;
      }
      if (cv && gov)
      {
        const double d = static_cast<double>(gpu2_otf_pois[i].deformation.v) -
                         static_cast<double>(cpu2_pois[i].deformation.v);
        diff_otf_sq += d * d;
        ++shared_otf;
      }
    }

    const double rmse1 = std::sqrt(err1_sq / std::max(1, valid1));
    const double rmse2 = std::sqrt(err2_sq / std::max(1, shared_lut));
    const double a1_hat = proj1_num / std::max(1e-12, proj1_den);
    const double a2_hat = proj2_num / std::max(1e-12, proj2_den);
    const double atten1 = std::fabs(amp - a1_hat);
    const double atten2 = std::fabs(amp - a2_hat);
    const double atten_gain = atten1 / std::max(1e-12, atten2);
    const double rms_lut = std::sqrt(diff_lut_sq / std::max(1, shared_lut));
    const double rms_otf = std::sqrt(diff_otf_sq / std::max(1, shared_otf));
    const double shared_pct = 100.0 * static_cast<double>(std::min(shared_lut, shared_otf)) /
                              static_cast<double>(std::max(1, valid2_cpu));

    std::printf("%6.1f | %10.6f | %10.6f | %10.6f | %10.6f | %8.1fx | %11.3e | %11.3e | %7.3f%%\n",
                T, rmse1, rmse2, atten1, atten2, atten_gain, rms_lut, rms_otf, shared_pct);

    if (shared_pct < 99.9 || rms_lut >= 1e-5 || rms_otf >= 1e-5)
    {
      std::cerr << "FAIL: Sinusoid parity failed at T=" << T << "\n";
      all_ok = false;
    }
    if (T == 30.0 && atten_gain < 10.0)
    {
      std::cerr << "FAIL: Expected >=10x amplitude attenuation reduction at T=30, got "
                << atten_gain << "x\n";
      all_ok = false;
    }
  }
}

void runGuardsAndSequenceTests(int device_id, bool& all_ok)
{
  std::cout << "\n=== Test 3: Safety Guards, Sequence Warm-Start, SecondOrder52 & Auto Threshold ===\n";
  const int w = 128;
  const int h = 128;
  AnalyticSpeckle speckle(4242u);
  opencorr::Image2D ref_img = makeImage(w, h);
  opencorr::Image2D tar_img = makeImage(w, h);

  for (int y = 0; y < h; ++y)
  {
    for (int x = 0; x < w; ++x)
    {
      // Top-left 30x30 block is zero-texture constant in ref.
      if (x < 30 && y < 30)
      {
        ref_img.eg_mat(y, x) = 77.0f;
      }
      else
      {
        ref_img.eg_mat(y, x) = speckle.eval(static_cast<double>(x), static_cast<double>(y));
      }
      // Bottom-right 30x30 block is zero-texture constant in tar.
      if (x >= w - 30 && y >= h - 30)
      {
        tar_img.eg_mat(y, x) = 55.0f;
      }
      else
      {
        tar_img.eg_mat(y, x) = speckle.eval(static_cast<double>(x) - 0.65,
                                            static_cast<double>(y) + 0.40);
      }
    }
  }

  std::vector<opencorr::POI2D> guard_pois;
  // 0: Zero-texture ref subset -> zncc == -3
  guard_pois.emplace_back(15, 15);
  // 1: Valid textured POI with OOB target guess -> zncc == -3
  {
    opencorr::POI2D p(64, 64);
    p.deformation.u = 60.0f;
    guard_pois.push_back(p);
  }
  // 2: Textured ref -> lands in zero-texture tar block -> zncc == -5
  {
    opencorr::POI2D p(112, 112);
    guard_pois.push_back(p);
  }
  // 3: Valid textured POI -> converges to (0.65, -0.40)
  guard_pois.emplace_back(64, 64);

  opencorr_gpu::ICGN2D2Cuda solver(5, 5, 0.001f, 20, device_id);
  solver.setImages(ref_img, tar_img);
  solver.prepareRef(guard_pois);
  solver.prepareTar();
  auto res = guard_pois;
  solver.compute(res);

  #ifdef OPENCORR_GPU_MVP_USE_CUDA
  const bool ref_zero_ok = (res[0].result.zncc == -3.0f);
#else
  const bool ref_zero_ok = (res[0].result.zncc == -5.0f || res[0].result.zncc == -3.0f);
#endif
  const bool guard_ok = ref_zero_ok &&
                        (res[1].result.zncc == -3.0f) &&
                        (res[2].result.zncc == -5.0f) &&
                        (res[3].result.zncc > 0.999f) &&
                        (std::fabs(res[3].deformation.u - 0.65f) < 2e-2f) &&
                        (std::fabs(res[3].deformation.v + 0.40f) < 2e-2f);
  std::cout << "  Guards: ref_zero=" << res[0].result.zncc
            << ", oob=" << res[1].result.zncc
            << ", tar_zero=" << res[2].result.zncc
            << ", valid_zncc=" << res[3].result.zncc
            << " (u=" << res[3].deformation.u << ", v=" << res[3].deformation.v << ") -> "
            << (guard_ok ? "PASS" : "FAIL") << "\n";
  if (!guard_ok) all_ok = false;

  // Test multi-frame stepSequenceFrame + SecondOrder52 packing + setTarDeviceView
  std::vector<opencorr::POI2D> seq_pois;
  for (int y = 40; y <= 84; y += 8)
  {
    for (int x = 40; x <= 84; x += 8)
    {
      seq_pois.emplace_back(x, y);
    }
  }
  opencorr_gpu::ICGN2D2Cuda seq_solver(6, 6, 0.001f, 20, device_id);
  seq_solver.setRefImage(ref_img);
  seq_solver.prepareRef(seq_pois);

  const size_t pack_bytes = seq_pois.size() * opencorr_gpu::kSecondOrder52Bytes;
  auto* pinned = static_cast<float*>(opencorr_gpu::ICGN2D2Cuda::allocPinnedBytes(pack_bytes));

  // Frame 1: shift (0.65, -0.40); Frame 2: shift (1.45, -0.90) warm-started from Frame 1
  opencorr::Image2D tar2 = makeImage(w, h);
  for (int y = 0; y < h; ++y)
  {
    for (int x = 0; x < w; ++x)
    {
      tar2.eg_mat(y, x) = speckle.eval(static_cast<double>(x) - 1.45,
                                       static_cast<double>(y) + 0.90);
    }
  }

  const uint32_t valid1 = seq_solver.stepSequenceFrame(
      &tar_img, nullptr, 0, 0, nullptr, true, pinned, pack_bytes);
  const uint32_t valid2 = seq_solver.stepSequenceFrame(
      &tar2, nullptr, 0, 0, nullptr, true, pinned, pack_bytes);

  const auto* recs = reinterpret_cast<const opencorr_gpu::SecondOrder52Record*>(pinned);
  double max_err_f2 = 0.0;
  for (size_t i = 0; i < seq_pois.size(); ++i)
  {
    max_err_f2 = std::max(max_err_f2, std::fabs(static_cast<double>(recs[i].p[0]) - 1.45));
    max_err_f2 = std::max(max_err_f2, std::fabs(static_cast<double>(recs[i].p[6]) + 0.90));
  }

#ifdef OPENCORR_GPU_MVP_USE_CUDA
  // Verify lastPackedDeviceFloats() matches pinned host copy byte-for-byte
  std::vector<uint8_t> dev_copy(pack_bytes);
  const float* d_packed = seq_solver.lastPackedDeviceFloats();
  bool dev_match = (d_packed != nullptr);
  if (dev_match)
  {
    cudaSetDevice(device_id);
    cudaMemcpy(dev_copy.data(), d_packed, pack_bytes, cudaMemcpyDeviceToHost);
    dev_match = (std::memcmp(dev_copy.data(), pinned, pack_bytes) == 0);
  }

  // Verify setTarDeviceView in OnTheFly mode AND Auto threshold (> 4,194,304 px -> OnTheFly)
  std::vector<float> tar2_row_major(static_cast<size_t>(w) * static_cast<size_t>(h));
  for (int y = 0; y < h; ++y)
  {
    for (int x = 0; x < w; ++x)
    {
      tar2_row_major[static_cast<size_t>(y) * w + x] = tar2.eg_mat(y, x);
    }
  }
  float* d_ext_tar = nullptr;
  cudaMalloc(&d_ext_tar, tar2_row_major.size() * sizeof(float));
  cudaMemcpy(d_ext_tar, tar2_row_major.data(), tar2_row_major.size() * sizeof(float),
             cudaMemcpyHostToDevice);

  // Re-run Frame 1 -> Frame 2 via OnTheFly + device view from clean state to compare apples-to-apples
  seq_solver.resetSequenceState();
  seq_solver.setInterpMode(opencorr_gpu::InterpMode::OnTheFly);
  auto* pinned_dev = static_cast<float*>(opencorr_gpu::ICGN2D2Cuda::allocPinnedBytes(pack_bytes));
  (void)seq_solver.stepSequenceFrame(&tar_img, nullptr, 0, 0, nullptr, true, pinned_dev, pack_bytes);
  const uint32_t valid_dev = seq_solver.stepSequenceFrame(
      nullptr, d_ext_tar, w, h, nullptr, true, pinned_dev, pack_bytes);
  double max_lut_vs_dev_otf = 0.0;
  const auto* recs_dev = reinterpret_cast<const opencorr_gpu::SecondOrder52Record*>(pinned_dev);
  for (size_t i = 0; i < seq_pois.size(); ++i)
  {
    max_lut_vs_dev_otf = std::max(
        max_lut_vs_dev_otf,
        std::fabs(static_cast<double>(recs_dev[i].p[0]) - static_cast<double>(recs[i].p[0])));
    max_lut_vs_dev_otf = std::max(
        max_lut_vs_dev_otf,
        std::fabs(static_cast<double>(recs_dev[i].p[6]) - static_cast<double>(recs[i].p[6])));
  }
  opencorr_gpu::ICGN2D2Cuda::freePinnedBytes(pinned_dev);
  cudaFree(d_ext_tar);

  // Auto threshold check: 2049 x 2048 = 4,196,352 > 4,194,304 -> OnTheFly (no 64 B/px LUT!)
  float* d_big_tar = nullptr;
  const int big_w = 2049;
  const int big_h = 2048;
  cudaMalloc(&d_big_tar, static_cast<size_t>(big_w) * static_cast<size_t>(big_h) * sizeof(float));
  seq_solver.setInterpMode(opencorr_gpu::InterpMode::Auto);
  seq_solver.setTarDeviceView(d_big_tar, big_w, big_h);
  seq_solver.prepareTar();
  const bool auto_big_otf =
      (seq_solver.resolvedInterpMode() == opencorr_gpu::InterpMode::OnTheFly);
  cudaFree(d_big_tar);
#else
  const bool dev_match = true;
  const uint32_t valid_dev = valid2;
  const double max_lut_vs_dev_otf = 0.0;
  const bool auto_big_otf = true;
#endif

  opencorr_gpu::ICGN2D2Cuda::freePinnedBytes(pinned);

  const bool seq_ok = (valid1 == seq_pois.size()) && (valid2 == seq_pois.size()) &&
                      (valid_dev == seq_pois.size()) && (max_err_f2 < 2.5e-2) &&
                      dev_match && (max_lut_vs_dev_otf < 1e-5) && auto_big_otf;
  std::cout << "  Sequence warm-start: valid=" << valid1 << "/" << valid2 << "/" << valid_dev
            << " (of " << seq_pois.size() << "), max_err_f2=" << max_err_f2
            << ", dev_match=" << dev_match
            << ", lut_vs_dev_otf=" << max_lut_vs_dev_otf
            << ", auto_4M_otf=" << auto_big_otf
            << " -> " << (seq_ok ? "PASS" : "FAIL") << "\n";
  if (!seq_ok) all_ok = false;
}

void runSpeedBenchmark(int device_id)
{
  std::cout << "\n=== Test 4: GPU vs CPU Speedup Benchmark (512x256, step=2, s15) ===\n";
  const int w = 512;
  const int h = 256;
  const int rx = 7;
  const int ry = 7;
  AnalyticSpeckle speckle(9991u);
  QuadraticField field;
  field.cx = w * 0.5;
  field.cy = h * 0.5;

  opencorr::Image2D ref_img = makeImage(w, h);
  opencorr::Image2D tar_img = makeImage(w, h);
  for (int y = 0; y < h; ++y)
  {
    for (int x = 0; x < w; ++x)
    {
      ref_img.eg_mat(y, x) = speckle.eval(static_cast<double>(x), static_cast<double>(y));
      double xr = 0.0, yr = 0.0;
      field.invert(static_cast<double>(x), static_cast<double>(y), xr, yr);
      tar_img.eg_mat(y, x) = speckle.eval(xr, yr);
    }
  }

  std::vector<opencorr::POI2D> pois;
  for (int y = ry + 6; y <= h - 1 - (ry + 6); y += 2)
  {
    for (int x = rx + 6; x <= w - 1 - (rx + 6); x += 2)
    {
      opencorr::POI2D p(x, y);
      double u = 0.0, v = 0.0;
      field.eval(x, y, u, v);
      p.deformation.u = std::round(static_cast<float>(u));
      p.deformation.v = std::round(static_cast<float>(v));
      pois.push_back(p);
    }
  }

  auto cpu_pois = pois;
  opencorr::ICGN2D2 cpu_solver(rx, ry, 0.001f, 20, 8);
  cpu_solver.setImages(ref_img, tar_img);
  cpu_solver.prepare();
  const double tc0 = wallSec();
  cpu_solver.compute(cpu_pois);
  const double cpu_sec = wallSec() - tc0;

  opencorr_gpu::ICGN2D2Cuda gpu_solver(rx, ry, 0.001f, 20, device_id);
  gpu_solver.setImages(ref_img, tar_img);
  gpu_solver.prepareRef(pois);
  gpu_solver.setInterpMode(opencorr_gpu::InterpMode::Lut);
  gpu_solver.prepareTar();
  // Warmup
  auto warm = pois;
  gpu_solver.compute(warm);

  auto gpu_lut_pois = pois;
  const double tgl0 = wallSec();
  gpu_solver.compute(gpu_lut_pois);
  const double gpu_lut_sec = wallSec() - tgl0;

  gpu_solver.setInterpMode(opencorr_gpu::InterpMode::OnTheFly);
  gpu_solver.prepareTar();
  auto gpu_otf_pois = pois;
  const double tgo0 = wallSec();
  gpu_solver.compute(gpu_otf_pois);
  const double gpu_otf_sec = wallSec() - tgo0;

  std::printf("  POIs=%zu | CPU(8T)=%.4f s | GPU-LUT=%.5f s (%.1fx) | GPU-OTF=%.5f s (%.1fx)\n",
              pois.size(), cpu_sec, gpu_lut_sec, cpu_sec / std::max(1e-9, gpu_lut_sec),
              gpu_otf_sec, cpu_sec / std::max(1e-9, gpu_otf_sec));
}

} // namespace

int main(int argc, char** argv)
{
  int device_id = 0;
  bool quick_sanitizer_mode = false;
  for (int i = 1; i < argc; ++i)
  {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc)
    {
      device_id = std::atoi(argv[++i]);
    }
    else if (arg == "--quick")
    {
      quick_sanitizer_mode = true;
    }
  }

  bool all_ok = true;

  std::cout << "=== Test 1: Synthetic Quadratic Field Parity (Square + Rectangular + SmemCache, LUT & OTF) ===\n";
  const int w = 220;
  const int h = 200;
  AnalyticSpeckle speckle(1337u);
  QuadraticField field;
  field.cx = w * 0.5;
  field.cy = h * 0.5;

  opencorr::Image2D ref_img = makeImage(w, h);
  opencorr::Image2D tar_img = makeImage(w, h);
  for (int y = 0; y < h; ++y)
  {
    for (int x = 0; x < w; ++x)
    {
      ref_img.eg_mat(y, x) = speckle.eval(static_cast<double>(x), static_cast<double>(y));
      double xr = 0.0, yr = 0.0;
      field.invert(static_cast<double>(x), static_cast<double>(y), xr, yr);
      tar_img.eg_mat(y, x) = speckle.eval(xr, yr);
    }
  }

  struct CaseSpec
  {
    const char* name;
    int rx;
    int ry;
    opencorr_gpu::InterpMode mode;
  };
  const std::vector<CaseSpec> cases = {
      {"s15(7x7) LUT", 7, 7, opencorr_gpu::InterpMode::Lut},
      {"s15(7x7) OTF", 7, 7, opencorr_gpu::InterpMode::OnTheFly},
      {"rect(11x5) LUT", 11, 5, opencorr_gpu::InterpMode::Lut},
      {"rect(11x5) OTF", 11, 5, opencorr_gpu::InterpMode::OnTheFly},
      {"rect(5x11) LUT", 5, 11, opencorr_gpu::InterpMode::Lut},
      {"rect(5x11) OTF", 5, 11, opencorr_gpu::InterpMode::OnTheFly},
      {"s23(11x11) LUT", 11, 11, opencorr_gpu::InterpMode::Lut},
      {"s23(11x11) OTF", 11, 11, opencorr_gpu::InterpMode::OnTheFly},
  };

  for (const auto& c : cases)
  {
    const ParitySummary s = compareCpuGpuQuadratic(ref_img, tar_img, field, c.rx, c.ry, c.mode, device_id);
    const bool ok = (s.shared_rate > 0.999) && (s.rms_du < 1e-5) && (s.rms_dv < 1e-5) &&
                    (s.gt_rms_u < 1e-2) && (s.gt_rms_v < 1e-2);
    std::printf("  %-16s | shared=%d/%d (%.3f%%) | rms_du=%.3e rms_dv=%.3e | max_d2=%.3e | gt_u=%.3e gt_v=%.3e | %s\n",
                c.name, s.shared_valid, s.cpu_valid, 100.0 * s.shared_rate,
                s.rms_du, s.rms_dv, s.max_d2, s.gt_rms_u, s.gt_rms_v,
                ok ? "PASS" : "FAIL");
    if (!ok) all_ok = false;
  }

  runGuardsAndSequenceTests(device_id, all_ok);

  if (!quick_sanitizer_mode)
  {
    runSinusoidStar1Test(device_id, all_ok);
    runSpeedBenchmark(device_id);
  }

  std::cout << "\nOVERALL: " << (all_ok ? "PASS" : "FAIL") << "\n";
  return all_ok ? 0 : 1;
}
