/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include "opencorr-gpu/fasticgn_c_api.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#ifdef OPENCORR_GPU_MVP_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

std::vector<uint8_t> makeSpeckleU8(int w, int h, float dx, float dy) {
  struct Wave { float kx, ky, phase, amp; };
  std::vector<Wave> waves;
  uint32_t state = 123456789U;
  auto nextU01 = [&]() -> float {
    state = state * 1664525U + 1013904223U;
    return static_cast<float>(state & 0x00FFFFFFU) / static_cast<float>(0x01000000U);
  };
  for (int i = 0; i < 48; ++i) {
    float angle = nextU01() * 6.2831853f;
    float freq = 0.50f + nextU01() * 0.70f;
    float phase = nextU01() * 6.2831853f;
    float amp = 0.6f + nextU01() * 0.8f;
    waves.push_back({std::cos(angle) * freq, std::sin(angle) * freq, phase, amp});
  }
  std::vector<uint8_t> img(static_cast<size_t>(w) * static_cast<size_t>(h));
  for (int y = 0; y < h; ++y) {
    float ys = static_cast<float>(y) - dy;
    for (int x = 0; x < w; ++x) {
      float xs = static_cast<float>(x) - dx;
      float acc = 0.0f;
      for (const auto& wv : waves) {
        acc += wv.amp * std::cos(wv.kx * xs + wv.ky * ys + wv.phase);
      }
      int v = static_cast<int>(std::lround(128.0f + acc * 5.5f));
      if (v < 10) v = 10;
      if (v > 245) v = 245;
      img[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = static_cast<uint8_t>(v);
    }
  }
  return img;
}

#define CHECK(cond, msg) do { if (!(cond)) { std::cerr << "FAIL: " << msg << " (err=" << fasticgn_last_error() << ")" << std::endl; return 1; } } while (0)

} // namespace

int main() {
  const int W = 96;
  const int H = 80;
  auto ref_u8 = makeSpeckleU8(W, H, 0.0f, 0.0f);
  auto tar1_u8 = makeSpeckleU8(W, H, 0.65f, -0.35f);
  auto tar2_u8 = makeSpeckleU8(W, H, 1.25f, -0.70f);

  // 1. First-order schema 0 (FirstOrder28) + compute ROI + mask
  std::vector<uint8_t> mask(static_cast<size_t>(W) * static_cast<size_t>(H), 255);
  for (int y = 34; y <= 46; ++y)
    for (int x = 42; x <= 54; ++x)
      mask[static_cast<size_t>(y) * W + x] = 0;

  FastIcgnRefConfig rcfg{};
  rcfg.width = W;
  rcfg.height = H;
  rcfg.row_stride_bytes = W;
  rcfg.input_dtype = FASTICGN_DTYPE_UINT8;
  rcfg.input_depth_bits = 8;
  rcfg.subset_rx = 7;
  rcfg.subset_ry = 7;
  rcfg.step = 4;
  rcfg.shape_order = 1;
  rcfg.interp_mode = FASTICGN_INTERP_AUTO;
  rcfg.device_id = 0;
  rcfg.roi_enabled = 1;
  rcfg.roi_x0 = 14;
  rcfg.roi_x1 = 82;
  rcfg.roi_y0 = 14;
  rcfg.roi_y1 = 66;
  rcfg.mask_u8 = mask.data();
  rcfg.mask_policy_center = 0;

  fasticgn_ref_handle ref = nullptr;
  CHECK(fasticgn_ref_create_host(ref_u8.data(), &rcfg, &ref) == 0, "fasticgn_ref_create_host");
  int32_t n_pois = 0;
  CHECK(fasticgn_ref_poi_count(ref, &n_pois) == 0 && n_pois > 0, "fasticgn_ref_poi_count");
  const int32_t* xy = nullptr;
  CHECK(fasticgn_ref_grid_xy(ref, &xy) == 0 && xy != nullptr, "fasticgn_ref_grid_xy");

  FastIcgnRunnerConfig scfg{};
  scfg.conv_threshold = 0.001f;
  scfg.max_iteration = 20;
  scfg.skip_fftcc = 1;
  scfg.poi_fallback_mode = FASTICGN_FALLBACK_BACKOFF;
  scfg.enable_uncertainty = 0;

  fasticgn_runner_handle runner = nullptr;
  CHECK(fasticgn_runner_create(ref, &scfg, &runner) == 0, "fasticgn_runner_create");

  FastIcgnStepInfo info{};
  CHECK(fasticgn_runner_step_host(runner, tar1_u8.data(), W, FASTICGN_DTYPE_UINT8, 0, &info) == 0, "step1 host");
  CHECK(info.poi_count == n_pois && info.num_channels == 7 && info.schema_id == FASTICGN_SCHEMA_FIRST28, "step1 schema");
  CHECK(info.host_pinned_f32 != nullptr && info.valid_count == static_cast<uint32_t>(n_pois), "step1 valid");
  double mean_u = 0.0, mean_v = 0.0;
  for (int i = 0; i < n_pois; ++i) {
    mean_u += info.host_pinned_f32[i * 7 + 0];
    mean_v += info.host_pinned_f32[i * 7 + 1];
  }
  mean_u /= n_pois;
  mean_v /= n_pois;
  CHECK(std::fabs(mean_u - 0.65) < 0.02 && std::fabs(mean_v - (-0.35)) < 0.02, "step1 accuracy");

  // Export host DLPack tensor
  DLManagedTensor* dl_host = nullptr;
  CHECK(fasticgn_runner_export_dlpack(runner, 0, &dl_host) == 0 && dl_host != nullptr, "export_dlpack host");
  CHECK(dl_host->dl_tensor.ndim == 2 && dl_host->dl_tensor.shape[0] == n_pois && dl_host->dl_tensor.shape[1] == 7, "dl_host shape");
  CHECK(dl_host->dl_tensor.dtype.code == kDLFloat && dl_host->dl_tensor.dtype.bits == 32, "dl_host dtype");
  dl_host->deleter(dl_host);

  // Step 2 (warm-start)
  CHECK(fasticgn_runner_step_host(runner, tar2_u8.data(), W, FASTICGN_DTYPE_UINT8, 0, &info) == 0, "step2 host");
  mean_u = 0.0; mean_v = 0.0;
  for (int i = 0; i < n_pois; ++i) {
    mean_u += info.host_pinned_f32[i * 7 + 0];
    mean_v += info.host_pinned_f32[i * 7 + 1];
  }
  mean_u /= n_pois;
  mean_v /= n_pois;
  CHECK(std::fabs(mean_u - 1.25) < 0.02 && std::fabs(mean_v - (-0.70)) < 0.02, "step2 accuracy");

#ifdef OPENCORR_GPU_MVP_USE_CUDA
  // Export device DLPack tensor (kDLCUDA) & verify device-only step + device_f32 input
  DLManagedTensor* dl_dev = nullptr;
  CHECK(fasticgn_runner_export_dlpack(runner, 1, &dl_dev) == 0 && dl_dev != nullptr, "export_dlpack device");
  CHECK(dl_dev->dl_tensor.device.device_type == kDLCUDA && dl_dev->dl_tensor.shape[0] == n_pois && dl_dev->dl_tensor.shape[1] == 7, "dl_dev shape");
  std::vector<float> dev_copy(static_cast<size_t>(n_pois) * 7);
  CHECK(cudaMemcpy(dev_copy.data(), dl_dev->dl_tensor.data, dev_copy.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H dl_dev");
  CHECK(std::memcmp(dev_copy.data(), info.host_pinned_f32, dev_copy.size() * sizeof(float)) == 0, "dl_dev == host_pinned byte-identical");
  dl_dev->deleter(dl_dev);

  // Test device_f32 target input + device_only=1
  std::vector<float> tar2_f32(tar2_u8.begin(), tar2_u8.end());
  float* d_tar = nullptr;
  CHECK(cudaMalloc(&d_tar, tar2_f32.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_tar");
  CHECK(cudaMemcpy(d_tar, tar2_f32.data(), tar2_f32.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D d_tar");
  CHECK(fasticgn_runner_reset(runner) == 0, "runner_reset");
  FastIcgnStepInfo info_dev{};
  CHECK(fasticgn_runner_step_device_f32(runner, d_tar, 1, &info_dev) == 0, "step_device_f32");
  CHECK(info_dev.device_f32 != nullptr && info_dev.valid_count == static_cast<uint32_t>(n_pois), "step_device_f32 valid");
  cudaFree(d_tar);
#endif

  fasticgn_runner_destroy(runner);

  // 2. First-order schema 1 (FirstOrderUncert44)
  scfg.enable_uncertainty = 1;
  CHECK(fasticgn_runner_create(ref, &scfg, &runner) == 0, "runner_create uncert44");
  CHECK(fasticgn_runner_step_host(runner, tar1_u8.data(), W, FASTICGN_DTYPE_UINT8, 0, &info) == 0, "step uncert44");
  CHECK(info.num_channels == 11 && info.schema_id == FASTICGN_SCHEMA_FIRST_UNCERT44, "uncert44 schema");
  fasticgn_runner_destroy(runner);
  fasticgn_ref_destroy(ref);

  // 3. Second-order schema 2 (SecondOrder52)
  rcfg.shape_order = 2;
  rcfg.mask_u8 = nullptr;
  CHECK(fasticgn_ref_create_host(ref_u8.data(), &rcfg, &ref) == 0, "ref_create 2nd order");
  scfg.enable_uncertainty = 0;
  CHECK(fasticgn_runner_create(ref, &scfg, &runner) == 0, "runner_create 2nd order");
  CHECK(fasticgn_runner_step_host(runner, tar1_u8.data(), W, FASTICGN_DTYPE_UINT8, 0, &info) == 0, "step 2nd order");
  CHECK(info.num_channels == 13 && info.schema_id == FASTICGN_SCHEMA_SECOND52, "second52 schema");
  CHECK(info.valid_count > 0 && info.host_pinned_f32 != nullptr, "second52 valid");
  mean_u = 0.0; mean_v = 0.0;
  for (int i = 0; i < info.poi_count; ++i) {
    mean_u += info.host_pinned_f32[i * 13 + 0];
    mean_v += info.host_pinned_f32[i * 13 + 6];
  }
  mean_u /= info.poi_count;
  mean_v /= info.poi_count;
  CHECK(std::fabs(mean_u - 0.65) < 0.02 && std::fabs(mean_v - (-0.35)) < 0.02, "second52 accuracy");
  fasticgn_runner_destroy(runner);
  fasticgn_ref_destroy(ref);

  std::cout << "ALL C API & DLPACK PROBE TESTS PASSED (n_pois=" << n_pois << ")" << std::endl;
  return 0;
}
