/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#include "sequence_domain.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

namespace opencorr_domain {
namespace {

bool parseIntField(const std::string& token, int& value) {
  if (token.empty()) return false;
  char* end = nullptr;
  errno = 0;
  long parsed = std::strtol(token.c_str(), &end, 10);
  if (errno != 0 || end == token.c_str() || *end != '\0') return false;
  if (parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max()) return false;
  value = static_cast<int>(parsed);
  return true;
}

class Sha256 {
public:
  Sha256() { reset(); }

  void update(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 64) {
        transform(buf_);
        bit_len_ += 512;
        buf_len_ = 0;
      }
    }
  }

  std::string finalHex() {
    uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8ULL;
    buf_[buf_len_++] = 0x80;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0;
      transform(buf_);
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xffU);
    }
    transform(buf_);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i) {
      for (int shift = 28; shift >= 0; shift -= 4) {
        out.push_back(kHex[(state_[i] >> shift) & 0xfU]);
      }
    }
    return out;
  }

private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

  void reset() {
    state_[0] = 0x6a09e667U; state_[1] = 0xbb67ae85U;
    state_[2] = 0x3c6ef372U; state_[3] = 0xa54ff53aU;
    state_[4] = 0x510e527fU; state_[5] = 0x9b05688cU;
    state_[6] = 0x1f83d9abU; state_[7] = 0x5be0cd19U;
    bit_len_ = 0;
    buf_len_ = 0;
  }

  void transform(const uint8_t block[64]) {
    static constexpr uint32_t k[64] = {
      0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
      0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
      0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
      0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
      0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
      0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
      0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
      0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24)
           | (static_cast<uint32_t>(block[i * 4 + 1]) << 16)
           | (static_cast<uint32_t>(block[i * 4 + 2]) << 8)
           | (static_cast<uint32_t>(block[i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = h + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = S0 + maj;
      h = g; g = f; f = e; e = d + temp1;
      d = c; c = b; b = a; a = temp1 + temp2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }

  uint32_t state_[8];
  uint8_t buf_[64];
  size_t buf_len_ = 0;
  uint64_t bit_len_ = 0;
};

} // namespace

bool parseComputeRoiStrict(const std::string& text, ComputeRoi& out, std::string& error) {
  if (text.empty()) {
    error = "--compute-roi must not be empty (expected x0,x1,y0,y1)";
    return false;
  }
  std::vector<int> values;
  std::stringstream ss(text);
  std::string token;
  while (std::getline(ss, token, ',')) {
    int v = 0;
    if (!parseIntField(token, v)) {
      error = "--compute-roi must be x0,x1,y0,y1 (four integers), got '" + text + "'";
      return false;
    }
    values.push_back(v);
  }
  if (!text.empty() && text.back() == ',') {
    error = "--compute-roi must be x0,x1,y0,y1 (four integers), got '" + text + "'";
    return false;
  }
  if (values.size() != 4) {
    error = "--compute-roi must be x0,x1,y0,y1 (four integers), got '" + text + "'";
    return false;
  }
  if (values[0] < 0 || values[2] < 0 || values[0] > values[1] || values[2] > values[3]) {
    error = "--compute-roi requires 0 <= x0 <= x1 and 0 <= y0 <= y1, got '" + text + "'";
    return false;
  }
  out.enabled = true;
  out.x0 = values[0];
  out.x1 = values[1];
  out.y0 = values[2];
  out.y1 = values[3];
  return true;
}

bool parseMaskPolicyStrict(const std::string& text, MaskPolicy& out, std::string& error) {
  if (text == "subset") {
    out = MaskPolicy::Subset;
    return true;
  }
  if (text == "center") {
    out = MaskPolicy::Center;
    return true;
  }
  error = "--mask-policy must be subset or center, got '" + text + "'";
  return false;
}

const char* maskPolicyName(MaskPolicy policy) noexcept {
  return policy == MaskPolicy::Center ? "center" : "subset";
}

bool validateOutputRoiWithinComputeRoi(const ComputeRoi& compute_roi,
                                       bool output_roi_enabled,
                                       int out_x1, int out_y1, int out_x2, int out_y2,
                                       std::string& error) {
  if (!compute_roi.enabled || !output_roi_enabled) return true;
  if (out_x1 < compute_roi.x0 || out_x2 > compute_roi.x1
      || out_y1 < compute_roi.y0 || out_y2 > compute_roi.y1) {
    std::ostringstream oss;
    oss << "--output-roi [" << out_x1 << "," << out_y1 << ".." << out_x2 << "," << out_y2
        << "] must lie within --compute-roi x=[" << compute_roi.x0 << ".." << compute_roi.x1
        << "], y=[" << compute_roi.y0 << ".." << compute_roi.y1 << "]";
    error = oss.str();
    return false;
  }
  return true;
}

std::string sha256FileHex(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open file for sha256: " + path.string());
  }
  Sha256 hasher;
  std::array<char, 64 * 1024> buf;
  while (in) {
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) {
      hasher.update(reinterpret_cast<const uint8_t*>(buf.data()), static_cast<size_t>(got));
    }
  }
  if (!in.eof()) {
    throw std::runtime_error("read error while hashing: " + path.string());
  }
  return hasher.finalHex();
}

bool buildDomainPoiQueueFromMemoryMask(int width,
                                       int height,
                                       int subset_radius_x,
                                       int subset_radius_y,
                                       int grid_space,
                                       const std::vector<int>& line_ys,
                                       const ComputeRoi& compute_roi,
                                       const uint8_t* mask_u8,
                                       MaskPolicy mask_policy,
                                       DomainBuildResult& out,
                                       std::string& error,
                                       std::vector<std::string>* warnings) {
  (void)error;
  out = DomainBuildResult{};
  const int W = width;
  const int H = height;
  const int margin_x = subset_radius_x + 2;
  const int margin_y = subset_radius_y + 2;

  std::vector<uint64_t> zero_prefix;
  const size_t stride = static_cast<size_t>(W) + 1;
  out.has_mask = (mask_u8 != nullptr);
  if (out.has_mask && mask_policy == MaskPolicy::Subset) {
    zero_prefix.assign((static_cast<size_t>(H) + 1) * stride, 0ULL);
    for (int y = 0; y < H; ++y) {
      const uint8_t* row = mask_u8 + static_cast<size_t>(y) * static_cast<size_t>(W);
      uint64_t row_sum = 0;
      const size_t prev_off = static_cast<size_t>(y) * stride;
      const size_t curr_off = static_cast<size_t>(y + 1) * stride;
      for (int x = 0; x < W; ++x) {
        row_sum += (row[x] == 0 ? 1ULL : 0ULL);
        zero_prefix[curr_off + static_cast<size_t>(x + 1)] =
            zero_prefix[prev_off + static_cast<size_t>(x + 1)] + row_sum;
      }
    }
  }

  auto keepPoint = [&](int x, int y) -> bool {
    if (compute_roi.enabled) {
      if (x < compute_roi.x0 || x > compute_roi.x1
          || y < compute_roi.y0 || y > compute_roi.y1) {
        return false;
      }
    }
    if (out.has_mask) {
      if (mask_policy == MaskPolicy::Center) {
        if (mask_u8[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] == 0) {
          return false;
        }
      } else {
        const int x0 = x - subset_radius_x;
        const int y0 = y - subset_radius_y;
        const int x1 = x + subset_radius_x + 1;
        const int y1 = y + subset_radius_y + 1;
        const uint64_t zeros =
            zero_prefix[static_cast<size_t>(y1) * stride + static_cast<size_t>(x1)]
            - zero_prefix[static_cast<size_t>(y0) * stride + static_cast<size_t>(x1)]
            - zero_prefix[static_cast<size_t>(y1) * stride + static_cast<size_t>(x0)]
            + zero_prefix[static_cast<size_t>(y0) * stride + static_cast<size_t>(x0)];
        if (zeros != 0) return false;
      }
    }
    return true;
  };

  if (!line_ys.empty()) {
    for (int y : line_ys) {
      if (y < margin_y || y >= H - margin_y) {
        if (warnings != nullptr) {
          warnings->push_back("line y=" + std::to_string(y) + " too close to edge, skipping");
        }
        continue;
      }
      for (int x = margin_x; x < W - margin_x; x += grid_space) {
        ++out.total_grid_pois;
        if (keepPoint(x, y)) {
          out.pois.emplace_back(opencorr::Point2D(static_cast<float>(x), static_cast<float>(y)));
        }
      }
    }
  } else {
    for (int y = margin_y; y < H - margin_y; y += grid_space) {
      for (int x = margin_x; x < W - margin_x; x += grid_space) {
        ++out.total_grid_pois;
        if (keepPoint(x, y)) {
          out.pois.emplace_back(opencorr::Point2D(static_cast<float>(x), static_cast<float>(y)));
        }
      }
    }
  }

  out.domain_active_pois = out.pois.size();
  out.domain_excluded_pois = out.total_grid_pois - out.domain_active_pois;
  if (compute_roi.enabled && out.has_mask) out.mode = "compute_roi+mask";
  else if (compute_roi.enabled) out.mode = "compute_roi";
  else if (out.has_mask) out.mode = "mask";
  else out.mode = "full";
  return true;
}

bool buildDomainPoiQueue(const opencorr::Image2D& ref_img,
                         int subset_radius_x,
                         int subset_radius_y,
                         int grid_space,
                         const std::vector<int>& line_ys,
                         const DomainSpec& spec,
                         DomainBuildResult& out,
                         std::string& error,
                         std::vector<std::string>* warnings) {
  cv::Mat mask_img;
  std::string mask_sha;
  const uint8_t* mask_ptr = nullptr;
  if (!spec.mask_path.empty()) {
    mask_img = cv::imread(spec.mask_path, cv::IMREAD_UNCHANGED);
    if (mask_img.empty()) {
      error = "failed to load --mask image: " + spec.mask_path;
      return false;
    }
    if (mask_img.type() != CV_8UC1) {
      error = "--mask must be an 8-bit single-channel grayscale image (CV_8UC1): " + spec.mask_path;
      return false;
    }
    if (mask_img.cols != ref_img.width || mask_img.rows != ref_img.height) {
      std::ostringstream oss;
      oss << "--mask dimensions (" << mask_img.cols << "x" << mask_img.rows
          << ") do not match reference image (" << ref_img.width << "x" << ref_img.height << ")";
      error = oss.str();
      return false;
    }
    if (!mask_img.isContinuous()) {
      mask_img = mask_img.clone();
    }
    try {
      mask_sha = sha256FileHex(spec.mask_path);
    } catch (const std::exception& ex) {
      error = ex.what();
      return false;
    }
    mask_ptr = mask_img.ptr<uint8_t>(0);
  }
  if (!buildDomainPoiQueueFromMemoryMask(ref_img.width, ref_img.height,
                                         subset_radius_x, subset_radius_y,
                                         grid_space, line_ys, spec.compute_roi,
                                         mask_ptr, spec.mask_policy,
                                         out, error, warnings)) {
    return false;
  }
  out.mask_sha256 = mask_sha;
  return true;
}

bool buildDomainPoiQueue(const opencorr::Image2D& ref_img,
                         int subset_radius,
                         int grid_space,
                         const std::vector<int>& line_ys,
                         const DomainSpec& spec,
                         DomainBuildResult& out,
                         std::string& error,
                         std::vector<std::string>* warnings) {
  return buildDomainPoiQueue(ref_img, subset_radius, subset_radius, grid_space,
                             line_ys, spec, out, error, warnings);
}

} // namespace opencorr_domain
