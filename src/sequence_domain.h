/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "oc_image.h"
#include "oc_poi.h"

namespace opencorr_domain {

struct ComputeRoi {
  bool enabled = false;
  int x0 = 0;
  int x1 = 0;
  int y0 = 0;
  int y1 = 0;
};

enum class MaskPolicy {
  Subset,
  Center,
};

struct DomainSpec {
  ComputeRoi compute_roi;
  std::string mask_path;
  MaskPolicy mask_policy = MaskPolicy::Subset;

  bool active() const noexcept {
    return compute_roi.enabled || !mask_path.empty();
  }
};

struct DomainBuildResult {
  std::vector<opencorr::POI2D> pois;
  size_t total_grid_pois = 0;
  size_t domain_active_pois = 0;
  size_t domain_excluded_pois = 0;
  std::string mode = "full"; // full | compute_roi | mask | compute_roi+mask
  std::string mask_sha256;   // 64-char lowercase hex when mask_path is set
  bool has_mask = false;
};

// Parses --compute-roi x0,x1,y0,y1 (inclusive pixel bounds, 0 <= x0 <= x1, 0 <= y0 <= y1).
bool parseComputeRoiStrict(const std::string& text, ComputeRoi& out, std::string& error);

// Parses --mask-policy subset|center.
bool parseMaskPolicyStrict(const std::string& text, MaskPolicy& out, std::string& error);
const char* maskPolicyName(MaskPolicy policy) noexcept;

// Checks that --output-roi [out_x1,out_x2] x [out_y1,out_y2] lies within --compute-roi [x0,x1] x [y0,y1].
bool validateOutputRoiWithinComputeRoi(const ComputeRoi& compute_roi,
                                       bool output_roi_enabled,
                                       int out_x1, int out_y1, int out_x2, int out_y2,
                                       std::string& error);

// Standard FIPS 180-4 SHA-256 hex digest of a file on disk.
std::string sha256FileHex(const std::filesystem::path& path);

// Builds the active POI queue for a sequence, applying optional --compute-roi and
// --mask (O(1) 2D integral-image subset check in Subset policy, or center pixel in Center policy).
// When neither is active, produces the exact same POI queue as legacy buildPoiQueue().
bool buildDomainPoiQueue(const opencorr::Image2D& ref_img,
                         int subset_radius_x,
                         int subset_radius_y,
                         int grid_space,
                         const std::vector<int>& line_ys,
                         const DomainSpec& spec,
                         DomainBuildResult& out,
                         std::string& error,
                         std::vector<std::string>* warnings = nullptr);

bool buildDomainPoiQueue(const opencorr::Image2D& ref_img,
                         int subset_radius,
                         int grid_space,
                         const std::vector<int>& line_ys,
                         const DomainSpec& spec,
                         DomainBuildResult& out,
                         std::string& error,
                         std::vector<std::string>* warnings = nullptr);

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
                                       std::vector<std::string>* warnings = nullptr);

} // namespace opencorr_domain
