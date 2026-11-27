/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#pragma once

#ifndef OPENCORR_FFTCC2D_RECT_CPU_H_
#define OPENCORR_FFTCC2D_RECT_CPU_H_

#include <cstddef>
#include <memory>
#include <vector>

#include "oc_image.h"
#include "oc_poi.h"

namespace opencorr
{

// First-party CPU FFTCC2D wrapper supporting non-square rectangular subsets
// (subset_radius_x != subset_radius_y) with row-major (subset_height, subset_width)
// FFTW R2C/C2R plans without modifying vendored src/oc_fftcc.cpp.
// When subset_radius_x == subset_radius_y, delegates directly to opencorr::FFTCC2D.
class FFTCC2DRectCpu
{
public:
  FFTCC2DRectCpu(int subset_radius_x, int subset_radius_y, int thread_number = 1);
  ~FFTCC2DRectCpu();

  FFTCC2DRectCpu(const FFTCC2DRectCpu&) = delete;
  FFTCC2DRectCpu& operator=(const FFTCC2DRectCpu&) = delete;

  void setImages(const Image2D& ref_img, const Image2D& tar_img);
  void setRefImage(const Image2D& ref_img);
  void setTarImage(const Image2D& tar_img);

  const Image2D* refImage() const noexcept;
  bool hasPreparedReference(const Image2D& ref) const noexcept;
  void prepareRef(const std::vector<POI2D>& poi_queue);
  void prepareTar();

  void compute(std::vector<POI2D>& poi_queue);
  void compute(std::vector<POI2D>& poi_queue, const std::vector<size_t>& cache_indices);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace opencorr

#endif
