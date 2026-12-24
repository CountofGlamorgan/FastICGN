/*
 * Copyright (c) 2026 Chonglang Wang
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

#ifndef FASTICGN_C_API_H_
#define FASTICGN_C_API_H_

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(FASTICGN_CAPI_EXPORTS)
#    define FASTICGN_API __declspec(dllexport)
#  else
#    define FASTICGN_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define FASTICGN_API __attribute__((visibility("default")))
#else
#  define FASTICGN_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Embedded standard DLPack C ABI (compatible with DLPack v0.8 / v1.0)
 * ========================================================================= */
#ifndef DLPACK_VERSION
#define DLPACK_VERSION 80

typedef enum {
  kDLCPU = 1,
  kDLCUDA = 2,
  kDLCUDAHost = 3,
  kDLOpenCL = 4,
  kDLVulkan = 7,
  kDLMetal = 8,
  kDLVPI = 9,
  kDLROCM = 10,
  kDLROCMHost = 11,
  kDLExtDev = 12,
  kDLCUDAManaged = 13,
  kDLOneAPI = 14,
  kDLWebGPU = 15,
  kDLHexagon = 16
} DLDeviceType;

typedef struct {
  DLDeviceType device_type;
  int32_t device_id;
} DLDevice;

typedef enum {
  kDLInt = 0U,
  kDLUInt = 1U,
  kDLFloat = 2U,
  kDLOpaqueHandle = 3U,
  kDLBfloat = 4U,
  kDLComplex = 5U,
  kDLBool = 6U
} DLDataTypeCode;

typedef struct {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
} DLDataType;

typedef struct {
  void* data;
  DLDevice device;
  int32_t ndim;
  DLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
  DLTensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(struct DLManagedTensor* self);
} DLManagedTensor;

#endif /* DLPACK_VERSION */

/* =========================================================================
 * FastICGN C99 Streaming & Zero-Copy ABI Constants
 * ========================================================================= */

enum {
  FASTICGN_DTYPE_UINT8 = 0,
  FASTICGN_DTYPE_UINT16 = 1,
  FASTICGN_DTYPE_FLOAT32 = 2
};

enum {
  FASTICGN_INTERP_AUTO = 0,
  FASTICGN_INTERP_LUT = 1,
  FASTICGN_INTERP_ONTHEFLY = 2,
  FASTICGN_INTERP_QUINTIC = 3 /* other displacements than 0-2, never chosen by AUTO; CUDA builds only */
};

enum {
  FASTICGN_FALLBACK_NONE = 0,
  FASTICGN_FALLBACK_ALWAYS = 1,
  FASTICGN_FALLBACK_BACKOFF = 2
};

enum {
  FASTICGN_SCHEMA_FIRST28 = 0,
  FASTICGN_SCHEMA_FIRST_UNCERT44 = 1,
  FASTICGN_SCHEMA_SECOND52 = 2
};

typedef struct FastIcgnRefOpaque* fasticgn_ref_handle;
typedef struct FastIcgnRunnerOpaque* fasticgn_runner_handle;

typedef struct {
  int32_t width;
  int32_t height;
  int32_t row_stride_bytes;
  int32_t input_dtype;
  int32_t input_depth_bits;
  int32_t input_align_left;
  int32_t subset_rx;
  int32_t subset_ry;
  int32_t step;
  int32_t shape_order;
  int32_t interp_mode;
  int32_t device_id;
  int32_t roi_enabled;
  int32_t roi_x0;
  int32_t roi_x1;
  int32_t roi_y0;
  int32_t roi_y1;
  const uint8_t* mask_u8;
  int32_t mask_policy_center;
  const int32_t* line_ys;
  int32_t num_line_ys;
} FastIcgnRefConfig;

typedef struct {
  float conv_threshold;
  int32_t max_iteration;
  int32_t skip_fftcc;
  int32_t poi_fallback_mode;
  int32_t temporal_extrapolation;
  int32_t enable_uncertainty; /* shape_order 1 in a CUDA build; otherwise fasticgn_runner_create fails */
} FastIcgnRunnerConfig;

typedef struct {
  int32_t poi_count;
  int32_t num_channels;
  int32_t schema_id;
  int32_t device_id;
  uint32_t valid_count;
  uint32_t bad_count;
  uint32_t fallback_submitted;
  uint32_t fallback_recovered;
  uint32_t used_frame_fallback;
  double gpu_sec;
  /* Both pointers are borrowed: valid until the next step or fasticgn_runner_destroy. */
  const float* host_pinned_f32;
  const float* device_f32;
} FastIcgnStepInfo;

/* Returns thread-local last error string (empty string if none). */
FASTICGN_API const char* fasticgn_last_error(void);

/* Reference state lifecycle (host image or GPU device float32 row-major image). */
FASTICGN_API int fasticgn_ref_create_host(const void* ref_pixels,
                                          const FastIcgnRefConfig* cfg,
                                          fasticgn_ref_handle* out_ref);

FASTICGN_API int fasticgn_ref_create_device_f32(const float* d_ref_row_major,
                                                const FastIcgnRefConfig* cfg,
                                                fasticgn_ref_handle* out_ref);

FASTICGN_API int fasticgn_ref_poi_count(fasticgn_ref_handle ref, int32_t* out_n);

/* Exposes borrowed pointer to interleaved int32[2*N] = {x0, y0, x1, y1, ...}. */
FASTICGN_API int fasticgn_ref_grid_xy(fasticgn_ref_handle ref, const int32_t** out_xy_2n);

FASTICGN_API void fasticgn_ref_destroy(fasticgn_ref_handle ref);

/* Sequence runner lifecycle & zero-copy frame stepping. */
FASTICGN_API int fasticgn_runner_create(fasticgn_ref_handle ref,
                                        const FastIcgnRunnerConfig* cfg,
                                        fasticgn_runner_handle* out_runner);

FASTICGN_API int fasticgn_runner_reset(fasticgn_runner_handle runner);

/* device_only=1 leaves the result on the GPU (out_info->host_pinned_f32 is NULL)
 * and fails in a CPU-only build. */
FASTICGN_API int fasticgn_runner_step_host(fasticgn_runner_handle runner,
                                           const void* tar_pixels,
                                           int32_t row_stride_bytes,
                                           int32_t input_dtype,
                                           int32_t device_only,
                                           FastIcgnStepInfo* out_info);

FASTICGN_API int fasticgn_runner_step_device_f32(fasticgn_runner_handle runner,
                                                 const float* d_tar_row_major,
                                                 int32_t device_only,
                                                 FastIcgnStepInfo* out_info);

/* Exports the latest frame output as an (N, C) float32 DLManagedTensor, without a copy:
 * device_tensor=1 -> kDLCUDA; device_tensor=0 -> kDLCUDAHost (pinned) or kDLCPU.
 * The tensor's memory lives until its deleter has run, also after
 * fasticgn_runner_destroy: a device tensor keeps the whole runner, a host tensor
 * the host output buffer. The next step on the runner overwrites it with the new
 * frame, so copy a frame that must outlive that step. */
FASTICGN_API int fasticgn_runner_export_dlpack(fasticgn_runner_handle runner,
                                               int32_t device_tensor,
                                               DLManagedTensor** out_dlpack);

FASTICGN_API void fasticgn_runner_destroy(fasticgn_runner_handle runner);

#ifdef __cplusplus
}
#endif

#endif /* FASTICGN_C_API_H_ */
