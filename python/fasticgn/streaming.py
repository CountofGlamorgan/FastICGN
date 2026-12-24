# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Zero-copy in-memory streaming DIC API over ``libfasticgn_capi.so``.

Provides :class:`ReferenceState`, :class:`SequenceRunner`, :class:`StepOutput`,
and :class:`DeviceArrayView` (supporting ``__cuda_array_interface__`` v3 and
``__dlpack__`` / ``__dlpack_device__``).

A runner has one output buffer. Two rules follow from that:

* The next ``step()`` overwrites it in place. Arrays, slices, and DLPack tensors
  of an earlier frame then show the new frame, so copy what you want to keep.
* Its memory lives as long as anything uses it. NumPy arrays, their slices, and
  DLPack tensors stay valid after ``close()``, or once the runner itself is gone.
  A ``__cuda_array_interface__`` pointer cannot hold memory: it ends with the runner.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from ._capi import (
    DLDEVICE_CUDA,
    DLManagedTensor,
    FASTICGN_DTYPE_FLOAT32,
    FASTICGN_DTYPE_UINT8,
    FASTICGN_DTYPE_UINT16,
    FASTICGN_FALLBACK_ALWAYS,
    FASTICGN_FALLBACK_BACKOFF,
    FASTICGN_FALLBACK_NONE,
    FASTICGN_INTERP_AUTO,
    FASTICGN_INTERP_LUT,
    FASTICGN_INTERP_ONTHEFLY,
    FASTICGN_INTERP_QUINTIC,
    FASTICGN_SCHEMA_FIRST28,
    FASTICGN_SCHEMA_FIRST_UNCERT44,
    FASTICGN_SCHEMA_SECOND52,
    FastIcgnError,
    FastIcgnRefConfig,
    FastIcgnRunnerConfig,
    FastIcgnStepInfo,
    SCHEMA_CHANNELS,
    check_status,
    load_capi,
    wrap_dlmanaged_tensor_capsule,
)

_INTERP_MAP = {
    "auto": FASTICGN_INTERP_AUTO,
    "lut": FASTICGN_INTERP_LUT,
    "onthefly": FASTICGN_INTERP_ONTHEFLY,
    "quintic": FASTICGN_INTERP_QUINTIC,
}

_FALLBACK_MAP = {
    "none": FASTICGN_FALLBACK_NONE,
    "off": FASTICGN_FALLBACK_NONE,
    "always": FASTICGN_FALLBACK_ALWAYS,
    "on": FASTICGN_FALLBACK_ALWAYS,
    "backoff": FASTICGN_FALLBACK_BACKOFF,
}


def parse_subset_radii(subset: int | str | tuple[int, int]) -> tuple[int, int]:
    """Parse ``subset`` (odd size ``15``, ``"31x11"``, or ``(rx, ry)`` radii)."""
    if isinstance(subset, tuple):
        if len(subset) != 2:
            raise ValueError(f"subset radii tuple must have 2 elements, got {subset!r}")
        rx, ry = int(subset[0]), int(subset[1])
        if rx < 1 or ry < 1:
            raise ValueError(f"subset radii must be >= 1, got ({rx}, {ry})")
        return rx, ry
    if isinstance(subset, int) and not isinstance(subset, bool):
        if subset < 3 or subset % 2 == 0:
            raise ValueError(f"subset size must be an odd integer >= 3, got {subset}")
        r = (subset - 1) // 2
        return r, r
    if isinstance(subset, str):
        text = subset.strip().lower()
        if "x" in text:
            parts = text.split("x")
            if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
                raise ValueError(f"invalid rectangular subset size {subset!r}; expected WxH")
            sx, sy = int(parts[0].strip()), int(parts[1].strip())
        elif text.isdigit():
            sx = sy = int(text)
        else:
            raise ValueError(f"invalid subset specification {subset!r}")
        if sx < 3 or sy < 3 or sx % 2 == 0 or sy % 2 == 0:
            raise ValueError(f"subset sizes must be odd integers >= 3, got {subset!r}")
        return (sx - 1) // 2, (sy - 1) // 2
    raise TypeError(f"unsupported subset specification: {subset!r}")


def _prepare_host_image(frame: Any) -> tuple[np.ndarray, int, int, int, int]:
    arr = np.asarray(frame)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        dtype_code = FASTICGN_DTYPE_UINT8
    elif arr.dtype == np.uint16:
        dtype_code = FASTICGN_DTYPE_UINT16
    elif arr.dtype == np.float32:
        dtype_code = FASTICGN_DTYPE_FLOAT32
    else:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        dtype_code = FASTICGN_DTYPE_FLOAT32
    if arr.strides[1] != arr.dtype.itemsize or arr.strides[0] <= 0:
        arr = np.ascontiguousarray(arr)
    height, width = int(arr.shape[0]), int(arr.shape[1])
    row_stride = int(arr.strides[0])
    return arr, width, height, row_stride, dtype_code


def _extract_cuda_f32_image(frame: Any) -> tuple[int, int, int] | None:
    cai = getattr(frame, "__cuda_array_interface__", None)
    if cai is None:
        return None
    shape = cai.get("shape")
    if not shape or len(shape) != 2:
        raise ValueError(f"CUDA frame must be 2-D, got shape {shape!r}")
    typestr = str(cai.get("typestr", ""))
    if typestr not in ("<f4", "=f4", "f4"):
        raise TypeError(f"CUDA device input requires float32 (<f4), got {typestr!r}")
    strides = cai.get("strides")
    height, width = int(shape[0]), int(shape[1])
    if strides is not None and tuple(strides) != (width * 4, 4):
        raise ValueError(f"CUDA device input must be C-contiguous, got strides {strides!r}")
    ptr = int(cai["data"][0])
    return ptr, width, height


class _HostBuffer:
    """A runner's host output buffer, for NumPy to hold as the base of its arrays.

    The buffer is freed when the runner is closed and the last array is gone.
    """

    def __init__(self, lib: Any, runner_handle: Any, shape: tuple[int, int]) -> None:
        self._tensor = ctypes.POINTER(DLManagedTensor)()
        rc = lib.fasticgn_runner_export_dlpack(
            runner_handle, ctypes.c_int32(0), ctypes.byref(self._tensor)
        )
        check_status(lib, rc, "fasticgn_runner_export_dlpack")
        self._lib = lib  # the deleter is its code
        self.__array_interface__ = {
            "version": 3,
            "shape": shape,
            "typestr": "<f4",
            "data": (self._tensor.contents.dl_tensor.data, True),
        }

    def __del__(self) -> None:
        if self._tensor:
            self._tensor.contents.deleter(self._tensor)


class DeviceArrayView:
    """Zero-copy GPU view of a ``(N, C)`` float32 step output.

    Implements ``__cuda_array_interface__`` (v3) and the DLPack producer
    protocol (``__dlpack__`` / ``__dlpack_device__``). A DLPack tensor keeps the
    runner's GPU memory until its consumer releases it. The array interface
    cannot: keep the runner open while its pointer is in use.
    """

    def __init__(
        self,
        ptr: int,
        shape: tuple[int, int],
        device_id: int,
        schema_id: int,
        *,
        owner_runner: "SequenceRunner | None" = None,
    ) -> None:
        self._ptr = int(ptr)
        self.shape = (int(shape[0]), int(shape[1]))
        self.device_id = int(device_id)
        self.schema_id = int(schema_id)
        self._owner_runner = owner_runner
        self.field_names = SCHEMA_CHANNELS.get(
            self.schema_id, tuple(f"c{i}" for i in range(self.shape[1]))
        )

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        if self._owner_runner is not None and self._owner_runner._handle is None:
            raise FastIcgnError("cannot export a GPU pointer from a closed SequenceRunner")
        return {
            "shape": self.shape,
            "typestr": "<f4",
            "data": (self._ptr, True),
            "strides": None,
            "version": 3,
        }

    def __dlpack_device__(self) -> tuple[int, int]:
        return (DLDEVICE_CUDA, self.device_id)

    def __dlpack__(self, stream: Any = None) -> Any:
        if self._owner_runner is None or self._owner_runner._handle is None:
            raise FastIcgnError("cannot export DLPack from a detached or closed SequenceRunner")
        lib = self._owner_runner._lib
        dlm_ptr = ctypes.POINTER(DLManagedTensor)()
        rc = lib.fasticgn_runner_export_dlpack(
            self._owner_runner._handle, ctypes.c_int32(1), ctypes.byref(dlm_ptr)
        )
        check_status(lib, rc, "fasticgn_runner_export_dlpack")
        return wrap_dlmanaged_tensor_capsule(dlm_ptr)

    def column_index(self, name: str) -> int:
        try:
            return self.field_names.index(name)
        except ValueError as exc:
            raise AttributeError(
                f"field {name!r} is not present in schema {self.schema_id} ({self.field_names})"
            ) from exc


class StepOutput:
    """Zero-copy output view for a single streamed frame.

    When produced with ``device_view=False`` (default), ``array`` and named
    properties (``u``, ``v``, ``zncc``, ``sigma_u``, ...) are zero-copy NumPy
    views directly over the C API's pinned host buffer, which they keep alive;
    call :meth:`copy` if you need to retain values across subsequent
    ``runner.step()`` calls, because each one reuses the buffer.
    When produced with ``device_view=True``, ``device`` exposes a GPU
    :class:`DeviceArrayView` and this object delegates ``__cuda_array_interface__``,
    ``__dlpack__``, and ``__dlpack_device__`` directly to it.
    """

    def __init__(
        self,
        info: FastIcgnStepInfo,
        grid_xy: np.ndarray,
        *,
        host_buffer: _HostBuffer | None = None,
        owner_runner: "SequenceRunner | None" = None,
    ) -> None:
        self.poi_count = int(info.poi_count)
        self.num_channels = int(info.num_channels)
        self.schema_id = int(info.schema_id)
        self.device_id = int(info.device_id)
        self.valid_count = int(info.valid_count)
        self.bad_count = int(info.bad_count)
        self.fallback_submitted = int(info.fallback_submitted)
        self.fallback_recovered = int(info.fallback_recovered)
        self.used_frame_fallback = bool(info.used_frame_fallback)
        self.gpu_sec = float(info.gpu_sec)
        self.grid_xy = grid_xy
        self.field_names = SCHEMA_CHANNELS.get(
            self.schema_id, tuple(f"c{i}" for i in range(self.num_channels))
        )
        self._field_index = {name: idx for idx, name in enumerate(self.field_names)}
        self._owner_runner = owner_runner

        self.array: np.ndarray | None = None if host_buffer is None else np.asarray(host_buffer)

        dev_ptr = ctypes.cast(info.device_f32, ctypes.c_void_p).value if info.device_f32 else 0
        self.device: DeviceArrayView | None = (
            DeviceArrayView(
                dev_ptr, (self.poi_count, self.num_channels),
                self.device_id, self.schema_id, owner_runner=owner_runner,
            )
            if dev_ptr
            else None
        )

    @property
    def x(self) -> np.ndarray:
        return self.grid_xy[:, 0]

    @property
    def y(self) -> np.ndarray:
        return self.grid_xy[:, 1]

    @property
    def valid_mask(self) -> np.ndarray:
        z = self.zncc
        return np.isfinite(z) & (z >= 0.0)

    def __getattr__(self, name: str) -> np.ndarray:
        idx = self._field_index.get(name)
        if idx is None:
            raise AttributeError(f"StepOutput has no attribute {name!r}")
        if self.array is None:
            raise RuntimeError(
                f"host array unavailable for {name!r}: step() was called with device_view=True"
            )
        return self.array[:, idx]

    def as_dict(self, copy: bool = False) -> dict[str, np.ndarray]:
        if self.array is None:
            raise RuntimeError("host array unavailable: step() was called with device_view=True")
        out: dict[str, np.ndarray] = {
            "x": self.x.copy() if copy else self.x,
            "y": self.y.copy() if copy else self.y,
        }
        for name, idx in self._field_index.items():
            col = self.array[:, idx]
            out[name] = col.copy() if copy else col
        return out

    def copy(self) -> dict[str, np.ndarray]:
        return self.as_dict(copy=True)

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        if self.device is None:
            raise AttributeError("StepOutput has no GPU device buffer")
        return self.device.__cuda_array_interface__

    def __dlpack_device__(self) -> tuple[int, int]:
        if self.device is None:
            raise FastIcgnError("StepOutput has no GPU device buffer")
        return self.device.__dlpack_device__()

    def __dlpack__(self, stream: Any = None) -> Any:
        if self.device is None:
            raise FastIcgnError("StepOutput has no GPU device buffer")
        return self.device.__dlpack__(stream=stream)


class ReferenceState:
    """GPU-resident reference image, gradients, Hessians, and active POI grid."""

    def __init__(
        self,
        ref_frame: Any,
        *,
        subset: int | str | tuple[int, int] = 15,
        step: int = 1,
        shape_order: int = 1,
        interp: str = "auto",
        device_id: int = 0,
        compute_roi: tuple[int, int, int, int] | None = None,
        mask: np.ndarray | None = None,
        mask_policy: str = "subset",
        line_ys: list[int] | tuple[int, ...] | None = None,
        input_depth_bits: int = 0,
        input_align_left: bool = False,
        lib_path: str | Path | None = None,
        _lib: Any = None,
    ) -> None:
        self._lib = _lib if _lib is not None else load_capi(lib_path)
        self._handle: ctypes.c_void_p | None = None

        rx, ry = parse_subset_radii(subset)
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        if shape_order not in (1, 2):
            raise ValueError(f"shape_order must be 1 or 2, got {shape_order}")
        interp_key = interp.strip().lower()
        if interp_key not in _INTERP_MAP:
            raise ValueError(f"interp must be one of {sorted(_INTERP_MAP)}, got {interp!r}")
        if mask_policy not in ("subset", "center"):
            raise ValueError(f"mask_policy must be 'subset' or 'center', got {mask_policy!r}")

        cuda_info = _extract_cuda_f32_image(ref_frame)
        host_arr: np.ndarray | None = None
        if cuda_info is not None:
            dev_ptr, width, height = cuda_info
            row_stride = width * 4
            dtype_code = FASTICGN_DTYPE_FLOAT32
        else:
            host_arr, width, height, row_stride, dtype_code = _prepare_host_image(ref_frame)
            dev_ptr = 0

        cfg = FastIcgnRefConfig()
        cfg.width = width
        cfg.height = height
        cfg.row_stride_bytes = row_stride
        cfg.input_dtype = dtype_code
        cfg.input_depth_bits = int(input_depth_bits)
        cfg.input_align_left = 1 if input_align_left else 0
        cfg.subset_rx = rx
        cfg.subset_ry = ry
        cfg.step = int(step)
        cfg.shape_order = int(shape_order)
        cfg.interp_mode = _INTERP_MAP[interp_key]
        cfg.device_id = int(device_id)

        if compute_roi is not None:
            x0, x1, y0, y1 = (int(v) for v in compute_roi)
            cfg.roi_enabled = 1
            cfg.roi_x0, cfg.roi_x1, cfg.roi_y0, cfg.roi_y1 = x0, x1, y0, y1
        else:
            cfg.roi_enabled = 0

        mask_buf = None
        if mask is not None:
            mask_buf = np.ascontiguousarray(mask, dtype=np.uint8)
            if mask_buf.shape != (height, width):
                raise ValueError(f"mask shape {mask_buf.shape} != reference shape {(height, width)}")
            cfg.mask_u8 = mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        cfg.mask_policy_center = 1 if mask_policy == "center" else 0

        lines_buf = None
        if line_ys is not None and len(line_ys) > 0:
            lines_buf = np.ascontiguousarray(line_ys, dtype=np.int32)
            cfg.line_ys = lines_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            cfg.num_line_ys = int(lines_buf.size)
        else:
            cfg.num_line_ys = 0

        out_handle = ctypes.c_void_p()
        if cuda_info is not None:
            rc = self._lib.fasticgn_ref_create_device_f32(
                ctypes.cast(dev_ptr, ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(cfg),
                ctypes.byref(out_handle),
            )
            check_status(self._lib, rc, "fasticgn_ref_create_device_f32")
        else:
            assert host_arr is not None
            rc = self._lib.fasticgn_ref_create_host(
                ctypes.c_void_p(host_arr.ctypes.data),
                ctypes.byref(cfg),
                ctypes.byref(out_handle),
            )
            check_status(self._lib, rc, "fasticgn_ref_create_host")
        self._handle = out_handle

        n_pois = ctypes.c_int32(0)
        check_status(
            self._lib,
            self._lib.fasticgn_ref_poi_count(self._handle, ctypes.byref(n_pois)),
            "fasticgn_ref_poi_count",
        )
        self.poi_count = int(n_pois.value)

        xy_ptr = ctypes.POINTER(ctypes.c_int32)()
        check_status(
            self._lib,
            self._lib.fasticgn_ref_grid_xy(self._handle, ctypes.byref(xy_ptr)),
            "fasticgn_ref_grid_xy",
        )
        if self.poi_count == 0 or not xy_ptr:
            self.grid_xy = np.empty((0, 2), dtype=np.int32)
        else:
            # A copy: the library's grid ends with the reference handle.
            grid = np.ctypeslib.as_array(xy_ptr, shape=(self.poi_count, 2)).copy()
            grid.setflags(write=False)
            self.grid_xy = grid

        self.width = width
        self.height = height
        self.subset_rx = rx
        self.subset_ry = ry
        self.step = int(step)
        self.shape_order = int(shape_order)
        self.device_id = int(device_id)

    def close(self) -> None:
        if self._handle is not None:
            self._lib.fasticgn_ref_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "ReferenceState":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class SequenceRunner:
    """Zero-disk in-memory sequence runner bound to a :class:`ReferenceState`."""

    def __init__(
        self,
        ref: ReferenceState,
        *,
        conv_threshold: float = 0.001,
        max_iteration: int = 10,
        skip_fftcc: bool = True,
        poi_fallback: str = "always",
        temporal_extrapolation: bool = False,
        uncertainty: bool = False,
    ) -> None:
        if ref._handle is None:
            raise FastIcgnError("ReferenceState is closed")
        fb_key = poi_fallback.strip().lower()
        if fb_key not in _FALLBACK_MAP:
            raise ValueError(f"poi_fallback must be one of {sorted(_FALLBACK_MAP)}, got {poi_fallback!r}")

        self._ref = ref
        self._lib = ref._lib
        self._handle: ctypes.c_void_p | None = None
        self._host_buffer: _HostBuffer | None = None

        cfg = FastIcgnRunnerConfig()
        cfg.conv_threshold = float(conv_threshold)
        cfg.max_iteration = int(max_iteration)
        cfg.skip_fftcc = 1 if skip_fftcc else 0
        cfg.poi_fallback_mode = _FALLBACK_MAP[fb_key]
        cfg.temporal_extrapolation = 1 if temporal_extrapolation else 0
        cfg.enable_uncertainty = 1 if uncertainty else 0

        out_handle = ctypes.c_void_p()
        rc = self._lib.fasticgn_runner_create(
            ref._handle, ctypes.byref(cfg), ctypes.byref(out_handle)
        )
        check_status(self._lib, rc, "fasticgn_runner_create")
        self._handle = out_handle

    def reset(self) -> None:
        if self._handle is None:
            raise FastIcgnError("SequenceRunner is closed")
        check_status(
            self._lib, self._lib.fasticgn_runner_reset(self._handle), "fasticgn_runner_reset"
        )

    def step(self, frame: Any, *, device_view: bool = False) -> StepOutput:
        """Correlate one target frame and return a zero-copy :class:`StepOutput`.

        This overwrites the output buffer that the previous frame's arrays and
        tensors show.
        """
        if self._handle is None:
            raise FastIcgnError("SequenceRunner is closed")
        info = FastIcgnStepInfo()
        dev_only = 1 if device_view else 0
        cuda_info = _extract_cuda_f32_image(frame)
        if cuda_info is not None:
            dev_ptr, width, height = cuda_info
            if (width, height) != (self._ref.width, self._ref.height):
                raise ValueError(
                    f"target shape {(height, width)} != reference shape {(self._ref.height, self._ref.width)}"
                )
            rc = self._lib.fasticgn_runner_step_device_f32(
                self._handle,
                ctypes.cast(dev_ptr, ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(dev_only),
                ctypes.byref(info),
            )
            check_status(self._lib, rc, "fasticgn_runner_step_device_f32")
        else:
            host_arr, width, height, row_stride, dtype_code = _prepare_host_image(frame)
            if (width, height) != (self._ref.width, self._ref.height):
                raise ValueError(
                    f"target shape {(height, width)} != reference shape {(self._ref.height, self._ref.width)}"
                )
            rc = self._lib.fasticgn_runner_step_host(
                self._handle,
                ctypes.c_void_p(host_arr.ctypes.data),
                ctypes.c_int32(row_stride),
                ctypes.c_int32(dtype_code),
                ctypes.c_int32(dev_only),
                ctypes.byref(info),
            )
            check_status(self._lib, rc, "fasticgn_runner_step_host")
        if device_view and not info.device_f32:
            raise FastIcgnError(
                "device_view=True needs a CUDA build of the FastICGN library; "
                "this one returned no device buffer"
            )
        if not device_view and self._host_buffer is None:
            self._host_buffer = _HostBuffer(
                self._lib, self._handle, (int(info.poi_count), int(info.num_channels))
            )
        return StepOutput(
            info, self._ref.grid_xy,
            host_buffer=None if device_view else self._host_buffer, owner_runner=self,
        )

    def close(self) -> None:
        """End the runner. What NumPy arrays and DLPack tensors still use stays allocated."""
        self._host_buffer = None
        if self._handle is not None:
            self._lib.fasticgn_runner_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "SequenceRunner":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
