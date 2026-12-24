# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Low-level ctypes bindings for ``libfasticgn_capi.so`` (C99 + DLPack ABI).

Structure layouts and function prototypes match
``include/opencorr-gpu/fasticgn_c_api.h`` field-for-field.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from pathlib import Path
from typing import Any

# ── C99 ABI constants (include/opencorr-gpu/fasticgn_c_api.h) ──

FASTICGN_DTYPE_UINT8 = 0
FASTICGN_DTYPE_UINT16 = 1
FASTICGN_DTYPE_FLOAT32 = 2

FASTICGN_INTERP_AUTO = 0
FASTICGN_INTERP_LUT = 1
FASTICGN_INTERP_ONTHEFLY = 2
FASTICGN_INTERP_QUINTIC = 3

FASTICGN_FALLBACK_NONE = 0
FASTICGN_FALLBACK_ALWAYS = 1
FASTICGN_FALLBACK_BACKOFF = 2

FASTICGN_SCHEMA_FIRST28 = 0
FASTICGN_SCHEMA_FIRST_UNCERT44 = 1
FASTICGN_SCHEMA_SECOND52 = 2

# DLPack device / dtype codes (standard DLPack C ABI)
DLDEVICE_CPU = 1
DLDEVICE_CUDA = 2
DLDEVICE_CUDA_HOST = 3

DLDTYPE_INT = 0
DLDTYPE_UINT = 1
DLDTYPE_FLOAT = 2

SCHEMA_CHANNELS: dict[int, tuple[str, ...]] = {
    FASTICGN_SCHEMA_FIRST28: ("u", "v", "ux", "uy", "vx", "vy", "zncc"),
    FASTICGN_SCHEMA_FIRST_UNCERT44: (
        "u", "v", "ux", "uy", "vx", "vy", "zncc",
        "sigma_u", "sigma_v", "sigma_uy", "cov_u_uy",
    ),
    FASTICGN_SCHEMA_SECOND52: (
        "u", "ux", "uy", "uxx", "uxy", "uyy",
        "v", "vx", "vy", "vxx", "vxy", "vyy", "zncc",
    ),
}


class FastIcgnError(RuntimeError):
    """Raised when ``libfasticgn_capi`` returns a non-zero status code."""


# ── Exact C99 ctypes structures ──

class FastIcgnRefConfig(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("row_stride_bytes", ctypes.c_int32),
        ("input_dtype", ctypes.c_int32),
        ("input_depth_bits", ctypes.c_int32),
        ("input_align_left", ctypes.c_int32),
        ("subset_rx", ctypes.c_int32),
        ("subset_ry", ctypes.c_int32),
        ("step", ctypes.c_int32),
        ("shape_order", ctypes.c_int32),
        ("interp_mode", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("roi_enabled", ctypes.c_int32),
        ("roi_x0", ctypes.c_int32),
        ("roi_x1", ctypes.c_int32),
        ("roi_y0", ctypes.c_int32),
        ("roi_y1", ctypes.c_int32),
        ("mask_u8", ctypes.POINTER(ctypes.c_uint8)),
        ("mask_policy_center", ctypes.c_int32),
        ("line_ys", ctypes.POINTER(ctypes.c_int32)),
        ("num_line_ys", ctypes.c_int32),
    ]


class FastIcgnRunnerConfig(ctypes.Structure):
    _fields_ = [
        ("conv_threshold", ctypes.c_float),
        ("max_iteration", ctypes.c_int32),
        ("skip_fftcc", ctypes.c_int32),
        ("poi_fallback_mode", ctypes.c_int32),
        ("temporal_extrapolation", ctypes.c_int32),
        ("enable_uncertainty", ctypes.c_int32),
    ]


class FastIcgnStepInfo(ctypes.Structure):
    _fields_ = [
        ("poi_count", ctypes.c_int32),
        ("num_channels", ctypes.c_int32),
        ("schema_id", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("valid_count", ctypes.c_uint32),
        ("bad_count", ctypes.c_uint32),
        ("fallback_submitted", ctypes.c_uint32),
        ("fallback_recovered", ctypes.c_uint32),
        ("used_frame_fallback", ctypes.c_uint32),
        ("gpu_sec", ctypes.c_double),
        ("host_pinned_f32", ctypes.POINTER(ctypes.c_float)),
        ("device_f32", ctypes.POINTER(ctypes.c_float)),
    ]


# ── Standard DLPack C ABI structs ──

class DLDevice(ctypes.Structure):
    _fields_ = [
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
    ]


class DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class DLManagedTensor(ctypes.Structure):
    pass


_DLPACK_DELETER_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensor))
DLManagedTensor._fields_ = [
    ("dl_tensor", DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DLPACK_DELETER_FN),
]


# ── PyCapsule bridge for __dlpack__ ──

# CRITICAL: capsule destructor receives a dying PyObject* (refcount == 0), so
# its argtype MUST be c_void_p (not py_object) to avoid refcount resurrection/double-free.
_PYCAPSULE_DESTRUCTOR = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _PYCAPSULE_DESTRUCTOR]
_PyCapsule_New.restype = ctypes.py_object

_PyCapsule_IsValid = ctypes.pythonapi.PyCapsule_IsValid
_PyCapsule_IsValid.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_PyCapsule_IsValid.restype = ctypes.c_int

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p

_DLPACK_CAPSULE_NAME = b"dltensor"


@_PYCAPSULE_DESTRUCTOR
def _dlpack_capsule_destructor(capsule_ptr: int) -> None:
    if capsule_ptr and _PyCapsule_IsValid(capsule_ptr, _DLPACK_CAPSULE_NAME):
        ptr = _PyCapsule_GetPointer(capsule_ptr, _DLPACK_CAPSULE_NAME)
        if ptr:
            dlm = ctypes.cast(ptr, ctypes.POINTER(DLManagedTensor))
            deleter = dlm.contents.deleter
            if deleter:
                deleter(dlm)


def wrap_dlmanaged_tensor_capsule(dlm_ptr: Any) -> Any:
    """Wrap a ``DLManagedTensor*`` in a standard ``"dltensor"`` PyCapsule."""
    raw_addr = ctypes.cast(dlm_ptr, ctypes.c_void_p).value
    if not raw_addr:
        raise FastIcgnError("fasticgn_runner_export_dlpack returned a null DLManagedTensor")
    return _PyCapsule_New(raw_addr, _DLPACK_CAPSULE_NAME, _dlpack_capsule_destructor)


# ── Library discovery & prototype binding ──

_CAPI_CACHE: dict[str, ctypes.CDLL] = {}


def _candidate_library_paths() -> list[Path]:
    candidates: list[Path] = []
    env_path = os.environ.get("FASTICGN_CAPI_LIB")
    if env_path:
        candidates.append(Path(env_path))
    lib_names = ("libfasticgn_capi.so", "libfasticgn_capi.dylib")
    repo_root = Path(__file__).resolve().parents[2]
    for preset in ("cuda-release", "cuda-fftw", "cuda-tests", "cuda-portable", "cpu-only"):
        for name in lib_names:
            candidates.append(repo_root / "build" / preset / name)
    for name in lib_names:
        candidates.append(repo_root / "build" / name)
        candidates.append(Path(sys.prefix) / "lib" / name)
        candidates.append(Path("/usr/local/lib") / name)
    return candidates


def find_capi_library(lib_path: str | Path | None = None) -> Path | None:
    """Locate ``libfasticgn_capi.so`` if available on this host."""
    if lib_path is not None:
        p = Path(lib_path)
        return p if p.is_file() else None
    for candidate in _candidate_library_paths():
        if candidate.is_file():
            return candidate
    found = ctypes.util.find_library("fasticgn_capi")
    if found:
        return Path(found)
    return None


def configure_capi_prototypes(lib: Any) -> Any:
    """Attach exact C99 argtypes/restype to a CDLL or compatible mock library."""
    c_void_p = ctypes.c_void_p
    c_int32 = ctypes.c_int32
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_int32_p = ctypes.POINTER(ctypes.c_int32)
    dlm_pp = ctypes.POINTER(ctypes.POINTER(DLManagedTensor))

    lib.fasticgn_last_error.argtypes = []
    lib.fasticgn_last_error.restype = ctypes.c_char_p

    lib.fasticgn_ref_create_host.argtypes = [
        c_void_p, ctypes.POINTER(FastIcgnRefConfig), ctypes.POINTER(c_void_p),
    ]
    lib.fasticgn_ref_create_host.restype = ctypes.c_int

    lib.fasticgn_ref_create_device_f32.argtypes = [
        c_float_p, ctypes.POINTER(FastIcgnRefConfig), ctypes.POINTER(c_void_p),
    ]
    lib.fasticgn_ref_create_device_f32.restype = ctypes.c_int

    lib.fasticgn_ref_poi_count.argtypes = [c_void_p, c_int32_p]
    lib.fasticgn_ref_poi_count.restype = ctypes.c_int

    lib.fasticgn_ref_grid_xy.argtypes = [c_void_p, ctypes.POINTER(c_int32_p)]
    lib.fasticgn_ref_grid_xy.restype = ctypes.c_int

    lib.fasticgn_ref_destroy.argtypes = [c_void_p]
    lib.fasticgn_ref_destroy.restype = None

    lib.fasticgn_runner_create.argtypes = [
        c_void_p, ctypes.POINTER(FastIcgnRunnerConfig), ctypes.POINTER(c_void_p),
    ]
    lib.fasticgn_runner_create.restype = ctypes.c_int

    lib.fasticgn_runner_reset.argtypes = [c_void_p]
    lib.fasticgn_runner_reset.restype = ctypes.c_int

    lib.fasticgn_runner_step_host.argtypes = [
        c_void_p, c_void_p, c_int32, c_int32, c_int32, ctypes.POINTER(FastIcgnStepInfo),
    ]
    lib.fasticgn_runner_step_host.restype = ctypes.c_int

    lib.fasticgn_runner_step_device_f32.argtypes = [
        c_void_p, c_float_p, c_int32, ctypes.POINTER(FastIcgnStepInfo),
    ]
    lib.fasticgn_runner_step_device_f32.restype = ctypes.c_int

    lib.fasticgn_runner_export_dlpack.argtypes = [c_void_p, c_int32, dlm_pp]
    lib.fasticgn_runner_export_dlpack.restype = ctypes.c_int

    lib.fasticgn_runner_destroy.argtypes = [c_void_p]
    lib.fasticgn_runner_destroy.restype = None
    return lib


def load_capi(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Load and cache ``libfasticgn_capi.so`` with configured prototypes."""
    resolved = find_capi_library(lib_path)
    if resolved is None:
        raise FileNotFoundError(
            "libfasticgn_capi.so not found; build FastICGN or set FASTICGN_CAPI_LIB"
        )
    key = str(resolved.resolve())
    cached = _CAPI_CACHE.get(key)
    if cached is not None:
        return cached
    lib = ctypes.CDLL(key)
    configure_capi_prototypes(lib)
    _CAPI_CACHE[key] = lib
    return lib


def check_status(lib: Any, rc: int, action: str) -> None:
    if rc != 0:
        msg_raw = lib.fasticgn_last_error()
        msg = msg_raw.decode("utf-8", errors="replace") if isinstance(msg_raw, (bytes, bytearray)) else str(msg_raw or "")
        raise FastIcgnError(f"{action} failed (rc={rc}): {msg or 'unknown error'}")
