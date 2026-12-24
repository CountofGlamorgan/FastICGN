# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit tests for the FastICGN 2.0 Python package (python/fasticgn) and multi-schema .ocraw I/O."""

from __future__ import annotations

import ctypes
import gc
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (str(REPO_ROOT / "python"), str(REPO_ROOT / "pipeline")):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

if np is not None:
    import fasticgn
    from fasticgn import _capi
    from fasticgn.fullfield import summarize_fullfield_run
    from fasticgn.io import (
        RAW_PACK_FILE_NAME,
        RAW_PACK_GRID_DTYPE,
        RAW_PACK_HEADER_BYTES,
        RAW_PACK_MAGIC,
        RAW_PACK_MANIFEST_NAME,
        RAW_PACK_SCHEMAS,
        RawFormatError,
        RawPackReader,
        read_raw_pack_header,
    )
    from fasticgn.streaming import (
        DeviceArrayView,
        ReferenceState,
        SequenceRunner,
        parse_subset_radii,
    )
    from fasticgn.transect import extract_profile, propagate_cod_uncertainty

_REQUIRES_NUMPY = unittest.skipIf(
    np is None,
    "requires numpy (pass --python <venv-python> to run full suite)",
)


def write_synthetic_ocraw(
    directory: Path,
    *,
    schema: int,
    xs: np.ndarray,
    ys: np.ndarray,
    frames: list[np.ndarray],
    frame_numbers: list[int] | None = None,
) -> Path:
    """Write a page-aligned 4096-byte OCRP frames.ocraw container for Schema 0, 1, or 2."""
    _, dtype = RAW_PACK_SCHEMAS[schema]
    n_pois = int(xs.size)
    n_frames = len(frames)
    grid = np.empty(n_pois, dtype=RAW_PACK_GRID_DTYPE)
    grid["x"] = np.asarray(xs, dtype=np.int32)
    grid["y"] = np.asarray(ys, dtype=np.int32)
    grid_offset = RAW_PACK_HEADER_BYTES
    grid_bytes = grid.nbytes
    data_offset = ((grid_offset + grid_bytes + 4095) // 4096) * 4096
    frame_bytes = n_pois * dtype.itemsize
    frame_stride = ((frame_bytes + 4095) // 4096) * 4096
    hdr = bytearray(RAW_PACK_HEADER_BYTES)
    hdr[0:4] = RAW_PACK_MAGIC
    struct.pack_into(
        "<7I4Q",
        hdr,
        4,
        1,
        0,
        dtype.itemsize,
        n_frames,
        n_pois,
        RAW_PACK_HEADER_BYTES,
        schema,
        grid_offset,
        data_offset,
        frame_stride,
        frame_bytes,
    )
    pack_path = directory / RAW_PACK_FILE_NAME
    with pack_path.open("wb") as fh:
        fh.write(hdr)
        fh.write(grid.tobytes())
        if data_offset > grid_offset + grid_bytes:
            fh.write(b"\x00" * (data_offset - (grid_offset + grid_bytes)))
        for arr in frames:
            structured = np.asarray(arr, dtype=dtype)
            assert structured.shape == (n_pois,)
            raw_f = structured.tobytes()
            fh.write(raw_f)
            if frame_stride > len(raw_f):
                fh.write(b"\x00" * (frame_stride - len(raw_f)))
    if frame_numbers is not None:
        schema_name, _ = RAW_PACK_SCHEMAS[schema]
        manifest = {
            "format": "opencorr-gpu-raw-pack-v1",
            "endianness": "little",
            "schema_id": schema,
            "schema": schema_name,
            "record_bytes": dtype.itemsize,
            "container": RAW_PACK_FILE_NAME,
            "frames": [
                {"index": idx, "output_name": f"frame_{fno:04d}.bin"}
                for idx, fno in enumerate(frame_numbers)
            ],
        }
        (directory / RAW_PACK_MANIFEST_NAME).write_text(
            json.dumps(manifest), encoding="utf-8"
        )
    return pack_path


def write_pack_ledger(
    directory: Path, indices: list[int], frame_numbers: list[int], *, tail: str = "", **override: Any
) -> None:
    """Write .opencorr-state/pack_commits.jsonl as the binary does: one line per written frame."""
    hdr = read_raw_pack_header(directory / RAW_PACK_FILE_NAME)
    lines = []
    for index in indices:
        record = {
            "algorithm": "xxh3-128", "bytes": hdr["frame_bytes"], "digest": "0" * 32, "frame_index": index,
            "key": f"frame/frame_{frame_numbers[index]:06d}.csv",
            "offset": hdr["data_offset"] + index * hdr["frame_stride"], "rows": hdr["poi_count"], "schema_version": 1,
        }
        lines.append(json.dumps({**record, **override}) + "\n")
    state = directory / ".opencorr-state"
    state.mkdir(exist_ok=True)
    (state / "pack_commits.jsonl").write_text("".join(lines) + tail, encoding="utf-8")


class FakeCApiLib:
    """In-process ctypes-compatible fake of libfasticgn_capi.so implementing Seam 4.

    Memory without a holder is overwritten with FREED and kept, so that a test reads
    the marker where a program would read freed memory. A handle holds its memory, a
    runner holds its reference, and an exported tensor holds its runner's memory.
    """

    FREED = -99
    _alive: list["FakeCApiLib"] = []  # a tensor that a failed test leaves behind still calls its deleter

    def __init__(self) -> None:
        self._next_handle = 100
        self.refs: dict[int, dict[str, Any]] = {}
        self.runners: dict[int, dict[str, Any]] = {}
        self.last_error = b""
        self.dlpack_deletes = 0
        self._tensors: dict[int, tuple[Any, ...]] = {}
        self.freed: list[dict[str, Any]] = []
        self._c_deleter = _capi._DLPACK_DELETER_FN(self._on_dlpack_delete)
        self._alive.append(self)

    def _on_dlpack_delete(self, dlm_ptr: Any) -> None:
        if dlm_ptr:
            self.dlpack_deletes += 1
            self._release(self._tensors.pop(ctypes.addressof(dlm_ptr.contents))[0])

    def _release(self, memory: dict[str, Any]) -> None:
        memory["holders"] -= 1
        if memory["holders"] == 0:
            memory["buffer"].fill(self.FREED)
            self.freed.append(memory)
            if "ref" in memory:
                self._release(memory["ref"])

    def fasticgn_last_error(self) -> bytes:
        return self.last_error

    def fasticgn_ref_create_host(self, ref_pixels, cfg_ptr, out_ref_ptr) -> int:
        cfg = getattr(cfg_ptr, '_obj', cfg_ptr)
        if cfg.subset_rx <= 0 or cfg.subset_ry <= 0:
            self.last_error = b"invalid subset radii"
            return -1
        if cfg.num_line_ys > 0 and cfg.line_ys:
            ys = [int(cfg.line_ys[i]) for i in range(cfg.num_line_ys)]
            xs = [10, 12, 14]
        else:
            ys = [10, 20]
            xs = [10, 20, 30]
        grid = np.array([[x, y] for y in ys for x in xs], dtype=np.int32)
        handle = self._next_handle
        self._next_handle += 1
        self.refs[handle] = {
            "width": int(cfg.width),
            "height": int(cfg.height),
            "stride": int(cfg.row_stride_bytes),
            "dtype": int(cfg.input_dtype),
            "rx": int(cfg.subset_rx),
            "ry": int(cfg.subset_ry),
            "interp_mode": int(cfg.interp_mode),
            "shape_order": int(cfg.shape_order),
            "roi_enabled": int(cfg.roi_enabled),
            "compute_roi": (int(cfg.roi_x0), int(cfg.roi_x1), int(cfg.roi_y0), int(cfg.roi_y1)),
            "has_mask": bool(cfg.mask_u8),
            "mask_policy_center": int(cfg.mask_policy_center),
            "device_id": int(cfg.device_id),
            "grid": grid,
            "ref_is_device": False,
            "buffer": grid,
            "holders": 1,
        }
        getattr(out_ref_ptr, '_obj', out_ref_ptr).value = handle
        return 0

    def fasticgn_ref_create_device_f32(self, d_ref_f32, cfg_ptr, out_ref_ptr) -> int:
        rc = self.fasticgn_ref_create_host(d_ref_f32, cfg_ptr, out_ref_ptr)
        if rc == 0:
            self.refs[getattr(out_ref_ptr, '_obj', out_ref_ptr).value]["ref_is_device"] = True
        return rc

    def fasticgn_ref_poi_count(self, ref_handle, out_count_ptr) -> int:
        getattr(out_count_ptr, '_obj', out_count_ptr).value = int(self.refs[int(ref_handle.value)]["grid"].shape[0])
        return 0

    def fasticgn_ref_grid_xy(self, ref_handle, out_xy_ptr_ptr) -> int:
        grid = self.refs[int(ref_handle.value)]["grid"]
        ptr_obj = getattr(out_xy_ptr_ptr, "_obj", out_xy_ptr_ptr); ctypes.memmove(ctypes.addressof(ptr_obj), ctypes.addressof(ctypes.c_void_p(grid.ctypes.data)), ctypes.sizeof(ctypes.c_void_p))
        return 0

    def fasticgn_ref_destroy(self, ref_handle) -> None:
        self._release(self.refs.pop(int(ref_handle.value)))

    def fasticgn_runner_create(self, ref_handle, cfg_ptr, out_runner_ptr) -> int:
        ref = self.refs[int(ref_handle.value)]
        uncert = int(getattr(cfg_ptr, '_obj', cfg_ptr).enable_uncertainty) != 0
        if ref["shape_order"] == 2 and uncert:
            self.last_error = b"uncertainty unsupported for shape_order=2"
            return -1
        if ref["shape_order"] == 2:
            schema, ncols = _capi.FASTICGN_SCHEMA_SECOND52, 13
        elif uncert:
            schema, ncols = _capi.FASTICGN_SCHEMA_FIRST_UNCERT44, 11
        else:
            schema, ncols = _capi.FASTICGN_SCHEMA_FIRST28, 7
        n_pois = int(ref["grid"].shape[0])
        host_buf = np.zeros((n_pois, ncols), dtype=np.float32)
        handle = self._next_handle
        self._next_handle += 1
        self.runners[handle] = {
            "ref": ref,
            "schema": schema,
            "ncols": ncols,
            "n_pois": n_pois,
            "frame_index": 0,
            "host_buf": host_buf,
            "buffer": host_buf,
            "holders": 1,
            "device_ptr": 0x7F001000 + handle * 0x1000,
            "device_id": ref["device_id"],
            "poi_fallback_mode": int(getattr(cfg_ptr, '_obj', cfg_ptr).poi_fallback_mode),
        }
        ref["holders"] += 1
        getattr(out_runner_ptr, '_obj', out_runner_ptr).value = handle
        return 0

    def _populate_step(self, runner: dict[str, Any], info_ptr, *, device_only: bool) -> int:
        runner["frame_index"] += 1
        fidx = runner["frame_index"]
        buf = runner["host_buf"]
        n = runner["n_pois"]
        schema = runner["schema"]
        buf.fill(0.0)
        if schema == _capi.FASTICGN_SCHEMA_FIRST28:
            buf[:, 0] = 0.25 * fidx + np.arange(n, dtype=np.float32) * 0.01
            buf[:, 1] = -0.10 * fidx
            buf[:, 2] = 0.002
            buf[:, 3] = 0.003
            buf[:, 4] = -0.001
            buf[:, 5] = 0.004
            buf[:, 6] = 0.995
        elif schema == _capi.FASTICGN_SCHEMA_FIRST_UNCERT44:
            buf[:, 0] = 0.5 * fidx
            buf[:, 1] = 0.1 * fidx
            buf[:, 6] = 0.992
            buf[:, 7] = 0.012
            buf[:, 8] = 0.015
            buf[:, 9] = 0.002
            buf[:, 10] = -1.0e-5
        else:
            buf[:, 0] = 0.75 * fidx
            buf[:, 3] = 0.0005
            buf[:, 6] = -0.20 * fidx
            buf[:, 11] = -0.0004
            buf[:, 12] = 0.997
        info = getattr(info_ptr, '_obj', info_ptr)
        info.poi_count = n
        info.num_channels = runner["ncols"]
        info.schema_id = schema
        info.device_id = runner["device_id"]
        info.valid_count = n
        info.bad_count = 0
        info.fallback_submitted = 0
        info.fallback_recovered = 0
        info.used_frame_fallback = 0
        info.gpu_sec = 0.0004
        info.host_pinned_f32 = None if device_only else buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        info.device_f32 = ctypes.cast(ctypes.c_void_p(runner["device_ptr"]), ctypes.POINTER(ctypes.c_float))
        return 0

    def fasticgn_runner_step_host(self, runner_handle, tar_pixels, stride, dtype, device_only, out_info_ptr) -> int:
        return self._populate_step(self.runners[int(runner_handle.value)], out_info_ptr, device_only=bool(device_only))

    def fasticgn_runner_step_device_f32(self, runner_handle, d_tar_f32, device_only, out_info_ptr) -> int:
        return self._populate_step(self.runners[int(runner_handle.value)], out_info_ptr, device_only=bool(device_only))

    def fasticgn_runner_export_dlpack(self, runner_handle, on_device, out_dlm_ptr) -> int:
        runner = self.runners[int(runner_handle.value)]
        shape_arr = (ctypes.c_int64 * 2)(runner["n_pois"], runner["ncols"])
        strides_arr = (ctypes.c_int64 * 2)(runner["ncols"], 1)
        dlm = _capi.DLManagedTensor()
        dlm.dl_tensor.data = ctypes.c_void_p(runner["device_ptr"] if on_device else runner["host_buf"].ctypes.data)
        dlm.dl_tensor.device = _capi.DLDevice(device_type=2 if on_device else 1, device_id=runner["device_id"])
        dlm.dl_tensor.ndim = 2
        dlm.dl_tensor.dtype = _capi.DLDataType(code=2, bits=32, lanes=1)
        dlm.dl_tensor.shape = ctypes.cast(shape_arr, ctypes.POINTER(ctypes.c_int64))
        dlm.dl_tensor.strides = ctypes.cast(strides_arr, ctypes.POINTER(ctypes.c_int64))
        dlm.dl_tensor.byte_offset = 0
        dlm.manager_ctx = None
        dlm.deleter = self._c_deleter
        self._tensors[ctypes.addressof(dlm)] = (runner, dlm, shape_arr, strides_arr)
        runner["holders"] += 1
        ptr_obj = getattr(out_dlm_ptr, "_obj", out_dlm_ptr); ctypes.memmove(ctypes.addressof(ptr_obj), ctypes.addressof(ctypes.c_void_p(ctypes.addressof(dlm))), ctypes.sizeof(ctypes.c_void_p))
        return 0

    def fasticgn_runner_reset(self, runner_handle) -> int:
        self.runners[int(runner_handle.value)]["frame_index"] = 0
        return 0

    def fasticgn_runner_destroy(self, runner_handle) -> None:
        self._release(self.runners.pop(int(runner_handle.value)))


class FakeCudaArray:
    """Minimal __cuda_array_interface__ v3 wrapper for testing device-side inputs."""

    def __init__(self, shape: tuple[int, int], ptr: int = 0x7F100000) -> None:
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": "<f4",
            "data": (ptr, True),
            "strides": None,
            "version": 3,
        }


@_REQUIRES_NUMPY
class CApiAndStreamingTests(unittest.TestCase):
    def test_ctypes_struct_layouts_match_seam4(self) -> None:
        ref_fields = [name for name, _ in _capi.FastIcgnRefConfig._fields_]
        self.assertEqual(
            ref_fields,
            [
                "width", "height", "row_stride_bytes", "input_dtype", "input_depth_bits",
                "input_align_left", "subset_rx", "subset_ry", "step", "shape_order",
                "interp_mode", "device_id", "roi_enabled", "roi_x0", "roi_x1", "roi_y0",
                "roi_y1", "mask_u8", "mask_policy_center", "line_ys", "num_line_ys",
            ],
        )
        run_fields = [name for name, _ in _capi.FastIcgnRunnerConfig._fields_]
        self.assertEqual(
            run_fields,
            [
                "conv_threshold", "max_iteration", "skip_fftcc",
                "poi_fallback_mode", "temporal_extrapolation", "enable_uncertainty",
            ],
        )
        step_fields = [name for name, _ in _capi.FastIcgnStepInfo._fields_]
        self.assertEqual(
            step_fields,
            [
                "poi_count", "num_channels", "schema_id", "device_id",
                "valid_count", "bad_count", "fallback_submitted", "fallback_recovered",
                "used_frame_fallback", "gpu_sec", "host_pinned_f32", "device_f32",
            ],
        )

    def test_parse_subset_radii_square_and_rectangular(self) -> None:
        self.assertEqual(parse_subset_radii(15), (7, 7))
        self.assertEqual(parse_subset_radii("31x11"), (15, 5))
        self.assertEqual(parse_subset_radii("21X15"), (10, 7))
        self.assertEqual(parse_subset_radii((15, 5)), (15, 5))
        with self.assertRaises(ValueError):
            parse_subset_radii(16)
        with self.assertRaises(ValueError):
            parse_subset_radii("30x11")

    def test_streaming_zero_copy_host_views_all_three_schemas(self) -> None:
        fake = FakeCApiLib()
        ref_img = np.zeros((48, 64), dtype=np.uint16)
        mask = np.ones((48, 64), dtype=np.uint8)

        with ReferenceState(
            ref_img,
            subset="31x11",
            interp="onthefly",
            compute_roi=(4, 60, 4, 44),
            mask=mask,
            mask_policy="center",
            line_ys=[12, 24],
            input_depth_bits=12,
            input_align_left=True,
            _lib=fake,
        ) as ref:
            self.assertEqual(ref.poi_count, 6)
            self.assertEqual(ref.grid_xy.shape, (6, 2))
            self.assertEqual(fake.refs[ref._handle.value]["rx"], 15)
            self.assertEqual(fake.refs[ref._handle.value]["ry"], 5)
            self.assertEqual(fake.refs[ref._handle.value]["compute_roi"], (4, 60, 4, 44))
            self.assertTrue(fake.refs[ref._handle.value]["has_mask"])
            self.assertEqual(fake.refs[ref._handle.value]["mask_policy_center"], 1)
            with SequenceRunner(ref, poi_fallback="backoff") as runner:
                out1 = runner.step(ref_img)
                self.assertEqual(out1.schema_id, _capi.FASTICGN_SCHEMA_FIRST28)
                self.assertEqual(out1.array.shape, (6, 7))
                pinned = fake.runners[runner._handle.value]["host_buf"]
                self.assertTrue(np.shares_memory(out1.array, pinned))
                self.assertTrue(np.shares_memory(out1.u, pinned))
                self.assertAlmostEqual(float(out1.u[0]), 0.25, places=6)
                self.assertAlmostEqual(float(out1.zncc[0]), 0.995, places=6)
                self.assertTrue(np.all(out1.valid_mask))
                copied = out1.copy()
                self.assertFalse(np.shares_memory(copied["u"], pinned))
                runner.reset()
                out_reset = runner.step(ref_img)
                self.assertAlmostEqual(float(out_reset.u[0]), 0.25, places=6)

        for interp, mode in (("auto", 0), ("lut", 1), ("onthefly", 2), ("quintic", 3)):
            with ReferenceState(np.zeros((48, 64), dtype=np.uint8), subset=15, interp=interp, _lib=fake) as ref:
                self.assertEqual(fake.refs[ref._handle.value]["interp_mode"], mode)
        with self.assertRaises(ValueError):
            ReferenceState(np.zeros((48, 64), dtype=np.uint8), subset=15, interp="septic", _lib=fake)

        with ReferenceState(np.zeros((48, 64), dtype=np.uint8), subset=15, _lib=fake) as ref:
            with SequenceRunner(ref, uncertainty=True) as runner:
                out = runner.step(np.zeros((48, 64), dtype=np.uint8))
                self.assertEqual(out.schema_id, _capi.FASTICGN_SCHEMA_FIRST_UNCERT44)
                self.assertEqual(out.array.shape[1], 11)
                self.assertAlmostEqual(float(out.sigma_u[0]), 0.012, places=6)
                self.assertAlmostEqual(float(out.sigma_uy[0]), 0.002, places=6)
                self.assertAlmostEqual(float(out.cov_u_uy[0]), -1.0e-5, places=7)

        with ReferenceState(np.zeros((48, 64), dtype=np.float32), subset=15, shape_order=2, _lib=fake) as ref:
            with SequenceRunner(ref) as runner:
                out = runner.step(np.zeros((48, 64), dtype=np.float32))
                self.assertEqual(out.schema_id, _capi.FASTICGN_SCHEMA_SECOND52)
                self.assertEqual(out.array.shape[1], 13)
                self.assertAlmostEqual(float(out.uxx[0]), 0.0005, places=6)
                self.assertAlmostEqual(float(out.vyy[0]), -0.0004, places=6)
                self.assertAlmostEqual(float(out.zncc[0]), 0.997, places=6)

    def test_streaming_device_view_cuda_array_interface_and_dlpack_deleter(self) -> None:
        fake = FakeCApiLib()
        dev_ref = FakeCudaArray((48, 64), ptr=0x7F200000)
        dev_tar = FakeCudaArray((48, 64), ptr=0x7F300000)
        with ReferenceState(dev_ref, subset=15, device_id=1, _lib=fake) as ref:
            self.assertTrue(fake.refs[ref._handle.value]["ref_is_device"])
            with SequenceRunner(ref, uncertainty=True) as runner:
                out = runner.step(dev_tar, device_view=True)
                self.assertIsNotNone(out.device)
                self.assertIsInstance(out.device, DeviceArrayView)
                cai = out.__cuda_array_interface__
                self.assertEqual(cai["version"], 3)
                self.assertEqual(cai["typestr"], "<f4")
                self.assertEqual(cai["shape"], (ref.poi_count, 11))
                self.assertTrue(cai["data"][1])
                self.assertGreater(cai["data"][0], 0)
                self.assertEqual(out.__dlpack_device__(), (2, 1))
                self.assertEqual(out.device.column_index("sigma_u"), 7)
                self.assertEqual(fake.dlpack_deletes, 0)
                cap = out.__dlpack__()
                self.assertEqual(type(cap).__name__, "PyCapsule")
                del cap
                gc.collect()
                self.assertEqual(fake.dlpack_deletes, 1)

    def test_numpy_arrays_keep_the_output_buffer_until_the_last_one_is_gone(self) -> None:
        # code-review-2026-12-22 R07.
        frame = np.zeros((48, 64), dtype=np.uint8)

        def temporary_runner(ref):
            return SequenceRunner(ref).step(frame).u

        def slice_of_an_array(ref):
            return SequenceRunner(ref).step(frame).array[2:5, 0]

        def explicit_close(ref):
            runner = SequenceRunner(ref)
            out = runner.step(frame)
            runner.close()
            return out.u

        for take, first_poi in ((temporary_runner, 0), (slice_of_an_array, 2), (explicit_close, 0)):
            with self.subTest(case=take.__name__):
                fake = FakeCApiLib()
                kept = take(ReferenceState(frame, subset=15, _lib=fake))
                gc.collect()
                self.assertEqual((fake.refs, fake.runners), ({}, {}))
                np.testing.assert_allclose(kept, 0.25 + 0.01 * (first_poi + np.arange(len(kept))), rtol=1e-6)
                self.assertEqual(fake.freed, [])
                del kept
                gc.collect()
                self.assertEqual(len(fake.freed), 2)  # the runner's memory and its reference

        # The next step writes into the same buffer; only a copy keeps the first frame.
        fake = FakeCApiLib()
        with ReferenceState(frame, subset=15, _lib=fake) as ref, SequenceRunner(ref) as runner:
            out = runner.step(frame)
            copied = out.copy()
            runner.step(frame)
            self.assertAlmostEqual(float(out.u[0]), 0.50, places=6)
            self.assertAlmostEqual(float(copied["u"][0]), 0.25, places=6)

        # The coordinates do not end with the reference either.
        fake = FakeCApiLib()
        grid = ReferenceState(frame, subset=15, _lib=fake).grid_xy
        gc.collect()
        self.assertEqual(len(fake.freed), 1)
        self.assertEqual(grid[:, 0].tolist(), [10, 20, 30, 10, 20, 30])

    def test_gpu_views_of_a_closed_runner(self) -> None:
        # code-review-2026-12-22 R07. A DLPack consumer holds the memory until it calls the
        # deleter; an array-interface pointer holds nothing, so it is refused.
        fake = FakeCApiLib()
        frame = np.zeros((48, 64), dtype=np.uint8)
        runner = SequenceRunner(ReferenceState(frame, subset=15, _lib=fake))
        out = runner.step(frame, device_view=True)
        capsule = out.__dlpack__()
        runner.close()
        with self.assertRaisesRegex(_capi.FastIcgnError, "closed"):
            getattr(out, "__cuda_array_interface__")
        with self.assertRaisesRegex(_capi.FastIcgnError, "closed"):
            out.__dlpack__()

        pointer = _capi._PyCapsule_GetPointer(id(capsule), b"dltensor")
        set_name = ctypes.pythonapi.PyCapsule_SetName
        set_name.argtypes, set_name.restype = [ctypes.py_object, ctypes.c_char_p], ctypes.c_int
        self.assertEqual(set_name(capsule, b"used_dltensor"), 0)
        del capsule, out, runner
        gc.collect()
        self.assertEqual((fake.runners, fake.dlpack_deletes, fake.freed), ({}, 0, []))
        tensor = ctypes.cast(pointer, ctypes.POINTER(_capi.DLManagedTensor))
        tensor.contents.deleter(tensor)
        self.assertEqual((fake.dlpack_deletes, len(fake.freed)), (1, 2))

    def test_device_view_is_refused_by_a_cpu_only_library(self) -> None:
        # code-review-2026-12-22 R17. A current library refuses device_only=1 itself; one
        # from before that check returns a frame without a device buffer.
        class Refusing(FakeCApiLib):
            def fasticgn_runner_step_host(self, runner_handle, tar_pixels, stride, dtype, device_only, out_info_ptr):
                if device_only.value:
                    self.last_error = b"device_only=1 requires a CUDA build"
                    return -1
                rc = super().fasticgn_runner_step_host(
                    runner_handle, tar_pixels, stride, dtype, False, out_info_ptr)
                getattr(out_info_ptr, "_obj", out_info_ptr).device_f32 = None
                return rc

        class Silent(Refusing):
            def fasticgn_runner_step_host(self, runner_handle, tar_pixels, stride, dtype, device_only, out_info_ptr):
                return super().fasticgn_runner_step_host(
                    runner_handle, tar_pixels, stride, dtype, ctypes.c_int32(0), out_info_ptr)

        frame = np.zeros((48, 64), dtype=np.uint8)
        for library in (Refusing(), Silent()):
            with self.subTest(library=type(library).__name__), \
                    ReferenceState(frame, subset=15, _lib=library) as ref, SequenceRunner(ref) as runner:
                with self.assertRaisesRegex(_capi.FastIcgnError, "CUDA build"):
                    runner.step(frame, device_view=True)
                out = runner.step(frame)
                self.assertEqual(out.array.shape, (6, 7))
                self.assertIsNone(out.device)


@_REQUIRES_NUMPY
class MultiSchemaOcrawAndAnalysisTests(unittest.TestCase):
    def test_raw_pack_reader_all_three_schemas_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xs = np.array([10, 12, 14], dtype=np.int32)
            ys = np.array([20, 20, 20], dtype=np.int32)

            for schema, expected_bytes, expected_name in (
                (0, 28, "first-order-28"),
                (1, 44, "first-order-uncert-44"),
                (2, 52, "second-order-52"),
            ):
                d = root / f"s{schema}"
                d.mkdir()
                _, dt = RAW_PACK_SCHEMAS[schema]
                f0 = np.zeros(3, dtype=dt)
                f0["u"] = [1.0, 2.0, 3.0]
                f0["v"] = [-0.5, -0.25, 0.0]
                f0["zncc"] = [0.99, 0.98, -3.0]
                if schema == 1:
                    f0["sigma_u"] = [0.01, 0.02, 0.03]
                    f0["sigma_v"] = [0.015, 0.025, 0.035]
                    f0["sigma_uy"] = [0.002, 0.003, 0.004]
                    f0["cov_u_uy"] = [-1e-5, 2e-5, 0.0]
                elif schema == 2:
                    f0["uxx"] = [1e-4, 2e-4, 3e-4]
                    f0["vyy"] = [-1e-4, -2e-4, -3e-4]
                pack = write_synthetic_ocraw(d, schema=schema, xs=xs, ys=ys, frames=[f0], frame_numbers=[2])
                hdr = read_raw_pack_header(pack)
                m_path = d / RAW_PACK_MANIFEST_NAME
                if m_path.is_file():
                    m_doc = fasticgn.io.read_manifest(m_path)
                    self.assertEqual(m_doc["schema_id"], schema)
                    self.assertEqual(m_doc["schema"], expected_name)
                self.assertEqual(hdr["schema"], schema)
                self.assertEqual(hdr["schema_name"], expected_name)
                self.assertEqual(hdr["record_bytes"], expected_bytes)
                with RawPackReader(pack) as reader:
                    self.assertEqual(reader.schema, schema)
                    self.assertEqual(reader.schema_name, expected_name)
                    self.assertEqual(reader.frame_count, 1)
                    self.assertEqual(reader.poi_count, 3)
                    np.testing.assert_allclose(reader.frame_payload(0)["u"], [1.0, 2.0, 3.0], rtol=1e-6)
                    if schema == 1:
                        np.testing.assert_allclose(reader.frame_payload(0)["cov_u_uy"], [-1e-5, 2e-5, 0.0], atol=1e-8)
                    if schema == 2:
                        np.testing.assert_allclose(reader.frame_payload(0)["uxx"], [1e-4, 2e-4, 3e-4], atol=1e-7)

            bad_dir = root / "bad"
            bad_dir.mkdir()
            bad_pack = bad_dir / RAW_PACK_FILE_NAME
            bad_hdr = bytearray(RAW_PACK_HEADER_BYTES)
            bad_hdr[0:4] = RAW_PACK_MAGIC
            struct.pack_into("<7I4Q", bad_hdr, 4, 1, 0, 28, 1, 1, RAW_PACK_HEADER_BYTES, 1, 4096, 8192, 4096, 28)
            bad_pack.write_bytes(bytes(bad_hdr))
            with self.assertRaises(RawFormatError):
                read_raw_pack_header(bad_pack)

    def test_propagate_cod_uncertainty_exact_naive_and_fillboundary(self) -> None:
        cal = 0.05
        su0 = np.array([0.03, 0.04])
        su1 = np.array([0.04, 0.03])
        naive = propagate_cod_uncertainty(su0, su1, cal, cod_method="naive")
        np.testing.assert_allclose(naive, [50.0 * 0.05, 50.0 * 0.05], rtol=1e-12)

        suy0 = np.array([0.002, 0.002])
        suy1 = np.array([0.002, 0.002])
        c0 = np.array([+2e-5, -2e-5])
        c1 = np.array([-2e-5, +2e-5])
        fb = propagate_cod_uncertainty(
            su0, su1, cal,
            cod_method="fillboundary", l0_y=10, l1_y=20,
            sigma_uy_l0=suy0, sigma_uy_l1=suy1, cov_u_uy_l0=c0, cov_u_uy_l1=c1,
        )
        var0_a = 0.03**2 + 2 * 5 * (+2e-5) + 25 * 0.002**2
        var1_a = 0.04**2 + 2 * (-5) * (-2e-5) + 25 * 0.002**2
        var0_b = 0.04**2 + 2 * 5 * (-2e-5) + 25 * 0.002**2
        var1_b = 0.03**2 + 2 * (-5) * (+2e-5) + 25 * 0.002**2
        expected = [50.0 * math.sqrt(var0_a + var1_a), 50.0 * math.sqrt(var0_b + var1_b)]
        np.testing.assert_allclose(fb, expected, rtol=1e-12)
        self.assertGreater(fb[0], fb[1])

    def test_summarize_fullfield_and_extract_profile_lines_and_transect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            gx, gy = np.meshgrid(np.arange(10, 32, 2, dtype=np.int32), np.arange(10, 32, 2, dtype=np.int32))
            xs = gx.ravel()
            ys = gy.ravel()
            _, dt = RAW_PACK_SCHEMAS[1]
            f0 = np.zeros(xs.size, dtype=dt)
            upper = ys > xs
            f0["u"] = np.where(upper, 1.0, -1.0)
            f0["v"] = np.where(upper, 1.0, -1.0)
            f0["ux"] = 0.001
            f0["uy"] = 0.01
            f0["vx"] = -0.002
            f0["vy"] = 0.003
            f0["zncc"] = 0.99
            f0["sigma_u"] = 0.03
            f0["sigma_v"] = 0.04
            f0["sigma_uy"] = 0.002
            f0["cov_u_uy"] = 1e-5
            pack = write_synthetic_ocraw(d, schema=1, xs=xs, ys=ys, frames=[f0], frame_numbers=[7])

            ff = summarize_fullfield_run(d, cal=0.1)
            self.assertEqual(ff["storage_format"], "raw-pack")
            self.assertEqual(ff["schema_id"], 1)
            self.assertEqual(ff["frames"], 1)
            self.assertEqual(ff["poi_count"], int(xs.size))
            self.assertIsNotNone(ff["uncertainty_px"])
            self.assertAlmostEqual(ff["uncertainty_px"]["sigma_u"]["median"], 0.03, places=5)
            self.assertIn("displacement_um", ff)
            self.assertIsNotNone(ff["strain"]["gamma_xy_abs_p95"])

            out_lines = d / "lines.csv"
            res_lines = extract_profile(
                pack,
                line_ys=(12, 28),
                cal=0.1,
                cod_method="fillboundary",
                include_uncertainty=True,
                output_path=out_lines,
            )
            self.assertEqual(res_lines["mode"], "lines")
            self.assertTrue(res_lines["has_uncertainty"])
            self.assertGreater(res_lines["rows"], 0)
            csv_text = out_lines.read_text(encoding="utf-8").splitlines()
            self.assertEqual(csv_text[0], "frame,x_mm,cod_um,cod_sigma_um")
            self.assertTrue(csv_text[1].startswith("7,"))

            out_tr = d / "transect.csv"
            res_tr = extract_profile(
                pack,
                start=(14.0, 14.0),
                end=(26.0, 26.0),
                offset_px=4.0,
                spacing_px=2.0,
                cal=0.1,
                include_uncertainty=True,
                output_path=out_tr,
            )
            self.assertEqual(res_tr["mode"], "transect")
            self.assertTrue(res_tr["has_uncertainty"])
            self.assertAlmostEqual(res_tr["slip_parallel_max_um"], 200.0 * math.sqrt(2.0), places=2)
            self.assertAlmostEqual(res_tr["sigma_median_um"], 5.0, places=3)
            tr_lines = out_tr.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                tr_lines[0],
                "frame,s_mm,slip_parallel_um,opening_normal_um,slip_sigma_um,opening_sigma_um",
            )


@_REQUIRES_NUMPY
class TransectSamplingTests(unittest.TestCase):
    """What a start/end transect may compare across the line."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def faulted_field(self, step: int) -> Path:
        """Grid of the given step over 20..419 px; across the line y = x, u and v step by 1 px."""
        directory = self.root / f"step-{step}"
        directory.mkdir()
        axis = np.arange(20, 420, step, dtype=np.int32)
        gx, gy = (values.ravel() for values in np.meshgrid(axis, axis))
        frame = np.zeros(gx.size, dtype=RAW_PACK_SCHEMAS[0][1])
        frame["zncc"] = 0.99
        frame["u"] = frame["v"] = np.where(gy > gx, 0.5, -0.5)
        write_synthetic_ocraw(directory, schema=0, xs=gx, ys=gy, frames=[frame])
        return directory

    def test_each_side_uses_a_point_on_its_own_side(self) -> None:
        """Review 2026-12-22 R06: with a step of 16 px, 83 of 284 samples took one and the same point
        for both sides and reported a slip of exactly zero; with 20 px it was 124."""
        slip_um = round(1000.0 * math.sqrt(2.0), 4)  # both sides differ by (1, 1) px along the 45 degree line
        matched = {}
        for step in (1, 4, 8, 16, 20):
            out = self.root / f"step-{step}.csv"
            result = extract_profile(self.faulted_field(step), start=(100, 100), end=(300, 300), offset_px=8,
                                     cal=1.0, output_path=out)
            rows = [line.split(",") for line in out.read_text(encoding="utf-8").splitlines()[1:]]
            self.assertEqual({float(row[2]) for row in rows}, {slip_um}, f"step {step}")
            self.assertEqual((result["samples"], result["samples_matched"]), (284, len(rows)), f"step {step}")
            matched[step] = len(rows)
        self.assertEqual((matched[1], matched[4], matched[8]), (284, 284, 284))
        self.assertTrue(0 < matched[20] < matched[16] < 284, matched)

    def test_a_transect_refuses_the_options_of_horizontal_lines(self) -> None:
        """Review 2026-12-22 R18: fillboundary and roi_cols were accepted with start/end and ignored."""
        directory = self.faulted_field(4)
        ends = {"start": (100, 100), "end": (300, 300)}
        reference = extract_profile(directory, **ends)
        self.assertEqual(extract_profile(directory, **ends, cod_method="naive", roi_cols=None), reference)
        out = self.root / "refused.csv"
        for option in ({"cod_method": "fillboundary"}, {"roi_cols": (40, 200)}):
            with self.subTest(option=option):
                with self.assertRaisesRegex(ValueError, "only to horizontal lines"):
                    extract_profile(directory, **ends, **option, output_path=out)
        self.assertFalse(out.exists())
        lines = extract_profile(directory, line_ys=(100, 200), cod_method="fillboundary", roi_cols=(40, 100))
        self.assertEqual((lines["cod_method"], lines["x_points"]), ("fillboundary", 16))

    def test_a_grid_that_cannot_resolve_the_two_sides_gives_no_rows(self) -> None:
        # Line y = 21 on a 20 px grid, 2 px to either side: the nearest row to both is y = 20.
        directory = self.faulted_field(20)
        for offset in (2.0, -2.0):
            result = extract_profile(directory, start=(40, 21), end=(80, 21), offset_px=offset, n_samples=5)
            self.assertEqual((result["samples_matched"], result["rows"]), (0, 0))
        # Reversing the offset swaps the sides and with them the sign.
        fine = self.faulted_field(1)
        plus, minus = (extract_profile(fine, start=(100, 100), end=(300, 300), offset_px=offset)
                       for offset in (8, -8))
        self.assertEqual(plus["rows"], minus["rows"])
        self.assertEqual(plus["slip_parallel_max_um"], -minus["slip_parallel_max_um"])


@_REQUIRES_NUMPY
class PartlyWrittenContainerTests(unittest.TestCase):
    """Review 2026-12-22 R03: the binary preallocates every frame, so a frame a killed run never
    wrote reads as zncc = 0, u = 0 and used to be counted as a measured zero displacement."""

    NUMBERS = [4, 6, 9, 11, 15]

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def container(self, name: str, written: tuple[int, ...], *, manifest: list[int] | None = None) -> Path:
        """Room for five frames; the frames in ``written`` hold u = 1 px on row 10 and 0 px on row 20."""
        directory = self.root / name
        directory.mkdir()
        gx, gy = np.meshgrid(np.arange(10, 14, dtype=np.int32), np.array([10, 20], dtype=np.int32))
        frames = []
        for index in range(5):
            frame = np.zeros(gx.size, dtype=RAW_PACK_SCHEMAS[0][1])
            if index in written:
                frame["u"] = np.where(gy.ravel() == 10, 1.0, 0.0)
                frame["zncc"] = 0.99
            frames.append(frame)
        write_synthetic_ocraw(directory, schema=0, xs=gx.ravel(), ys=gy.ravel(), frames=frames)
        if manifest is not None:
            (directory / RAW_PACK_MANIFEST_NAME).write_text(json.dumps({
                "format": "opencorr-gpu-raw-pack-v1", "endianness": "little", "schema_id": 0, "record_bytes": 28,
                "frames": [{"index": i, "output_name": f"frame_{self.NUMBERS[i]:06d}.csv"} for i in manifest],
            }), encoding="utf-8")
        return directory

    def profile(self, directory: Path, **options: Any) -> tuple[dict, list[list[float]]]:
        out = directory.parent / f"{directory.name}.csv"
        result = extract_profile(directory, line_ys=(10, 20), cal=0.1, output_path=out, **options)
        rows = [[float(v) for v in line.split(",")] for line in out.read_text(encoding="utf-8").splitlines()[1:]]
        return result, rows

    def test_only_committed_frames_are_read(self) -> None:
        # Out of order, one frame twice, and half a line at the end, as a killed run leaves it.
        directory = self.container("killed", written=(0, 1, 2))
        write_pack_ledger(directory, [2, 0, 1, 0], self.NUMBERS, tail='{"algorithm":"xxh3-128","bytes":22')
        result, rows = self.profile(directory)
        self.assertEqual(result["frames"], 3)
        self.assertEqual((result["frames_committed"], result["frames_total"], result["frames_complete"]), (3, 5, False))
        self.assertEqual([item["code"] for item in result["warnings"]], ["raw_pack_incomplete"])
        self.assertIn("3 of 5", result["warnings"][0]["message"])
        # The frame numbers come from the ledger: there is no manifest yet.
        self.assertEqual(sorted({int(row[0]) for row in rows}), [4, 6, 9])
        self.assertEqual({row[2] for row in rows}, {100.0})

        transect = extract_profile(directory, start=(10.0, 15.0), end=(13.0, 15.0), offset_px=5.0, cal=0.1)
        self.assertEqual((transect["frames"], transect["frames_total"]), (3, 5))
        self.assertEqual(transect["slip_parallel_min_um"], transect["slip_parallel_max_um"])
        self.assertEqual([item["code"] for item in transect["warnings"]], ["raw_pack_incomplete"])

        summary = summarize_fullfield_run(directory, cal=0.1)
        self.assertEqual((summary["frames"], summary["frames_committed"], summary["frames_total"]), (3, 3, 5))
        self.assertIs(summary["frames_complete"], False)
        self.assertEqual([item["code"] for item in summary["warnings"]], ["raw_pack_incomplete"])
        self.assertAlmostEqual(summary["zncc_median"], 0.99, places=5)
        self.assertEqual(summarize_fullfield_run(directory, max_sample_frames=2)["zncc_median"], summary["zncc_median"])

    def test_a_header_behind_the_recorded_target_list(self) -> None:
        # An append replaces contract.json first and the header right after it.
        directory = self.container("append", written=(0, 1, 2, 3, 4))
        write_pack_ledger(directory, range(5), self.NUMBERS)
        contract = directory / ".opencorr-state" / "contract.json"
        for targets, complete in ((4, True), (5, True), (6, False)):
            with self.subTest(targets=targets):
                contract.write_text(json.dumps({"targets": [{}] * targets}), encoding="utf-8")
                with RawPackReader(directory) as reader:
                    report = reader.commit_report()
                self.assertEqual((report["frames_committed"], report["frames_complete"]), (5, complete))
                self.assertEqual([item["code"] for item in report["warnings"]],
                                 [] if complete else ["raw_pack_incomplete"])

    def test_frames_that_are_not_committed_are_refused(self) -> None:
        directory = self.container("one", written=(1,))
        write_pack_ledger(directory, [1], self.NUMBERS)
        result, rows = self.profile(directory, frame_indices=[1])
        self.assertEqual((result["frames"], {int(row[0]) for row in rows}), (1, {6}))
        for indices in ([0], [1, 3], [1, 99], [-1]):
            with self.subTest(frame_indices=indices):
                with self.assertRaisesRegex(RawFormatError, "not committed"):
                    extract_profile(directory, line_ys=(10, 20), frame_indices=indices)
        with RawPackReader(directory) as reader:
            self.assertEqual(float(reader.frame_payload(1)["u"][0]), 1.0)
            for read in (reader.frame_payload, reader.frame_records):
                with self.assertRaisesRegex(RawFormatError, "not committed"):
                    read(0)

    def test_a_container_without_a_committed_frame_is_an_error(self) -> None:
        for name, tail in (("nothing", ""), ("half-a-line", '{"frame_index":0,"key":"frame/frame_0000')):
            with self.subTest(ledger=name):
                directory = self.container(name, written=())
                write_pack_ledger(directory, [], self.NUMBERS, tail=tail)
                for read in (lambda d: extract_profile(d, line_ys=(10, 20)), summarize_fullfield_run):
                    with self.assertRaisesRegex(RawFormatError, "none of the 5 frame"):
                        read(directory)

    def test_a_record_that_contradicts_the_container_commits_nothing(self) -> None:
        directory = self.container("foreign", written=(0, 1))
        write_pack_ledger(directory, [0, 1], self.NUMBERS, offset=8192)  # right for frame 0 only
        result, rows = self.profile(directory)
        self.assertEqual((result["frames_committed"], {int(row[0]) for row in rows}), (1, {4}))
        self.assertIn("contradict", result["warnings"][0]["message"])

    def test_the_manifest_decides_without_a_ledger_and_a_bare_container_is_marked(self) -> None:
        result, rows = self.profile(self.container("listed", written=(0, 1, 2, 3, 4), manifest=[0, 1, 2, 3, 4]))
        self.assertEqual((result["frames_committed"], result["frames_total"], result["frames_complete"]), (5, 5, True))
        self.assertEqual(result["warnings"], [])
        self.assertEqual(sorted({int(row[0]) for row in rows}), self.NUMBERS)

        # A manifest older than the container (an append that was interrupted).
        result, rows = self.profile(self.container("shorter", written=(0, 1), manifest=[0, 1]))
        self.assertEqual((result["frames_committed"], result["frames_total"], result["frames_complete"]), (2, 5, False))
        self.assertEqual(sorted({int(row[0]) for row in rows}), [4, 6])

        bare = self.container("bare", written=(0, 1))
        result, rows = self.profile(bare)
        self.assertEqual(result["frames"], 5)  # read as it is, and said so
        self.assertEqual((result["frames_committed"], result["frames_total"], result["frames_complete"]), (None, 5, None))
        self.assertEqual([item["code"] for item in result["warnings"]], ["raw_pack_completeness_unknown"])
        self.assertEqual([item["code"] for item in summarize_fullfield_run(bare)["warnings"]],
                         ["raw_pack_completeness_unknown"])

    def test_a_measured_zero_displacement_still_counts(self) -> None:
        directory = self.container("still", written=(0, 1, 2, 3, 4))
        write_pack_ledger(directory, [0, 1, 2, 3, 4], self.NUMBERS)
        result = extract_profile(directory, line_ys=(20, 20), cal=0.1)
        self.assertEqual((result["frames"], result["rows"], result["slip_max_um"]), (5, 20, 0.0))
        self.assertEqual((result["frames_complete"], result["warnings"]), (True, []))


if __name__ == "__main__":
    unittest.main()
