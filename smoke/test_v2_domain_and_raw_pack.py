#!/usr/bin/env python3
# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""End-to-end regression suite for FastICGN 2.0-dev host-io features (stdlib-only core):
  - --compute-roi x0,x1,y0,y1 & --output-roi containment validation (rc=2)
  - --mask <path> & --mask-policy subset|center (O(1) integral image + sha256)
  - --output-format raw-pack (OCRP container, --verify-only, corruption, resume, append)
  - --poi-fallback-backoff CLI & contract handling
  - --uncertainty: finite sigmas at every valid POI (CUDA), exit 2 without output (CPU-only)
  - Optional (when numpy is present): fasticgn_io.RawPackReader & dic_pipeline.py COD byte-identity
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BINARY: Path = Path()
IS_CUDA: bool = False


def write_bmp_gray8(path: Path, width: int, height: int, pixels: bytearray) -> None:
    row_stride = (width + 3) & ~3
    img_size = row_stride * height
    palette = b"".join(bytes((i, i, i, 0)) for i in range(256))
    pixel_offset = 14 + 40 + len(palette)
    file_size = pixel_offset + img_size
    file_hdr = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, pixel_offset)
    dib_hdr = struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 8, 0, img_size, 2835, 2835, 256, 256)
    pad = b"\x00" * (row_stride - width)
    body = bytearray()
    for y in range(height):
        body.extend(pixels[y * width : (y + 1) * width])
        body.extend(pad)
    path.write_bytes(file_hdr + dib_hdr + palette + bytes(body))


def write_pgm(path: Path, width: int, height: int, pixels: bytearray) -> None:
    assert len(pixels) == width * height
    path.write_bytes(f"P5\n{width} {height}\n255\n".encode("ascii") + bytes(pixels))


def write_ppm_rgb(path: Path, width: int, height: int, value: int = 255) -> None:
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + bytes([value]) * (width * height * 3))


def render_speckle(width: int, height: int, blobs: list[tuple[float, float, float, float]], dx: float, dy: float) -> bytearray:
    out = bytearray(width * height)
    for y in range(height):
        ys = y - dy
        row_off = y * width
        for x in range(width):
            xs = x - dx
            acc = 128.0
            for bx, by, amp, inv_2s2 in blobs:
                ddx = xs - bx
                ddy = ys - by
                d2 = ddx * ddx + ddy * ddy
                if d2 < 36.0:
                    acc += amp * math.exp(-d2 * inv_2s2)
            v = int(round(acc))
            out[row_off + x] = 10 if v < 10 else (245 if v > 245 else v)
    return out


def make_blobs(width: int, height: int, count: int = 380, seed: int = 101) -> list[tuple[float, float, float, float]]:
    rng = random.Random(seed)
    blobs = []
    for _ in range(count):
        bx = rng.uniform(0.0, float(width - 1))
        by = rng.uniform(0.0, float(height - 1))
        amp = rng.uniform(-75.0, 75.0)
        sigma = rng.uniform(1.3, 2.2)
        blobs.append((bx, by, amp, 0.5 / (sigma * sigma)))
    return blobs


def parse_ocraw_header(pack_path: Path) -> dict[str, int | bytes]:
    raw = pack_path.read_bytes()[:4096]
    assert len(raw) == 4096
    magic = raw[0:4]
    ver, flags, rec_bytes, frame_count, poi_count, hdr_bytes = struct.unpack_from("<IIIIII", raw, 4)
    grid_off, data_off, frame_stride, frame_bytes = struct.unpack_from("<QQQQ", raw, 32)
    return {
        "magic": magic,
        "version": ver,
        "flags": flags,
        "record_bytes": rec_bytes,
        "frame_count": frame_count,
        "poi_count": poi_count,
        "header_bytes": hdr_bytes,
        "grid_offset": grid_off,
        "data_offset": data_off,
        "frame_stride": frame_stride,
        "frame_bytes": frame_bytes,
    }


def read_ocraw_grid(pack_path: Path, hdr: dict[str, int | bytes]) -> list[tuple[int, int]]:
    data = pack_path.read_bytes()
    off = int(hdr["grid_offset"])
    n = int(hdr["poi_count"])
    return [struct.unpack_from("<ii", data, off + i * 8) for i in range(n)]


def run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = [str(BINARY), *args]
    if not IS_CUDA and "--verify-only" not in args and "--fftcc" not in args:
        cmd.extend(["--fftcc", "cpu"])
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


class V2DomainAndRawPackTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="fasticgn_v2_test_")
        self.root = Path(self._tmp.name)
        self.w = 96
        self.h = 80
        blobs = make_blobs(self.w, self.h, count=260, seed=101)
        self.ref_path = self.root / "frame_0001.pgm"
        write_pgm(self.ref_path, self.w, self.h, render_speckle(self.w, self.h, blobs, 0.0, 0.0))

        self.tar_paths: list[Path] = []
        for idx, (dx, dy) in enumerate([(0.35, -0.15), (0.70, -0.30), (1.05, -0.45), (1.40, -0.60)], start=2):
            p = self.root / f"frame_{idx:04d}.pgm"
            write_pgm(p, self.w, self.h, render_speckle(self.w, self.h, blobs, dx, dy))
            self.tar_paths.append(p)

        self.tar_list_3 = self.root / "targets_3.txt"
        self.tar_list_3.write_text(
            "\n".join(f"{p}\tframe_{i:04d}.csv" for i, p in enumerate(self.tar_paths[:3], start=2)) + "\n",
            encoding="utf-8",
        )
        self.tar_list_4 = self.root / "targets_4.txt"
        self.tar_list_4.write_text(
            "\n".join(f"{p}\tframe_{i:04d}.csv" for i, p in enumerate(self.tar_paths[:4], start=2)) + "\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_compute_roi_and_validation_exit_2(self) -> None:
        # Invalid x0 > x1 -> rc=2
        res = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(self.root / "bad_roi"), "--compute-roi", "60,30,10,60", "5", "4",
        ])
        self.assertEqual(res.returncode, 2, res.stderr)

        # --output-roi outside --compute-roi -> rc=2
        res = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(self.root / "bad_out_roi"),
            "--compute-roi", "20,76,16,64", "--output-roi", "10,16,76,64", "5", "4",
        ])
        self.assertEqual(res.returncode, 2, res.stderr)

        # Valid --compute-roi
        out_roi = self.root / "valid_roi"
        res = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(out_roi), "--output-format", "raw-pack",
            "--compute-roi", "20,76,16,64", "--skip-fftcc", "--quiet", "5", "4",
        ])
        self.assertEqual(res.returncode, 0, res.stderr)
        manifest = json.loads((out_roi / "manifest.opencorr-raw-pack.json").read_text(encoding="utf-8"))
        dom = manifest["domain"]
        self.assertEqual(dom["mode"], "compute_roi")
        self.assertEqual(dom["compute_roi"], {"x0": 20, "x1": 76, "y0": 16, "y1": 64})
        self.assertEqual(dom["domain_active_pois"] + dom["domain_excluded_pois"], dom["total_grid_pois"])
        self.assertGreater(dom["domain_excluded_pois"], 0)
        self.assertIsNone(dom["mask_sha256"])

        hdr = parse_ocraw_header(out_roi / "frames.ocraw")
        grid = read_ocraw_grid(out_roi / "frames.ocraw", hdr)
        self.assertEqual(len(grid), dom["domain_active_pois"])
        for x, y in grid:
            self.assertTrue(20 <= x <= 76 and 16 <= y <= 64, (x, y))

    def test_mask_subset_vs_center_and_errors(self) -> None:
        # Wrong dimensions -> rc=2
        bad_dim = self.root / "mask_bad_dim.pgm"
        write_pgm(bad_dim, 32, 32, bytearray([255] * (32 * 32)))
        res = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(self.root / "m_bad_dim"), "--mask", str(bad_dim), "5", "4",
        ])
        self.assertEqual(res.returncode, 2, res.stderr)

        # RGB 3-channel mask -> rc=2
        bad_rgb = self.root / "mask_rgb.ppm"
        write_ppm_rgb(bad_rgb, self.w, self.h, 255)
        res = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(self.root / "m_bad_rgb"), "--mask", str(bad_rgb), "5", "4",
        ])
        self.assertEqual(res.returncode, 2, res.stderr)

        # Missing mask -> rc=2
        res = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(self.root / "m_missing"), "--mask", str(self.root / "nope.pgm"), "5", "4",
        ])
        self.assertEqual(res.returncode, 2, res.stderr)

        # Valid 8UC1 mask with a central zero hole x in [38..56], y in [30..48]
        mask = bytearray([255] * (self.w * self.h))
        for y in range(30, 49):
            for x in range(38, 57):
                mask[y * self.w + x] = 0
        mask_path = self.root / "mask_hole.pgm"
        write_pgm(mask_path, self.w, self.h, mask)
        expected_sha = hashlib.sha256(mask_path.read_bytes()).hexdigest()

        out_sub = self.root / "mask_subset"
        res_sub = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(out_sub), "--output-format", "raw-pack",
            "--mask", str(mask_path), "--mask-policy", "subset", "--quiet", "5", "4",
        ])
        self.assertEqual(res_sub.returncode, 0, res_sub.stderr)

        out_ctr = self.root / "mask_center"
        res_ctr = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(out_ctr), "--output-format", "raw-pack",
            "--mask", str(mask_path), "--mask-policy", "center", "--quiet", "5", "4",
        ])
        self.assertEqual(res_ctr.returncode, 0, res_ctr.stderr)

        m_sub = json.loads((out_sub / "manifest.opencorr-raw-pack.json").read_text(encoding="utf-8"))
        m_ctr = json.loads((out_ctr / "manifest.opencorr-raw-pack.json").read_text(encoding="utf-8"))
        self.assertEqual(m_sub["domain"]["mode"], "mask")
        self.assertEqual(m_sub["domain"]["mask_policy"], "subset")
        self.assertEqual(m_sub["domain"]["mask_sha256"], expected_sha)
        self.assertEqual(m_ctr["domain"]["mask_policy"], "center")
        self.assertEqual(m_ctr["domain"]["mask_sha256"], expected_sha)
        self.assertLess(m_sub["domain"]["domain_active_pois"], m_ctr["domain"]["domain_active_pois"])

        r = 5
        hdr = parse_ocraw_header(out_sub / "frames.ocraw")
        for x, y in read_ocraw_grid(out_sub / "frames.ocraw", hdr):
            for py in range(y - r, y + r + 1):
                for px in range(x - r, x + r + 1):
                    self.assertGreater(mask[py * self.w + px], 0, f"POI ({x},{y}) touched masked ({px},{py})")

    def test_raw_pack_byte_exact_verify_resume_append_and_corruption(self) -> None:
        out_raw = self.root / "out_raw"
        out_pack = self.root / "out_pack"
        for fmt, out_dir in (("raw", out_raw), ("raw-pack", out_pack)):
            res = run_cli([
                "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
                "--output-dir", str(out_dir), "--output-format", fmt, "--skip-fftcc", "--quiet", "5", "4",
            ])
            self.assertEqual(res.returncode, 0, res.stderr)

        # Bitwise identical bytes [0..7] -> grid, bytes [8..35] -> payload across all 3 frames
        pack_file = out_pack / "frames.ocraw"
        hdr = parse_ocraw_header(pack_file)
        self.assertEqual(hdr["magic"], b"OCRP")
        self.assertEqual(hdr["version"], 1)
        self.assertEqual(hdr["record_bytes"], 28)
        self.assertEqual(hdr["header_bytes"], 4096)
        self.assertEqual(hdr["grid_offset"], 4096)
        self.assertEqual(int(hdr["data_offset"]) % 4096, 0)
        self.assertEqual(int(hdr["frame_stride"]) % 4096, 0)
        self.assertEqual(hdr["frame_count"], 3)

        pack_bytes = pack_file.read_bytes()
        grid_bytes = pack_bytes[int(hdr["grid_offset"]) : int(hdr["grid_offset"]) + int(hdr["poi_count"]) * 8]
        n = int(hdr["poi_count"])
        for fi, raw_name in enumerate(("frame_0002.bin", "frame_0003.bin", "frame_0004.bin")):
            rb = (out_raw / raw_name).read_bytes()
            self.assertEqual(len(rb), n * 36)
            p_off = int(hdr["data_offset"]) + fi * int(hdr["frame_stride"])
            pb = pack_bytes[p_off : p_off + n * 28]
            for k in range(n):
                self.assertEqual(rb[k * 36 : k * 36 + 8], grid_bytes[k * 8 : k * 8 + 8])
                self.assertEqual(rb[k * 36 + 8 : k * 36 + 36], pb[k * 28 : k * 28 + 28])

        # --verify-only complete
        v = run_cli(["--verify-only", str(out_pack)])
        self.assertEqual(v.returncode, 0, v.stderr)
        vdoc = json.loads(v.stdout)
        self.assertEqual(vdoc["status"], "complete")
        self.assertTrue(vdoc["complete"])
        self.assertEqual(vdoc["frames_verified"], 3)
        self.assertEqual(vdoc["files_expected"], 2)
        self.assertEqual(vdoc["files_verified"], 2)

        # Re-run identical command -> skipped without recompute
        r_noop = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(out_pack), "--output-format", "raw-pack", "--skip-fftcc", "--quiet", "5", "4",
        ])
        self.assertEqual(r_noop.returncode, 0, r_noop.stderr)
        s_noop = json.loads(r_noop.stdout.strip().splitlines()[-1])
        self.assertEqual(s_noop["frames_processed"], 0)
        self.assertEqual(s_noop["frames_skipped"], 3)

        # Append 4th frame -> extends frames.ocraw cleanly
        r_app = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_4),
            "--output-dir", str(out_pack), "--output-format", "raw-pack", "--skip-fftcc", "--quiet", "5", "4",
        ])
        self.assertEqual(r_app.returncode, 0, r_app.stderr)
        v2 = run_cli(["--verify-only", str(out_pack)])
        self.assertEqual(v2.returncode, 0, v2.stderr)
        self.assertEqual(json.loads(v2.stdout)["frames_verified"], 4)

        # Single-frame raw-pack
        sf_out = self.root / "single.ocraw"
        r_sf = run_cli([
            str(self.ref_path), str(self.tar_paths[0]), "5", "4", str(sf_out), "--output-format", "raw-pack",
        ])
        self.assertEqual(r_sf.returncode, 0, r_sf.stderr)
        sf_hdr = parse_ocraw_header(sf_out)
        self.assertEqual(sf_hdr["frame_count"], 1)
        self.assertGreater(int(sf_hdr["poi_count"]), 0)

        # Corrupt 1 byte in frame 1 payload -> --verify-only must detect damage
        hdr2 = parse_ocraw_header(pack_file)
        with pack_file.open("r+b") as fh:
            pos = int(hdr2["data_offset"]) + int(hdr2["frame_stride"]) + 16
            fh.seek(pos)
            b = fh.read(1)
            fh.seek(pos)
            fh.write(bytes([b[0] ^ 0xFF]))
        v_bad = run_cli(["--verify-only", str(out_pack)])
        self.assertNotEqual(v_bad.returncode, 0)
        vbad_doc = json.loads(v_bad.stdout)
        self.assertEqual(vbad_doc["status"], "damaged")
        self.assertFalse(vbad_doc["complete"])

    def test_poi_fallback_backoff_flag(self) -> None:
        out_bo = self.root / "out_backoff"
        res = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_4),
            "--output-dir", str(out_bo), "--output-format", "raw-pack",
            "--skip-fftcc", "--poi-fallback-backoff", "--quiet", "5", "4",
        ])
        self.assertEqual(res.returncode, 0, res.stderr)
        contract = json.loads((out_bo / ".opencorr-state/contract.json").read_text(encoding="utf-8"))
        self.assertTrue(contract["options"].get("poi_fallback_backoff"))

    def test_optional_numpy_fasticgn_io_and_pipeline_cod(self) -> None:
        try:
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed in this Python interpreter")
        sys.path.insert(0, str(REPO_ROOT / "pipeline"))
        import fasticgn_io  # noqa: E402

        out_pack = self.root / "np_pack"
        res = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(out_pack), "--output-format", "raw-pack", "--skip-fftcc", "--quiet", "5", "4",
        ])
        self.assertEqual(res.returncode, 0, res.stderr)
        rs = fasticgn_io.run_status(out_pack)
        self.assertTrue(rs["complete"], rs)
        with fasticgn_io.RawPackReader(out_pack) as rdr:
            self.assertEqual(rdr.frame_count, 3)
            self.assertEqual(len(rdr.frame_payload(0)), rdr.poi_count)

        # The diagnostics files are named after the frames, not after the container.
        out_diag = self.root / "np_pack_diagnostics"
        res = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(out_diag), "--output-format", "raw-pack", "--diagnostics", "--quiet", "5", "4",
        ])
        self.assertEqual(res.returncode, 0, res.stderr)
        rs = fasticgn_io.run_status(out_diag)
        self.assertEqual((rs["verdict"], rs["problems"], rs["diagnostics"]["present"]), ("complete", [], 3))

        if not IS_CUDA:
            return
        img_dir = self.root / "event_imgs"
        img_dir.mkdir()
        def pgm_to_bmp(src: Path, dst: Path) -> None:
            raw = src.read_bytes()
            hdr_end = raw.index(b"255\n") + 4
            write_bmp_gray8(dst, self.w, self.h, bytearray(raw[hdr_end:]))
        pgm_to_bmp(self.ref_path, img_dir / "img_0001.bmp")
        for idx, p in enumerate(self.tar_paths[:3], start=2):
            pgm_to_bmp(p, img_dir / f"img_{idx:04d}.bmp")
        pipe = REPO_ROOT / "pipeline/dic_pipeline.py"
        for method in ("naive", "fillboundary"):
            out_r = self.root / f"cod_raw_{method}"
            out_p = self.root / f"cod_pack_{method}"
            for fmt, out_d in (("raw", out_r), ("raw-pack", out_p)):
                proc = subprocess.run(
                    [
                        sys.executable, str(pipe),
                        "--image-dir", str(img_dir), "--image-pattern", r".*\.bmp$",
                        "--output-dir", str(out_d),
                        "--gpu-bin", str(BINARY),
                        "--gpu-device", "0",
                        "--subset", "11", "--step", "2",
                        "--interface-y", "40", "--gauge", "14", "--cal", "0.5",
                        "--cod-method", method, "--raw-format", fmt,
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertEqual(
                (out_r / "cod_result.csv").read_bytes(),
                (out_p / "cod_result.csv").read_bytes(),
                f"cod_result.csv mismatch for method={method}",
            )


    def test_m4_shape_order_2_csv_and_raw_pack(self) -> None:
        # Single-frame --shape-order 2 CSV (15 columns)
        sf_csv = self.root / "so2_single.csv"
        r_sf = run_cli([
            str(self.ref_path), str(self.tar_paths[0]), "5", "4", str(sf_csv),
            "--shape-order", "2", "--output-format", "csv",
        ])
        self.assertEqual(r_sf.returncode, 0, r_sf.stderr)
        lines = sf_csv.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(lines[0], "x,y,u,ux,uy,uxx,uxy,uyy,v,vx,vy,vxx,vxy,vyy,zncc")
        self.assertGreater(len(lines), 10)
        cols = [float(c) for c in lines[1].split(",")]
        self.assertEqual(len(cols), 15)

        # Multi-frame --shape-order 2 raw-pack (schema=2, 52 B/POI) + --verify-only + corruption check
        out_so2 = self.root / "out_so2_pack"
        r_mf = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(out_so2), "--output-format", "raw-pack",
            "--shape-order", "2", "--skip-fftcc", "--quiet", "5", "4",
        ])
        self.assertEqual(r_mf.returncode, 0, r_mf.stderr)
        pack_file = out_so2 / "frames.ocraw"
        raw_hdr = pack_file.read_bytes()[:64]
        schema_id = struct.unpack_from("<I", raw_hdr, 28)[0]
        rec_bytes = struct.unpack_from("<I", raw_hdr, 12)[0]
        self.assertEqual(schema_id, 2)
        self.assertEqual(rec_bytes, 52)
        manifest = json.loads((out_so2 / "manifest.opencorr-raw-pack.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_id"], 2)
        self.assertEqual(manifest["schema"], "second-order-52")
        self.assertEqual(manifest["record_bytes"], 52)
        self.assertEqual(len(manifest["fields"]), 13)
        self.assertEqual(len(manifest["csv_field_order"]), 15)
        v_ok = run_cli(["--verify-only", str(out_so2)])
        self.assertEqual(v_ok.returncode, 0, v_ok.stdout + v_ok.stderr)
        self.assertEqual(json.loads(v_ok.stdout)["frames_verified"], 3)

        # Resume no-op works on schema=2
        r_noop = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(out_so2), "--output-format", "raw-pack",
            "--shape-order", "2", "--skip-fftcc", "--quiet", "5", "4",
        ])
        self.assertEqual(r_noop.returncode, 0, r_noop.stderr)
        self.assertEqual(json.loads(r_noop.stdout)["frames_skipped"], 3)

        # Reject invalid combos with rc=2
        r_bad1 = run_cli([
            str(self.ref_path), str(self.tar_paths[0]), "5", "4", str(self.root / "bad1.bin"),
            "--shape-order", "2", "--output-format", "raw",
        ])
        self.assertEqual(r_bad1.returncode, 2)
        r_bad2 = run_cli([
            str(self.ref_path), str(self.tar_paths[0]), "5", "4", str(self.root / "bad2.csv"),
            "--shape-order", "2", "--uncertainty",
        ])
        self.assertEqual(r_bad2.returncode, 2)

    def test_cuda_only_options_are_refused_without_cuda(self) -> None:
        # code-review-2026-12-22 R17: a CPU-only build used to exit 0 and write NaN sigmas.
        if IS_CUDA:
            self.skipTest("CPU-only builds")
        sf_csv = self.root / "refused.csv"
        out_u = self.root / "out_refused"
        for option in (["--uncertainty"], ["--interp", "quintic"]):
            for cmd, output in (
                ([str(self.ref_path), str(self.tar_paths[0]), "5", "4", str(sf_csv),
                  "--output-format", "csv"], sf_csv),
                (["--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
                  "--output-dir", str(out_u), "--output-format", "raw-pack", "5", "4"], out_u),
            ):
                refused = run_cli(cmd + option)
                self.assertEqual(refused.returncode, 2, refused.stdout + refused.stderr)
                self.assertIn(" ".join(option) + " requires a CUDA build", refused.stderr)
                self.assertFalse(output.exists(), output)

        # The other options of the test below do not need CUDA.
        r_sf = run_cli([
            str(self.ref_path), str(self.tar_paths[0]), "4", str(sf_csv),
            "--subset-radius", "5,5", "--interp", "onthefly", "--output-format", "csv",
        ])
        self.assertEqual(r_sf.returncode, 0, r_sf.stderr)
        self.assertEqual(sf_csv.read_text(encoding="utf-8").splitlines()[0], "x,y,u,v,zncc,uy,vy,ux,vx")
        out_lut = self.root / "out_lut_pack"
        r_mf = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(out_lut), "--output-format", "raw-pack",
            "--subset-size", "11x11", "--interp", "lut", "--skip-fftcc", "--quiet", "4",
        ])
        self.assertEqual(r_mf.returncode, 0, r_mf.stderr)
        contract = json.loads((out_lut / ".opencorr-state/contract.json").read_text(encoding="utf-8"))
        self.assertEqual(contract["options"].get("interp"), "lut")

    def test_quintic_interpolation_is_recorded_and_never_mixed(self) -> None:
        if not IS_CUDA:
            self.skipTest("--interp quintic requires a CUDA build")
        unknown = run_cli([str(self.ref_path), str(self.tar_paths[0]), "5", "4", str(self.root / "x.csv"),
                           "--interp", "septic"])
        self.assertEqual(unknown.returncode, 2)
        self.assertIn("--interp must be auto, lut, onthefly, or quintic", unknown.stderr)

        for order in ("1", "2"):
            def multi(out: Path, *interp: str) -> subprocess.CompletedProcess[str]:
                return run_cli([
                    "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
                    "--output-dir", str(out), "--output-format", "raw-pack", "--shape-order", order,
                    "--skip-fftcc", *interp, "5", "4",
                ])
            payload, engine = {}, {}
            for name, interp in (("cubic", ()), ("quintic", ("--interp", "quintic"))):
                out = self.root / f"interp_{name}_{order}"
                run = multi(out, *interp)
                self.assertEqual(run.returncode, 0, run.stderr)
                payload[name] = (out / "frames.ocraw").read_bytes()
                engine[name] = json.loads((out / "manifest.opencorr-raw-pack.json").read_text(encoding="utf-8"))["engine"]
                self.assertEqual("quintic B-spline" in run.stderr, name == "quintic")
            self.assertNotEqual(payload["cubic"], payload["quintic"])
            self.assertEqual(engine["quintic"].get("interp"), "quintic")
            self.assertNotIn("interp", engine["cubic"])
            contract = json.loads((self.root / f"interp_quintic_{order}/.opencorr-state/contract.json").read_text(encoding="utf-8"))
            self.assertEqual(contract["options"].get("interp"), "quintic")
            # Neither tree can be continued with the other interpolant.
            for name, interp in (("quintic", ()), ("cubic", ("--interp", "quintic"))):
                out = self.root / f"interp_{name}_{order}"
                self.assertNotEqual(multi(out, *interp).returncode, 0)
                self.assertEqual((out / "frames.ocraw").read_bytes(), payload[name])

            tables = []
            for interp in ((), ("--interp", "quintic")):
                csv_path = self.root / f"single_{order}_{len(interp)}.csv"
                run = run_cli([str(self.ref_path), str(self.tar_paths[0]), "5", "4", str(csv_path),
                               "--shape-order", order, *interp])
                self.assertEqual(run.returncode, 0, run.stderr)
                tables.append(csv_path.read_text(encoding="utf-8"))
            self.assertNotEqual(*tables)

    def check_sigmas(self, records: list[tuple[float, ...]]) -> None:
        """records: (zncc, sigma_u, sigma_v, sigma_uy, cov_u_uy) per POI."""
        valid = [r for r in records if math.isfinite(r[0]) and r[0] >= 0]
        self.assertGreater(len(valid), len(records) // 2)
        for zncc, sigma_u, sigma_v, sigma_uy, cov_u_uy in valid:
            self.assertTrue(all(math.isfinite(s) and s > 0 for s in (sigma_u, sigma_v, sigma_uy)),
                            (zncc, sigma_u, sigma_v, sigma_uy))
            self.assertTrue(math.isfinite(cov_u_uy))

    def test_m4_uncertainty_interp_and_subset_radius(self) -> None:
        if not IS_CUDA:
            self.skipTest("--uncertainty requires a CUDA build")
        # Single-frame --uncertainty CSV (13 columns) + --interp onthefly + --subset-radius 5,5
        sf_csv = self.root / "uncert_single.csv"
        r_sf = run_cli([
            str(self.ref_path), str(self.tar_paths[0]), "4", str(sf_csv),
            "--subset-radius", "5,5", "--interp", "onthefly", "--uncertainty", "--output-format", "csv",
        ])
        self.assertEqual(r_sf.returncode, 0, r_sf.stderr)
        lines = sf_csv.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(lines[0], "x,y,u,v,zncc,uy,vy,ux,vx,sigma_u,sigma_v,sigma_uy,cov_u_uy")
        self.assertEqual(len(lines[1].split(",")), 13)
        rows = [[float(v) for v in line.split(",")] for line in lines[1:]]
        self.check_sigmas([(row[4], *row[9:13]) for row in rows])

        # Multi-frame --uncertainty raw-pack (schema=1, 44 B/POI) + --interp lut + --verify-only
        out_u = self.root / "out_uncert_pack"
        r_mf = run_cli([
            "--multi-frame", "--ref", str(self.ref_path), "--tar-list", str(self.tar_list_3),
            "--output-dir", str(out_u), "--output-format", "raw-pack",
            "--subset-size", "11x11", "--interp", "lut", "--uncertainty", "--skip-fftcc", "--quiet", "4",
        ])
        self.assertEqual(r_mf.returncode, 0, r_mf.stderr)
        pack_file = out_u / "frames.ocraw"
        raw_hdr = pack_file.read_bytes()[:64]
        self.assertEqual(struct.unpack_from("<I", raw_hdr, 28)[0], 1)
        self.assertEqual(struct.unpack_from("<I", raw_hdr, 12)[0], 44)
        manifest = json.loads((out_u / "manifest.opencorr-raw-pack.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_id"], 1)
        hdr = parse_ocraw_header(pack_file)
        data = pack_file.read_bytes()
        for frame in range(3):
            start = int(hdr["data_offset"]) + frame * int(hdr["frame_stride"])
            self.check_sigmas([
                struct.unpack_from("<5f", data, start + poi * 44 + 24) for poi in range(int(hdr["poi_count"]))
            ])
        self.assertEqual(manifest["schema"], "first-order-uncert-44")
        self.assertEqual(manifest["record_bytes"], 44)
        self.assertEqual(len(manifest["fields"]), 11)
        contract = json.loads((out_u / ".opencorr-state/contract.json").read_text(encoding="utf-8"))
        self.assertEqual(contract["options"].get("interp"), "lut")
        self.assertTrue(contract["options"].get("uncertainty"))
        v_ok = run_cli(["--verify-only", str(out_u)])
        self.assertEqual(v_ok.returncode, 0, v_ok.stdout + v_ok.stderr)

        # Reject --uncertainty --output-format raw with rc=2
        r_bad_u = run_cli([
            str(self.ref_path), str(self.tar_paths[0]), "5", "4", str(self.root / "bad_u.bin"),
            "--uncertainty", "--output-format", "raw",
        ])
        self.assertEqual(r_bad_u.returncode, 2)

        # Reject even --subset-size 12x11
        r_bad_sz = run_cli([
            str(self.ref_path), str(self.tar_paths[0]), "4", str(self.root / "bad_sz.csv"),
            "--subset-size", "12x11",
        ])
        self.assertNotEqual(r_bad_sz.returncode, 0)

        # Verify sibling opencorr_cli_cpu --shape-order 2 if present
        cpu_bin = BINARY.parent / "opencorr_cli_cpu"
        if cpu_bin.exists():
            cpu_csv = self.root / "cpu_so2.csv"
            r_cpu = subprocess.run(
                [str(cpu_bin), str(self.ref_path), str(self.tar_paths[0]),
                 "5", "4", str(cpu_csv), "--subset-size", "11x11", "--shape-order", "2", "--threads", "2"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_cpu.returncode, 0, r_cpu.stderr)
            cpu_lines = cpu_csv.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(cpu_lines[0], "x,y,u,ux,uy,uxx,uxy,uyy,v,vx,vy,vxx,vxy,vyy,zncc")
            self.assertGreater(len(cpu_lines), 10)


def main() -> int:
    global BINARY, IS_CUDA
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--cuda", action="store_true")
    args, _ = parser.parse_known_args()
    BINARY = Path(args.binary).resolve()
    IS_CUDA = bool(args.cuda)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(V2DomainAndRawPackTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
