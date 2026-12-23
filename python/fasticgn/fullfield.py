# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Full-field displacement, strain-proxy, and uncertainty summary helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import io as fio


def _quantiles_summary(values: np.ndarray) -> dict[str, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"min": None, "median": None, "max": None, "abs_p95": None}
    return {
        "min": round(float(np.min(finite)), 6),
        "median": round(float(np.median(finite)), 6),
        "max": round(float(np.max(finite)), 6),
        "abs_p95": round(float(np.percentile(np.abs(finite), 95)), 6),
    }


def summarize_fullfield_run(
    frame_dir: str | Path,
    *,
    cal: float | None = None,
    max_sample_frames: int | None = None,
) -> dict[str, Any]:
    """Compute a compact displacement, strain, and uncertainty summary for a run directory.

    Supports ``frames.ocraw`` (schemas 0/1/2), per-frame ``.bin``, and ``.csv``
    outputs without re-running the GPU. Of a container only the committed frames count
    (``fasticgn_io.raw_pack_commit_status``): ``frames`` is their number, and
    ``frames_committed``, ``frames_total``, ``frames_complete`` and ``warnings`` say
    whether the container is complete (None for per-file outputs, and for a bare
    container nothing can confirm). One without a committed frame raises
    ``RawFormatError``.
    """
    directory = Path(frame_dir)
    pack_path = directory / fio.RAW_PACK_FILE_NAME
    manifest_pack = directory / fio.RAW_PACK_MANIFEST_NAME

    schema_id: int | None = None
    schema_name: str | None = None
    storage_format: str = "unknown"
    domain_info: dict[str, Any] | None = None
    frame_count = 0
    commit_report: dict[str, Any] = {
        "frames_committed": None, "frames_total": None, "frames_complete": None, "warnings": [],
    }
    poi_count: int | None = None

    u_chunks: list[np.ndarray] = []
    v_chunks: list[np.ndarray] = []
    exx_chunks: list[np.ndarray] = []
    eyy_chunks: list[np.ndarray] = []
    exy_chunks: list[np.ndarray] = []
    zncc_chunks: list[np.ndarray] = []
    sigma_u_chunks: list[np.ndarray] = []
    sigma_v_chunks: list[np.ndarray] = []
    valid_total = 0
    rows_total = 0

    if pack_path.is_file():
        storage_format = "raw-pack"
        if manifest_pack.is_file():
            try:
                manifest = json.loads(manifest_pack.read_text(encoding="utf-8"))
                domain_info = manifest.get("domain")
            except Exception:
                domain_info = None
        with fio.RawPackReader(pack_path) as reader:
            schema_id = int(reader.header.get("schema", 0))
            schema_name = getattr(reader, "schema_name", None)
            committed = reader.select_frames()
            commit_report = reader.commit_report()
            frame_count = len(committed)
            poi_count = reader.poi_count
            limit = frame_count if max_sample_frames is None else min(frame_count, max(1, int(max_sample_frames)))
            indices = (
                committed
                if limit == frame_count
                else [committed[i] for i in np.linspace(0, frame_count - 1, limit, dtype=int)]
            )
            for idx in indices:
                p = reader.frame_payload(int(idx))
                z = p["zncc"]
                valid = np.isfinite(z) & (z >= 0.0)
                rows_total += int(z.size)
                valid_total += int(np.count_nonzero(valid))
                if not np.any(valid):
                    continue
                zncc_chunks.append(z[valid])
                u_chunks.append(p["u"][valid])
                v_chunks.append(p["v"][valid])
                exx_chunks.append(p["ux"][valid])
                eyy_chunks.append(p["vy"][valid])
                exy_chunks.append(0.5 * (p["uy"][valid] + p["vx"][valid]))
                if "sigma_u" in p.dtype.names:
                    sigma_u_chunks.append(p["sigma_u"][valid])
                    sigma_v_chunks.append(p["sigma_v"][valid])
    else:
        bin_files = sorted(f for f in directory.iterdir() if f.name.startswith("frame_") and f.suffix == ".bin")
        csv_files = sorted(f for f in directory.iterdir() if f.name.startswith("frame_") and f.suffix == ".csv")
        files = bin_files if bin_files else csv_files
        storage_format = "raw" if bin_files else ("csv" if csv_files else "empty")
        frame_count = len(files)
        limit = frame_count if max_sample_frames is None else min(frame_count, max(1, int(max_sample_frames)))
        sample = files if limit == frame_count else [files[i] for i in np.linspace(0, frame_count - 1, limit, dtype=int)]
        for fpath in sample:
            if storage_format == "raw":
                rec = fio.read_raw_frame(fpath)
                poi_count = int(rec.shape[0])
                z = rec["zncc"]
                valid = np.isfinite(z) & (z >= 0.0)
                rows_total += int(z.size)
                valid_total += int(np.count_nonzero(valid))
                if np.any(valid):
                    zncc_chunks.append(z[valid])
                    u_chunks.append(rec["u"][valid])
                    v_chunks.append(rec["v"][valid])
                    exx_chunks.append(rec["ux"][valid])
                    eyy_chunks.append(rec["vy"][valid])
                    exy_chunks.append(0.5 * (rec["uy"][valid] + rec["vx"][valid]))
            else:
                names, data = fio.read_csv_frame_data(fpath)
                poi_count = int(data.shape[0])
                if poi_count == 0:
                    continue
                idx_map = {n: i for i, n in enumerate(names)}
                z = data[:, idx_map["zncc"]]
                valid = np.isfinite(z) & (z >= 0.0)
                rows_total += int(z.size)
                valid_total += int(np.count_nonzero(valid))
                if not np.any(valid):
                    continue
                zncc_chunks.append(z[valid])
                u_chunks.append(data[valid, idx_map["u"]])
                v_chunks.append(data[valid, idx_map["v"]])
                if all(k in idx_map for k in ("ux", "uy", "vx", "vy")):
                    exx_chunks.append(data[valid, idx_map["ux"]])
                    eyy_chunks.append(data[valid, idx_map["vy"]])
                    exy_chunks.append(0.5 * (data[valid, idx_map["uy"]] + data[valid, idx_map["vx"]]))
                if "sigma_u" in idx_map and "sigma_v" in idx_map:
                    sigma_u_chunks.append(data[valid, idx_map["sigma_u"]])
                    sigma_v_chunks.append(data[valid, idx_map["sigma_v"]])

    u_all = np.concatenate(u_chunks) if u_chunks else np.empty(0, dtype=np.float64)
    v_all = np.concatenate(v_chunks) if v_chunks else np.empty(0, dtype=np.float64)
    zncc_all = np.concatenate(zncc_chunks) if zncc_chunks else np.empty(0, dtype=np.float64)
    exx_all = np.concatenate(exx_chunks) if exx_chunks else np.empty(0, dtype=np.float64)
    eyy_all = np.concatenate(eyy_chunks) if eyy_chunks else np.empty(0, dtype=np.float64)
    exy_all = np.concatenate(exy_chunks) if exy_chunks else np.empty(0, dtype=np.float64)

    summary: dict[str, Any] = {
        "frame_dir": str(directory.resolve()),
        "storage_format": storage_format,
        "schema_id": schema_id,
        "schema_name": schema_name,
        "frames": frame_count,
        **commit_report,
        "poi_count": poi_count,
        "valid_ratio": round(float(valid_total / rows_total), 6) if rows_total else None,
        "zncc_median": round(float(np.median(zncc_all)), 6) if zncc_all.size else None,
        "displacement_px": {
            "u": _quantiles_summary(u_all),
            "v": _quantiles_summary(v_all),
        },
        "strain": {
            "exx": _quantiles_summary(exx_all),
            "eyy": _quantiles_summary(eyy_all),
            "exy": _quantiles_summary(exy_all),
            "gamma_xy_abs_p95": (
                round(float(np.percentile(2.0 * np.abs(exy_all[np.isfinite(exy_all)]), 95)), 6)
                if exy_all.size and np.any(np.isfinite(exy_all))
                else None
            ),
        },
        "uncertainty_px": None,
        "domain": domain_info,
    }
    if cal is not None and cal > 0 and u_all.size:
        scale = float(cal) * 1000.0
        summary["displacement_um"] = {
            "cal_mm_per_px": float(cal),
            "u": _quantiles_summary(u_all * scale),
            "v": _quantiles_summary(v_all * scale),
        }
    if sigma_u_chunks:
        su = np.concatenate(sigma_u_chunks)
        sv = np.concatenate(sigma_v_chunks)
        summary["uncertainty_px"] = {
            "sigma_u": _quantiles_summary(su),
            "sigma_v": _quantiles_summary(sv),
        }
    return summary
