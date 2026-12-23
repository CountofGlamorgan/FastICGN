# Copyright (c) 2026 Chonglang Wang
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Direct profile/transect extraction and analytic slip uncertainty propagation
from ``frames.ocraw`` containers without re-running the GPU."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from . import io as fio


def propagate_cod_uncertainty(
    sigma_u_l0: np.ndarray,
    sigma_u_l1: np.ndarray,
    cal: float,
    *,
    cod_method: str = "naive",
    l0_y: float = 0.0,
    l1_y: float = 0.0,
    sigma_uy_l0: np.ndarray | None = None,
    sigma_uy_l1: np.ndarray | None = None,
    cov_u_uy_l0: np.ndarray | None = None,
    cov_u_uy_l1: np.ndarray | None = None,
) -> np.ndarray:
    """Analytic slip uncertainty ``cod_sigma_um`` in micrometres.

    - ``naive``: ``cal * 1000 * sqrt(sigma_u(L0)^2 + sigma_u(L1)^2)``
    - ``fillboundary``: uses midpoint ``y0 = 0.5 * (l0_y + l1_y)``,
      ``dy_k = y0 - y_k``, and
      ``var(U_extrap,k) = max(0, sigma_u^2 + 2*dy_k*cov(u, uy) + dy_k^2 * sigma_uy^2)``
      before summing both sides in quadrature and scaling by ``cal * 1000``.
    """
    su0 = np.asarray(sigma_u_l0, dtype=np.float64)
    su1 = np.asarray(sigma_u_l1, dtype=np.float64)
    scale = float(cal) * 1000.0
    if cod_method == "fillboundary":
        if sigma_uy_l0 is None or sigma_uy_l1 is None or cov_u_uy_l0 is None or cov_u_uy_l1 is None:
            raise ValueError("fillboundary uncertainty propagation requires sigma_uy and cov_u_uy for both lines")
        suy0 = np.asarray(sigma_uy_l0, dtype=np.float64)
        suy1 = np.asarray(sigma_uy_l1, dtype=np.float64)
        c0 = np.asarray(cov_u_uy_l0, dtype=np.float64)
        c1 = np.asarray(cov_u_uy_l1, dtype=np.float64)
        y0 = 0.5 * (float(l0_y) + float(l1_y))
        d0 = y0 - float(l0_y)
        d1 = y0 - float(l1_y)
        var0 = su0 * su0 + 2.0 * d0 * c0 + (d0 * d0) * (suy0 * suy0)
        var1 = su1 * su1 + 2.0 * d1 * c1 + (d1 * d1) * (suy1 * suy1)
        valid = np.isfinite(var0) & np.isfinite(var1)
        out = np.full(np.broadcast(su0, su1).shape, np.nan, dtype=np.float64)
        out[valid] = np.sqrt(np.maximum(0.0, var0[valid]) + np.maximum(0.0, var1[valid])) * scale
        return out
    var = su0 * su0 + su1 * su1
    valid = np.isfinite(su0) & np.isfinite(su1)
    out = np.full(np.broadcast(su0, su1).shape, np.nan, dtype=np.float64)
    out[valid] = np.sqrt(np.maximum(0.0, var[valid])) * scale
    return out


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(100):
        tmp = path.parent / f".{path.name}.{os.getpid()}.{attempt}.tmp"
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        os.close(fd)
        break
    else:  # pragma: no cover
        raise FileExistsError(f"cannot create temp file next to {path}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _nearest_grid_indices(
    grid_x: np.ndarray, grid_y: np.ndarray, qx: np.ndarray, qy: np.ndarray, max_dist_px: float
) -> np.ndarray:
    """Fast regular-grid or general nearest-POI lookup within ``max_dist_px``."""
    ux = np.unique(grid_x)
    uy = np.unique(grid_y)
    # Build lookup dictionary (x, y) -> poi_index for O(1) exact/grid snapping.
    coord_to_idx: dict[tuple[int, int], int] = {
        (int(x), int(y)): i for i, (x, y) in enumerate(zip(grid_x, grid_y))
    }
    step_x = int(np.min(np.diff(ux))) if ux.size > 1 else 1
    step_y = int(np.min(np.diff(uy))) if uy.size > 1 else 1
    tol_sq = max(float(max_dist_px), 0.75 * math.hypot(step_x, step_y)) ** 2

    out = np.full(qx.shape[0], -1, dtype=np.int64)
    ix_pos = np.searchsorted(ux, qx)
    iy_pos = np.searchsorted(uy, qy)
    for k in range(qx.shape[0]):
        best_idx = -1
        best_d2 = tol_sq + 1e-9
        cx_cands = [ux[j] for j in (ix_pos[k] - 1, ix_pos[k]) if 0 <= j < ux.size]
        cy_cands = [uy[j] for j in (iy_pos[k] - 1, iy_pos[k]) if 0 <= j < uy.size]
        for gx in cx_cands:
            dx = float(gx) - float(qx[k])
            for gy in cy_cands:
                idx = coord_to_idx.get((int(gx), int(gy)))
                if idx is None:
                    continue
                dy = float(gy) - float(qy[k])
                d2 = dx * dx + dy * dy
                if d2 <= best_d2:
                    best_d2 = d2
                    best_idx = idx
        out[k] = best_idx
    return out


def _keep_own_side(
    indices: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray,
    origin: tuple[float, float], normal: tuple[float, float], offset_px: float,
) -> np.ndarray:
    """``indices`` with -1 for every point that is not on the side of the line ``offset_px`` points to.

    On a grid coarse against the offset, the point nearest to a position on one side can lie on
    the line or across it. Its displacement is not that side's: both sides could even take the
    same point, and their difference would be a false zero slip.
    """
    kept = indices.copy()
    found = np.flatnonzero(indices >= 0)
    points = indices[found]
    distance = (grid_x[points] - origin[0]) * normal[0] + (grid_y[points] - origin[1]) * normal[1]
    kept[found[distance * np.sign(offset_px) <= 1e-9]] = -1
    return kept


def extract_profile(
    pack_path_or_dir: str | Path,
    *,
    line_ys: tuple[int, int] | list[int] | None = None,
    interface_y: int | None = None,
    gauge: int | None = None,
    start: tuple[float, float] | list[float] | None = None,
    end: tuple[float, float] | list[float] | None = None,
    offset_px: float = 8.0,
    n_samples: int | None = None,
    spacing_px: float = 1.0,
    roi_cols: tuple[int, int] | list[int] | None = None,
    cal: float = 1.0,
    cod_method: str = "naive",
    frame_indices: list[int] | None = None,
    max_frames: int | None = None,
    include_uncertainty: bool = True,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Extract a horizontal two-line slip profile or arbitrary inclined fault
    transect directly from ``frames.ocraw``.

    Only committed frames are read (``fasticgn_io.raw_pack_commit_status``): the result
    carries ``frames_committed``, ``frames_total`` and ``frames_complete`` (None when a
    bare container cannot be confirmed) and names an incomplete container in ``warnings``.
    A container without a committed frame, or a ``frame_indices`` entry that is not
    committed, raises ``RawFormatError``.

    A transect compares, at every sample, the grid points nearest to the positions
    ``offset_px`` to either side of the line. A point counts only if it lies on that side;
    a sample without a point on each side is left out (``samples_matched`` counts the rest).
    ``cod_method="fillboundary"`` and ``roi_cols`` exist for horizontal lines only and raise
    ValueError with a transect.

    ``output_path`` is written atomically and only when there is a valid row: without
    one, an existing file stays as it is and the result's ``output_path`` is None.
    """
    p = Path(pack_path_or_dir)
    pack_path = (p / fio.RAW_PACK_FILE_NAME) if p.is_dir() else p
    if not pack_path.is_file():
        raise FileNotFoundError(f"raw-pack container not found: {pack_path}")

    has_lines = (line_ys is not None) or (interface_y is not None)
    has_transect = (start is not None) or (end is not None)
    if has_lines and has_transect:
        raise ValueError("specify either horizontal lines (line_ys/interface_y) or transect (start/end), not both")
    if not has_lines and not has_transect:
        raise ValueError("must specify either line_ys/interface_y or start/end")
    if cod_method not in ("naive", "fillboundary"):
        raise ValueError(f"cod_method must be 'naive' or 'fillboundary', got {cod_method!r}")
    if has_transect and cod_method != "naive":
        raise ValueError(f"cod_method={cod_method!r} applies only to horizontal lines (line_ys/interface_y); "
                         "a start/end transect is always the direct difference of its two sides")
    if has_transect and roi_cols is not None:
        raise ValueError("roi_cols applies only to horizontal lines (line_ys/interface_y); "
                         "choose start and end to limit a transect")
    if cal <= 0 or not math.isfinite(cal):
        raise ValueError(f"cal must be a positive finite number, got {cal!r}")

    with fio.RawPackReader(pack_path) as reader:
        schema_id = int(reader.header.get("schema", 0))
        schema_name = getattr(reader, "schema_name", "first-order-28")
        grid_x = reader.grid["x"].astype(np.int64)
        grid_y = reader.grid["y"].astype(np.int64)

        selected = reader.select_frames(frame_indices)
        if max_frames is not None:
            selected = selected[: max(1, int(max_frames))]
        n_frames = len(selected)
        sel_frame_numbers = [reader.frame_numbers[i] for i in selected]
        commit_report = reader.commit_report()

        has_uncert = (
            include_uncertainty
            and schema_id == 1
            and "sigma_u" in reader.frame_dtype.names
        )

        if has_lines:
            if line_ys is not None:
                l0_y, l1_y = int(line_ys[0]), int(line_ys[1])
            else:
                assert interface_y is not None
                half = (int(gauge) if gauge is not None else 16) // 2
                l0_y, l1_y = int(interface_y) - half, int(interface_y) + half
            all_xs = np.sort(np.unique(grid_x))
            if roi_cols is not None:
                all_xs = all_xs[(all_xs >= int(roi_cols[0])) & (all_xs <= int(roi_cols[1]))]
            x_to_idx = {int(x): i for i, x in enumerate(all_xs)}
            n_pts = int(all_xs.size)

            l0_pos = np.flatnonzero(grid_y == l0_y)
            l1_pos = np.flatnonzero(grid_y == l1_y)
            l0_xi = np.array([x_to_idx.get(int(grid_x[q]), -1) for q in l0_pos], dtype=np.int64)
            l1_xi = np.array([x_to_idx.get(int(grid_x[q]), -1) for q in l1_pos], dtype=np.int64)
            k0, k1 = l0_xi >= 0, l1_xi >= 0
            l0_pos_k, l0_xi_k = l0_pos[k0], l0_xi[k0]
            l1_pos_k, l1_xi_k = l1_pos[k1], l1_xi[k1]

            u0 = np.full((n_frames, n_pts), np.nan, dtype=np.float64)
            u1 = np.full((n_frames, n_pts), np.nan, dtype=np.float64)
            uy0 = np.zeros((n_frames, n_pts), dtype=np.float64)
            uy1 = np.zeros((n_frames, n_pts), dtype=np.float64)
            su0 = np.full((n_frames, n_pts), np.nan, dtype=np.float64) if has_uncert else None
            su1 = np.full((n_frames, n_pts), np.nan, dtype=np.float64) if has_uncert else None
            suy0 = np.full((n_frames, n_pts), np.nan, dtype=np.float64) if has_uncert else None
            suy1 = np.full((n_frames, n_pts), np.nan, dtype=np.float64) if has_uncert else None
            cov0 = np.full((n_frames, n_pts), np.nan, dtype=np.float64) if has_uncert else None
            cov1 = np.full((n_frames, n_pts), np.nan, dtype=np.float64) if has_uncert else None

            for fi, ridx in enumerate(selected):
                pay = reader.frame_payload(ridx)
                z = pay["zncc"].astype(np.float64)
                valid = np.isfinite(z) & (z >= 0.0)
                u = pay["u"].astype(np.float64)
                uy = pay["uy"].astype(np.float64)
                v0 = valid[l0_pos_k]
                if np.any(v0):
                    u0[fi, l0_xi_k[v0]] = u[l0_pos_k[v0]]
                    uy0[fi, l0_xi_k[v0]] = uy[l0_pos_k[v0]]
                    if has_uncert:
                        assert su0 is not None and suy0 is not None and cov0 is not None
                        su0[fi, l0_xi_k[v0]] = pay["sigma_u"][l0_pos_k[v0]]
                        suy0[fi, l0_xi_k[v0]] = pay["sigma_uy"][l0_pos_k[v0]]
                        cov0[fi, l0_xi_k[v0]] = pay["cov_u_uy"][l0_pos_k[v0]]
                v1 = valid[l1_pos_k]
                if np.any(v1):
                    u1[fi, l1_xi_k[v1]] = u[l1_pos_k[v1]]
                    uy1[fi, l1_xi_k[v1]] = uy[l1_pos_k[v1]]
                    if has_uncert:
                        assert su1 is not None and suy1 is not None and cov1 is not None
                        su1[fi, l1_xi_k[v1]] = pay["sigma_u"][l1_pos_k[v1]]
                        suy1[fi, l1_xi_k[v1]] = pay["sigma_uy"][l1_pos_k[v1]]
                        cov1[fi, l1_xi_k[v1]] = pay["cov_u_uy"][l1_pos_k[v1]]

            if cod_method == "fillboundary":
                y0 = 0.5 * (l0_y + l1_y)
                d0, d1 = y0 - l0_y, y0 - l1_y
                slip_um = ((u0 + uy0 * d0) - (u1 + uy1 * d1)) * cal * 1000.0
            else:
                slip_um = (u0 - u1) * cal * 1000.0

            sigma_um = None
            if has_uncert:
                assert su0 is not None and su1 is not None
                sigma_um = propagate_cod_uncertainty(
                    su0, su1, cal,
                    cod_method=cod_method, l0_y=l0_y, l1_y=l1_y,
                    sigma_uy_l0=suy0, sigma_uy_l1=suy1,
                    cov_u_uy_l0=cov0, cov_u_uy_l1=cov1,
                )

            x_mm = all_xs.astype(np.float64) * cal
            finite = np.isfinite(slip_um)
            vals = slip_um[finite]
            out_p = Path(output_path) if output_path is not None and vals.size else None
            if out_p is not None:
                lines = ["frame,x_mm,cod_um,cod_sigma_um\n" if sigma_um is not None else "frame,x_mm,cod_um\n"]
                for fi, fno in enumerate(sel_frame_numbers):
                    for xi in range(n_pts):
                        val = slip_um[fi, xi]
                        if np.isfinite(val):
                            if sigma_um is not None:
                                sig = sigma_um[fi, xi]
                                sig_str = f"{sig:.4f}" if np.isfinite(sig) else "nan"
                                lines.append(f"{fno},{x_mm[xi]:.4f},{val:.4f},{sig_str}\n")
                            else:
                                lines.append(f"{fno},{x_mm[xi]:.4f},{val:.4f}\n")
                _atomic_write_text(out_p, "".join(lines))

            sig_vals = sigma_um[np.isfinite(sigma_um)] if sigma_um is not None else np.empty(0)
            return {
                "mode": "lines",
                "pack_path": str(pack_path.resolve()),
                "schema_id": schema_id,
                "schema_name": schema_name,
                "cod_method": cod_method,
                "line_ys": [l0_y, l1_y],
                "frames": n_frames,
                **commit_report,
                "x_points": n_pts,
                "rows": int(vals.size),
                "has_uncertainty": sigma_um is not None,
                "slip_max_um": round(float(np.max(vals)), 4) if vals.size else None,
                "slip_min_um": round(float(np.min(vals)), 4) if vals.size else None,
                "slip_abs_p95_um": round(float(np.percentile(np.abs(vals), 95)), 4) if vals.size else None,
                "sigma_median_um": round(float(np.median(sig_vals)), 4) if sig_vals.size else None,
                "sigma_p95_um": round(float(np.percentile(sig_vals, 95)), 4) if sig_vals.size else None,
                "output_path": str(out_p.resolve()) if out_p is not None else None,
            }

        # Mode 2: Arbitrary / inclined fault transect
        assert start is not None and end is not None
        x0, y0 = float(start[0]), float(start[1])
        x1, y1 = float(end[0]), float(end[1])
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length <= 0.0:
            raise ValueError("transect start and end must be distinct points")
        tx, ty = dx / length, dy / length
        nx, ny = -ty, tx  # unit normal
        if n_samples is not None:
            ns = max(2, int(n_samples))
        else:
            ns = max(2, int(round(length / max(0.25, float(spacing_px)))) + 1)
        s_px = np.linspace(0.0, length, ns, dtype=np.float64)
        cx = x0 + tx * s_px
        cy = y0 + ty * s_px
        px_plus, py_plus = cx + float(offset_px) * nx, cy + float(offset_px) * ny
        px_minus, py_minus = cx - float(offset_px) * nx, cy - float(offset_px) * ny

        idx_plus = _nearest_grid_indices(grid_x, grid_y, px_plus, py_plus, max_dist_px=2.0)
        idx_minus = _nearest_grid_indices(grid_x, grid_y, px_minus, py_minus, max_dist_px=2.0)
        idx_plus = _keep_own_side(idx_plus, grid_x, grid_y, (x0, y0), (nx, ny), float(offset_px))
        idx_minus = _keep_own_side(idx_minus, grid_x, grid_y, (x0, y0), (nx, ny), -float(offset_px))
        both_found = (idx_plus >= 0) & (idx_minus >= 0)

        slip_par = np.full((n_frames, ns), np.nan, dtype=np.float64)
        open_nrm = np.full((n_frames, ns), np.nan, dtype=np.float64)
        sig_par = np.full((n_frames, ns), np.nan, dtype=np.float64) if has_uncert else None
        sig_nrm = np.full((n_frames, ns), np.nan, dtype=np.float64) if has_uncert else None
        scale = float(cal) * 1000.0

        pos_k = np.flatnonzero(both_found)
        ip_k = idx_plus[pos_k]
        im_k = idx_minus[pos_k]
        for fi, ridx in enumerate(selected):
            pay = reader.frame_payload(ridx)
            z = pay["zncc"].astype(np.float64)
            valid = np.isfinite(z) & (z >= 0.0)
            ok = valid[ip_k] & valid[im_k]
            if not np.any(ok):
                continue
            kp = ip_k[ok]
            km = im_k[ok]
            ks = pos_k[ok]
            du = pay["u"][kp].astype(np.float64) - pay["u"][km].astype(np.float64)
            dv = pay["v"][kp].astype(np.float64) - pay["v"][km].astype(np.float64)
            slip_par[fi, ks] = (du * tx + dv * ty) * scale
            open_nrm[fi, ks] = (du * nx + dv * ny) * scale
            if has_uncert:
                assert sig_par is not None and sig_nrm is not None
                var_du = (
                    pay["sigma_u"][kp].astype(np.float64) ** 2
                    + pay["sigma_u"][km].astype(np.float64) ** 2
                )
                var_dv = (
                    pay["sigma_v"][kp].astype(np.float64) ** 2
                    + pay["sigma_v"][km].astype(np.float64) ** 2
                )
                sig_par[fi, ks] = np.sqrt(np.maximum(0.0, var_du * (tx * tx) + var_dv * (ty * ty))) * scale
                sig_nrm[fi, ks] = np.sqrt(np.maximum(0.0, var_du * (nx * nx) + var_dv * (ny * ny))) * scale

        s_mm = s_px * float(cal)
        finite = np.isfinite(slip_par)
        vals = slip_par[finite]
        out_p = Path(output_path) if output_path is not None and vals.size else None
        if out_p is not None:
            header = (
                "frame,s_mm,slip_parallel_um,opening_normal_um,slip_sigma_um,opening_sigma_um\n"
                if sig_par is not None
                else "frame,s_mm,slip_parallel_um,opening_normal_um\n"
            )
            lines = [header]
            for fi, fno in enumerate(sel_frame_numbers):
                for si in range(ns):
                    if np.isfinite(slip_par[fi, si]):
                        if sig_par is not None and sig_nrm is not None:
                            sp = sig_par[fi, si]
                            sn = sig_nrm[fi, si]
                            sp_s = f"{sp:.4f}" if np.isfinite(sp) else "nan"
                            sn_s = f"{sn:.4f}" if np.isfinite(sn) else "nan"
                            lines.append(
                                f"{fno},{s_mm[si]:.4f},{slip_par[fi, si]:.4f},{open_nrm[fi, si]:.4f},{sp_s},{sn_s}\n"
                            )
                        else:
                            lines.append(
                                f"{fno},{s_mm[si]:.4f},{slip_par[fi, si]:.4f},{open_nrm[fi, si]:.4f}\n"
                            )
            _atomic_write_text(out_p, "".join(lines))

        sig_vals = sig_par[np.isfinite(sig_par)] if sig_par is not None else np.empty(0)
        return {
            "mode": "transect",
            "pack_path": str(pack_path.resolve()),
            "schema_id": schema_id,
            "schema_name": schema_name,
            "start": [x0, y0],
            "end": [x1, y1],
            "offset_px": float(offset_px),
            "tangent": [round(tx, 6), round(ty, 6)],
            "normal": [round(nx, 6), round(ny, 6)],
            "frames": n_frames,
            **commit_report,
            "samples": ns,
            "samples_matched": int(np.count_nonzero(both_found)),
            "rows": int(vals.size),
            "has_uncertainty": sig_par is not None,
            "slip_parallel_max_um": round(float(np.max(vals)), 4) if vals.size else None,
            "slip_parallel_min_um": round(float(np.min(vals)), 4) if vals.size else None,
            "slip_parallel_abs_p95_um": round(float(np.percentile(np.abs(vals), 95)), 4) if vals.size else None,
            "sigma_median_um": round(float(np.median(sig_vals)), 4) if sig_vals.size else None,
            "sigma_p95_um": round(float(np.percentile(sig_vals, 95)), 4) if sig_vals.size else None,
            "output_path": str(out_p.resolve()) if out_p is not None else None,
        }
