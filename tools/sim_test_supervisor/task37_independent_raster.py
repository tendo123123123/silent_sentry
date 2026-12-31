#!/usr/bin/env python3
"""Task 37 P4: Genuinely independent offline classification & occupancy rasterizer.

NEVER imports or calls C++ `ugv_obstacle::ObstacleCore::rasterize_grid()`.
Independently re-implements:
  1. DEM bilinear lookup (`dem_flip_y=True`).
  2. Point validity, cell support, median datum offset, DEM-prior / local-jump
     classification, and active-rule `evidence_available` semantics.
  3. Auxiliary tri-state occupancy rasterization (`-1` unknown, `0` supported free
     with complete evidence, `100` occupied).
  4. Exact 3x3 confusion matrix comparing any two occupancy grids:
       occ_as_free, occ_as_unk, free_as_occ, free_as_unk, unk_as_free, unk_as_occ.
  5. Intentional fault injectors proving the validator catches:
       - axis reversal
       - one-cell displacement
       - incorrect origin
       - missing occupied cells
       - unknown-to-free conversion
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np


def load_dem_bin(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        cols, rows = struct.unpack("<II", f.read(8))
        return np.frombuffer(f.read(cols * rows * 4), dtype="<f4").reshape((rows, cols), order="F")


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def transform_points(pts_sensor: np.ndarray, tx: float, ty: float, tz: float, qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    if pts_sensor.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    R = quat_to_rot(qx, qy, qz, qw)
    t = np.array([tx, ty, tz], dtype=np.float64)
    return (pts_sensor.astype(np.float64) @ R.T + t).astype(np.float32)


def dem_at_scalar(dem: np.ndarray, x: float, y: float, res: float = 1.0, origin_x: float = -450.0, origin_y: float = -150.0, flip_y: bool = True) -> float:
    rows, cols = dem.shape
    if rows < 2 or cols < 2 or not math.isfinite(x) or not math.isfinite(y):
        return float("nan")
    col = (x - origin_x) / res
    iy = (y - origin_y) / res
    row = (rows - 1 - iy) if flip_y else iy
    if col < 0.0 or row < 0.0 or col > cols - 1 or row > rows - 1:
        return float("nan")
    c0 = int(math.floor(col))
    r0 = int(math.floor(row))
    c1 = min(c0 + 1, cols - 1)
    r1 = min(r0 + 1, rows - 1)
    fc = col - c0
    fr = row - r0
    top = float(dem[r0, c0]) * (1.0 - fc) + float(dem[r0, c1]) * fc
    bot = float(dem[r1, c0]) * (1.0 - fc) + float(dem[r1, c1]) * fc
    return float(top * (1.0 - fr) + bot * fr)


def classify_and_rasterize_reference(
    pts_map: np.ndarray,
    sensor_x: float,
    sensor_y: float,
    dem: np.ndarray | None,
    confidence: float,
    *,
    dem_res: float = 1.0,
    dem_origin_x: float = -450.0,
    dem_origin_y: float = -150.0,
    dem_flip_y: bool = True,
    tau_prior: float = 0.3,
    tau_local: float = 0.5,
    low_conf_relax: float = 0.2,
    self_radius: float = 1.0,
    max_range: float = 30.0,
    min_height: float = -2.0,
    max_height: float = 4.0,
    cell_size: float = 0.4,
    min_points_per_cell: int = 2,
    grid_size: float = 40.0,
    grid_res: float = 0.25,
    center_x: float | None = None,
    center_y: float | None = None,
    override_dem_offset: float | None = None,
    override_dem_offset_avail: bool | None = None,
) -> dict[str, Any]:
    """Pure-Python independent reference classifier + rasterizer."""
    cx0 = sensor_x if center_x is None else center_x
    cy0 = sensor_y if center_y is None else center_y
    width = max(1, int(round(grid_size / grid_res)))
    height = width
    origin_x = cx0 - 0.5 * width * grid_res
    origin_y = cy0 - 0.5 * height * grid_res

    has_dem = dem is not None and dem.size > 0
    conf = max(0.0, min(1.0, float(confidence))) if math.isfinite(confidence) else 0.0
    tau_eff = tau_prior + (1.0 - conf) * low_conf_relax
    used_dem_only = bool(has_dem and conf > 0.5)

    n = int(pts_map.shape[0])
    valid = np.zeros(n, dtype=bool)
    cell_min: dict[tuple[int, int], float] = {}
    cell_cnt: dict[tuple[int, int], int] = {}
    sr2 = self_radius * self_radius
    mr2 = max_range * max_range

    for i in range(n):
        x, y, z = float(pts_map[i, 0]), float(pts_map[i, 1]), float(pts_map[i, 2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        dx, dy = x - sensor_x, y - sensor_y
        r2 = dx * dx + dy * dy
        if r2 < sr2 or r2 > mr2 or z < min_height or z > max_height:
            continue
        valid[i] = True
        key = (int(math.floor(x / cell_size)), int(math.floor(y / cell_size)))
        if key not in cell_min:
            cell_min[key] = z
            cell_cnt[key] = 1
        else:
            if z < cell_min[key]:
                cell_min[key] = z
            cell_cnt[key] += 1

    dem_off = 0.0
    dem_off_avail = False
    offs: list[float] = []
    if has_dem and dem is not None:
        for (ix, iy), zm in cell_min.items():
            h = dem_at_scalar(dem, (ix + 0.5) * cell_size, (iy + 0.5) * cell_size, dem_res, dem_origin_x, dem_origin_y, dem_flip_y)
            if math.isfinite(h):
                offs.append(zm - h)
        if len(offs) >= 8:
            offs_sorted = sorted(offs)
            dem_off = offs_sorted[len(offs_sorted) // 2]
            dem_off_avail = True
    if override_dem_offset is not None:
        dem_off = float(override_dem_offset)
    if override_dem_offset_avail is not None:
        dem_off_avail = bool(override_dem_offset_avail)

    # Independent classification & direct rasterization into (height, width) row-major [iy, ix]
    any_obs = np.zeros((height, width), dtype=bool)
    evid_cnt = np.zeros((height, width), dtype=np.int32)
    unclass_sup_cnt = np.zeros((height, width), dtype=np.int32)
    obs_pts = 0
    evid_pts = 0

    for i in range(n):
        if not valid[i]:
            continue
        x, y, z = float(pts_map[i, 0]), float(pts_map[i, 1]), float(pts_map[i, 2])
        cx_i = int(math.floor(x / cell_size))
        cy_i = int(math.floor(y / cell_size))
        cnt = cell_cnt.get((cx_i, cy_i), 0)
        enough = cnt >= min_points_per_cell
        g_min = float("inf")
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                zv = cell_min.get((cx_i + a, cy_i + b))
                if zv is not None and zv < g_min:
                    g_min = zv
        local_obs = enough and math.isfinite(g_min) and (z - g_min > tau_local)
        dem_cov = False
        dem_obs = False
        if has_dem and dem is not None:
            h = dem_at_scalar(dem, x, y, dem_res, dem_origin_x, dem_origin_y, dem_flip_y)
            if math.isfinite(h):
                dem_cov = True
                dem_obs = enough and (z - (h + dem_off) > tau_eff)
        has_ev = enough and ((dem_cov and dem_off_avail) if used_dem_only else True)
        is_obs = dem_obs if used_dem_only else (local_obs or dem_obs)
        if is_obs:
            obs_pts += 1
        if has_ev:
            evid_pts += 1

        gx = int(math.floor((x - origin_x) / grid_res))
        gy = int(math.floor((y - origin_y) / grid_res))
        if 0 <= gx < width and 0 <= gy < height:
            if is_obs:
                any_obs[gy, gx] = True
            if enough:
                if has_ev:
                    evid_cnt[gy, gx] += 1
                else:
                    unclass_sup_cnt[gy, gx] += 1

    occ = np.full((height, width), -1, dtype=np.int16)
    occ[(evid_cnt > 0) & (unclass_sup_cnt == 0)] = 0
    occ[any_obs] = 100
    return {
        "occupancy": occ,
        "origin_x": origin_x,
        "origin_y": origin_y,
        "width": width,
        "height": height,
        "resolution": grid_res,
        "dem_offset": dem_off,
        "dem_offset_available": dem_off_avail,
        "dem_offset_support": len(offs),
        "obstacle_points": obs_pts,
        "evidence_available_points": evid_pts,
    }


def strict_validate_occupancy_array(
    arr: np.ndarray,
    *,
    name: str = "occupancy",
    allow_nan_as_unknown: bool = False,
) -> tuple[np.ndarray | None, list[str]]:
    """Strictly validate occupancy values BEFORE any integer conversion.

    Accepts ONLY {-1, 0, 100} (plus NaN mapped to -1 when allow_nan_as_unknown=True).
    Rejects inf, -inf, unexpected NaN, non-integral floats (e.g. 0.5), and invalid codes (e.g. 42, 255).
    """
    errors: list[str] = []
    if arr is None or arr.ndim != 2 or arr.size == 0:
        return None, [f"{name}_empty_or_non2d"]
    if np.issubdtype(arr.dtype, np.bool_):
        return None, [f"{name}_bool_dtype_invalid"]

    a64 = np.asarray(arr, dtype=np.float64)
    if np.any(np.isinf(a64)):
        errors.append(f"{name}_non_finite_inf")
        return None, errors

    nan_mask = np.isnan(a64)
    if np.any(nan_mask) and not allow_nan_as_unknown:
        errors.append(f"{name}_unexpected_nan_{int(np.sum(nan_mask))}")
        return None, errors

    fin = a64[~nan_mask]
    if fin.size > 0:
        frac = np.abs(fin - np.rint(fin))
        n_nonint = int(np.sum(frac > 1e-9))
        if n_nonint > 0:
            errors.append(f"{name}_non_integral_values_{n_nonint}")
            return None, errors
        fin_i = np.rint(fin).astype(np.int64)
        bad_mask = (fin_i != -1) & (fin_i != 0) & (fin_i != 100)
        if np.any(bad_mask):
            bad_vals = sorted({int(v) for v in np.unique(fin_i[bad_mask])})[:8]
            errors.append(f"{name}_invalid_codes_{bad_vals}")
            return None, errors

    out = np.full(arr.shape, -1, dtype=np.int16)
    if fin.size > 0:
        out[~nan_mask] = np.rint(fin).astype(np.int16)
    return out, []


def occupancy_confusion_matrix(
    expected: np.ndarray,
    actual: np.ndarray,
    *,
    allow_expected_nan: bool = False,
    allow_actual_nan: bool = False,
) -> dict[str, int]:
    """Exact 3x3 confusion matrix with STRICT value validation & population conservation."""
    if expected.shape != actual.shape:
        raise ValueError(f"Shape mismatch: {expected.shape} vs {actual.shape}")
    e, e_errs = strict_validate_occupancy_array(expected, name="expected", allow_nan_as_unknown=allow_expected_nan)
    if e_errs or e is None:
        raise ValueError(f"Invalid expected occupancy: {e_errs}")
    a, a_errs = strict_validate_occupancy_array(actual, name="actual", allow_nan_as_unknown=allow_actual_nan)
    if a_errs or a is None:
        raise ValueError(f"Invalid actual occupancy: {a_errs}")

    cm = {
        "occ_as_occ": int(np.sum((e == 100) & (a == 100))),
        "occ_as_free": int(np.sum((e == 100) & (a == 0))),
        "occ_as_unk": int(np.sum((e == 100) & (a == -1))),
        "free_as_occ": int(np.sum((e == 0) & (a == 100))),
        "free_as_free": int(np.sum((e == 0) & (a == 0))),
        "free_as_unk": int(np.sum((e == 0) & (a == -1))),
        "unk_as_occ": int(np.sum((e == -1) & (a == 100))),
        "unk_as_free": int(np.sum((e == -1) & (a == 0))),
        "unk_as_unk": int(np.sum((e == -1) & (a == -1))),
    }
    pop_sum = sum(cm.values())
    total_cells = int(e.size)
    if pop_sum != total_cells:
        raise ValueError(f"Confusion population mismatch: sum={pop_sum} != total_cells={total_cells}")
    cm["total_disagreements"] = (
        cm["occ_as_free"] + cm["occ_as_unk"]
        + cm["free_as_occ"] + cm["free_as_unk"]
        + cm["unk_as_occ"] + cm["unk_as_free"]
    )
    cm["population_sum"] = pop_sum
    cm["total_cells"] = total_cells
    return cm


def validate_occupancy_with_metadata(
    expected_occ: np.ndarray,
    actual_occ: np.ndarray,
    expected_origin: tuple[float, float],
    actual_origin: tuple[float, float],
    expected_res: float,
    actual_res: float,
    origin_tol_m: float = 1e-4,
    *,
    expected_frame: str | None = None,
    actual_frame: str | None = None,
    allow_expected_nan: bool = False,
    allow_actual_nan: bool = False,
) -> dict[str, Any]:
    """Strictly validate BOTH occupancy values AND spatial/frame metadata."""
    failures: list[str] = []
    origin_err = math.hypot(expected_origin[0] - actual_origin[0], expected_origin[1] - actual_origin[1])
    res_err = abs(expected_res - actual_res)
    if not (math.isfinite(origin_err) and origin_err <= origin_tol_m):
        failures.append(f"origin_mismatch_{origin_err:.6f}m")
    if not (math.isfinite(res_err) and res_err <= 1e-6):
        failures.append(f"resolution_mismatch_{res_err:.6f}m")
    if expected_occ.shape != actual_occ.shape:
        failures.append(f"shape_mismatch_{expected_occ.shape}_vs_{actual_occ.shape}")
    if expected_frame is not None or actual_frame is not None:
        if not expected_frame or not actual_frame:
            failures.append("missing_frame_id")
        elif expected_frame != actual_frame:
            failures.append(f"frame_mismatch_{expected_frame}_vs_{actual_frame}")

    cm: dict[str, int] | None = None
    if expected_occ.shape == actual_occ.shape:
        try:
            cm = occupancy_confusion_matrix(
                expected_occ, actual_occ,
                allow_expected_nan=allow_expected_nan,
                allow_actual_nan=allow_actual_nan,
            )
            if cm["total_disagreements"] > 0:
                failures.append(f"cell_disagreements_{cm['total_disagreements']}")
        except ValueError as exc:
            failures.append(str(exc))

    return {
        "valid": len(failures) == 0,
        "failure_reasons": failures,
        "origin_err_m": round(origin_err, 6) if math.isfinite(origin_err) else None,
        "res_err_m": round(res_err, 6) if math.isfinite(res_err) else None,
        "confusion": cm,
    }


def inject_fault(occ: np.ndarray, origin: tuple[float, float], fault: str) -> tuple[np.ndarray, tuple[float, float]]:
    """Intentional corruption fixtures proving the independent validator catches spatial & semantic bugs."""
    out = occ.copy()
    ox, oy = origin
    if fault == "axis_reversal":
        return np.flipud(out), (ox, oy)
    if fault == "one_cell_shift":
        return np.roll(out, 1, axis=1), (ox, oy)
    if fault == "wrong_origin":
        return out, (ox + 0.25, oy)
    if fault == "missing_occupied":
        out[out == 100] = 0
        return out, (ox, oy)
    if fault == "unknown_to_free":
        out[out == -1] = 0
        return out, (ox, oy)
    raise ValueError(f"Unknown fault: {fault}")
