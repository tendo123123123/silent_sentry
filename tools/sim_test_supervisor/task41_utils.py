#!/usr/bin/env python3
"""Task 41 P1/P2/P3:
  - 4-state sensor preflight classifier (`PASS`, `PASS_WITH_WARNING`, `BLOCKED`, `INCONCLUSIVE`)
  - Mutually-exclusive 9-state per-point perception accounting & common-grid comparison
  - Thin reuse wrappers around established `watchdog_v3.py` & `nav_supervisor.py`
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task37_independent_raster import dem_at_scalar, transform_points  # noqa: E402
from task39_runner_utils import query_gz_models_strict_v2  # noqa: E402
from task40_guards import gz_topic_info_parsed  # noqa: E402
from watchdog_v3 import (  # noqa: E402
    SimulationWatchdogV3,
    TelemetrySampleV3,
    TerminationReasonV3,
    WatchdogConfigV3,
    verify_wheel_stoppage_v3,
)
from nav_supervisor import check_command_authority, verify_sustained_stop  # noqa: E402


def check_gz_topic_silence_strict(topic: str, timeout_s: float = 1.2) -> tuple[str, int | None]:
    """Return ('SILENT', 0), ('ACTIVE', n), or ('UNKNOWN', None).

    NEVER treats a failed `gz topic` command as proof of silence!
    """
    try:
        r = subprocess.run(
            ["gz", "topic", "-e", "-t", topic, "-n", "1"],
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        # Topic command ran cleanly and received zero messages during timeout window.
        return "SILENT", 0
    except Exception:
        return "UNKNOWN", None
    if r.returncode != 0:
        return "UNKNOWN", None
    if "header {" in r.stdout or "stamp {" in r.stdout:
        return "ACTIVE", 1
    return "SILENT", 0


def classify_preflight_4state(
    *,
    world_ok: bool,
    models: list[str] | None,
    bot_name: str,
    imu_pub_count: int | None,
    imu_emission_state: str,          # 'SILENT' | 'ACTIVE' | 'UNKNOWN'
    navsat_pub_count: int | None,
    navsat_emission_state: str,       # 'SILENT' | 'ACTIVE' | 'UNKNOWN'
    expected_world_model: str = "terrain_with_vegetation",
) -> dict[str, Any]:
    """Explicit 4-state preflight classification: PASS | PASS_WITH_WARNING | BLOCKED | INCONCLUSIVE."""
    blockers: list[str] = []
    inconclusive: list[str] = []
    warnings: list[str] = []

    if not world_ok or models is None:
        inconclusive.append("world_query_failed")
    else:
        if expected_world_model not in models:
            blockers.append(f"missing_world_model_{expected_world_model}")
        if bot_name in models:
            blockers.append(f"unexpected_existing_entity_{bot_name}")

    if imu_pub_count is None:
        inconclusive.append("imu_topic_query_failed")
    elif imu_pub_count > 0:
        blockers.append(f"unexpected_imu_publishers_{imu_pub_count}")

    if imu_emission_state == "ACTIVE":
        blockers.append("active_imu_emission_while_absent")
    elif imu_emission_state == "UNKNOWN":
        inconclusive.append("imu_silence_unknown")

    if navsat_pub_count is None:
        inconclusive.append("navsat_topic_query_failed")
    elif navsat_pub_count > 0:
        if navsat_emission_state == "ACTIVE":
            warnings.append(f"unused_active_navsat_publishers_{navsat_pub_count}")
        elif navsat_emission_state == "SILENT":
            warnings.append(f"unused_silent_navsat_advertisements_{navsat_pub_count}")
        else:
            inconclusive.append("navsat_silence_unknown")

    if blockers:
        status = "BLOCKED"
    elif inconclusive:
        status = "INCONCLUSIVE"
    elif warnings:
        status = "PASS_WITH_WARNING"
    else:
        status = "PASS"
    return {
        "status": status,
        "permitted": status in ("PASS", "PASS_WITH_WARNING"),
        "blockers": blockers,
        "inconclusive": inconclusive,
        "warnings": warnings,
    }


def preflight_4state_live(bot_name: str = "alpha", expected_world: str = "thar_desert") -> dict[str, Any]:
    ok_w, models, rsn_w = False, None, "not_queried"
    for _ in range(4):
        ok_w, models, rsn_w = query_gz_models_strict_v2(expected_world)
        if ok_w and models is not None:
            break
        time.sleep(0.8)
    ok_i, imu_i, _ = gz_topic_info_parsed(f"/{bot_name}/imu", "gz.msgs.IMU")
    imu_em, imu_n = check_gz_topic_silence_strict(f"/{bot_name}/imu", 1.0)
    ok_n, nav_i, _ = gz_topic_info_parsed(f"/{bot_name}/navsat", "gz.msgs.NavSat")
    nav_em, nav_n = check_gz_topic_silence_strict(f"/{bot_name}/navsat", 0.8)
    v = classify_preflight_4state(
        world_ok=ok_w,
        models=models,
        bot_name=bot_name,
        imu_pub_count=imu_i["publisher_count"] if ok_i else None,
        imu_emission_state=imu_em,
        navsat_pub_count=nav_i["publisher_count"] if ok_n else None,
        navsat_emission_state=nav_em,
    )
    return {
        **v,
        "world_query_reason": rsn_w,
        "models": models,
        "imu_pubs": imu_i["publisher_count"] if ok_i else None,
        "imu_emission_state": imu_em,
        "imu_emitted_n": imu_n,
        "navsat_pubs": nav_i["publisher_count"] if ok_n else None,
        "navsat_emission_state": nav_em,
        "navsat_emitted_n": nav_n,
    }


class PointState(str, Enum):
    INVALID_INPUT = "invalid_input"
    OUTSIDE_RANGE = "outside_range"
    OUTSIDE_HEIGHT = "outside_height"
    SELF_FILTERED = "self_filtered"
    INSUFFICIENT_SUPPORT = "insufficient_support"
    DEM_UNAVAILABLE = "dem_unavailable"
    EVIDENCE_UNAVAILABLE = "evidence_unavailable"
    SUPPORTED_NON_OBSTACLE = "supported_non_obstacle"
    SUPPORTED_OBSTACLE = "supported_obstacle"


def classify_points_9state(
    pts_map: np.ndarray,
    sensor_x: float,
    sensor_y: float,
    dem: np.ndarray,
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
) -> dict[str, Any]:
    """Assign exactly ONE mutually-exclusive PointState to every input point index i."""
    n = int(pts_map.shape[0])
    conf = max(0.0, min(1.0, float(confidence))) if math.isfinite(confidence) else 0.0
    tau_eff = tau_prior + (1.0 - conf) * low_conf_relax
    used_dem_only = bool(conf > 0.5)
    sr2 = self_radius * self_radius
    mr2 = max_range * max_range

    states: list[PointState] = [PointState.INVALID_INPUT] * n
    cell_min: dict[tuple[int, int], float] = {}
    cell_cnt: dict[tuple[int, int], int] = {}

    for i in range(n):
        x, y, z = float(pts_map[i, 0]), float(pts_map[i, 1]), float(pts_map[i, 2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            states[i] = PointState.INVALID_INPUT
            continue
        dx, dy = x - sensor_x, y - sensor_y
        r2 = dx * dx + dy * dy
        if r2 < sr2:
            states[i] = PointState.SELF_FILTERED
            continue
        if r2 > mr2:
            states[i] = PointState.OUTSIDE_RANGE
            continue
        if z < min_height or z > max_height:
            states[i] = PointState.OUTSIDE_HEIGHT
            continue
        k = (int(math.floor(x / cell_size)), int(math.floor(y / cell_size)))
        if k not in cell_min:
            cell_min[k] = z
            cell_cnt[k] = 1
        else:
            if z < cell_min[k]:
                cell_min[k] = z
            cell_cnt[k] += 1
        states[i] = PointState.INSUFFICIENT_SUPPORT  # tentative

    offs = []
    for (ix, iy), zm in cell_min.items():
        h = dem_at_scalar(dem, (ix + 0.5) * cell_size, (iy + 0.5) * cell_size, dem_res, dem_origin_x, dem_origin_y, dem_flip_y)
        if math.isfinite(h):
            offs.append(zm - h)
    dem_off_avail = len(offs) >= 8
    dem_off = sorted(offs)[len(offs) // 2] if dem_off_avail else 0.0

    for i in range(n):
        if states[i] != PointState.INSUFFICIENT_SUPPORT:
            continue
        x, y, z = float(pts_map[i, 0]), float(pts_map[i, 1]), float(pts_map[i, 2])
        cx_i, cy_i = int(math.floor(x / cell_size)), int(math.floor(y / cell_size))
        if cell_cnt.get((cx_i, cy_i), 0) < min_points_per_cell:
            states[i] = PointState.INSUFFICIENT_SUPPORT
            continue
        h = dem_at_scalar(dem, x, y, dem_res, dem_origin_x, dem_origin_y, dem_flip_y)
        dem_cov = math.isfinite(h)
        if used_dem_only:
            if not dem_cov:
                states[i] = PointState.DEM_UNAVAILABLE
                continue
            if not dem_off_avail:
                states[i] = PointState.EVIDENCE_UNAVAILABLE
                continue
            is_obs = (z - (h + dem_off)) > tau_eff
        else:
            g_min = float("inf")
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    zv = cell_min.get((cx_i + a, cy_i + b))
                    if zv is not None and zv < g_min:
                        g_min = zv
            local_obs = math.isfinite(g_min) and (z - g_min > tau_local)
            dem_obs = dem_cov and dem_off_avail and ((z - (h + dem_off)) > tau_eff)
            is_obs = local_obs or dem_obs
        states[i] = PointState.SUPPORTED_OBSTACLE if is_obs else PointState.SUPPORTED_NON_OBSTACLE

    return {"states": states, "dem_off": dem_off, "dem_off_avail": dem_off_avail}


def compare_9state_tf_modes(
    sp_xyz: np.ndarray,
    tf_latest: tuple[float, ...],
    tf_exact: tuple[float, ...],
    dem: np.ndarray,
    confidence: float,
    *,
    grid_size: float = 40.0,
    grid_res: float = 0.25,
) -> dict[str, Any]:
    """Compare two TF modes preserving point index i & separating filter/support/DEM/true class/in-grid cell movement."""
    pts_l = transform_points(sp_xyz, *tf_latest)
    pts_e = transform_points(sp_xyz, *tf_exact)
    rl = classify_points_9state(pts_l, tf_latest[0], tf_latest[1], dem, confidence)
    re = classify_points_9state(pts_e, tf_exact[0], tf_exact[1], dem, confidence)

    cx = round(tf_exact[0] / grid_res) * grid_res
    cy = round(tf_exact[1] / grid_res) * grid_res
    width = int(round(grid_size / grid_res))
    ox = cx - 0.5 * width * grid_res
    oy = cy - 0.5 * width * grid_res

    filter_states = {PointState.INVALID_INPUT, PointState.SELF_FILTERED, PointState.OUTSIDE_RANGE, PointState.OUTSIDE_HEIGHT}
    dem_states = {PointState.DEM_UNAVAILABLE, PointState.EVIDENCE_UNAVAILABLE}
    supp_states = {PointState.SUPPORTED_OBSTACLE, PointState.SUPPORTED_NON_OBSTACLE}

    filter_changes = support_changes = dem_changes = 0
    true_obs_to_non = true_non_to_obs = 0
    same_obs_moved_in_grid = 0
    entered_grid = left_grid = 0
    both_obs_in_grid = 0

    for i, (se, sl) in enumerate(zip(re["states"], rl["states"])):
        if se != sl:
            if (se in filter_states) != (sl in filter_states):
                filter_changes += 1
            elif (se == PointState.INSUFFICIENT_SUPPORT) != (sl == PointState.INSUFFICIENT_SUPPORT):
                support_changes += 1
            elif (se in dem_states) != (sl in dem_states):
                dem_changes += 1
            elif se in supp_states and sl in supp_states:
                if se == PointState.SUPPORTED_OBSTACLE and sl == PointState.SUPPORTED_NON_OBSTACLE:
                    true_obs_to_non += 1
                elif se == PointState.SUPPORTED_NON_OBSTACLE and sl == PointState.SUPPORTED_OBSTACLE:
                    true_non_to_obs += 1
        elif se == PointState.SUPPORTED_OBSTACLE:
            gxe = int(math.floor((float(pts_e[i, 0]) - ox) / grid_res))
            gye = int(math.floor((float(pts_e[i, 1]) - oy) / grid_res))
            gxl = int(math.floor((float(pts_l[i, 0]) - ox) / grid_res))
            gyl = int(math.floor((float(pts_l[i, 1]) - oy) / grid_res))
            in_e = 0 <= gxe < width and 0 <= gye < width
            in_l = 0 <= gxl < width and 0 <= gyl < width
            if in_e and in_l:
                both_obs_in_grid += 1
                if gxe != gxl or gye != gyl:
                    same_obs_moved_in_grid += 1
            elif (not in_e) and in_l:
                entered_grid += 1
            elif in_e and (not in_l):
                left_grid += 1

    return {
        "n_points": int(sp_xyz.shape[0]),
        "filter_changes": filter_changes,
        "support_changes": support_changes,
        "dem_coverage_changes": dem_changes,
        "true_obs_to_non_obs": true_obs_to_non,
        "true_non_obs_to_obs": true_non_to_obs,
        "true_class_changes_total": true_obs_to_non + true_non_to_obs,
        "same_obs_moved_in_grid": same_obs_moved_in_grid,
        "both_obs_in_grid": both_obs_in_grid,
        "entered_grid": entered_grid,
        "left_grid": left_grid,
    }
