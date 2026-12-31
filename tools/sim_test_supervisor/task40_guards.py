#!/usr/bin/env python3
"""Task 40 P0/P2/P4: Reusable sensor lifecycle guards, strict Gazebo pub/sub
parsing, ROS single-pipeline verification, and common-origin world-aligned
point-level & occupancy TF comparison helpers.
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task37_independent_raster import classify_and_rasterize_reference, transform_points  # noqa: E402
from task39_runner_utils import query_gz_models_strict_v2  # noqa: E402


def parse_gz_topic_info(stdout: str, msg_type: str | None = None) -> dict[str, Any]:
    """Strictly parse `gz topic -i` separating Publishers and Subscribers sections."""
    pubs: list[tuple[str, str]] = []
    subs: list[tuple[str, str]] = []
    section = None
    for raw in stdout.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("Publishers"):
            section = "pub"
            continue
        if s.startswith("Subscribers"):
            section = "sub"
            continue
        if s.startswith("No publishers") or s.startswith("No subscribers"):
            section = None
            continue
        if "," in s and section in ("pub", "sub"):
            addr, typ = [p.strip() for p in s.split(",", 1)]
            if msg_type is None or typ == msg_type:
                (pubs if section == "pub" else subs).append((addr, typ))
    return {
        "publisher_count": len(pubs),
        "subscriber_count": len(subs),
        "publishers": pubs,
        "subscribers": subs,
    }


def parse_ros_topic_info_v(stdout: str) -> dict[str, Any]:
    """Parse `ros2 topic info -v` returning exact publisher/subscriber counts & GIDs."""
    pub_cnt = sub_cnt = None
    pub_gids: list[str] = []
    pub_nodes: list[str] = []
    cur_type = None
    cur_node = None
    for raw in stdout.splitlines():
        s = raw.strip()
        if s.startswith("Publisher count:"):
            pub_cnt = int(s.split(":", 1)[1].strip())
        elif s.startswith("Subscription count:"):
            sub_cnt = int(s.split(":", 1)[1].strip())
        elif s.startswith("Node name:"):
            cur_node = s.split(":", 1)[1].strip()
        elif s.startswith("Endpoint type:"):
            cur_type = s.split(":", 1)[1].strip()
        elif s.startswith("GID:") and cur_type == "PUBLISHER":
            pub_gids.append(s.split(":", 1)[1].strip())
            if cur_node:
                pub_nodes.append(cur_node)
    return {
        "publisher_count": pub_cnt if pub_cnt is not None else len(pub_gids),
        "subscriber_count": sub_cnt if sub_cnt is not None else 0,
        "publisher_gids": pub_gids,
        "publisher_nodes": pub_nodes,
    }


def check_single_obstacle_pipeline(ros_obs_info_text: str) -> tuple[bool, dict[str, Any], str]:
    info = parse_ros_topic_info_v(ros_obs_info_text)
    if info["publisher_count"] == 1:
        return True, info, "ok_single_publisher"
    if info["publisher_count"] == 0:
        return False, info, "missing_obstacle_publisher"
    return False, info, f"duplicate_obstacle_publishers_{info['publisher_count']}"


def gz_topic_info_parsed(topic: str, msg_type: str, timeout_s: float = 6.0) -> tuple[bool, dict[str, Any], str]:
    try:
        r = subprocess.run(["gz", "topic", "-i", "-t", topic], capture_output=True, text=True, timeout=timeout_s)
    except Exception as exc:
        return False, {"publisher_count": None, "subscriber_count": None, "publishers": [], "subscribers": []}, f"error_{type(exc).__name__}"
    txt = r.stdout + r.stderr
    if r.returncode != 0:
        return False, {"publisher_count": None, "subscriber_count": None, "publishers": [], "subscribers": []}, f"rc_{r.returncode}"
    return True, parse_gz_topic_info(txt, msg_type=msg_type), "ok"


def check_gz_topic_silent(topic: str, timeout_s: float = 1.5) -> tuple[bool, int]:
    """Verify no active messages are being emitted on a Gazebo topic during timeout_s."""
    try:
        r = subprocess.run(
            ["gz", "topic", "-e", "-t", topic, "-n", "1"],
            capture_output=True, text=True, timeout=timeout_s,
        )
        emitted = 1 if ("header {" in r.stdout or "stamp {" in r.stdout) else 0
        return (emitted == 0), emitted
    except subprocess.TimeoutExpired:
        return True, 0


def evaluate_sensor_preflight(
    *,
    world_ok: bool,
    models: list[str] | None,
    bot_name: str,
    imu_pub_count: int | None,
    imu_silent: bool,
    navsat_pub_count: int | None = None,
    expected_world_model: str = "terrain_with_vegetation",
) -> dict[str, Any]:
    """Pure decision function verifying clean pre-spawn simulation state."""
    reasons: list[str] = []
    if not world_ok or models is None:
        reasons.append("world_query_failed")
    else:
        if expected_world_model not in models:
            reasons.append(f"missing_world_model_{expected_world_model}")
        if bot_name in models:
            reasons.append(f"entity_already_present_{bot_name}")
    if imu_pub_count is None:
        reasons.append("imu_topic_query_failed")
    elif imu_pub_count > 0:
        reasons.append(f"contaminated_imu_publishers_{imu_pub_count}")
    if not imu_silent:
        reasons.append("active_imu_emissions_while_absent")
    if navsat_pub_count is not None and navsat_pub_count > 0:
        reasons.append(f"contaminated_navsat_publishers_{navsat_pub_count}")
    return {"ok": len(reasons) == 0, "reasons": reasons}


def preflight_clean_world(bot_name: str = "alpha", expected_world: str = "thar_desert") -> dict[str, Any]:
    ok_w, models, rsn_w = False, None, "not_queried"
    for _ in range(4):
        ok_w, models, rsn_w = query_gz_models_strict_v2(expected_world)
        if ok_w and models is not None:
            break
        time.sleep(0.8)
    ok_i, imu_info, _ = gz_topic_info_parsed(f"/{bot_name}/imu", "gz.msgs.IMU")
    imu_silent, imu_emitted = check_gz_topic_silent(f"/{bot_name}/imu", timeout_s=1.0)
    ok_n, nav_info, _ = gz_topic_info_parsed(f"/{bot_name}/navsat", "gz.msgs.NavSat")
    verdict = evaluate_sensor_preflight(
        world_ok=ok_w,
        models=models,
        bot_name=bot_name,
        imu_pub_count=imu_info["publisher_count"] if ok_i else None,
        imu_silent=imu_silent,
        navsat_pub_count=nav_info["publisher_count"] if ok_n else None,
    )
    return {
        **verdict,
        "world_query_reason": rsn_w,
        "models": models,
        "imu_pubs": imu_info["publisher_count"],
        "imu_subs": imu_info["subscriber_count"],
        "imu_emitted_while_absent": imu_emitted,
        "navsat_pubs": nav_info["publisher_count"],
        "navsat_subs": nav_info["subscriber_count"],
    }


def _classify_points_detailed(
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
    """Per-point classification preserving original input point index i."""
    from task37_independent_raster import dem_at_scalar

    n = int(pts_map.shape[0])
    conf = max(0.0, min(1.0, float(confidence))) if math.isfinite(confidence) else 0.0
    tau_eff = tau_prior + (1.0 - conf) * low_conf_relax
    used_dem_only = bool(conf > 0.5)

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
        k = (int(math.floor(x / cell_size)), int(math.floor(y / cell_size)))
        if k not in cell_min:
            cell_min[k] = z
            cell_cnt[k] = 1
        else:
            if z < cell_min[k]:
                cell_min[k] = z
            cell_cnt[k] += 1

    offs = []
    for (ix, iy), zm in cell_min.items():
        h = dem_at_scalar(dem, (ix + 0.5) * cell_size, (iy + 0.5) * cell_size, dem_res, dem_origin_x, dem_origin_y, dem_flip_y)
        if math.isfinite(h):
            offs.append(zm - h)
    dem_off_avail = len(offs) >= 8
    dem_off = sorted(offs)[len(offs) // 2] if dem_off_avail else 0.0

    is_obs = np.zeros(n, dtype=bool)
    enough_arr = np.zeros(n, dtype=bool)
    dem_cov_arr = np.zeros(n, dtype=bool)
    for i in range(n):
        if not valid[i]:
            continue
        x, y, z = float(pts_map[i, 0]), float(pts_map[i, 1]), float(pts_map[i, 2])
        cx_i, cy_i = int(math.floor(x / cell_size)), int(math.floor(y / cell_size))
        enough = cell_cnt.get((cx_i, cy_i), 0) >= min_points_per_cell
        enough_arr[i] = enough
        g_min = float("inf")
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                zv = cell_min.get((cx_i + a, cy_i + b))
                if zv is not None and zv < g_min:
                    g_min = zv
        local_obs = enough and math.isfinite(g_min) and (z - g_min > tau_local)
        h = dem_at_scalar(dem, x, y, dem_res, dem_origin_x, dem_origin_y, dem_flip_y)
        dem_cov = math.isfinite(h)
        dem_cov_arr[i] = dem_cov
        dem_obs = enough and dem_cov and (z - (h + dem_off) > tau_eff)
        is_obs[i] = dem_obs if used_dem_only else (local_obs or dem_obs)

    return {
        "valid": valid,
        "enough": enough_arr,
        "dem_cov": dem_cov_arr,
        "is_obs": is_obs,
        "dem_off": dem_off,
        "dem_off_avail": dem_off_avail,
    }


def compare_tf_modes_common_grid(
    sp_xyz: np.ndarray,
    tf_latest: tuple[float, ...],   # (tx, ty, tz, qx, qy, qz, qw)
    tf_exact: tuple[float, ...],
    dem: np.ndarray,
    confidence: float,
    *,
    grid_size: float = 40.0,
    grid_res: float = 0.25,
) -> dict[str, Any]:
    """Compare latest-TF vs acquisition-time-TF on identical cloud:
      - Exact per-point classification transitions (preserving input index i)
      - Common world-aligned grid (IDENTICAL origin & resolution!)
      - Original sensor-centered grids (for explicit comparison!)
      - Obstacle points that kept obstacle class but MOVED to a different common-grid cell!
    """
    pts_l = transform_points(sp_xyz, *tf_latest)
    pts_e = transform_points(sp_xyz, *tf_exact)

    cl_l = _classify_points_detailed(pts_l, tf_latest[0], tf_latest[1], dem, confidence)
    cl_e = _classify_points_detailed(pts_e, tf_exact[0], tf_exact[1], dem, confidence)

    obs_l, obs_e = cl_l["is_obs"], cl_e["is_obs"]
    val_l, val_e = cl_l["valid"], cl_e["valid"]
    both_obs = int(np.sum(obs_l & obs_e))
    both_non_obs = int(np.sum(val_l & val_e & (~obs_l) & (~obs_e)))
    obs_to_non = int(np.sum(obs_e & (~obs_l)))
    non_to_obs = int(np.sum((~obs_e) & obs_l))
    excluded_either = int(np.sum((~val_l) | (~val_e)))
    dem_cov_diff = int(np.sum(cl_l["dem_cov"] != cl_e["dem_cov"]))

    # Common world-aligned grid anchored at rounded exact sensor pose
    cx_common = round(tf_exact[0] / grid_res) * grid_res
    cy_common = round(tf_exact[1] / grid_res) * grid_res
    ref_l_common = classify_and_rasterize_reference(
        pts_l, tf_latest[0], tf_latest[1], dem, confidence,
        grid_size=grid_size, grid_res=grid_res, center_x=cx_common, center_y=cy_common,
    )
    ref_e_common = classify_and_rasterize_reference(
        pts_e, tf_exact[0], tf_exact[1], dem, confidence,
        grid_size=grid_size, grid_res=grid_res, center_x=cx_common, center_y=cy_common,
    )
    ox_c, oy_c = ref_e_common["origin_x"], ref_e_common["origin_y"]

    # Count points classified obstacle in BOTH modes that moved into a DIFFERENT common-grid cell!
    obs_both_mask = obs_l & obs_e
    obs_moved_cell = 0
    if np.any(obs_both_mask):
        gx_l = np.floor((pts_l[obs_both_mask, 0] - ox_c) / grid_res).astype(np.int64)
        gy_l = np.floor((pts_l[obs_both_mask, 1] - oy_c) / grid_res).astype(np.int64)
        gx_e = np.floor((pts_e[obs_both_mask, 0] - ox_c) / grid_res).astype(np.int64)
        gy_e = np.floor((pts_e[obs_both_mask, 1] - oy_c) / grid_res).astype(np.int64)
        obs_moved_cell = int(np.sum((gx_l != gx_e) | (gy_l != gy_e)))

    # Sensor-centered grids (independently shifted origins, like Task 39)
    ref_l_sens = classify_and_rasterize_reference(pts_l, tf_latest[0], tf_latest[1], dem, confidence, grid_size=grid_size, grid_res=grid_res)
    ref_e_sens = classify_and_rasterize_reference(pts_e, tf_exact[0], tf_exact[1], dem, confidence, grid_size=grid_size, grid_res=grid_res)

    occ_l_c, occ_e_c = ref_l_common["occupancy"], ref_e_common["occupancy"]
    occ_l_s, occ_e_s = ref_l_sens["occupancy"], ref_e_sens["occupancy"]
    common_changed = int(np.sum(occ_l_c != occ_e_c))
    sensor_centered_changed = int(np.sum(occ_l_s != occ_e_s))
    return {
        "n_points": int(sp_xyz.shape[0]),
        "both_obs_pts": both_obs,
        "both_non_obs_pts": both_non_obs,
        "obs_to_non_obs_pts": obs_to_non,
        "non_obs_to_obs_pts": non_to_obs,
        "pt_class_changed_total": obs_to_non + non_to_obs,
        "obs_same_class_moved_cell_pts": obs_moved_cell,
        "excluded_either_pts": excluded_either,
        "dem_cov_diff_pts": dem_cov_diff,
        "dem_off_diff_m": abs(cl_l["dem_off"] - cl_e["dem_off"]) if (cl_l["dem_off_avail"] and cl_e["dem_off_avail"]) else None,
        "common_grid_changed_cells": common_changed,
        "sensor_centered_changed_cells": sensor_centered_changed,
        "common_grid_origin": [ox_c, oy_c],
        "common_grid_total_cells": int(occ_l_c.size),
        "common_occ_to_free": int(np.sum((occ_e_c == 100) & (occ_l_c == 0))),
        "common_occ_to_unk": int(np.sum((occ_e_c == 100) & (occ_l_c == -1))),
        "common_free_to_occ": int(np.sum((occ_e_c == 0) & (occ_l_c == 100))),
        "common_free_to_unk": int(np.sum((occ_e_c == 0) & (occ_l_c == -1))),
        "common_unk_to_occ": int(np.sum((occ_e_c == -1) & (occ_l_c == 100))),
        "common_unk_to_free": int(np.sum((occ_e_c == -1) & (occ_l_c == 0))),
    }
