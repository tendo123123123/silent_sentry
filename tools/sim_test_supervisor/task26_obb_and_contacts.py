#!/usr/bin/env python3
"""Task 26 P4: Exact orientation-aware 2D OBB separating-axis clearance for Group E.

Compares:
  - Actual rotated chassis OBB (1.40 x 0.80 m from nav2_params.yaml) vs obstacle AABB
  - Conservative circumscribed circle approximation (r = 0.806 m)
  - Explicitly notes Gazebo contact-topic availability (verified directly via `gz topic -l`).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
T25_RUNS = REPO / "docs" / "validation" / "task25_integrated_sblp_apf_validation" / "runs"
T26 = REPO / "docs" / "validation" / "task26_navigation_integrity"

HALF_L = 0.70  # chassis length 1.40 m
HALF_W = 0.40  # chassis width  0.80 m
CIRC_R = math.hypot(HALF_L, HALF_W)  # 0.806 m


def obb_corners(cx: float, cy: float, yaw: float, hl: float, hw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([cx, cy])


def point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab) / denom)))
    return float(np.linalg.norm(p - (a + t * ab)))


def poly_overlap(p1: np.ndarray, p2: np.ndarray) -> bool:
    """SAT overlap test for two convex 2D polygons."""
    for poly in (p1, p2):
        n = len(poly)
        for i in range(n):
            edge = poly[(i + 1) % n] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            norm = np.linalg.norm(axis)
            if norm < 1e-12:
                continue
            axis /= norm
            proj1 = p1 @ axis
            proj2 = p2 @ axis
            if proj1.max() < proj2.min() or proj2.max() < proj1.min():
                return False
    return True


def obb_aabb_signed_distance(cx: float, cy: float, yaw: float, bx: float, by: float, sx: float, sy: float) -> float:
    """Exact minimum edge/vertex distance between rotated rover OBB and static obstacle AABB.
    Returns negative (-1.0 placeholder) if overlapping; otherwise positive separation (m).
    """
    p_rov = obb_corners(cx, cy, yaw, HALF_L, HALF_W)
    p_obs = obb_corners(bx, by, 0.0, sx * 0.5, sy * 0.5)
    if poly_overlap(p_rov, p_obs):
        return -0.01  # confirmed footprint overlap
    best = float("inf")
    for p in p_rov:
        for i in range(4):
            best = min(best, point_to_segment_dist(p, p_obs[i], p_obs[(i + 1) % 4]))
    for p in p_obs:
        for i in range(4):
            best = min(best, point_to_segment_dist(p, p_rov[i], p_rov[(i + 1) % 4]))
    return best


def main():
    T26.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in ("E0_control_clear", "E1_box_inline", "E2_wall_blocked"):
        rd = T25_RUNS / case
        ss = json.loads((rd / "session_summary.json").read_text())
        osafe = ss.get("obstacle_safety") or {}
        obs = osafe.get("obstacle")
        tr = [json.loads(l) for l in (rd / "traj.jsonl").read_text().splitlines() if l.strip()]
        ns = ss.get("normal_stop") or {}
        g = ss["goals"][0]
        if obs is None:
            rows.append({
                "case": case, "obstacle_spawned": "N/A",
                "goal_status": g["status"], "phys_err_m": g["phys_err_m"],
                "min_circ_clearance_m": "", "circ_overlap_flag": False,
                "min_obb_clearance_m": "", "obb_overlap_flag": False,
                "min_obb_t_s": "", "traj_dt_s": 0.25,
                "gazebo_contact_evidence": "not_applicable_control",
                "normal_stop_verified": ns.get("verified_stopped"),
                "fallback_invoked": ss.get("emergency_fallback_invoked"),
            })
            continue
        obb_d = []
        circ_d = []
        for p in tr:
            od = obb_aabb_signed_distance(float(p["gt_x"]), float(p["gt_y"]), float(p["gt_yaw"]),
                                          obs["x"], obs["y"], obs["sx"], obs["sy"])
            dx = max(abs(float(p["gt_x"]) - obs["x"]) - obs["sx"] * 0.5, 0.0)
            dy = max(abs(float(p["gt_y"]) - obs["y"]) - obs["sy"] * 0.5, 0.0)
            cd = math.hypot(dx, dy) - CIRC_R
            obb_d.append((float(p["sim_rel_s"]), od))
            circ_d.append(cd)
        best_t, best_obb = min(obb_d, key=lambda x: x[1])
        best_circ = min(circ_d)
        rows.append({
            "case": case, "obstacle_spawned": osafe.get("obstacle_spawned"),
            "goal_status": g["status"], "phys_err_m": g["phys_err_m"],
            "min_circ_clearance_m": round(best_circ, 4),
            "circ_overlap_flag": best_circ <= 0.0,
            "min_obb_clearance_m": round(best_obb, 4),
            "obb_overlap_flag": best_obb < 0.0,
            "min_obb_t_s": round(best_t, 3),
            "traj_dt_s": 0.25,
            "gazebo_contact_evidence": "inconclusive_no_gz_contact_topic_published",
            "normal_stop_verified": ns.get("verified_stopped"),
            "fallback_invoked": ss.get("emergency_fallback_invoked"),
        })
    with (T26 / "obstacle_contact_results.csv").open("w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
