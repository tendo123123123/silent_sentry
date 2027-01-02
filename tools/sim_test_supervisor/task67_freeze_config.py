#!/usr/bin/env python3
"""Task 67 P3 — Committed machine-readable configuration freeze manifest.

Hashes terrain, map, DEM, and URDF files, records resolved production parameters
(frozen Task 64 stall-gate thresholds, Task 65 P1.5 re-anchor fix, Task 24 profile,
zero_delta_debounce_s=0.10, Task 60 baseline A0 rationale), sector polygons,
allowed J1–J3 seeds (strictly excluding J4/J5), software/hardware versions, and
measurement tolerances.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task67_measurement_core as tm

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task67_integrated_system_evaluation"


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cmd(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=5.0).stdout.strip()
    except Exception:
        return "unavailable"


def main() -> int:
    head = _cmd(["git", "rev-parse", "HEAD"])
    reg_def = json.loads((REPO / "docs/validation/task54_sustained_patrol_and_full_map/region_definition.json").read_text())

    # Checksums of critical frozen world/map/robot assets (repo-relative keys only)
    asset_paths = [
        "src/1_base_station_env/base_station_bringup/worlds/thar_desert.sdf",
        "src/2_ugv_fleet_brain/bot_description/urdf/bot.urdf.xacro",
        "src/2_ugv_fleet_brain/bot_navigation/maps/synthetic_dem.bin",
        "src/2_ugv_fleet_brain/bot_navigation/maps/continuous_planner_map.pgm",
        "src/2_ugv_fleet_brain/bot_navigation/maps/terrain_costmap.yaml",
        "src/2_ugv_fleet_brain/ugv_localization/config/factor_graph.yaml",
        "src/2_ugv_fleet_brain/ugv_localization/config/terramechanic_odometry.yaml",
        "src/2_ugv_fleet_brain/ugv_localization/config/trn_slam.yaml",
        "src/2_ugv_fleet_brain/bot_controller/config/bot_controller.yaml",
    ]
    checksums = {p: _sha256(REPO / p) for p in asset_paths}

    manifest = {
        "schema_version": "task67_configuration_freeze_v1",
        "git_commit": head,
        "selected_navigation_variant": "baseline",
        "variant_rationale": (
            "Task 60 integrated whole-map comparison showed frozen baseline (A0) achieved "
            "higher physical <=2m arrival per dispatched (33/54 = 61.1% vs t60_a3 35/71 = 49.3%), "
            "higher <=2m per succeeded (33/35 = 94.3% vs 35/51 = 68.6%), lower SAFE_HOLD duration "
            "(562.27 s vs 876.90 s), and greater sensor coverage (14948 vs 12888 m^2). "
            "Task 60 A3 is NOT promoted."
        ),
        "fleet": {
            "max_robots": 3,
            "robots": ["alpha", "beta", "gamma"],
            "partition_type": reg_def["partition_type"],
            "regions": {
                b: {
                    "label": reg_def["regions"][b]["label"],
                    "polygon": reg_def["regions"][b]["polygon"],
                    "spawn_xy": reg_def["regions"][b]["spawn_xy"],
                    "spawn_yaw_rad": reg_def["regions"][b]["spawn_yaw_rad"],
                }
                for b in ("alpha", "beta", "gamma")
            },
        },
        "localization": {
            "localization_profile": "task24",
            "enable_trn_factors": True,
            "zero_delta_debounce_s": 0.10,
            "publish_diagnostics": True,
            "stall_gate_frozen_from_task64": True,
            "reanchor_fix_frozen_from_task65_m2": True,
            "ambiguous_decay_rate": 0.5,
            "stall_accum_threshold_s": 3.0,
            "omega_kin_threshold_rad_s": 0.015,
            "odom_pub_timer_wall_ms": 20,
            "odom_pub_timer_note": "Unchanged in Task 67 comparative freeze; same-stamp pose diffs monitored explicitly.",
        },
        "experiments": {
            "session_order": [
                "J1_r1", "J2_r1", "J3_r1", "J3_r2", "J2_r2", "J1_r2"
            ],
            "seeds": {
                "J1": {"alpha": 4001, "beta": 4111, "gamma": 4211},
                "J2": {"alpha": 4327, "beta": 4421, "gamma": 4513},
                "J3": {"alpha": 4621, "beta": 4721, "gamma": 4813},
            },
            "forbidden_held_out": ["J4", "J5"],
            "mission_duration_sim_s": 600.0,
            "planned_sessions": 6,
            "planned_robot_runs": 18,
            "planned_fleet_sim_s": 3600.0,
            "planned_robot_sim_s": 10800.0,
            "no_localization_resets_during_mission": True,
            "no_teleports_during_mission": True,
            "no_manual_rescue": True,
        },
        "measurement_tolerances": {
            "rest_min_continuous_s": tm.DEFAULT_MIN_REST_NS * 1e-9,
            "rest_max_gap_s": tm.DEFAULT_MAX_GAP_NS * 1e-9,
            "rest_max_chassis_speed_mps": tm.DEFAULT_MAX_CHASSIS_SPEED_MPS,
            "rest_max_chassis_yaw_rad_s": tm.DEFAULT_MAX_CHASSIS_YAW_RAD_S,
            "rest_max_cum_disp_m": tm.DEFAULT_MAX_CUM_DISP_M,
            "rest_max_wheel_rad_s": tm.DEFAULT_MAX_WHEEL_RAD_S,
            "arrival_thresholds_m": [1.0, 2.0],
        },
        "asset_sha256": checksums,
        "environment": {
            "ros_distro": os.environ.get("ROS_DISTRO", "jazzy"),
            "rmw_implementation": os.environ.get("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp"),
            "cyclonedds_uri": "file:///tmp/ss_cyclone_fleet3.xml",
            "python_version": platform.python_version(),
            "kernel": platform.release(),
            "cpu_count": os.cpu_count(),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "configuration_freeze.json"
    out_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {out_path} (git_commit={head[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
