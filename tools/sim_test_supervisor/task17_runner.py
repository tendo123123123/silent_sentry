#!/usr/bin/env python3
"""Task 17 bounded Gazebo experiment runner with full TRN/fuser pipeline capture.

Fixes Task 16 measurement defects:
  1. Subscribes to /trn/global_correction (geometry_msgs/PoseWithCovarianceStamped)
     instead of the nonexistent /trn/correction (Vector3). Records every correction
     event with full 6x6 covariance, quaternion, finite/dup/out-of-order flags.
  2. Records exact integer nanosecond timestamps separately:
       - src_ns: message header stamp (None if zero/unstamped, never manufactured)
       - recv_sim_ns: latest /clock integer ns at callback reception
       - recv_wall_ns: time.monotonic_ns()
       - exp_rel_sim_ns: recv_sim_ns - sim_t0_ns
     Never mixes clock domains.
  3. Subscribes to optional read-only JSON diagnostics:
       - /trn/eval_diag (every TRN evaluation, including withheld)
       - /fuser/correction_diag (every fuser correction & iSAM2 pred/opt state)
  4. Optionally captures /elevation_map/local_dem snapshots (--capture-local-dem)
     for offline score-landscape, posterior ablation, and LocalDEM residual analysis.

Ground truth (/ground_truth/pose) is strictly isolated for evaluation and
Watchdog v3 supervision only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rclpy
from rclpy._rclpy_pybind11 import InvalidHandle, RCLError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Pose, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, Float64, Float64MultiArray, String
from tf2_msgs.msg import TFMessage

try:
    from silent_sentry_interfaces.msg import LocalDEM
    HAS_LOCAL_DEM = True
except Exception:
    try:
        from ugv_interfaces.msg import LocalDEM
        HAS_LOCAL_DEM = True
    except Exception:
        LocalDEM = None
        HAS_LOCAL_DEM = False

from tools.sim_test_supervisor import (
    SimulationWatchdogV3,
    TelemetrySampleV3,
    WatchdogConfigV3,
    run_supervised_loop_v3,
)


def stamp_to_ns(sec: int, nanosec: int) -> Optional[int]:
    """Convert ROS builtin_interfaces/Time to exact integer ns, or None if unstamped."""
    if sec == 0 and nanosec == 0:
        return None
    val = int(sec) * 1_000_000_000 + int(nanosec)
    return val if val > 0 else None


def classify_stamp_order(src_ns: Optional[int], last_max_ns: Optional[int], last_ns: Optional[int]) -> Tuple[bool, bool, Optional[int], Optional[int]]:
    """Classify duplicate / out-of-order source timestamps using integer ns.

    Returns (is_duplicate, is_out_of_order, new_last_max_ns, new_last_ns).
    Never manufactures a timestamp when src_ns is None.
    """
    if src_ns is None:
        return False, False, last_max_ns, last_ns
    is_dup = (last_ns is not None and src_ns == last_ns) or (last_max_ns is not None and src_ns == last_max_ns)
    is_ooo = last_max_ns is not None and src_ns < last_max_ns
    new_max = src_ns if (last_max_ns is None or src_ns > last_max_ns) else last_max_ns
    return is_dup, is_ooo, new_max, src_ns


def compute_timing_record(
    stream: str,
    src_ns: Optional[int],
    recv_sim_ns: Optional[int],
    recv_wall_ns: int,
    sim_t0_ns: Optional[int],
) -> Dict:
    """Build a clock-domain-separated timing record without rounding away sub-ms jitter."""
    exp_rel_sim_ns = (recv_sim_ns - sim_t0_ns) if (recv_sim_ns is not None and sim_t0_ns is not None) else None
    sim_age_ms = ((recv_sim_ns - src_ns) * 1e-6) if (recv_sim_ns is not None and src_ns is not None) else None
    return {
        "stream": stream,
        "src_ns": src_ns,
        "src_status": "available" if src_ns is not None else "unavailable",
        "recv_sim_ns": recv_sim_ns,
        "recv_wall_ns": recv_wall_ns,
        "exp_rel_sim_ns": exp_rel_sim_ns,
        "sim_age_ms": sim_age_ms,
    }


def _quat_to_rpy(q) -> Tuple[float, float, float]:
    sinr = 2.0 * (q.w * q.x + q.y * q.z)
    cosr = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr, cosr)
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def _read_proc(pid: int) -> Optional[Tuple[int, int]]:
    try:
        rss_kib = 0
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kib = int(line.split()[1])
                    break
        with open(f"/proc/{pid}/stat") as f:
            parts = f.read().rsplit(")", 1)[1].split()
            ticks = int(parts[11]) + int(parts[12])
        return rss_kib, ticks
    except Exception:
        return None


def _safe_spin(node: Node) -> None:
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        return
    except (RCLError, InvalidHandle):
        if rclpy.ok():
            raise


def _compose_map_pose(tf_mo, odom) -> Optional[Tuple[float, float, float]]:
    if tf_mo is None or odom is None:
        return None
    mx, my, myaw = tf_mo
    c, s = math.cos(myaw), math.sin(myaw)
    x = mx + c * odom["x"] - s * odom["y"]
    y = my + s * odom["x"] + c * odom["y"]
    yaw = math.atan2(math.sin(myaw + odom["yaw"]), math.cos(myaw + odom["yaw"]))
    return x, y, yaw


# =====================================================================
# Motion Profiles (all routes stay clear of (15.61, 0.87) & (-22.45, -6.63))
# =====================================================================
def get_profile(name: str) -> Tuple[float, callable]:
    # Stationary-to-motion regression profiles (60 s moving after d s stationary)
    if name == "T21_stat_slope_180s":
        return 180.0, (lambda t: ("stationary", 0.0, 0.0))

    if name == "T21_fresh_sw_420s":
        # Fresh unseen route curving gently WSW then back E (stays clear of known snags)
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 48.0:   return "arc_r_s", 0.42, -0.10
            if t < 108.0:  return "leg_wsw_1", 0.42, 0.0
            if t < 138.0:  return "stat_mid_1", 0.0, 0.0
            if t < 176.0:  return "arc_l_w", 0.40, 0.09
            if t < 236.0:  return "leg_w_2", 0.42, 0.0
            if t < 266.0:  return "stat_mid_2", 0.0, 0.0
            if t < 326.0:  return "rev_w_2", -0.38, 0.0
            if t < 362.0:  return "rev_arc_ne", -0.38, -0.09
            if t < 400.0:  return "rev_return", -0.38, 0.0
            return "stat_end", 0.0, 0.0
        return 420.0, fn

    if name == "T21_fresh_nw_ext_480s":
        # Fresh extended NW/W route covering new dune terrain with two stationary pauses
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 42.0:   return "arc_l_nw", 0.44, 0.10
            if t < 120.0:  return "leg_nw_long", 0.45, 0.0
            if t < 150.0:  return "stat_mid_1", 0.0, 0.0
            if t < 185.0:  return "arc_r_n", 0.42, -0.11
            if t < 245.0:  return "leg_n_mid", 0.44, 0.0
            if t < 275.0:  return "stat_mid_2", 0.0, 0.0
            if t < 335.0:  return "rev_n_mid", -0.40, 0.0
            if t < 370.0:  return "rev_arc_se", -0.40, 0.11
            if t < 430.0:  return "rev_nw_long", -0.42, 0.0
            return "stat_end", 0.0, 0.0
        return 480.0, fn

    for d in (0, 5, 15, 30, 60, 120):
        if name == f"stat_motion_{d}s":
            dur = float(d + 50)
            def _make(delay: float):
                def fn(t: float):
                    if t < delay:
                        return "stat_wait", 0.0, 0.0
                    mt = t - delay
                    if mt < 18.0:  return "fwd_1", 0.30, 0.0
                    if mt < 36.0:  return "rev_1", -0.30, 0.0
                    if mt < 46.0:  return "fwd_left", 0.28, 0.08
                    return "stat_end", 0.0, 0.0
                return fn
            return dur, _make(float(d))

    if name == "A_stat_300s":
        return 300.0, (lambda t: ("stationary", 0.0, 0.0))

    if name == "B_start_stop_rev_300s":
        def fn(t: float):
            if t < 15.0 or t >= 285.0:
                return "stationary", 0.0, 0.0
            idx = int((t - 15.0) // 18.0)
            c = (t - 15.0) % 18.0
            sgn = 1.0 if idx % 2 == 0 else -1.0
            if c < 10.0:
                return ("burst_fwd" if sgn > 0 else "burst_rev"), 0.30 * sgn, 0.0
            return "stop_hold", 0.0, 0.0
        return 300.0, fn

    # Exact Task 16 E/F schedule (for direct A/B reproduction & calibration)
    if name in ("E_mixed_600s", "F_mixed_repeat_600s", "C_mixed_cal_600s", "D_mixed_cal_repeat_600s"):
        def fn(t: float):
            if t < 60.0:   return "stat_init", 0.0, 0.0
            if t < 160.0:
                c = (t - 60.0) % 50.0
                if c < 20.0: return "shuttle_fwd", 0.30, 0.0
                if c < 25.0: return "shuttle_pause", 0.0, 0.0
                if c < 45.0: return "shuttle_rev", -0.30, 0.0
                return "shuttle_pause", 0.0, 0.0
            if t < 280.0:
                c = (t - 160.0) % 40.0
                if c < 10.0: return "steer_fwd_l", 0.28, 0.08
                if c < 20.0: return "steer_rev_r", -0.28, -0.08
                if c < 30.0: return "steer_fwd_r", 0.28, -0.08
                return "steer_rev_l", -0.28, 0.08
            if t < 340.0:  return "stat_mid", 0.0, 0.0
            if t < 440.0:
                idx = int((t - 340.0) // 16.0)
                c = (t - 340.0) % 16.0
                sgn = 1.0 if idx % 2 == 0 else -1.0
                if c < 9.0: return ("ss_fwd" if sgn > 0 else "ss_rev"), 0.35 * sgn, 0.0
                return "ss_stop", 0.0, 0.0
            if t < 540.0:
                c = (t - 440.0) % 50.0
                if c < 12.0: return "sat_fwd_l", 0.25, 0.10
                if c < 25.0: return "sat_rev_l", -0.25, 0.10
                if c < 37.0: return "sat_fwd_r", 0.25, -0.10
                return "sat_rev_r", -0.25, -0.10
            return "stat_end", 0.0, 0.0
        return 600.0, fn

    # Distinct HELD-OUT mixed profile (different speeds, headings, stationary durations)
    if name == "E_holdout_mixed_600s":
        def fn(t: float):
            if t < 20.0:   return "stat_init", 0.0, 0.0
            # Curve north-west into clear area
            if t < 50.0:   return "arc_left_open", 0.38, 0.09
            if t < 95.0:   return "straight_open_1", 0.40, 0.0
            if t < 140.0:  return "stat_mid_1", 0.0, 0.0
            # Reverse & gentle right figure-8-like loop
            if t < 175.0:  return "rev_open_1", -0.32, 0.0
            if t < 215.0:  return "arc_right_1", 0.35, -0.09
            if t < 255.0:  return "straight_open_2", 0.38, 0.0
            if t < 330.0:  return "stat_mid_2", 0.0, 0.0
            # Resumed motion after 75 s stationary pause (tests long-gap handling)
            if t < 375.0:  return "rev_curve_r", -0.30, -0.08
            if t < 425.0:  return "fwd_curve_l", 0.36, 0.08
            if t < 475.0:  return "rev_straight_2", -0.34, 0.0
            if t < 515.0:  return "fwd_curve_r", 0.34, -0.07
            if t < 560.0:  return "straight_return", 0.32, 0.0
            return "stat_end", 0.0, 0.0
        return 600.0, fn

    # Held-out wide-area profile (>=300 s, curves north/west staying clear of known snags)
    if name == "F_wide_holdout_360s":
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 42.0:   return "arc_left_n", 0.45, 0.12
            if t < 90.0:   return "leg_1", 0.45, 0.0
            if t < 118.0:  return "arc_left_w", 0.45, 0.11
            if t < 160.0:  return "leg_2", 0.45, 0.0
            if t < 190.0:  return "stat_mid", 0.0, 0.0
            if t < 218.0:  return "arc_right_s", 0.45, -0.11
            if t < 265.0:  return "leg_3", 0.45, 0.0
            if t < 292.0:  return "arc_right_e", 0.45, -0.11
            if t < 340.0:  return "leg_4", 0.42, 0.0
            return "stat_end", 0.0, 0.0
        return 360.0, fn

    # Task 18 calibration: cross-ridge + along-ridge + oblique + return (bounded clear area)
    if name == "T18_cal_ridge_300s":
        def fn(t: float):
            if t < 12.0:   return "stat_init", 0.0, 0.0
            if t < 38.0:   return "arc_left_cross", 0.35, 0.10     # climb N across E-W ridge
            if t < 68.0:   return "cross_ridge_n", 0.35, 0.0
            if t < 96.0:   return "arc_right_along", 0.35, -0.09   # align W-E along ridge
            if t < 126.0:  return "stat_mid", 0.0, 0.0
            if t < 156.0:  return "rev_along", -0.32, 0.0          # reverse along ridge
            if t < 186.0:  return "rev_arc_oblique", -0.32, 0.08   # oblique reverse
            if t < 226.0:  return "fwd_oblique", 0.35, -0.06       # oblique forward
            if t < 266.0:  return "rev_return", -0.32, 0.0         # revisit start zone
            return "stat_end", 0.0, 0.0
        return 300.0, fn

    # Task 18 held-out wide loop staying in clear North/West corridor
    if name == "T18_H3_wide_loop_360s":
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 45.0:   return "arc_l_n", 0.40, 0.10
            if t < 85.0:   return "leg_n", 0.40, 0.0
            if t < 115.0:  return "rev_arc_w", -0.36, -0.09
            if t < 155.0:  return "rev_leg", -0.36, 0.0
            if t < 195.0:  return "stat_mid", 0.0, 0.0
            if t < 225.0:  return "arc_r_e", 0.40, -0.10
            if t < 265.0:  return "leg_e", 0.40, 0.0
            if t < 295.0:  return "rev_arc_back", -0.36, 0.09
            if t < 335.0:  return "rev_leg_2", -0.36, 0.0
            return "stat_end", 0.0, 0.0
        return 360.0, fn

    # Task 19 fresh unseen wide-area routes (North/West/Central clear corridors, max disp ~35 m)
    if name == "T19_fresh_north_360s":
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 48.0:   return "arc_l_nnw", 0.42, 0.11
            if t < 96.0:   return "leg_nnw", 0.42, 0.0
            if t < 130.0:  return "arc_r_ne", 0.40, -0.09
            if t < 165.0:  return "stat_mid", 0.0, 0.0
            if t < 205.0:  return "leg_ne", 0.42, 0.0
            if t < 245.0:  return "rev_ne", -0.38, 0.0
            if t < 280.0:  return "rev_arc_s", -0.38, 0.09
            if t < 330.0:  return "rev_return", -0.38, 0.0
            return "stat_end", 0.0, 0.0
        return 360.0, fn

    if name == "T19_fresh_west_wide_420s":
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 44.0:   return "arc_l_nw", 0.45, 0.12
            if t < 110.0:  return "leg_w_long", 0.45, 0.0
            if t < 140.0:  return "stat_mid_1", 0.0, 0.0
            if t < 170.0:  return "arc_r_n", 0.40, -0.10
            if t < 230.0:  return "leg_n_long", 0.42, 0.0
            if t < 260.0:  return "rev_arc_e", -0.38, 0.10
            if t < 320.0:  return "rev_leg_e", -0.40, 0.0
            if t < 350.0:  return "stat_mid_2", 0.0, 0.0
            if t < 395.0:  return "fwd_oblique", 0.40, -0.06
            return "stat_end", 0.0, 0.0
        return 420.0, fn

    # Task 20 extended traversable routes staying clear of (15.61, 0.87), (-23.64, -5.23), (-9.28, -11.68), (-35.59, 3.23)
    if name == "T20_ext_nw_loop_480s":
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 48.0:   return "arc_l_n", 0.42, 0.11       # head NW into open dune corridor
            if t < 110.0:  return "leg_nw", 0.44, 0.0         # ~27 m clear NW leg
            if t < 140.0:  return "stat_mid_1", 0.0, 0.0
            if t < 176.0:  return "arc_r_ne", 0.40, -0.10     # turn N->NE
            if t < 236.0:  return "leg_ne", 0.42, 0.0         # ~25 m NE across dune crests
            if t < 266.0:  return "stat_mid_2", 0.0, 0.0
            if t < 316.0:  return "rev_ne", -0.38, 0.0        # reverse back
            if t < 352.0:  return "rev_arc_se", -0.38, 0.10   # reverse arc
            if t < 410.0:  return "rev_return", -0.40, 0.0    # return toward central corridor
            if t < 448.0:  return "fwd_cross", 0.38, -0.06
            return "stat_end", 0.0, 0.0
        return 480.0, fn

    if name == "T20_holdout_ne_420s":
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 50.0:   return "arc_l_nnw", 0.42, 0.12     # curve strongly NNW
            if t < 105.0:  return "leg_n", 0.44, 0.0          # drive N into fresh corridor
            if t < 135.0:  return "arc_r_e", 0.40, -0.11      # curve E across ridge
            if t < 165.0:  return "stat_mid", 0.0, 0.0
            if t < 225.0:  return "leg_e", 0.42, 0.0          # drive E staying y > 12 m
            if t < 280.0:  return "rev_e", -0.38, 0.0         # reverse W
            if t < 315.0:  return "rev_arc_sw", -0.38, 0.10
            if t < 375.0:  return "rev_sw", -0.38, 0.0
            return "stat_end", 0.0, 0.0
        return 420.0, fn

    if name == "T20_holdout_n_repeat_360s":
        # Fresh unseen route sweeping far north then west-return (y in [0, 35], x in [-26, 4])
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 46.0:   return "arc_l_n", 0.40, 0.11
            if t < 96.0:   return "leg_n_1", 0.42, 0.0
            if t < 126.0:  return "arc_r_n", 0.40, -0.09
            if t < 156.0:  return "stat_mid", 0.0, 0.0
            if t < 206.0:  return "leg_n_2", 0.40, 0.0
            if t < 256.0:  return "rev_s_1", -0.36, 0.0
            if t < 288.0:  return "rev_arc_w", -0.36, 0.09
            if t < 335.0:  return "rev_s_2", -0.38, 0.0
            return "stat_end", 0.0, 0.0
        return 360.0, fn

    # Task 22 genuinely unseen traversable routes + bounded level stationary check
    if name == "T22_stat_level_60s":
        def fn(t: float):
            return "stat_level", 0.0, 0.0
        return 60.0, fn

    if name == "T22_unseen_n_arc_420s":
        # Unseen sweeping N->NNW->reverse S arc across gentle dune corridor
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 50.0:   return "arc_l_n", 0.42, 0.11
            if t < 115.0:  return "leg_nnw", 0.42, 0.0
            if t < 145.0:  return "stat_mid_1", 0.0, 0.0
            if t < 185.0:  return "arc_r_nne", 0.40, -0.07
            if t < 245.0:  return "leg_nne", 0.42, 0.0
            if t < 275.0:  return "stat_mid_2", 0.0, 0.0
            if t < 335.0:  return "rev_nne", -0.38, 0.0
            if t < 375.0:  return "rev_arc_se", -0.38, 0.07
            if t < 405.0:  return "rev_final", -0.36, 0.0
            return "stat_end", 0.0, 0.0
        return 420.0, fn

    if name == "T22_unseen_nw_serp_480s":
        # Unseen NW serpentine sweeping across cross-slopes & reversals (480 s)
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 46.0:   return "arc_l_nw", 0.42, 0.12
            if t < 100.0:  return "leg_nw_1", 0.44, 0.0
            if t < 134.0:  return "arc_r_n", 0.42, -0.10
            if t < 184.0:  return "leg_n_mid", 0.42, 0.0
            if t < 214.0:  return "stat_mid_1", 0.0, 0.0
            if t < 250.0:  return "arc_l_nw2", 0.42, 0.10
            if t < 304.0:  return "leg_nw_2", 0.42, 0.0
            if t < 334.0:  return "stat_mid_2", 0.0, 0.0
            if t < 394.0:  return "rev_nw2", -0.38, 0.0
            if t < 430.0:  return "rev_arc_r", -0.38, -0.09
            if t < 465.0:  return "rev_tail", -0.36, 0.0
            return "stat_end", 0.0, 0.0
        return 480.0, fn

    if name == "T22_unseen_ne_long_540s":
        # Longer-duration (540 s) unseen N/NW/NE traverse staying in clear northern dunes
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 48.0:   return "arc_l_n", 0.44, 0.11
            if t < 118.0:  return "leg_n_1", 0.45, 0.0
            if t < 148.0:  return "stat_mid_1", 0.0, 0.0
            if t < 186.0:  return "arc_r_ne", 0.42, -0.10
            if t < 256.0:  return "leg_ne_1", 0.44, 0.0
            if t < 286.0:  return "stat_mid_2", 0.0, 0.0
            if t < 322.0:  return "arc_l_nnw", 0.42, 0.10
            if t < 382.0:  return "leg_nnw_2", 0.42, 0.0
            if t < 412.0:  return "stat_mid_3", 0.0, 0.0
            if t < 472.0:  return "rev_nnw_2", -0.38, 0.0
            if t < 515.0:  return "rev_arc_back", -0.38, 0.08
            return "stat_end", 0.0, 0.0
        return 540.0, fn

    if name == "T23_stat_level_60s":
        def fn(t: float):
            return "stat_level", 0.0, 0.0
        return 60.0, fn

    if name == "T23_unseen_w_arc_420s":
        # Task 23 frozen holdout 1: sweeping W->WNW->reverse E gentle dune arc
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 65.0:   return "leg_w_init", 0.42, 0.0
            if t < 105.0:  return "arc_r_wnw", 0.42, -0.09
            if t < 170.0:  return "leg_wnw", 0.42, 0.0
            if t < 200.0:  return "stat_mid_1", 0.0, 0.0
            if t < 245.0:  return "arc_l_w", 0.40, 0.08
            if t < 305.0:  return "rev_w_1", -0.38, 0.0
            if t < 345.0:  return "rev_arc_ne", -0.38, 0.08
            if t < 405.0:  return "rev_w_2", -0.38, 0.0
            return "stat_end", 0.0, 0.0
        return 420.0, fn

    if name == "T23_unseen_nw_fig8_480s":
        # Task 23 frozen holdout 2: wide N/NW gentle S-curve + crest/valley reversal
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 50.0:   return "arc_l_nw", 0.42, 0.10
            if t < 115.0:  return "leg_nw_a", 0.43, 0.0
            if t < 155.0:  return "arc_r_nnw", 0.42, -0.09
            if t < 215.0:  return "leg_n_b", 0.43, 0.0
            if t < 245.0:  return "stat_mid_1", 0.0, 0.0
            if t < 295.0:  return "arc_l_w2", 0.42, 0.09
            if t < 355.0:  return "leg_w_c", 0.42, 0.0
            if t < 385.0:  return "stat_mid_2", 0.0, 0.0
            if t < 445.0:  return "rev_w_c", -0.38, 0.0
            if t < 465.0:  return "rev_tail", -0.36, 0.0
            return "stat_end", 0.0, 0.0
        return 480.0, fn

    if name == "T23_unseen_nw_long_540s":
        # Task 23 frozen holdout 3: longer 540 s wide NW traverse (different arc & headings from T22)
        def fn(t: float):
            if t < 15.0:   return "stat_init", 0.0, 0.0
            if t < 55.0:   return "arc_l_n", 0.44, 0.10
            if t < 130.0:  return "leg_n_1", 0.44, 0.0
            if t < 160.0:  return "stat_mid_1", 0.0, 0.0
            if t < 210.0:  return "arc_l_wnw", 0.44, 0.08
            if t < 285.0:  return "leg_wnw_2", 0.44, 0.0
            if t < 315.0:  return "stat_mid_2", 0.0, 0.0
            if t < 365.0:  return "arc_r_nw", 0.42, -0.07
            if t < 435.0:  return "leg_nw_3", 0.44, 0.0
            if t < 465.0:  return "stat_mid_3", 0.0, 0.0
            if t < 525.0:  return "rev_nw_3", -0.38, 0.0
            return "stat_end", 0.0, 0.0
        return 540.0, fn

    # Extended 900 s reliability run
    if name == "G_reliability_900s":
        def fn(t: float):
            if t < 30.0:   return "stat_init", 0.0, 0.0
            if t < 150.0:
                c = (t - 30.0) % 60.0
                if c < 25.0: return "shuttle_fwd", 0.35, 0.0
                if c < 30.0: return "shuttle_pause", 0.0, 0.0
                if c < 55.0: return "shuttle_rev", -0.35, 0.0
                return "shuttle_pause", 0.0, 0.0
            if t < 270.0:
                c = (t - 150.0) % 40.0
                if c < 12.0: return "arc_l_f", 0.32, 0.09
                if c < 20.0: return "arc_r_r", -0.30, -0.09
                if c < 32.0: return "arc_r_f", 0.32, -0.09
                return "arc_l_r", -0.30, 0.09
            if t < 360.0:  return "stat_mid_90s", 0.0, 0.0
            if t < 510.0:
                c = (t - 360.0) % 50.0
                if c < 18.0: return "ss_fwd", 0.38, 0.0
                if c < 26.0: return "ss_hold", 0.0, 0.0
                if c < 44.0: return "ss_rev", -0.38, 0.0
                return "ss_hold", 0.0, 0.0
            if t < 630.0:
                c = (t - 510.0) % 60.0
                if c < 15.0: return "wide_l_f", 0.40, 0.10
                if c < 30.0: return "wide_l_r", -0.32, 0.08
                if c < 45.0: return "wide_r_f", 0.40, -0.10
                return "wide_r_r", -0.32, -0.08
            if t < 690.0:  return "stat_mid_60s", 0.0, 0.0
            if t < 840.0:
                c = (t - 690.0) % 50.0
                if c < 20.0: return "final_fwd", 0.34, 0.04
                if c < 25.0: return "final_hold", 0.0, 0.0
                if c < 45.0: return "final_rev", -0.34, -0.04
                return "final_hold", 0.0, 0.0
            return "stat_end", 0.0, 0.0
        return 900.0, fn

    raise ValueError(f"Unknown profile: {name}")


class Task17RecorderNode(Node):
    def __init__(self, out_dir: Path, capture_local_dem: bool = False, record_fuser_stream: bool = False, timing_sample_period_s: float = 0.25) -> None:
        super().__init__("task17_supervisor_recorder")
        self.lock = threading.Lock()
        self.out_dir = out_dir
        self.capture_local_dem = capture_local_dem
        self.record_fuser_stream = record_fuser_stream
        self._fuser_stream_fp = open(out_dir / "fuser_stream.jsonl", "w") if record_fuser_stream else None
        self.timing_sample_period_ns = int(timing_sample_period_s * 1_000_000_000)

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=20)
        rel_static = QoSProfile(
            depth=20,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        self.sim_ns: Optional[int] = None
        self.sim_t0_ns: Optional[int] = None
        self.gt: Optional[Tuple[float, float, float, float, float, float]] = None
        self.gt_recv_sim_ns: Optional[int] = None
        self.gt_seq = 0
        self.joint_seq = 0
        self.joints: Dict[str, Tuple[float, float]] = {}
        self.joints_src_ns: Optional[int] = None
        self.joints_recv_sim_ns: Optional[int] = None

        self.imu: Optional[Dict] = None
        self.imu_filt: Optional[Dict] = None
        self.terra_odom: Optional[Dict] = None
        self.filt_odom: Optional[Dict] = None
        self.tf_map_odom: Optional[Tuple[float, float, float]] = None
        self.tf_map_odom_src_ns: Optional[int] = None
        self.tf_parents: Dict[str, set] = {}
        self.tf_static_parents: Dict[str, set] = {}

        self.slip_ratio: Optional[float] = None
        self.stall_active: Optional[bool] = None
        self.zupt_active: Optional[bool] = None
        self.r_eff: Optional[float] = None
        self.sinkage: Optional[float] = None
        self.omega_fused: Optional[float] = None
        self.omega_imu: Optional[float] = None
        self.omega_kinem: Optional[float] = None
        self.trn_quality: Optional[float] = None
        self.trn_entropy: Optional[float] = None
        self.trn_corr_count = 0
        self.trn_eval_count = 0
        self.fuser_diag_count = 0
        self.local_dem_count = 0
        self.steer_cmd: Optional[Tuple[float, float]] = None
        self.wheel_cmd: Optional[Tuple[float, float]] = None

        # Integrity counters
        self.msg_counts: Dict[str, int] = {}
        self.bad_counts: Dict[str, int] = {}
        self.dup_stamp_counts: Dict[str, int] = {}
        self.ooo_stamp_counts: Dict[str, int] = {}
        self._last_stamp_ns: Dict[str, int] = {}
        self._last_max_stamp_ns: Dict[str, int] = {}
        self._last_timing_wall_ns: Dict[str, int] = {}
        self.clock_resets = 0
        self._last_clk_ns: Optional[int] = None

        # Full event logs (in-memory lists flushed on exit for minimal callback latency)
        self.trn_corrections: List[Dict] = []
        self.trn_eval_diags: List[Dict] = []
        self.fuser_corr_diags: List[Dict] = []
        self.timing_events: List[Dict] = []
        self.local_dem_snapshots: List[Dict] = []
        self.local_dem_provenance: List[Dict] = []

        self.create_subscription(Clock, "/clock", self._clock_cb, be)
        self.create_subscription(Pose, "/ground_truth/pose", self._gt_cb, be)
        self.create_subscription(JointState, "/joint_states", self._js_cb, 20)
        self.create_subscription(Imu, "/imu", lambda m: self._imu_cb("imu", m), be)
        self.create_subscription(Imu, "/imu/data_filtered", lambda m: self._imu_cb("imu_filt", m), be)
        self.create_subscription(Odometry, "/terramechanic_odom", lambda m: self._odom_cb("terra_odom", m), 20)
        self.create_subscription(Odometry, "/odometry/filtered", lambda m: self._odom_cb("filt_odom", m), 20)
        self.create_subscription(TFMessage, "/tf", lambda m: self._tf_cb(m, False), 50)
        self.create_subscription(TFMessage, "/tf_static", lambda m: self._tf_cb(m, True), rel_static)

        self.create_subscription(Float64, "/terramechanic/slip_ratio", lambda m: self._scalar("slip_ratio", float(m.data)), 10)
        self.create_subscription(Bool, "/terramechanic/stall_active", lambda m: self._scalar("stall_active", bool(m.data)), 10)
        self.create_subscription(Bool, "/terramechanic/zupt_active", lambda m: self._scalar("zupt_active", bool(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/r_eff", lambda m: self._scalar("r_eff", float(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/sinkage", lambda m: self._scalar("sinkage", float(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/omega_fused", lambda m: self._scalar("omega_fused", float(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/omega_imu", lambda m: self._scalar("omega_imu", float(m.data)), 10)
        self.create_subscription(Float64, "/terramechanic/omega_kinem", lambda m: self._scalar("omega_kinem", float(m.data)), 10)
        self.create_subscription(Float64, "/trn/match_quality", lambda m: self._scalar("trn_quality", float(m.data)), 10)
        self.create_subscription(Float64, "/trn/entropy", lambda m: self._scalar("trn_entropy", float(m.data)), 10)

        # Correct TRN global correction topic (PoseWithCovarianceStamped)
        self.create_subscription(PoseWithCovarianceStamped, "/trn/global_correction", self._trn_corr_cb, 20)
        # Optional read-only diagnostics
        self.create_subscription(String, "/trn/eval_diag", self._trn_eval_diag_cb, 50)
        self.create_subscription(String, "/fuser/correction_diag", self._fuser_diag_cb, 50)
        self.create_subscription(String, "/elevation_map/local_dem_provenance", self._dem_prov_cb, 20)
        if self.capture_local_dem and HAS_LOCAL_DEM:
            self.create_subscription(LocalDEM, "/elevation_map/local_dem", self._local_dem_cb, 10)

        self.create_subscription(Float64MultiArray, "/forward_position_controller/commands", self._st_cmd_cb, 10)
        self.create_subscription(Float64MultiArray, "/forward_velocity_controller/commands", self._wh_cmd_cb, 10)

    def mark_experiment_start(self) -> Optional[int]:
        with self.lock:
            self.sim_t0_ns = self.sim_ns
            return self.sim_t0_ns

    def _inc(self, d: Dict[str, int], k: str) -> None:
        d[k] = d.get(k, 0) + 1

    def _check_stamp_ns(self, key: str, src_ns: Optional[int]) -> Tuple[bool, bool]:
        is_dup, is_ooo, new_max, new_last = classify_stamp_order(
            src_ns, self._last_max_stamp_ns.get(key), self._last_stamp_ns.get(key)
        )
        if is_dup:
            self._inc(self.dup_stamp_counts, key)
        if is_ooo:
            self._inc(self.ooo_stamp_counts, key)
        if new_max is not None:
            self._last_max_stamp_ns[key] = new_max
        if new_last is not None:
            self._last_stamp_ns[key] = new_last
        return is_dup, is_ooo

    def _maybe_log_timing(self, stream: str, src_ns: Optional[int], wall_ns: int, force: bool = False) -> None:
        prev = self._last_timing_wall_ns.get(stream)
        if force or prev is None or (wall_ns - prev) >= self.timing_sample_period_ns:
            self._last_timing_wall_ns[stream] = wall_ns
            self.timing_events.append(
                compute_timing_record(stream, src_ns, self.sim_ns, wall_ns, self.sim_t0_ns)
            )

    def _scalar(self, attr: str, val) -> None:
        with self.lock:
            self._inc(self.msg_counts, attr)
            if isinstance(val, float) and not math.isfinite(val):
                self._inc(self.bad_counts, attr)
            setattr(self, attr, val)

    def _clock_cb(self, m: Clock) -> None:
        ns = int(m.clock.sec) * 1_000_000_000 + int(m.clock.nanosec)
        with self.lock:
            self._inc(self.msg_counts, "clock")
            if self._last_clk_ns is not None and ns < self._last_clk_ns - 1_000:
                self.clock_resets += 1
            self._last_clk_ns = ns
            self.sim_ns = ns

    def _gt_cb(self, m: Pose) -> None:
        wall_ns = time.monotonic_ns()
        r, p, y = _quat_to_rpy(m.orientation)
        vals = (m.position.x, m.position.y, m.position.z, r, p, y)
        with self.lock:
            self._inc(self.msg_counts, "gt")
            if not all(math.isfinite(v) for v in vals):
                self._inc(self.bad_counts, "gt")
                return
            self.gt = vals
            self.gt_recv_sim_ns = self.sim_ns
            self.gt_seq += 1
            self._maybe_log_timing("gt", None, wall_ns)  # Pose is unstamped -> src_ns=None

    def _js_cb(self, m: JointState) -> None:
        wall_ns = time.monotonic_ns()
        src_ns = stamp_to_ns(m.header.stamp.sec, m.header.stamp.nanosec)
        with self.lock:
            self._inc(self.msg_counts, "joint_states")
            self._check_stamp_ns("joint_states", src_ns)
            for i, name in enumerate(m.name):
                pos = m.position[i] if i < len(m.position) else math.nan
                vel = m.velocity[i] if i < len(m.velocity) else math.nan
                if not (math.isfinite(pos) and math.isfinite(vel)):
                    self._inc(self.bad_counts, "joint_states")
                self.joints[name] = (pos, vel)
            self.joints_src_ns = src_ns
            self.joints_recv_sim_ns = self.sim_ns
            self.joint_seq += 1
            self._maybe_log_timing("joint_states", src_ns, wall_ns)

    def _imu_cb(self, key: str, m: Imu) -> None:
        wall_ns = time.monotonic_ns()
        src_ns = stamp_to_ns(m.header.stamp.sec, m.header.stamp.nanosec)
        q = m.orientation
        a = m.linear_acceleration
        w = m.angular_velocity
        q_norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
        a_mag = math.sqrt(a.x*a.x + a.y*a.y + a.z*a.z)
        with self.lock:
            self._inc(self.msg_counts, key)
            self._check_stamp_ns(key, src_ns)
            if not (math.isfinite(q_norm) and math.isfinite(a_mag) and math.isfinite(w.z)):
                self._inc(self.bad_counts, key)
                return
            setattr(self, key, {
                "src_ns": src_ns, "recv_sim_ns": self.sim_ns, "recv_wall_ns": wall_ns,
                "q_norm": q_norm, "ax": a.x, "ay": a.y, "az": a.z, "a_mag": a_mag, "gz": w.z,
            })
            if self._fuser_stream_fp is not None and key == "imu_filt" and self.sim_t0_ns is not None:
                self._fuser_stream_fp.write(json.dumps({
                    "t": "imu", "s": src_ns, "r": self.sim_ns,
                    "q": [q.x, q.y, q.z, q.w], "a": [a.x, a.y, a.z], "w": [w.x, w.y, w.z],
                }) + "\n")
            self._maybe_log_timing(key, src_ns, wall_ns)

    def _odom_cb(self, key: str, m: Odometry) -> None:
        wall_ns = time.monotonic_ns()
        src_ns = stamp_to_ns(m.header.stamp.sec, m.header.stamp.nanosec)
        p = m.pose.pose.position
        r, pi, y = _quat_to_rpy(m.pose.pose.orientation)
        tw = m.twist.twist
        vals = (p.x, p.y, p.z, r, pi, y, tw.linear.x, tw.angular.z)
        with self.lock:
            self._inc(self.msg_counts, key)
            self._check_stamp_ns(key, src_ns)
            if not all(math.isfinite(v) for v in vals):
                self._inc(self.bad_counts, key)
                return
            setattr(self, key, {
                "src_ns": src_ns, "recv_sim_ns": self.sim_ns, "recv_wall_ns": wall_ns,
                "x": p.x, "y": p.y, "z": p.z, "roll": r, "pitch": pi, "yaw": y,
                "vx": tw.linear.x, "wz": tw.angular.z,
            })
            if self._fuser_stream_fp is not None and key == "terra_odom" and self.sim_t0_ns is not None:
                self._fuser_stream_fp.write(json.dumps({
                    "t": "whl", "s": src_ns, "r": self.sim_ns,
                    "vx": tw.linear.x, "wz": tw.angular.z,
                }) + "\n")
            self._maybe_log_timing(key, src_ns, wall_ns)

    def _tf_cb(self, m: TFMessage, is_static: bool) -> None:
        wall_ns = time.monotonic_ns()
        with self.lock:
            store = self.tf_static_parents if is_static else self.tf_parents
            for tr in m.transforms:
                p, c = tr.header.frame_id, tr.child_frame_id
                store.setdefault(c, set()).add(p)
                if not is_static and p == "map" and c == "odom":
                    t = tr.transform.translation
                    _, _, yaw = _quat_to_rpy(tr.transform.rotation)
                    src_ns = stamp_to_ns(tr.header.stamp.sec, tr.header.stamp.nanosec)
                    self.tf_map_odom = (t.x, t.y, yaw)
                    self.tf_map_odom_src_ns = src_ns
                    self._maybe_log_timing("tf_map_odom", src_ns, wall_ns)

    def _trn_corr_cb(self, m: PoseWithCovarianceStamped) -> None:
        wall_ns = time.monotonic_ns()
        src_ns = stamp_to_ns(m.header.stamp.sec, m.header.stamp.nanosec)
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        cov = [float(v) for v in m.pose.covariance]
        q_norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
        r, pi, y = _quat_to_rpy(q)
        finite = (
            all(math.isfinite(v) for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w, q_norm))
            and all(math.isfinite(v) for v in cov)
        )
        with self.lock:
            self._inc(self.msg_counts, "trn_global_correction")
            is_dup, is_ooo = self._check_stamp_ns("trn_global_correction", src_ns)
            if not finite:
                self._inc(self.bad_counts, "trn_global_correction")
            self.trn_corr_count += 1
            seq = self.trn_corr_count
            exp_rel_sim_ns = (self.sim_ns - self.sim_t0_ns) if (self.sim_ns is not None and self.sim_t0_ns is not None) else None
            self.trn_corrections.append({
                "seq": seq,
                "src_ns": src_ns,
                "recv_sim_ns": self.sim_ns,
                "recv_wall_ns": wall_ns,
                "exp_rel_sim_ns": exp_rel_sim_ns,
                "frame_id": m.header.frame_id,
                "x": p.x, "y": p.y, "z": p.z,
                "qx": q.x, "qy": q.y, "qz": q.z, "qw": q.w,
                "q_norm": q_norm,
                "roll_deg": math.degrees(r),
                "pitch_deg": math.degrees(pi),
                "yaw_deg": math.degrees(y),
                "cov": cov,
                "finite": finite,
                "dup_stamp": is_dup,
                "out_of_order": is_ooo,
                "gt_at_recv": list(self.gt) if self.gt else None,
                "filt_at_recv": (
                    [self.filt_odom["x"], self.filt_odom["y"], self.filt_odom["yaw"]]
                    if self.filt_odom else None
                ),
            })
            if self._fuser_stream_fp is not None and self.sim_t0_ns is not None:
                self._fuser_stream_fp.write(json.dumps({
                    "t": "trn", "s": src_ns, "r": self.sim_ns,
                    "p": [p.x, p.y, p.z], "q": [q.x, q.y, q.z, q.w], "c": cov,
                }) + "\n")
            self._maybe_log_timing("trn_global_correction", src_ns, wall_ns, force=True)

    def _dem_prov_cb(self, m: String) -> None:
        wall_ns = time.monotonic_ns()
        try:
            d = json.loads(m.data)
        except Exception as e:
            d = {"parse_error": str(e)}
        with self.lock:
            self._inc(self.msg_counts, "local_dem_provenance")
            d["recv_sim_ns"] = self.sim_ns
            d["recv_wall_ns"] = wall_ns
            if self.sim_ns is not None and self.sim_t0_ns is not None:
                d["exp_rel_sim_ns"] = self.sim_ns - self.sim_t0_ns
            self.local_dem_provenance.append(d)

    def _trn_eval_diag_cb(self, m: String) -> None:
        wall_ns = time.monotonic_ns()
        try:
            payload = json.loads(m.data)
        except Exception as e:
            payload = {"parse_error": str(e), "raw": m.data[:500]}
        with self.lock:
            self._inc(self.msg_counts, "trn_eval_diag")
            self.trn_eval_count += 1
            exp_rel_sim_ns = (self.sim_ns - self.sim_t0_ns) if (self.sim_ns is not None and self.sim_t0_ns is not None) else None
            payload["recv_sim_ns"] = self.sim_ns
            payload["recv_wall_ns"] = wall_ns
            payload["exp_rel_sim_ns"] = exp_rel_sim_ns
            payload["gt_at_recv"] = list(self.gt) if self.gt else None
            payload["filt_at_recv"] = (
                [self.filt_odom["x"], self.filt_odom["y"], self.filt_odom["yaw"]]
                if self.filt_odom else None
            )
            payload["map_odom_at_recv"] = list(self.tf_map_odom) if self.tf_map_odom else None
            self.trn_eval_diags.append(payload)

    def _fuser_diag_cb(self, m: String) -> None:
        wall_ns = time.monotonic_ns()
        try:
            payload = json.loads(m.data)
        except Exception as e:
            payload = {"parse_error": str(e), "raw": m.data[:500]}
        with self.lock:
            self._inc(self.msg_counts, "fuser_correction_diag")
            self.fuser_diag_count += 1
            exp_rel_sim_ns = (self.sim_ns - self.sim_t0_ns) if (self.sim_ns is not None and self.sim_t0_ns is not None) else None
            payload["recv_sim_ns"] = self.sim_ns
            payload["recv_wall_ns"] = wall_ns
            payload["exp_rel_sim_ns"] = exp_rel_sim_ns
            payload["gt_at_recv"] = list(self.gt) if self.gt else None
            self.fuser_corr_diags.append(payload)

    def _local_dem_cb(self, m) -> None:
        wall_ns = time.monotonic_ns()
        src_ns = stamp_to_ns(m.header.stamp.sec, m.header.stamp.nanosec)
        acq_ns = stamp_to_ns(m.acquisition_stamp.sec, m.acquisition_stamp.nanosec)
        data = [float(v) for v in m.data]
        with self.lock:
            self._inc(self.msg_counts, "local_dem")
            self.local_dem_count += 1
            exp_rel_sim_ns = (self.sim_ns - self.sim_t0_ns) if (self.sim_ns is not None and self.sim_t0_ns is not None) else None
            self.local_dem_snapshots.append({
                "idx": self.local_dem_count,
                "src_ns": src_ns,
                "acq_ns": acq_ns,
                "recv_sim_ns": self.sim_ns,
                "recv_wall_ns": wall_ns,
                "exp_rel_sim_ns": exp_rel_sim_ns,
                "width": int(m.width),
                "height": int(m.height),
                "resolution": float(m.resolution),
                "origin_x": float(m.origin_x),
                "origin_y": float(m.origin_y),
                "center_x": float(m.center_x),
                "center_y": float(m.center_y),
                "no_data_value": float(m.no_data_value),
                "gt_at_recv": list(self.gt) if self.gt else None,
                "filt_at_recv": (
                    [self.filt_odom["x"], self.filt_odom["y"], self.filt_odom["yaw"]]
                    if self.filt_odom else None
                ),
                "map_odom_at_recv": list(self.tf_map_odom) if self.tf_map_odom else None,
                "data": data,
            })

    def _st_cmd_cb(self, m: Float64MultiArray) -> None:
        if len(m.data) >= 2:
            with self.lock:
                self.steer_cmd = (float(m.data[0]), float(m.data[1]))

    def _wh_cmd_cb(self, m: Float64MultiArray) -> None:
        if len(m.data) >= 2:
            with self.lock:
                self.wheel_cmd = (float(m.data[0]), float(m.data[1]))

    def snap(self) -> Dict:
        with self.lock:
            return {
                "sim_ns": self.sim_ns,
                "sim_s": self.sim_ns * 1e-9 if self.sim_ns is not None else None,
                "gt": self.gt,
                "gt_recv_sim_ns": self.gt_recv_sim_ns,
                "gt_seq": self.gt_seq,
                "joint_seq": self.joint_seq,
                "joints": dict(self.joints),
                "joints_src_ns": self.joints_src_ns,
                "joints_recv_sim_ns": self.joints_recv_sim_ns,
                "imu": dict(self.imu) if self.imu else None,
                "imu_filt": dict(self.imu_filt) if self.imu_filt else None,
                "terra_odom": dict(self.terra_odom) if self.terra_odom else None,
                "filt_odom": dict(self.filt_odom) if self.filt_odom else None,
                "tf_map_odom": self.tf_map_odom,
                "slip_ratio": self.slip_ratio,
                "stall_active": self.stall_active,
                "zupt_active": self.zupt_active,
                "r_eff": self.r_eff,
                "sinkage": self.sinkage,
                "omega_fused": self.omega_fused,
                "omega_imu": self.omega_imu,
                "omega_kinem": self.omega_kinem,
                "trn_quality": self.trn_quality,
                "trn_entropy": self.trn_entropy,
                "trn_corr_count": self.trn_corr_count,
                "trn_eval_count": self.trn_eval_count,
                "fuser_diag_count": self.fuser_diag_count,
                "local_dem_count": self.local_dem_count,
                "steer_cmd": self.steer_cmd,
                "wheel_cmd": self.wheel_cmd,
            }

    def integrity_report(self) -> Dict:
        with self.lock:
            all_parents: Dict[str, set] = {}
            for src in (self.tf_parents, self.tf_static_parents):
                for child, ps in src.items():
                    all_parents.setdefault(child, set()).update(ps)
            conflicts = {c: sorted(ps) for c, ps in all_parents.items() if len(ps) > 1}
            return {
                "msg_counts": dict(self.msg_counts),
                "bad_counts": dict(self.bad_counts),
                "dup_stamp_counts": dict(self.dup_stamp_counts),
                "ooo_stamp_counts": dict(self.ooo_stamp_counts),
                "clock_resets": self.clock_resets,
                "tf_conflicts": conflicts,
                "trn_correction_events": len(self.trn_corrections),
                "trn_eval_diag_events": len(self.trn_eval_diags),
                "fuser_diag_events": len(self.fuser_corr_diags),
                "timing_events": len(self.timing_events),
                "local_dem_snapshots": len(self.local_dem_snapshots),
                "local_dem_provenance_events": len(self.local_dem_provenance),
            }

    def publish_cmd(self, v: float, w: float) -> None:
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_pub.publish(msg)

    def zero_cmd(self) -> None:
        self.publish_cmd(0.0, 0.0)


def _write_jsonl(path: Path, rows: List[Dict]) -> int:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path.stat().st_size if path.exists() else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pid-map", default="")
    ap.add_argument("--sample-period", type=float, default=0.5)
    ap.add_argument("--res-period", type=float, default=2.0)
    ap.add_argument("--capture-local-dem", action="store_true")
    ap.add_argument("--record-fuser-stream", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    duration_s, profile_fn = get_profile(args.profile)

    tracked_pids: Dict[str, int] = {"supervisor_recorder": os.getpid()}
    if args.pid_map:
        for item in args.pid_map.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                if v.strip().isdigit():
                    tracked_pids[k.strip()] = int(v.strip())

    stop_flag = threading.Event()
    prev_sig = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda _s, _f: stop_flag.set())

    rclpy.init()
    node = Task17RecorderNode(out, capture_local_dem=args.capture_local_dem, record_fuser_stream=args.record_fuser_stream)
    spin_t = threading.Thread(target=_safe_spin, args=(node,), daemon=True)
    spin_t.start()

    t_w = time.monotonic()
    while not stop_flag.is_set() and time.monotonic() - t_w < 15.0:
        sn = node.snap()
        if sn["sim_ns"] is not None and sn["gt"] is not None and sn["joint_seq"] > 0:
            break
        time.sleep(0.05)

    sim_t0_ns = node.mark_experiment_start()
    sim_t0 = sim_t0_ns * 1e-9 if sim_t0_ns is not None else None
    wall_t0_ns = time.monotonic_ns()
    wall_t0 = wall_t0_ns * 1e-9

    wd = SimulationWatchdogV3(
        WatchdogConfigV3(
            max_wall_duration_s=duration_s + 120.0,
            max_sim_duration_s=duration_s + 15.0,
            planned_sim_duration_s=duration_s,
            immobilization_window_s=4.5,
            oscillation_window_s=18.0,
            oscillation_min_span_m=0.30,
            max_reversals_without_progress=3,
            min_displacement_m=0.12,
            min_cumulative_disp_m=0.12,
            startup_grace_s=1.2,
            telemetry_timeout_s=3.5,
            sim_pause_timeout_s=5.0,
        )
    )

    samples: List[Dict] = []
    res_rows: List[Dict] = []
    last_s = [None]
    last_r = [None]
    last_ph = ["init"]

    def _wtup(js: Dict):
        keys = ("base_back_left_wheel_joint", "base_back_right_wheel_joint",
                "base_front_left_wheel_joint", "base_front_right_wheel_joint")
        vs = [js[k][1] for k in keys if k in js]
        return tuple(vs) if len(vs) == 4 else None

    def poll() -> TelemetrySampleV3:
        sn = node.snap()
        rel = (sn["sim_s"] - sim_t0) if (sn["sim_s"] is not None and sim_t0 is not None) else 0.0
        ph, v, w = profile_fn(max(0.0, rel))
        last_ph[0] = ph
        gt = sn["gt"]
        return TelemetrySampleV3(
            wall_s=time.monotonic(), sim_s=sn["sim_s"],
            gt_x=gt[0] if gt else None, gt_y=gt[1] if gt else None, gt_yaw=gt[5] if gt else None,
            cmd_v=v, cmd_w=w, telemetry_seq=sn["gt_seq"],
            wheel_velocities_rad_s=_wtup(sn["joints"]), joint_seq=sn["joint_seq"],
        )

    def on_sample(s: TelemetrySampleV3, st) -> None:
        if s.sim_s is None or sim_t0 is None or sim_t0_ns is None:
            return
        rel = s.sim_s - sim_t0
        if st.terminated or last_s[0] is None or (rel - last_s[0]) >= args.sample_period:
            last_s[0] = rel
            sn = node.snap()
            gt = sn["gt"]
            js = sn["joints"]
            to = sn["terra_odom"]
            fo = sn["filt_odom"]
            mp = _compose_map_pose(sn["tf_map_odom"], fo)
            im = sn["imu"]
            imf = sn["imu_filt"]
            sc = sn["steer_cmd"]
            wc = sn["wheel_cmd"]
            samples.append({
                "sim_rel_s": round(rel, 6),
                "sim_ns": sn["sim_ns"],
                "wall_rel_s": round(s.wall_s - wall_t0, 6),
                "phase": last_ph[0],
                "cmd_v": round(s.cmd_v, 4),
                "cmd_w": round(s.cmd_w, 4),
                "gt_x": round(gt[0], 5) if gt else None,
                "gt_y": round(gt[1], 5) if gt else None,
                "gt_z": round(gt[2], 5) if gt else None,
                "gt_roll_deg": round(math.degrees(gt[3]), 4) if gt else None,
                "gt_pitch_deg": round(math.degrees(gt[4]), 4) if gt else None,
                "gt_yaw_deg": round(math.degrees(gt[5]), 4) if gt else None,
                "js_src_ns": sn["joints_src_ns"],
                "js_recv_sim_ns": sn["joints_recv_sim_ns"],
                "fl_steer_deg": round(math.degrees(js["base_front_left_steering_joint"][0]), 4) if "base_front_left_steering_joint" in js else None,
                "fr_steer_deg": round(math.degrees(js["base_front_right_steering_joint"][0]), 4) if "base_front_right_steering_joint" in js else None,
                "bl_vel": round(js["base_back_left_wheel_joint"][1], 4) if "base_back_left_wheel_joint" in js else None,
                "br_vel": round(js["base_back_right_wheel_joint"][1], 4) if "base_back_right_wheel_joint" in js else None,
                "fl_vel": round(js["base_front_left_wheel_joint"][1], 4) if "base_front_left_wheel_joint" in js else None,
                "fr_vel": round(js["base_front_right_wheel_joint"][1], 4) if "base_front_right_wheel_joint" in js else None,
                "cmd_steer_j0_deg": round(math.degrees(sc[0]), 4) if sc else None,
                "cmd_steer_j1_deg": round(math.degrees(sc[1]), 4) if sc else None,
                "cmd_wheel_j0": round(wc[0], 4) if wc else None,
                "cmd_wheel_j1": round(wc[1], 4) if wc else None,
                "imu_src_ns": im["src_ns"] if im else None,
                "imu_recv_sim_ns": im["recv_sim_ns"] if im else None,
                "imu_gz": round(im["gz"], 6) if im else None,
                "imu_a_mag": round(im["a_mag"], 5) if im else None,
                "imu_q_norm": round(im["q_norm"], 6) if im else None,
                "imuf_q_norm": round(imf["q_norm"], 6) if imf else None,
                "terra_src_ns": to["src_ns"] if to else None,
                "terra_recv_sim_ns": to["recv_sim_ns"] if to else None,
                "terra_x": round(to["x"], 5) if to else None,
                "terra_y": round(to["y"], 5) if to else None,
                "terra_yaw_deg": round(math.degrees(to["yaw"]), 4) if to else None,
                "terra_vx": round(to["vx"], 4) if to else None,
                "terra_wz": round(to["wz"], 4) if to else None,
                "filt_src_ns": fo["src_ns"] if fo else None,
                "filt_recv_sim_ns": fo["recv_sim_ns"] if fo else None,
                "filt_x": round(fo["x"], 5) if fo else None,
                "filt_y": round(fo["y"], 5) if fo else None,
                "filt_z": round(fo["z"], 5) if fo else None,
                "filt_yaw_deg": round(math.degrees(fo["yaw"]), 4) if fo else None,
                "map_x": round(mp[0], 5) if mp else None,
                "map_y": round(mp[1], 5) if mp else None,
                "map_yaw_deg": round(math.degrees(mp[2]), 4) if mp else None,
                "tf_mo_x": round(sn["tf_map_odom"][0], 5) if sn["tf_map_odom"] else None,
                "tf_mo_y": round(sn["tf_map_odom"][1], 5) if sn["tf_map_odom"] else None,
                "tf_mo_yaw_deg": round(math.degrees(sn["tf_map_odom"][2]), 4) if sn["tf_map_odom"] else None,
                "slip_ratio": round(sn["slip_ratio"], 5) if sn["slip_ratio"] is not None else None,
                "stall_active": sn["stall_active"],
                "zupt_active": sn["zupt_active"],
                "r_eff": round(sn["r_eff"], 5) if sn["r_eff"] is not None else None,
                "sinkage": round(sn["sinkage"], 5) if sn["sinkage"] is not None else None,
                "omega_fused": round(sn["omega_fused"], 5) if sn["omega_fused"] is not None else None,
                "omega_imu": round(sn["omega_imu"], 5) if sn["omega_imu"] is not None else None,
                "omega_kinem": round(sn["omega_kinem"], 5) if sn["omega_kinem"] is not None else None,
                "trn_quality": round(sn["trn_quality"], 5) if sn["trn_quality"] is not None else None,
                "trn_entropy": round(sn["trn_entropy"], 5) if sn["trn_entropy"] is not None else None,
                "trn_corr_count": sn["trn_corr_count"],
                "trn_eval_count": sn["trn_eval_count"],
                "fuser_diag_count": sn["fuser_diag_count"],
                "wd_status": st.reason.value,
            })

        if st.terminated or last_r[0] is None or (rel - last_r[0]) >= args.res_period:
            last_r[0] = rel
            sn = node.snap()
            for pname, pid in tracked_pids.items():
                pr = _read_proc(pid)
                if pr is not None:
                    res_rows.append({
                        "sim_rel_s": round(rel, 3),
                        "wall_rel_s": round(s.wall_s - wall_t0, 3),
                        "phase": last_ph[0],
                        "trn_corr_count": sn["trn_corr_count"],
                        "trn_eval_count": sn["trn_eval_count"],
                        "proc": pname,
                        "pid": pid,
                        "rss_kib": pr[0],
                        "cpu_ticks": pr[1],
                    })

    final_st = run_supervised_loop_v3(
        wd, poll_fn=poll, publish_cmd_fn=node.publish_cmd, zero_cmd_fn=node.zero_cmd,
        should_stop_fn=stop_flag.is_set, zero_repeats=8, tick_s=0.05,
        on_sample_fn=on_sample, post_stop_max_samples=40, post_stop_sleep_s=0.1,
        stop_timeout_s=4.0, wheel_vel_threshold_rad_s=0.05, min_consecutive_stationary_samples=3,
    )

    integ = node.integrity_report()
    signal.signal(signal.SIGINT, prev_sig)
    if rclpy.ok():
        rclpy.shutdown()
    spin_t.join(timeout=2.0)
    if node._fuser_stream_fp is not None:
        node._fuser_stream_fp.flush()
        node._fuser_stream_fp.close()
        node._fuser_stream_fp = None
    node.destroy_node()

    # Flush outputs (all kept local in run directory)
    raw_bytes = _write_jsonl(out / "samples.jsonl", samples)
    _write_jsonl(out / "trn_corrections.jsonl", node.trn_corrections)
    _write_jsonl(out / "trn_eval_diags.jsonl", node.trn_eval_diags)
    _write_jsonl(out / "fuser_correction_diags.jsonl", node.fuser_corr_diags)
    _write_jsonl(out / "timing_events.jsonl", node.timing_events)
    if node.local_dem_snapshots:
        _write_jsonl(out / "local_dem_snapshots.jsonl", node.local_dem_snapshots)
    if node.local_dem_provenance:
        _write_jsonl(out / "local_dem_provenance.jsonl", node.local_dem_provenance)

    if res_rows:
        with open(out / "resource_timeline.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(res_rows)

    def _rel(v):
        return round(v - sim_t0, 3) if (v is not None and sim_t0 is not None) else None

    summary = {
        "profile": args.profile,
        "sim_t0_ns": sim_t0_ns,
        "planned_sim_s": duration_s,
        "actual_sim_s": round(samples[-1]["sim_rel_s"], 3) if samples else 0.0,
        "actual_wall_s": round(time.monotonic() - wall_t0, 2),
        "samples": len(samples),
        "termination_reason": final_st.reason.value,
        "terminated_normally": final_st.reason.value == "completed",
        "detail": final_st.detail,
        "window_start_sim_rel_s": _rel(final_st.window_start_sim_s),
        "physical_stall_onset_sim_rel_s": _rel(final_st.physical_stall_onset_sim_s),
        "detection_sim_rel_s": _rel(final_st.detection_sim_s),
        "window_latency_s": round(final_st.window_latency_s, 3) if final_st.window_latency_s is not None else None,
        "physical_stall_latency_s": round(final_st.physical_stall_latency_s, 3) if final_st.physical_stall_latency_s is not None else None,
        "direction_reversals_seen": final_st.direction_reversals_seen,
        "cleanup": asdict(final_st.cleanup) if final_st.cleanup else None,
        "wheel_stop": asdict(final_st.wheel_stop) if final_st.wheel_stop else None,
        "integrity": integ,
        "tracked_pids": tracked_pids,
        "raw_samples_bytes": raw_bytes,
        "capture_local_dem": bool(args.capture_local_dem),
        "has_local_dem_msg": bool(HAS_LOCAL_DEM),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
