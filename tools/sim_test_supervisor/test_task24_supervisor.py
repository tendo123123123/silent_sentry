"""Task 24 regression tests: command authority, TF-jump decomposition, and sustained stop."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_supervisor import (
    check_command_authority,
    tf_induced_displacement_at_point,
    verify_sustained_stop,
)

REPO = Path(__file__).resolve().parents[2]


def test_nav2_trn_launch_remaps_behavior_server_to_cmd_vel_nav():
    txt = (REPO / "src/2_ugv_fleet_brain/bot_navigation/launch/nav2_trn.launch.py").read_text()
    assert "executable='behavior_server'" in txt
    bs_block = txt.split("executable='behavior_server'")[1].split("Node(")[0]
    assert "('cmd_vel', 'cmd_vel_nav')" in bs_block
    vs_block = txt.split("executable='velocity_smoother'")[1].split("Node(")[0]
    assert "('cmd_vel_smoothed', 'cmd_vel')" in vs_block


def test_command_authority_rejects_duplicate_and_unauthorized_publishers():
    ok = check_command_authority(["/velocity_smoother"])
    assert ok["single_authorized"] is True
    assert ok["unauthorized"] == []

    dup = check_command_authority(["/behavior_server", "/velocity_smoother"])
    assert dup["single_authorized"] is False
    assert dup["unauthorized"] == ["/behavior_server"]

    smoke = check_command_authority(["/velocity_smoother", "/task23_nav_smoke"])
    assert smoke["single_authorized"] is False
    assert smoke["count"] == 2

    empty = check_command_authority([])
    assert empty["single_authorized"] is False


def test_tf_pure_rotation_at_nonzero_displacement_separates_origin_from_rover():
    # Rover at odom=(60, 0), map->odom rotates by 5 deg around odom origin
    th = math.radians(5.0)
    res = tf_induced_displacement_at_point((0.0, 0.0, 0.0), (0.0, 0.0, th), (60.0, 0.0))
    assert math.isclose(res["origin_jump_m"], 0.0, abs_tol=1e-9)
    assert math.isclose(res["rot_jump_deg"], 5.0, abs_tol=1e-6)
    expected = 2.0 * 60.0 * math.sin(th / 2.0)  # ~5.234 m
    assert math.isclose(res["induced_at_rover_m"], expected, abs_tol=1e-6)

    # Compensated rotation keeping rover stationary (origin swings ~5.234 m, rover stays 0 m!)
    tx_b = 60.0 - 60.0 * math.cos(th)
    ty_b = -60.0 * math.sin(th)
    res_comp = tf_induced_displacement_at_point((0.0, 0.0, 0.0), (tx_b, ty_b, th), (60.0, 0.0))
    assert res_comp["origin_jump_m"] > 5.0
    assert math.isclose(res_comp["induced_at_rover_m"], 0.0, abs_tol=1e-6)


def test_sustained_stop_requires_final_wheel_and_chassis_streaks():
    # Brief stop at 0.2..1.5 s followed by renewed wheel spin at 2.0 s -> MUST FAIL
    wh_renewed = [(t * 0.2, 0.0 if t < 10 else 0.4) for t in range(15)]
    ch_flat = [(t * 0.2, 1.0, 2.0, 0.0) for t in range(15)]
    r_bad = verify_sustained_stop(wh_renewed, ch_flat, 0.0, min_sustained_s=1.0)
    assert r_bad["verified_stopped"] is False
    assert r_bad["wheel_verified"] is False

    # Wheel stopped, chassis still sliding downhill -> MUST FAIL
    wh_ok = [(t * 0.2, 0.0) for t in range(15)]
    ch_slide = [(t * 0.2, 1.0 + 0.05 * t, 2.0, 0.0) for t in range(15)]
    r_slide = verify_sustained_stop(wh_ok, ch_slide, 0.0, min_sustained_s=1.0)
    assert r_slide["verified_stopped"] is False
    assert r_slide["chassis_verified"] is False

    # Missing post-zero telemetry -> MUST FAIL
    r_miss = verify_sustained_stop([], [], 5.0, min_sustained_s=1.0)
    assert r_miss["verified_stopped"] is False
    assert r_miss["reason"] == "missing_post_zero_telemetry"

    # Both sustained >= 1.0 s -> PASS
    r_ok = verify_sustained_stop(wh_ok, ch_flat, 0.0, min_sustained_s=1.0)
    assert r_ok["verified_stopped"] is True
    assert r_ok["wheel_verified"] is True
    assert r_ok["chassis_verified"] is True
