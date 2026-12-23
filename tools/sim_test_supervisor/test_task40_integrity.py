#!/usr/bin/env python3
"""Task 40 P0/P2/P4/P8 deterministic regression tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/ugv_terramechanics"))

from task40_guards import (  # noqa: E402
    check_single_obstacle_pipeline,
    compare_tf_modes_common_grid,
    evaluate_sensor_preflight,
    parse_gz_topic_info,
)
from ugv_terramechanics.terramechanic_core import (  # noqa: E402
    TerramechanicConfig,
    TerramechanicOdometryCore,
)


def _mk_core() -> TerramechanicOdometryCore:
    cfg = TerramechanicConfig(
        wheelbase=0.9, track_width=0.67, r_nominal=0.175, tire_width=0.10,
        vehicle_mass=85.0, wheel_count=4, bekker_n=1.1, bekker_kc=900.0, bekker_kphi=1528000.0,
        k_slip=50.0, max_slip_ratio=0.95, K_us=0.08,
        gyro_kf_Q_omega=0.1, gyro_kf_Q_bias=0.001, gyro_kf_R_kin=0.5, gyro_kf_R_imu=0.01,
        zupt_omega_threshold=0.02, zupt_accel_threshold=0.3,
        imu_accel_bias_alpha=0.001, max_imu_velocity=5.0,
        stall_detection_enabled=True, stall_imu_vel_thresh=0.15, stall_encoder_vel_thresh=0.1,
        stall_duration_thresh=0.5, stall_slip_ratio_thresh=0.7, stall_cov_multiplier=100.0,
        sand_slip_coeff=0.4, tilt_cov_gain=3.0, yaw_sign=1.0,
        odom_frame="odom", base_frame="base_footprint",
        left_wheel_joint="base_back_left_wheel_joint", right_wheel_joint="base_back_right_wheel_joint",
        left_steering_joint="base_front_left_steering_joint", right_steering_joint="base_front_right_steering_joint",
        publish_rate=50.0, base_pos_var=0.005, base_orient_var=0.01, base_vel_var=0.01,
        velocity_filter_alpha=0.3, max_wheel_accel=5.0, deadzone=0.003,
    )
    return TerramechanicOdometryCore(cfg)


def test_01_healthy_first_vs_corrupt_first_imu_delivery():
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    w_ok = np.array([0.0, 0.0, 0.02])
    a_ok = np.array([0.0, 0.0, 9.81])
    w_bad = np.array([-0.25, 0.01, -0.04])
    a_bad = np.array([30.0, -10.0, 9_100_000.0])

    # Healthy first -> corrupt second rejected, healthy retained
    c1 = _mk_core()
    v1a = c1.process_imu(q_id, w_ok, a_ok, 10.00)
    v1b = c1.process_imu(q_id, w_bad, a_bad, 10.00)
    assert v1a == {"accepted": True, "integrated": False, "status": "accepted_init"}
    assert v1b == {"accepted": False, "integrated": False, "status": "rejected_duplicate"}
    assert c1.imu_gyro_yaw_rate == pytest.approx(0.02, abs=1e-12)
    assert abs(c1.imu_linear_accel_body[2]) < 1e-6

    # Corrupt first -> healthy second rejected, corrupt retained! (Documents first-arrival-wins risk)
    c2 = _mk_core()
    v2a = c2.process_imu(q_id, w_bad, a_bad, 10.00)
    v2b = c2.process_imu(q_id, w_ok, a_ok, 10.00)
    assert v2a == {"accepted": True, "integrated": False, "status": "accepted_init"}
    assert v2b == {"accepted": False, "integrated": False, "status": "rejected_duplicate"}
    assert c2.imu_gyro_yaw_rate == pytest.approx(-0.04, abs=1e-12)
    assert c2.imu_linear_accel_body[2] == pytest.approx(9_100_000.0 - 9.81, abs=1e-3)


def test_02_true_ingestion_statuses_for_integration_invalid_and_reset():
    c = _mk_core()
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    w = np.array([0.0, 0.0, 0.0])
    a = np.array([0.0, 0.0, 9.81])
    assert c.process_imu(q_id, w, a, 10.00)["status"] == "accepted_init"
    v_int = c.process_imu(q_id, w, a, 10.01)
    assert v_int == {"accepted": True, "integrated": True, "status": "accepted_integrated"}
    v_dup = c.process_imu(q_id, w, a, 10.01)
    assert v_dup == {"accepted": False, "integrated": False, "status": "rejected_duplicate"}
    v_rev = c.process_imu(q_id, w, a, 10.005)
    assert v_rev == {"accepted": False, "integrated": False, "status": "rejected_reversed"}
    v_nan = c.process_imu(q_id, w, np.array([np.nan, 0.0, 9.81]), 10.02)
    assert v_nan == {"accepted": False, "integrated": False, "status": "rejected_invalid_payload"}
    v_rst = c.process_imu(q_id, w, a, 1.00)
    assert v_rst == {"accepted": True, "integrated": False, "status": "clock_reset_reanchor"}


def test_03_gz_topic_info_separates_publishers_and_subscribers():
    txt = (
        "Publishers [Address, Message Type]:\n"
        "  tcp://172.19.0.1:45961, gz.msgs.IMU\n"
        "  tcp://172.19.0.1:45961, gz.msgs.IMU\n"
        "Subscribers [Address, Message Type]:\n"
        "  tcp://172.19.0.1:33237, gz.msgs.IMU\n"
    )
    res = parse_gz_topic_info(txt, msg_type="gz.msgs.IMU")
    assert res["publisher_count"] == 2
    assert res["subscriber_count"] == 1


def test_04_duplicate_obstacle_publishers_rejected():
    dup_txt = (
        "Type: sensor_msgs/msg/PointCloud2\n"
        "Publisher count: 2\n"
        "Node name: ugv_obstacle_node\nEndpoint type: PUBLISHER\nGID: aa.bb\n"
        "Node name: ugv_obstacle_node\nEndpoint type: PUBLISHER\nGID: cc.dd\n"
        "Subscription count: 1\n"
    )
    ok, info, rsn = check_single_obstacle_pipeline(dup_txt)
    assert ok is False and info["publisher_count"] == 2 and "duplicate_obstacle_publishers" in rsn

    ok1, _, _ = check_single_obstacle_pipeline(
        "Publisher count: 1\nNode name: ugv_obstacle_node\nEndpoint type: PUBLISHER\nGID: aa.bb\nSubscription count: 1\n"
    )
    assert ok1 is True


def test_05_preflight_rejects_contaminated_or_invalid_world():
    v_bad_imu = evaluate_sensor_preflight(
        world_ok=True, models=["terrain_with_vegetation"], bot_name="alpha",
        imu_pub_count=1, imu_silent=False, navsat_pub_count=0,
    )
    assert v_bad_imu["ok"] is False
    assert "contaminated_imu_publishers_1" in v_bad_imu["reasons"]
    assert "active_imu_emissions_while_absent" in v_bad_imu["reasons"]

    v_bad_nav = evaluate_sensor_preflight(
        world_ok=True, models=["terrain_with_vegetation"], bot_name="alpha",
        imu_pub_count=0, imu_silent=True, navsat_pub_count=3,
    )
    assert v_bad_nav["ok"] is False
    assert "contaminated_navsat_publishers_3" in v_bad_nav["reasons"]

    v_ok = evaluate_sensor_preflight(
        world_ok=True, models=["terrain_with_vegetation"], bot_name="alpha",
        imu_pub_count=0, imu_silent=True, navsat_pub_count=0,
    )
    assert v_ok["ok"] is True and v_ok["reasons"] == []


def test_06_common_grid_separates_moved_obstacle_cell_from_class_change():
    # Flat DEM at 0; ground points support datum offset; obstacle pair sits near cell boundary
    dem = np.zeros((1000, 1000), dtype=np.float32)
    pts = []
    for k in range(12):
        x, y = 4.0 + (k % 4) * 1.5, 4.0 + (k // 4) * 1.5
        pts.extend([[x, y, 0.0], [x + 0.05, y, 0.0]])
    # Obstacle cluster at x=10.22 (just below 10.25 cell edge!)
    pts.extend([[10.22, 10.10, 1.0], [10.225, 10.10, 1.0]])
    arr = np.asarray(pts, dtype=np.float32)

    tf_exact = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    # Shift +0.06 m in X -> BOTH points stay obstacles, but BOTH move across 10.25 m cell edge!
    tf_latest = (0.06, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    res = compare_tf_modes_common_grid(arr, tf_latest, tf_exact, dem, 1.0, grid_size=40.0, grid_res=0.25)
    assert res["pt_class_changed_total"] == 0
    assert res["both_obs_pts"] == 2
    assert res["obs_same_class_moved_cell_pts"] == 2
    assert res["common_grid_changed_cells"] > 0
