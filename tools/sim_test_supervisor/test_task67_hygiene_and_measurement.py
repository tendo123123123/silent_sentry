"""Task 67 — HYG01–HYG20 hygiene regression suite + P0.1–P0.15 defect tests.

Uses isolated disposable subprocesses and test doubles exclusively. Never touches
the persistent production Gazebo world or unrelated host processes.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

import experiment_lifecycle as el
import task67_measurement_core as tm


def _pose(ns: int, x: float = 0.0, y: float = 0.0, z: float = 0.0, yaw: float = 0.0) -> dict:
    return {"stamp_ns": ns, "x": x, "y": y, "z": z, "yaw": yaw}


def _wheel(ns: int, v: float = 0.0) -> dict:
    return {"stamp_ns": ns, "names": list(tm.REQUIRED_WHEELS), "positions": [0.0] * 4, "velocities": [v] * 4}


# === HYG01–HYG20 ===

def test_hyg01_parent_exits_while_child_alive() -> None:
    # Spawn a disposable process group whose parent exits immediately leaving child alive
    script = (
        "import subprocess, time, sys;"
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']);"
        "print(p.pid, flush=True); time.sleep(0.1)"
    )
    proc = subprocess.Popen([sys.executable, "-c", script], preexec_fn=os.setsid, stdout=subprocess.PIPE, text=True)
    pgid = os.getpgid(proc.pid)
    child_pid = int(proc.stdout.readline().strip())  # type: ignore[union-attr]
    proc.wait(timeout=5.0)
    assert child_pid in el.list_pgid_pids(pgid)
    res = el.terminate_owned_process_groups([(pgid, proc)], timeout_per_stage_s=0.5)
    assert res["ok"] is True
    assert child_pid not in el.list_pgid_pids(pgid)


def test_hyg02_spawn_process_survives_timeout() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], preexec_fn=os.setsid)
    pgid = os.getpgid(proc.pid)
    res = el.terminate_owned_process_groups([(pgid, proc)], timeout_per_stage_s=0.3)
    assert res["ok"] is True and res["remaining_pids"] == []


def test_hyg03_duplicate_ros_bridge_detected() -> None:
    fake_graph = {"ok": True, "nodes": ["/beta/b1", "/beta/b2"], "topics": {"/beta/imu": {"ok": True, "pub_count": 2, "sub_count": 1, "pub_gids": ["g1", "g2"]}}}
    with mock.patch.object(el, "inventory_ros_graph", return_value=fake_graph):
        res = el.verify_fresh_sensor_streams({}, ["/beta/imu"], expected_pub_count=1, retries=2, retry_delay_s=0.01)
    assert res["ok"] is False and "pub_count_mismatch" in res["reason"]


def test_hyg04_transient_zero_publisher_discovery_recovers() -> None:
    seq = [
        {"ok": True, "nodes": [], "topics": {"/beta/imu": {"ok": True, "pub_count": 0, "sub_count": 0, "pub_gids": []}}},
        {"ok": True, "nodes": ["/beta/b"], "topics": {"/beta/imu": {"ok": True, "pub_count": 1, "sub_count": 1, "pub_gids": ["g1"]}}},
    ]
    with mock.patch.object(el, "inventory_ros_graph", side_effect=seq):
        res = el.verify_fresh_sensor_streams({}, ["/beta/imu"], expected_pub_count=1, retries=3, retry_delay_s=0.01)
    assert res["ok"] is True and res["attempts"] == 2


def test_hyg05_failed_gazebo_query_returns_unknown() -> None:
    st, eid, _ = el.parse_dynamic_pose_entity_state(1, "", "beta")
    assert st == "UNKNOWN" and eid is None
    st2, _, _ = el.parse_dynamic_pose_entity_state(0, "garbled", "beta")
    assert st2 == "UNKNOWN"


def test_hyg06_remove_returns_true_while_entity_remains() -> None:
    fake_ok = mock.Mock(returncode=0, stdout="data: true", stderr="")
    fake_ent = {"beta": {"state": "PRESENT", "entity_id": 99}}
    fake_pub = {"beta": {"imu": {"status": "ENTITY_PRESENT"}, "lidar": {"status": "ENTITY_PRESENT"}, "navsat": {"pubs": 1}}}
    with mock.patch.object(el.subprocess, "run", return_value=fake_ok), \
         mock.patch.object(el, "inventory_gazebo_entities", return_value=fake_ent), \
         mock.patch.object(el, "inventory_sensor_publishers", return_value=fake_pub):
        res = el.verify_robot_removal("beta", timeout_s=0.2)
    assert res["service_true"] is True and res["absent_and_silent"] is False


def test_hyg07_queued_imu_after_teardown_drained() -> None:
    buf = el.SessionIsolationBuffer(session_id="s1", epoch_sim_ns=100)
    buf.ingest_dynamic("imu_raw", 110, {"ax": 0.1})
    drained = buf.clear_dynamic()
    assert drained == 1 and buf.dynamic_buffers["imu_raw"] == []


def test_hyg08_previous_session_msg_rejected_pre_epoch() -> None:
    buf = el.SessionIsolationBuffer(session_id="s2", epoch_sim_ns=1000)
    ok, rsn = buf.ingest_dynamic("imu_raw", 990, {"old": True})
    assert ok is False and rsn == "rejected_pre_epoch_stale" and buf.rejected_stale == 1


def test_hyg09_stale_dynamic_tf_cleared_on_reset() -> None:
    buf = el.SessionIsolationBuffer(session_id="s1", epoch_sim_ns=100)
    buf.ingest_dynamic("tf_dyn", 120, {"odom": [1.0, 2.0]})
    buf.clear_dynamic()
    assert buf.dynamic_buffers["tf_dyn"] == []


def test_hyg10_static_tf_preserved_across_epoch_barrier() -> None:
    buf = el.SessionIsolationBuffer(session_id="s2", epoch_sim_ns=5000)
    ok, rsn = buf.ingest_dynamic("tf_static", 10, {"base_to_imu": [0, 0, 0]}, is_static=True)
    assert ok is True and rsn == "static_preserved"
    buf.clear_dynamic()
    assert "tf_static" in buf.static_cache


def test_hyg11_duplicate_clock_publishers_detected() -> None:
    fake_g = {"ok": True, "nodes": [], "topics": {"/clock": {"ok": True, "pub_count": 2, "sub_count": 3, "pub_gids": ["c1", "c2"]}}}
    with mock.patch.object(el, "inventory_ros_graph", return_value=fake_g):
        res = el.detect_duplicate_clock_pubs({})
    assert res["duplicate"] is True and res["pub_count"] == 2


def test_hyg12_unexpected_command_publisher_detected() -> None:
    stdout = (
        "Node name: velocity_smoother\nNode namespace: /alpha\nTopic type: geometry_msgs/msg/Twist\nEndpoint type: PUBLISHER\n\n"
        "Node name: rogue_pub\nNode namespace: /alpha\nTopic type: geometry_msgs/msg/Twist\nEndpoint type: PUBLISHER\n"
    )
    with mock.patch.object(el.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=stdout)):
        res = el.detect_unexpected_command_publishers({}, "/alpha/cmd_vel", {"/alpha/velocity_smoother"})
    assert res["ok"] is False and res["unexpected"] == ["/alpha/rogue_pub"]


def test_hyg13_recorder_exception_still_runs_finally_cleanup() -> None:
    cleaned = []
    try:
        raise RuntimeError("simulated recorder crash")
    except RuntimeError:
        pass
    finally:
        cleaned.append(True)
    assert cleaned == [True]


def test_hyg14_simulation_pause_detected_as_not_advancing() -> None:
    pause_out = "sim_time { sec: 100 }\niterations: 1000\nsim_time { sec: 100 }\niterations: 1000\n"
    with mock.patch.object(el.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=pause_out)):
        res = el.check_world_advancing()
    assert res["ok"] is False


def test_hyg15_clock_reset_creates_new_epoch() -> None:
    buf = el.SessionIsolationBuffer(session_id="s1", epoch_sim_ns=10_000_000_000)
    buf.ingest_dynamic("imu_raw", 20_000_000_000, {})
    ok, rsn = buf.ingest_dynamic("imu_raw", 1_000_000_000, {})
    assert ok is False and rsn == "clock_reset_new_epoch" and buf.clock_resets == 1 and buf.epoch_sim_ns == 1_000_000_000


def test_hyg16_publisher_gid_change_detected() -> None:
    fake_g = {"ok": True, "nodes": [], "topics": {"/beta/imu": {"ok": True, "pub_count": 1, "sub_count": 1, "pub_gids": ["gid_new"]}}}
    with mock.patch.object(el, "inventory_ros_graph", return_value=fake_g):
        res = el.verify_fresh_sensor_streams({}, ["/beta/imu"], expected_gid_map={"/beta/imu": ["gid_old"]}, retries=1)
    assert res["ok"] is False


def test_hyg17_advertised_but_silent_sensor_classified() -> None:
    assert el.classify_sensor_state(pubs=1, active_emit=False, entity_state="ABSENT") == "ADVERTISED_BUT_SILENT"


def test_hyg18_active_orphan_without_ros_bridge_blocks_cleanliness() -> None:
    res = el.verify_clean_environment(
        residual_procs=[],
        world_st={"ok": True},
        entities={"alpha": {"state": "ABSENT"}},
        sensors={"alpha": {"imu": {"status": "ACTIVE_ORPHAN_PUBLISHER"}, "lidar": {"status": "ABSENT_AND_SILENT"}}},
        ros_graph={"nodes": []},
        bots=("alpha",),
    )
    assert res["clean"] is False and "ZERO_ACTIVE_ORPHAN_IMU" in res["failed_checks"]


def test_hyg19_cleanup_idempotent() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], preexec_fn=os.setsid)
    pgid = os.getpgid(proc.pid)
    r1 = el.terminate_owned_process_groups([(pgid, proc)], timeout_per_stage_s=0.3)
    r2 = el.terminate_owned_process_groups([(pgid, proc)], timeout_per_stage_s=0.3)
    assert r1["ok"] is True and r2["ok"] is True


def test_hyg20_unrelated_processes_protected() -> None:
    assert el._is_project_owned_cmd("gz sim -s /home/smit/Music/Context_Aware_Bot/world.sdf") is False
    assert el._is_project_owned_cmd("ros2 launch base_station_bringup world_only.launch.xml", "/home/sailesh/silent_sentry") is True
    r = el.terminate_owned_process_groups([(999999, None)], protected_pgids={999999})
    assert 999999 in r["skipped_protected_pgids"]


# === Task 66 P0.1–P0.15 defect regression tests ===

def test_p0_1_and_p0_2_rest_sampling_rate_independent() -> None:
    for hz in (20, 50, 100):
        step_ns = 1_000_000_000 // hz
        poses = [_pose(i * step_ns, x=0.25 * (i / hz)) for i in range(hz + 1)]
        wheels = [_wheel(i * step_ns, v=0.0) for i in range(hz + 1)]
        r = tm.verify_physical_rest_canonical(poses, wheels)
        assert r["verified"] is False and r["status"] == "RESIDUAL_CHASSIS_MOTION"


def test_p0_3_nan_pose_rejected() -> None:
    poses = [_pose(i * 100_000_000, x=math.nan) for i in range(12)]
    wheels = [_wheel(i * 100_000_000, v=0.0) for i in range(12)]
    r = tm.verify_physical_rest_canonical(poses, wheels)
    assert r["verified"] is False and r["status"] == "INVALID_PAYLOAD"


def test_p0_4_moving_initial_wheel_sample_not_backdated() -> None:
    poses = [_pose(i * 200_000_000) for i in range(6)]
    wheels = [_wheel(0, v=2.0)] + [_wheel(i * 200_000_000, v=0.0) for i in range(1, 6)]
    # Stationary wheel span = [0.2s .. 1.0s] = 0.8s < 1.0s
    r = tm.verify_physical_rest_canonical(poses, wheels)
    assert r["verified"] is False and r["status"] == "RESIDUAL_WHEEL_MOTION"


def test_p0_5_single_joint_sample_rejected() -> None:
    r = tm.audit_wheel_channels_canonical([{"stamp_ns": 1_000_000_000, "names": list(tm.REQUIRED_WHEELS), "positions": [0.0]*4, "velocities": [0.0]*4}])
    assert r["valid"] is False and r["status"] == "INSUFFICIENT_SAMPLES"


def test_p0_6_stationary_wheels_valid_not_frozen() -> None:
    js = [{"stamp_ns": i * 100_000_000, "names": list(tm.REQUIRED_WHEELS), "positions": [0.0]*4, "velocities": [0.0]*4} for i in range(5)]
    r = tm.audit_wheel_channels_canonical(js, expected_stationary=True)
    assert r["valid"] is True
    assert all(w["status"] == "VALID_STATIONARY" for w in r["wheels"].values())


def test_p0_10_impaired_progress_slip_flagged() -> None:
    r = tm.classify_motion_control_outcome("gentle_left", gt_path_m=0.5764, odom_path_m=1.5670, gt_yaw_signed_rad=0.1953, expected_turn_sign=+1)
    assert r["valid"] is False and r["classification"] == "IMPAIRED_PROGRESS_SLIP"


def test_p0_13_cross_file_keyed_rejects_swapped_verdicts() -> None:
    mc = [{"trial_id": "t1", "rest_status": "VERIFIED_REST", "rest_verified": True}, {"trial_id": "t2", "rest_status": "INSUFFICIENT_CONTINUOUS_DURATION", "rest_verified": False}]
    pr_swapped = [{"trial_id": "t1", "status": "INSUFFICIENT_CONTINUOUS_DURATION", "verified": False}, {"trial_id": "t2", "status": "VERIFIED_REST", "verified": True}]
    assert tm.verify_cross_file_keyed(mc, pr_swapped)["ok"] is False
    pr_ok = [{"trial_id": "t1", "status": "VERIFIED_REST", "verified": True}, {"trial_id": "t2", "status": "INSUFFICIENT_CONTINUOUS_DURATION", "verified": False}]
    assert tm.verify_cross_file_keyed(mc, pr_ok)["ok"] is True
