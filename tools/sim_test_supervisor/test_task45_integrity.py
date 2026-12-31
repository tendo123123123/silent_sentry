"""Task 45 P1/P6 regression & deliberate corruption tests."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from task45_measurement import (
    compute_causal_goal_timeline,
    compute_split_tf_rmse,
    find_earliest_causal_verified_stop,
)
from task45_replay_verify import verify_robot_record_v4


def _make_clean_fixture(tmp_path: Path, robot_id: str = "alpha", uuid: str = "aaaa1111"):
    rdir = tmp_path / robot_id
    rdir.mkdir(parents=True, exist_ok=True)
    poses = []
    wheel_mag = []
    wheel_cmp = []
    wlist = [
        "base_front_left_wheel_joint",
        "base_front_right_wheel_joint",
        "base_back_left_wheel_joint",
        "base_back_right_wheel_joint",
    ]
    for i in range(60):
        t = 10.0 + i * 0.1
        x = min(5.0, i * 0.25)  # moves 0->5.0 by t=12.0, then stationary
        poses.append({"src_sim_s": round(t, 4), "x": x, "y": 0.0, "yaw": 0.0, "model_name": robot_id})
        vel = 0.5 if i < 20 else 0.0
        wheel_mag.append([round(t, 4), vel])
        wheel_cmp.append([round(t, 4), {w: vel for w in wlist}])
    (rdir / "source_pose_samples.jsonl").write_text("\n".join(json.dumps(p) for p in poses) + "\n")
    (rdir / "full_trace.json").write_text(json.dumps({
        "cmd_auth_hist": [{"sim_t_s": 10.5, "publisher_count": 1, "nodes": [f"/{robot_id}/velocity_smoother"], "gids": ["01020304"]}],
        "tf_provenance": [
            {"requested_sim_s": 11.0, "returned_sim_s": 11.0, "mode": "exact", "age_s": 0.0, "available": True, "x": 2.5, "y": 0.0},
            {"requested_sim_s": 12.0, "returned_sim_s": 11.95, "mode": "fallback", "age_s": 0.05, "available": True, "x": 5.0, "y": 0.0},
        ],
        "wp_stop_windows": [{"wp_id": "SESSION_TERM", "t_stop_req": 12.2, "t_eval": 15.0}],
        "wheel_mag_hist": wheel_mag,
        "wheel_cmp_hist": wheel_cmp,
    }))
    summary = {
        "exp_id": f"exp_{robot_id}",
        "session_id": f"sess_{robot_id}",
        "robot_id": robot_id,
        "action_status": "SUCCEEDED",
        "action_uuid": uuid,
        "goal_xy": [5.0, 0.0],
        "result_sim_s": 12.1,
        "phys_err_m": 0.0,
        "term_stop_verified": True,
        "timeline": {
            "stop_request_sim_s": 12.2,
            "sustained_rest_start_sim_s": 12.5,
            "verified_stop_sim_s": 15.0,
        },
    }
    return summary, rdir


def test_p1_causal_timeline_and_earliest_stop():
    poses = [{"src_sim_s": round(10.0 + i * 0.1, 4), "x": min(5.0, i * 0.2), "y": 0.0, "yaw": 0.0} for i in range(80)]
    wlist = ["base_front_left_wheel_joint", "base_front_right_wheel_joint", "base_back_left_wheel_joint", "base_back_right_wheel_joint"]
    wmag = [(p["src_sim_s"], 0.4 if p["src_sim_s"] < 12.5 else 0.0) for p in poses]
    wcmp = [(t, {w: v for w in wlist}) for t, v in wmag]
    gt_ch = [(p["src_sim_s"], p["x"], p["y"], 0.0) for p in poses]
    stop = find_earliest_causal_verified_stop(wmag, gt_ch, 12.6, wheel_complete_hist=wcmp)
    assert stop["verified_stopped"] is True
    assert stop["verified_stop_sim_s"] > 12.6

    tl = compute_causal_goal_timeline(
        goal_xy=(5.0, 0.0),
        t_generated=9.9,
        t_dispatched=10.0,
        t_accepted=10.1,
        t_terminal=12.4,
        t_stop_req=12.6,
        p_all=poses,
        est_hist=[[p["src_sim_s"], p["x"], 0.0] for p in poses],
        cmd_hist=[[12.0, 0.4, 0.0], [12.7, 0.0, 0.0]],
        verified_stop_sim_s=stop["verified_stop_sim_s"],
    )
    assert tl["phys_closest_action_sim_s"] <= tl["terminal_result_sim_s"]
    assert tl["first_zero_cmd_after_stop_sim_s"] == 12.7
    assert tl["verified_stop_sim_s"] > tl["stop_request_sim_s"]
    assert "goal_check_est_2m_sim_s" not in tl

    # Backdated verified_stop must be rejected to None
    tl_bad = compute_causal_goal_timeline(
        goal_xy=(5.0, 0.0), t_generated=None, t_dispatched=10.0, t_accepted=10.1,
        t_terminal=12.4, t_stop_req=12.6, p_all=poses, est_hist=[], cmd_hist=[], verified_stop_sim_s=12.6,
    )
    assert tl_bad["verified_stop_sim_s"] is None


def test_p1_split_tf_rmse():
    gt = [(1.0, 1.0, 0.0), (2.0, 2.0, 0.0)]
    recs = [
        {"requested_sim_s": 1.0, "returned_sim_s": 1.0, "mode": "exact", "age_s": 0.0, "available": True, "x": 1.5, "y": 0.0},
        {"requested_sim_s": 2.0, "returned_sim_s": 1.9, "mode": "fallback", "age_s": 0.1, "available": True, "x": 4.0, "y": 0.0},
        {"requested_sim_s": 3.0, "returned_sim_s": None, "mode": "unavailable", "age_s": None, "available": False},
    ]
    out = compute_split_tf_rmse(recs, gt)
    assert out["exact_cnt"] == 1 and out["fallback_cnt"] == 1 and out["unavailable_cnt"] == 1
    assert out["rmse_exact_only_m"] == 0.5
    assert out["rmse_fallback_inclusive_diag_m"] > out["rmse_exact_only_m"]


def test_p6_v4_accepts_clean_and_rejects_all_10_corruptions(tmp_path: Path):
    base_s, rdir = _make_clean_fixture(tmp_path, "alpha", "uuid-alpha")
    assert verify_robot_record_v4(base_s, rdir, expected_robot_id="alpha", peer_uuids={"uuid-beta"})["ok"] is True

    # 1. Swapped Alpha/Beta trajectory
    s1 = copy.deepcopy(base_s)
    s1["robot_id"] = "beta"
    assert not verify_robot_record_v4(s1, rdir, expected_robot_id="beta")["ok"]

    # 2. Wrong robot identity
    assert not verify_robot_record_v4(base_s, rdir, expected_robot_id="beta")["ok"]

    # 3. Missing robot identity
    s3 = copy.deepcopy(base_s)
    s3.pop("robot_id")
    assert not verify_robot_record_v4(s3, rdir)["ok"]

    # 4. Corrupted terminal status
    s4 = copy.deepcopy(base_s)
    s4["action_status"] = "BOGUS_STATUS"
    assert not verify_robot_record_v4(s4, rdir)["ok"]

    # 5. Cross-robot cancellation UUID
    assert not verify_robot_record_v4(base_s, rdir, peer_uuids={"uuid-alpha"})["ok"]

    # 6. Missing stop evidence
    d6 = tmp_path / "c6"
    d6.mkdir()
    (d6 / "source_pose_samples.jsonl").write_text((rdir / "source_pose_samples.jsonl").read_text())
    ft6 = json.loads((rdir / "full_trace.json").read_text())
    ft6["wp_stop_windows"] = []
    (d6 / "full_trace.json").write_text(json.dumps(ft6))
    assert not verify_robot_record_v4(base_s, d6)["ok"]

    # 7. Incorrect physical error
    s7 = copy.deepcopy(base_s)
    s7["phys_err_m"] = 9.99
    assert not verify_robot_record_v4(s7, rdir)["ok"]

    # 8. Backdated stop verification
    s8 = copy.deepcopy(base_s)
    s8["timeline"]["verified_stop_sim_s"] = 12.1
    assert not verify_robot_record_v4(s8, rdir)["ok"]

    # 9. Incorrect TF provenance
    d9 = tmp_path / "c9"
    d9.mkdir()
    (d9 / "source_pose_samples.jsonl").write_text((rdir / "source_pose_samples.jsonl").read_text())
    ft9 = json.loads((rdir / "full_trace.json").read_text())
    ft9["tf_provenance"][0]["age_s"] = -0.25
    (d9 / "full_trace.json").write_text(json.dumps(ft9))
    assert not verify_robot_record_v4(base_s, d9)["ok"]

    # 10. Missing required publisher evidence
    d10 = tmp_path / "c10"
    d10.mkdir()
    (d10 / "source_pose_samples.jsonl").write_text((rdir / "source_pose_samples.jsonl").read_text())
    ft10 = json.loads((rdir / "full_trace.json").read_text())
    ft10["cmd_auth_hist"] = []
    (d10 / "full_trace.json").write_text(json.dumps(ft10))
    assert not verify_robot_record_v4(base_s, d10)["ok"]
