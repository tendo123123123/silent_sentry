"""Task 46 P7 deliberate corruption tests for live fleet replay verifier v5."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task46_replay_verify import verify_live_fleet_run


def _make_fleet_fixture(tmp_path: Path) -> Path:
    rd = tmp_path / "fleet_ok"
    rd.mkdir(parents=True, exist_ok=True)
    wlist = ["base_front_left_wheel_joint", "base_front_right_wheel_joint", "base_back_left_wheel_joint", "base_back_right_wheel_joint"]
    poses = [{"src_sim_s": round(10.0 + i * 0.1, 4), "x": min(8.0, i * 0.4), "y": 0.0, "yaw": 0.0, "model_name": "alpha"} for i in range(60)]
    wmag = [[p["src_sim_s"], 0.4 if p["src_sim_s"] < 12.2 else 0.0] for p in poses]
    wcmp = [[t, {w: v for w in wlist}] for t, v in wmag]
    (rd / "alpha_pose.jsonl").write_text("\n".join(json.dumps(p) for p in poses) + "\n")
    (rd / "alpha_trace.json").write_text(json.dumps({
        "robot_id": "alpha",
        "cmd_auth_hist": [{"sim_t_s": 10.5, "gids": ["aabbccdd"]}],
        "tf_provenance": [{"requested_sim_s": 11.0, "returned_sim_s": 11.0, "mode": "exact", "age_s": 0.0, "available": True}],
        "wheel_mag_hist": wmag,
        "wheel_cmp_hist": wcmp,
    }))
    (rd / "summary.json").write_text(json.dumps({
        "nav_stages": [{
            "stage": "M1_alpha_only",
            "robots": {
                "alpha": {
                    "robot_id": "alpha", "status": "SUCCEEDED", "action_uuid": "u1", "cancel_uuid": "",
                    "goal_xy": [8.0, 0.0], "phys_err_m": 0.0, "term_stop_verified": True,
                    "timeline": {"terminal_result_sim_s": 12.2, "stop_request_sim_s": 12.3, "verified_stop_sim_s": 15.0},
                }
            },
        }]
    }))
    return rd


def test_v5_accepts_clean_and_rejects_all_corruptions(tmp_path: Path):
    rd = _make_fleet_fixture(tmp_path)
    assert verify_live_fleet_run(rd)["ok"] is True

    # 1. Swapped trace robot_id
    tr = json.loads((rd / "alpha_trace.json").read_text())
    tr["robot_id"] = "beta"
    (rd / "alpha_trace.json").write_text(json.dumps(tr))
    assert not verify_live_fleet_run(rd)["ok"]

    # restore
    tr["robot_id"] = "alpha"
    # 2. Fabricated TF mode
    tr["tf_provenance"][0]["mode"] = "magic"
    (rd / "alpha_trace.json").write_text(json.dumps(tr))
    assert not verify_live_fleet_run(rd)["ok"]
    tr["tf_provenance"][0]["mode"] = "exact"

    # 3. Missing cmd auth GIDs
    tr["cmd_auth_hist"] = [{"sim_t_s": 10.5, "gids": []}]
    (rd / "alpha_trace.json").write_text(json.dumps(tr))
    assert not verify_live_fleet_run(rd)["ok"]
    tr["cmd_auth_hist"] = [{"sim_t_s": 10.5, "gids": ["aabbccdd"]}]
    (rd / "alpha_trace.json").write_text(json.dumps(tr))

    # 4. Mixed namespace in pose trace
    lines = (rd / "alpha_pose.jsonl").read_text().splitlines()
    p0 = json.loads(lines[0]); p0["model_name"] = "beta"
    (rd / "alpha_pose.jsonl").write_text("\n".join([json.dumps(p0)] + lines[1:]) + "\n")
    assert not verify_live_fleet_run(rd)["ok"]
    p0["model_name"] = "alpha"
    (rd / "alpha_pose.jsonl").write_text("\n".join([json.dumps(p0)] + lines[1:]) + "\n")

    # 5. Stop request before terminal result
    s = json.loads((rd / "summary.json").read_text())
    s["nav_stages"][0]["robots"]["alpha"]["timeline"]["stop_request_sim_s"] = 11.9
    (rd / "summary.json").write_text(json.dumps(s))
    assert not verify_live_fleet_run(rd)["ok"]

    # 6. Incorrect physical error
    s["nav_stages"][0]["robots"]["alpha"]["timeline"]["stop_request_sim_s"] = 12.3
    s["nav_stages"][0]["robots"]["alpha"]["phys_err_m"] = 5.5
    (rd / "summary.json").write_text(json.dumps(s))
    assert not verify_live_fleet_run(rd)["ok"]

    # 7. Altered outcome
    s["nav_stages"][0]["robots"]["alpha"]["phys_err_m"] = 0.0
    s["nav_stages"][0]["robots"]["alpha"]["status"] = "MAGIC"
    (rd / "summary.json").write_text(json.dumps(s))
    assert not verify_live_fleet_run(rd)["ok"]
