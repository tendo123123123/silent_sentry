"""Task 47 P1/P7 tests: physical motion overlap + ALL 12 external probe mutations + 7 v5 checks + 1-robot control."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task47_motion import compute_physical_overlap_and_clearances, polygon_clearance_m, rot_corners
from task47_replay_verify import verify_live_fleet_run_v6

ROBOTS = {"alpha": (0.0, 0.0), "beta": (30.0, -10.0), "gamma": (60.0, -20.0)}


def _build_clean_3bot(root: Path) -> Path:
    rd = root / "clean3"
    rd.mkdir(parents=True, exist_ok=True)
    wlist = ["base_front_left_wheel_joint", "base_front_right_wheel_joint", "base_back_left_wheel_joint", "base_back_right_wheel_joint"]
    records = {}
    for idx, (bot, (dx, dy)) in enumerate(ROBOTS.items(), start=1):
        poses = [
            {"name": bot, "entity_id": idx, "stamp_ns": int(round((10.0 + i * 0.1) * 1e9)),
             "src_sim_s": round(10.0 + i * 0.1, 4), "x": dx + min(8.0, i * 0.4), "y": dy, "yaw": 0.0}
            for i in range(60)
        ]
        wmag = [[p["src_sim_s"], 0.4 if p["src_sim_s"] < 12.2 else 0.0] for p in poses]
        wcmp = [[t, {w: v for w in wlist}] for t, v in wmag]
        (rd / f"{bot}_pose.jsonl").write_text("".join(json.dumps(p) + "\n" for p in poses))
        (rd / f"{bot}_trace.json").write_text(json.dumps({
            "robot_id": bot,
            "cmd_auth_hist": [{"sim_t_s": 10.5, "gids": [f"{idx:032x}"]}],
            "tf_provenance": [{"requested_sim_s": 11.0, "returned_sim_s": 11.0, "mode": "exact", "age_s": 0.0, "available": True}],
            "wheel_mag_hist": wmag,
            "wheel_cmp_hist": wcmp,
        }))
        uid = f"{idx:032x}"
        (rd / f"{bot}_action_events.jsonl").write_text(json.dumps({"action_uuid": uid, "event": "RESULT", "status": "SUCCEEDED", "sim_s": 12.2}) + "\n")
        records[bot] = {
            "robot_id": bot, "status": "SUCCEEDED", "action_uuid": uid, "cancel_uuid": "", "cancel_rc": None,
            "goal_xy": [dx + 8.0, dy], "phys_err_m": 0.0, "phys_err_settled_m": 0.0, "term_stop_verified": True,
            "timeline": {"goal_dispatched_sim_s": 10.0, "goal_accepted_sim_s": 10.1, "terminal_result_sim_s": 12.2, "stop_request_sim_s": 12.3, "verified_stop_sim_s": 15.0},
        }
    step = (30.0 ** 2 + 10.0 ** 2) ** 0.5
    (rd / "summary.json").write_text(json.dumps({
        "exp_id": "synthetic_m7", "expected_robots": list(ROBOTS),
        "nav_stages": [{
            "stage": "M7_all_three_simultaneous_1", "pass": True, "robots": records,
            "moving_together_s": 2.0,
            "min_pair_sep_m": {"alpha_beta": step, "alpha_gamma": 2 * step, "beta_gamma": step},
        }],
    }))
    return rd


def test_clean_3bot_and_1bot_controls(tmp_path: Path):
    rd3 = _build_clean_3bot(tmp_path / "t3")
    r3 = verify_live_fleet_run_v6(rd3)
    assert r3["ok"] is True, r3["errors"]

    # Valid single-robot control
    rd1 = _build_clean_3bot(tmp_path / "t1")
    s1 = json.loads((rd1 / "summary.json").read_text())
    s1["expected_robots"] = ["alpha"]
    s1["nav_stages"][0]["stage"] = "M1_alpha_only"
    s1["nav_stages"][0]["robots"] = {"alpha": s1["nav_stages"][0]["robots"]["alpha"]}
    s1["nav_stages"][0]["expected_robots"] = ["alpha"]
    s1["nav_stages"][0]["moving_together_s"] = 0.0
    (rd1 / "summary.json").write_text(json.dumps(s1))
    r1 = verify_live_fleet_run_v6(rd1)
    assert r1["ok"] is True, r1["errors"]


@pytest.mark.parametrize("mutation,expected_tag", [
    ("missing_gamma_trace", "missing_robot_trace:gamma"),
    ("missing_gamma_record", "missing_robot_record:gamma"),
    ("no_navigation_stages", "no_navigation_stages"),
    ("valid_status_swap", "valid_status_swap"),
    ("missing_action_uuid", "missing_action_uuid"),
    ("cancel_without_response_uuid", "cancel_without_response_uuid"),
    ("false_exact_transform", "false_exact_transform"),
    ("negative_pair_distance", "negative_pair_distance"),
    ("impossible_overlap", "impossible_overlap"),
    ("removed_stop_evidence", "removed_stop_evidence"),
    ("wrong_settled_error", "wrong_settled_error"),
    ("duplicate_action_uuid", "duplicate_action_uuid"),
])
def test_v6_rejects_all_12_external_probe_mutations(tmp_path: Path, mutation: str, expected_tag: str):
    rd = _build_clean_3bot(tmp_path)
    s = json.loads((rd / "summary.json").read_text())
    st = s["nav_stages"][0]
    a = st["robots"]["alpha"]
    b = st["robots"]["beta"]

    if mutation == "missing_gamma_trace":
        (rd / "gamma_trace.json").unlink()
    elif mutation == "missing_gamma_record":
        st["robots"].pop("gamma")
    elif mutation == "no_navigation_stages":
        s["nav_stages"] = []
    elif mutation == "valid_status_swap":
        a["status"] = "ABORTED"
    elif mutation == "missing_action_uuid":
        a["action_uuid"] = ""
    elif mutation == "cancel_without_response_uuid":
        a["status"] = "CANCELED"
        a["cancel_uuid"] = ""
        ev = json.loads((rd / "alpha_action_events.jsonl").read_text().strip())
        ev["status"] = "CANCELED"
        (rd / "alpha_action_events.jsonl").write_text(json.dumps(ev) + "\n")
    elif mutation == "false_exact_transform":
        tr = json.loads((rd / "alpha_trace.json").read_text())
        tr["tf_provenance"][0]["returned_sim_s"] = 5.0
        (rd / "alpha_trace.json").write_text(json.dumps(tr))
    elif mutation == "negative_pair_distance":
        st["min_pair_sep_m"]["alpha_beta"] = -1.5
    elif mutation == "impossible_overlap":
        st["moving_together_s"] = 999.0
    elif mutation == "removed_stop_evidence":
        a["timeline"].pop("verified_stop_sim_s")
        a["term_stop_verified"] = False
        tr = json.loads((rd / "alpha_trace.json").read_text())
        tr["wheel_mag_hist"] = []
        tr["wheel_cmp_hist"] = []
        (rd / "alpha_trace.json").write_text(json.dumps(tr))
    elif mutation == "wrong_settled_error":
        a["phys_err_settled_m"] = 7.77
    elif mutation == "duplicate_action_uuid":
        b["action_uuid"] = a["action_uuid"]

    (rd / "summary.json").write_text(json.dumps(s))
    res = verify_live_fleet_run_v6(rd)
    assert res["ok"] is False, f"{mutation} was not rejected!"
    assert any(expected_tag in e for e in res["errors"]), f"{mutation}: expected '{expected_tag}' in {res['errors']}"


def test_physical_overlap_and_clearance_edge_cases():
    # Two robots moving simultaneously for 1.0 s, third stationary -> overlap 0.0 s
    def mk(name, eid, x0, v):
        return [{"name": name, "entity_id": eid, "stamp_ns": int(round(i * 50_000_000)), "x": x0 + v * (i * 0.05), "y": 0.0, "yaw": 0.0} for i in range(60)]
    rep_async = compute_physical_overlap_and_clearances(
        {"alpha": mk("alpha", 1, 0.0, 0.5), "beta": mk("beta", 2, 10.0, 0.5), "gamma": mk("gamma", 3, 20.0, 0.0)},
        500_000_000, 2_000_000_000,
    )
    assert rep_async["physical_overlap_s"] == 0.0

    # All 3 moving at 0.5 m/s -> full overlap
    rep_all = compute_physical_overlap_and_clearances(
        {"alpha": mk("alpha", 1, 0.0, 0.5), "beta": mk("beta", 2, 10.0, 0.5), "gamma": mk("gamma", 3, 20.0, 0.5)},
        500_000_000, 2_000_000_000,
    )
    assert rep_all["physical_overlap_s"] >= 1.4
    assert rep_all["min_clearance_m"]["alpha_beta"]["m"] > 8.0

    # Overlapping rectangles return exact 0.0 clearance
    assert polygon_clearance_m(rot_corners(0, 0, 0), rot_corners(0.2, 0.1, 0.1)) == 0.0

    # Dropout gap creates excluded_s instead of extrapolating
    drop_g = [p for p in mk("gamma", 3, 20.0, 0.5) if not (1_000_000_000 <= p["stamp_ns"] <= 1_400_000_000)]
    rep_drop = compute_physical_overlap_and_clearances(
        {"alpha": mk("alpha", 1, 0.0, 0.5), "beta": mk("beta", 2, 10.0, 0.5), "gamma": drop_g},
        500_000_000, 2_000_000_000,
    )
    assert rep_drop["excluded_s"] > 0.0
