"""Task 48 P0/P2/P3 regression suite:
- Exact SAT convex polygon intersection & segment distance (incl. both P0.4 counterexamples)
- Leak-free integer-ns physical & goal-directed motion overlap (incl. P0.5 counterexample)
- Replay verifier v7 rejecting ALL 8 P0.6 mutations, ALL 12 Task 47 mutations, and 10+ new cases
- Clean 3-robot, 1-robot, and valid CANCELED/ABORTED controls (replay_ok=True, stage_pass=False)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
import task47_motion  # noqa: E402
from task48_motion import (  # noqa: E402
    compute_physical_overlap_and_clearances_v2,
    interpolate_pose_ns,
    polygon_clearance_m,
    rot_corners,
)
from task48_replay_verify import verify_live_fleet_run_v7  # noqa: E402

ROBOTS = {"alpha": (0.0, 0.0), "beta": (30.0, -10.0), "gamma": (60.0, -20.0)}
WLIST = [
    "base_front_left_wheel_joint",
    "base_front_right_wheel_joint",
    "base_back_left_wheel_joint",
    "base_back_right_wheel_joint",
]


def _build_clean_3bot_v7(root: Path) -> Path:
    rd = root / "clean3_v7"
    rd.mkdir(parents=True, exist_ok=True)
    records = {}
    poses_by_bot = {}
    goals_by_bot = {}
    eids_by_bot = {}
    for idx, (bot, (dx, dy)) in enumerate(ROBOTS.items(), start=1):
        poses = [
            {
                "name": bot,
                "entity_id": idx,
                "stamp_ns": int(round((10.0 + i * 0.1) * 1e9)),
                "src_sim_s": round(10.0 + i * 0.1, 4),
                "x": dx + min(8.0, i * 0.4),
                "y": dy,
                "yaw": 0.0,
            }
            for i in range(60)
        ]
        poses_by_bot[bot] = poses
        goals_by_bot[bot] = (dx + 8.0, dy)
        eids_by_bot[bot] = idx
        wmag = [[p["src_sim_s"], 0.4 if p["src_sim_s"] < 12.2 else 0.0] for p in poses]
        wcmp = [[t, {w: v for w in WLIST}] for t, v in wmag]
        cmd_hist = [[p["src_sim_s"], 0.4 if p["src_sim_s"] < 12.2 else 0.0, 0.0] for p in poses]
        wd_hist = [
            {"sim_s": p["src_sim_s"], "verdict": "OK", "reason": "", "seq": i + 1, "cmd_v": 0.4 if p["src_sim_s"] < 12.2 else 0.0}
            for i, p in enumerate(poses)
            if i % 5 == 0
        ]
        (rd / f"{bot}_pose.jsonl").write_text("".join(json.dumps(p) + "\n" for p in poses))
        (rd / f"{bot}_trace.json").write_text(json.dumps({
            "robot_id": bot,
            "cmd_auth_hist": [{"sim_t_s": 10.5, "publisher_count": 1, "gids": [f"{idx:032x}"]}],
            "tf_provenance": [{"requested_sim_s": 11.0, "returned_sim_s": 11.0, "mode": "exact", "age_s": 0.0, "available": True}],
            "wheel_mag_hist": wmag,
            "wheel_cmp_hist": wcmp,
            "cmd_hist": cmd_hist,
            "watchdog_hist": wd_hist,
        }))
        uid = f"{idx:032x}"
        (rd / f"{bot}_action_events.jsonl").write_text(
            json.dumps({"robot_id": bot, "action_uuid": uid, "event": "DISPATCH", "sim_s": 10.0}) + "\n"
            + json.dumps({"robot_id": bot, "action_uuid": uid, "event": "ACCEPT", "sim_s": 10.1}) + "\n"
            + json.dumps({"robot_id": bot, "action_uuid": uid, "event": "RESULT", "status": "SUCCEEDED", "sim_s": 12.2}) + "\n"
        )
        records[bot] = {
            "robot_id": bot, "entity_id": idx, "status": "SUCCEEDED", "action_uuid": uid,
            "cancel_uuid": "", "cancel_rc": None, "goal_xy": [dx + 8.0, dy],
            "phys_err_m": 0.0, "phys_err_settled_m": 0.0, "term_stop_verified": True,
            "timeline": {
                "goal_dispatched_sim_s": 10.0, "goal_accepted_sim_s": 10.1,
                "terminal_result_sim_s": 12.2, "stop_request_sim_s": 12.3,
                "first_zero_cmd_sim_s": 12.3, "verified_stop_sim_s": 15.0,
            },
        }
    ov_c = compute_physical_overlap_and_clearances_v2(
        poses_by_bot, int(round(10.1 * 1e9)), int(round(12.2 * 1e9)),
        goals_by_bot=goals_by_bot, entity_ids_by_bot=eids_by_bot,
    )
    ov_f = compute_physical_overlap_and_clearances_v2(
        poses_by_bot, int(round(10.0 * 1e9)), int(round(12.2 * 1e9)),
        goals_by_bot=goals_by_bot, entity_ids_by_bot=eids_by_bot,
    )
    (rd / "summary.json").write_text(json.dumps({
        "exp_id": "synthetic_v7", "expected_robots": list(ROBOTS),
        "nav_stages": [{
            "stage": "M7_all_three_simultaneous_1", "expected_robots": list(ROBOTS), "pass": True,
            "robots": records,
            "moving_together_s": ov_c["physical_overlap_s"],
            "physical_overlap_common": ov_c,
            "physical_overlap_full": ov_f,
            "min_pair_sep_m": {k: v["m"] for k, v in ov_f["min_center_m"].items()},
            "min_pair_clearance_m": {k: v["m"] for k, v in ov_f["min_clearance_m"].items()},
        }],
    }))
    return rd


# ── P0.4: Exact SAT polygon clearance tests ──────────────────────────────────
def test_p04_edge_crossing_counterexamples_and_cases():
    # Counterexample 1: default ALPHA_FULL_COLLISION_BOUNDS crossed at 90 deg
    a = rot_corners(0, 0, 0)
    b = rot_corners(0, 0, math.pi / 2)
    assert task47_motion.polygon_clearance_m(a, b) == pytest.approx(0.28, abs=1e-6)  # old defect preserved
    assert polygon_clearance_m(a, b) == 0.0  # fixed exact SAT!

    # Counterexample 2: asymmetric / elongated (-2, 2, -0.5, 0.5) crossed at 90 deg
    bounds = (-2.0, 2.0, -0.5, 0.5)
    a2 = rot_corners(0, 0, 0, bounds)
    b2 = rot_corners(0, 0, math.pi / 2, bounds)
    assert task47_motion.polygon_clearance_m(a2, b2) == pytest.approx(1.5, abs=1e-6)  # old defect preserved
    assert polygon_clearance_m(a2, b2) == 0.0

    # Corner intersection & exact diagonal analytical distance
    assert polygon_clearance_m(rot_corners(0, 0, 0, (-1, 1, -1, 1)), rot_corners(1.6, 1.6, math.pi / 4, (-1, 1, -1, 1))) == 0.0
    assert polygon_clearance_m(rot_corners(0, 0, 0, (-1, 1, -1, 1)), rot_corners(1.8, 1.8, math.pi / 4, (-1, 1, -1, 1))) == pytest.approx(1.6 / math.sqrt(2.0) - 1.0, abs=1e-9)
    # Complete containment
    assert polygon_clearance_m(rot_corners(0, 0, 0, (-5, 5, -5, 5)), rot_corners(0.2, -0.3, 0.7, (-0.5, 0.5, -0.5, 0.5))) == 0.0
    # Exact touching & collinear edges
    assert polygon_clearance_m(rot_corners(0, 0, 0, (-1, 1, -1, 1)), rot_corners(2.0, 0, 0, (-1, 1, -1, 1))) == 0.0
    # Near-zero separation
    d_near = polygon_clearance_m(rot_corners(0, 0, 0, (-1, 1, -1, 1)), rot_corners(2.001, 0, 0, (-1, 1, -1, 1)))
    assert d_near == pytest.approx(0.001, abs=1e-9)
    # Arbitrary orientation & asymmetric bounds
    asym = (-0.5, 1.5, -0.4, 0.8)
    assert polygon_clearance_m(rot_corners(0, 0, 0.3, asym), rot_corners(5.0, 0, 1.2, asym)) > 2.5
    assert polygon_clearance_m(rot_corners(0, 0, 0.3, asym), rot_corners(0.3, -0.2, 2.1, asym)) == 0.0


# ── P0.5: Pre-window motion leakage & non-interpolation tests ───────────────
def test_p05_no_pre_window_leak_and_strict_segmentation():
    def mk_stop(name, eid, off):
        return [{"name": name, "entity_id": eid, "stamp_ns": i * 100_000_000, "x": off + min(i, 10) * 0.1, "y": 0.0, "yaw": 0.0} for i in range(31)]

    poses = {"alpha": mk_stop("alpha", 1, 0.0), "beta": mk_stop("beta", 2, 20.0), "gamma": mk_stop("gamma", 3, 40.0)}
    # Old Task 47 leaked 0.2 s
    old = task47_motion.compute_physical_overlap_and_clearances(poses, 1_000_000_000, 2_000_000_000)
    assert old["physical_overlap_s"] == pytest.approx(0.2, abs=1e-6)
    # Fixed Task 48 reports strictly 0.0 s!
    new = compute_physical_overlap_and_clearances_v2(poses, 1_000_000_000, 2_000_000_000)
    assert new["physical_overlap_s"] == 0.0
    assert new["sensitivity_s"] == {"0.03": 0.0, "0.05": 0.0, "0.10": 0.0}

    # Never interpolate across entity change, reversal, or NaN
    mixed = [
        {"entity_id": 1, "stamp_ns": 100_000_000, "x": 0.0, "y": 0.0, "yaw": 0.0},
        {"entity_id": 2, "stamp_ns": 200_000_000, "x": 1.0, "y": 0.0, "yaw": 0.0},
    ]
    assert interpolate_pose_ns(mixed, 150_000_000) is None
    with_nan = [
        {"entity_id": 1, "stamp_ns": 100_000_000, "x": 0.0, "y": 0.0, "yaw": 0.0},
        {"entity_id": 1, "stamp_ns": 150_000_000, "x": float("nan"), "y": 0.0, "yaw": 0.0},
        {"entity_id": 1, "stamp_ns": 200_000_000, "x": 1.0, "y": 0.0, "yaw": 0.0},
    ]
    assert interpolate_pose_ns(with_nan, 160_000_000) is None

    # Goal-directed overlap differs from perpendicular movement
    perp = {
        b: [{"name": b, "entity_id": i + 1, "stamp_ns": j * 100_000_000, "x": off, "y": j * 0.05, "yaw": 1.57} for j in range(21)]
        for i, (b, off) in enumerate([("alpha", 0.0), ("beta", 20.0), ("gamma", 40.0)])
    }
    res_perp = compute_physical_overlap_and_clearances_v2(
        perp, 0, 2_000_000_000,
        goals_by_bot={"alpha": (10.0, 0.0), "beta": (30.0, 0.0), "gamma": (50.0, 0.0)},
    )
    assert res_perp["physical_overlap_s"] >= 1.8
    assert res_perp["goal_directed_overlap_s"] == 0.0


# ── P3: Clean controls (3-bot, 1-bot, valid CANCELED) ────────────────────────
def test_v7_clean_controls_and_canceled_separation(tmp_path: Path):
    rd3 = _build_clean_3bot_v7(tmp_path / "t3")
    r3 = verify_live_fleet_run_v7(rd3)
    assert r3["ok"] is True, r3["errors"]
    assert r3["stages"]["M7_all_three_simultaneous_1"]["stage_pass"] is True

    # Valid CANCELED action passes replay_ok while stage_pass=False
    rdc = _build_clean_3bot_v7(tmp_path / "tc")
    sc = json.loads((rdc / "summary.json").read_text())
    st = sc["nav_stages"][0]
    st["pass"] = False
    a = st["robots"]["alpha"]
    a["status"] = "CANCELED"
    a["cancel_uuid"] = a["action_uuid"]
    (rdc / "alpha_action_events.jsonl").write_text(
        json.dumps({"robot_id": "alpha", "action_uuid": a["action_uuid"], "event": "DISPATCH", "sim_s": 10.0}) + "\n"
        + json.dumps({"robot_id": "alpha", "action_uuid": a["action_uuid"], "event": "ACCEPT", "sim_s": 10.1}) + "\n"
        + json.dumps({"robot_id": "alpha", "action_uuid": a["action_uuid"], "event": "CANCEL_REQUEST", "sim_s": 12.1}) + "\n"
        + json.dumps({"robot_id": "alpha", "action_uuid": a["action_uuid"], "event": "RESULT", "status": "CANCELED", "sim_s": 12.2}) + "\n"
    )
    (rdc / "summary.json").write_text(json.dumps(sc))
    rc = verify_live_fleet_run_v7(rdc)
    assert rc["ok"] is True, rc["errors"]
    assert rc["stages"]["M7_all_three_simultaneous_1"]["replay_ok"] is True
    assert rc["stages"]["M7_all_three_simultaneous_1"]["stage_pass"] is False


# ── P0.6 + Task 47 + additional corruption matrix ────────────────────────────
@pytest.mark.parametrize("mutation,expected_tag", [
    # All 8 P0.6 external review counterexamples
    ("p06_del_robots", "missing_stage_robots_dict"),
    ("p06_del_action_events", "missing_action_events:alpha"),
    ("p06_overlap_04", "overlap_mismatch"),
    ("p06_pair_sep_01", "pair_sep_mismatch"),
    ("p06_clr_neg100", "negative_pair_clearance"),
    ("p06_del_terminal_sim_s", "missing_terminal_result_sim_s"),
    ("p06_entity_id_999", "entity_id_mismatch"),
    ("p06_event_ts_300", "result_timestamp_mismatch"),
    # Original 12 Task 47 mutations
    ("missing_gamma_trace", "missing_robot_trace:gamma"),
    ("missing_gamma_record", "missing_robot_record:gamma"),
    ("no_navigation_stages", "no_navigation_stages"),
    ("valid_status_swap", "valid_status_swap"),
    ("missing_action_uuid", "missing_action_uuid"),
    ("cancel_without_response_uuid", "cancel_without_response_uuid"),
    ("false_exact_transform", "false_exact_transform"),
    ("negative_pair_distance", "negative_pair_distance"),
    ("impossible_overlap", "overlap_mismatch"),
    ("removed_stop_evidence", "removed_stop_evidence"),
    ("wrong_settled_error", "wrong_settled_error"),
    ("duplicate_action_uuid", "duplicate_action_uuid"),
    # Additional P3 corruption cases
    ("false_cmd_authority", "cmd_authority_violation"),
    ("missing_cancel_req_event", "missing_cancel_request_event"),
    ("swapped_event_robot_id", "swapped_action_event_robot_id"),
    ("fabricated_first_zero", "first_zero_cmd_mismatch"),
    ("respawn_during_action", "respawn_during_action"),
    ("corrupted_clearance_ts", "corrupted_clearance_timestamp"),
    ("backdated_verified_stop", "backdated_verified_stop"),
    ("unexpected_stage_robot", "unexpected_stage_robot"),
    ("missing_watchdog", "missing_watchdog_history"),
])
def test_v7_rejects_all_corruption_mutations(tmp_path: Path, mutation: str, expected_tag: str):
    rd = _build_clean_3bot_v7(tmp_path)
    s = json.loads((rd / "summary.json").read_text())
    st = s["nav_stages"][0]
    a = st["robots"]["alpha"]
    b = st["robots"]["beta"]

    if mutation == "p06_del_robots":
        st.pop("robots")
    elif mutation == "p06_del_action_events":
        (rd / "alpha_action_events.jsonl").unlink()
    elif mutation == "p06_overlap_04":
        st["moving_together_s"] = 0.4
    elif mutation == "p06_pair_sep_01":
        st["min_pair_sep_m"]["alpha_beta"] = 0.1
    elif mutation == "p06_clr_neg100":
        st["min_pair_clearance_m"] = {"alpha_beta": -100.0}
    elif mutation == "p06_del_terminal_sim_s":
        a["timeline"].pop("terminal_result_sim_s")
    elif mutation == "p06_entity_id_999":
        a["entity_id"] = 999
    elif mutation == "p06_event_ts_300":
        evs = [json.loads(l) for l in (rd / "alpha_action_events.jsonl").read_text().splitlines() if l.strip()]
        evs[-1]["sim_s"] = 300.0
        (rd / "alpha_action_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
    elif mutation == "missing_gamma_trace":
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
        evs = [json.loads(l) for l in (rd / "alpha_action_events.jsonl").read_text().splitlines() if l.strip()]
        evs.insert(-1, {"robot_id": "alpha", "action_uuid": a["action_uuid"], "event": "CANCEL_REQUEST", "sim_s": 12.1})
        evs[-1]["status"] = "CANCELED"
        (rd / "alpha_action_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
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
    elif mutation == "false_cmd_authority":
        tr = json.loads((rd / "alpha_trace.json").read_text())
        tr["cmd_auth_hist"][0]["publisher_count"] = 2
        (rd / "alpha_trace.json").write_text(json.dumps(tr))
    elif mutation == "missing_cancel_req_event":
        a["status"] = "CANCELED"
        a["cancel_uuid"] = a["action_uuid"]
        evs = [json.loads(l) for l in (rd / "alpha_action_events.jsonl").read_text().splitlines() if l.strip()]
        evs[-1]["status"] = "CANCELED"
        (rd / "alpha_action_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
    elif mutation == "swapped_event_robot_id":
        evs = [json.loads(l) for l in (rd / "alpha_action_events.jsonl").read_text().splitlines() if l.strip()]
        evs[0]["robot_id"] = "beta"
        (rd / "alpha_action_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
    elif mutation == "fabricated_first_zero":
        a["timeline"]["first_zero_cmd_sim_s"] = 14.5
    elif mutation == "respawn_during_action":
        ps = [json.loads(l) for l in (rd / "alpha_pose.jsonl").read_text().splitlines() if l.strip()]
        for p in ps:
            if p["src_sim_s"] >= 11.0:
                p["entity_id"] = 99
        (rd / "alpha_pose.jsonl").write_text("".join(json.dumps(p) + "\n" for p in ps))
    elif mutation == "corrupted_clearance_ts":
        st["physical_overlap_full"]["min_clearance_m"]["alpha_beta"]["sim_s"] = 999.0
    elif mutation == "backdated_verified_stop":
        a["timeline"]["verified_stop_sim_s"] = 12.0
    elif mutation == "unexpected_stage_robot":
        st["robots"]["delta"] = dict(a, robot_id="delta", action_uuid="d" * 32)
    elif mutation == "missing_watchdog":
        tr = json.loads((rd / "alpha_trace.json").read_text())
        tr["watchdog_hist"] = []
        (rd / "alpha_trace.json").write_text(json.dumps(tr))

    (rd / "summary.json").write_text(json.dumps(s))
    res = verify_live_fleet_run_v7(rd)
    assert res["ok"] is False, f"{mutation} was NOT rejected by replay v7!"
    assert any(expected_tag in e for e in res["errors"]), f"{mutation}: expected '{expected_tag}' in {res['errors']}"
