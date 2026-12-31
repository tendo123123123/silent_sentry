"""Task 49 M1 integrity suite:
- C1–C6 production SBLPCore / SBLPSessionManager independence controls
- Coverage evaluator math (footprint, proximity, spatial union, revisit, resolution sensitivity)
- Clean asynchronous 3-robot SBLP control (Alpha=2 wps, Beta=3 wps, Gamma=1 wp)
- ALL 20 mandatory Replay v8 deliberate corruption tests
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))

from sblp_planner.sblp_core import SBLPConfig, SBLPCore  # noqa: E402
from sblp_planner.sblp_session import SBLPSessionManager  # noqa: E402
from task49_coverage import compute_trajectory_diversity, evaluate_robot_and_fleet_coverage  # noqa: E402
from task49_replay_verify import DEFAULT_REGIONS, verify_async_sblp_fleet_v8  # noqa: E402

WLIST = [
    "base_front_left_wheel_joint",
    "base_front_right_wheel_joint",
    "base_back_left_wheel_joint",
    "base_back_right_wheel_joint",
]


# ── C1–C6: Production SBLPCore / Session Independence Controls ──────────────
def _sample_seq(seed: int, polygon: list[tuple[float, float]], start: tuple[float, float], n: int = 5):
    cfg = SBLPConfig(l_min=8.0, l_max=80.0, levy_beta=1.8, geofence_polygon=polygon)
    core = SBLPCore(cfg, rng=random.Random(seed))
    x, y, yaw = start[0], start[1], 0.0
    out = []
    for _ in range(n):
        wp = core.generate_waypoint(x, y, yaw)
        out.append((round(wp.x, 4), round(wp.y, 4), round(wp.step_len, 4)))
        x, y, yaw = wp.x, wp.y, wp.yaw
    return out


def test_c1_to_c6_sblp_independence_controls():
    poly_a = DEFAULT_REGIONS["alpha"]
    poly_b = DEFAULT_REGIONS["beta"]
    poly_c = DEFAULT_REGIONS["gamma"]
    # C1: Same seed, identical state & polygon -> reproducible
    assert _sample_seq(42, poly_a, (0.0, 0.0)) == _sample_seq(42, poly_a, (0.0, 0.0))
    # C2: Different seeds, identical state & polygon -> divergent sequences
    assert _sample_seq(42, poly_a, (0.0, 0.0)) != _sample_seq(101, poly_a, (0.0, 0.0))
    # C3: Same seed, shifted/different polygon shapes -> rejection-induced divergence
    s_a = _sample_seq(42, [(-25, -35), (50, -35), (50, 40), (-25, 40)], (0.0, 0.0))
    s_tight = _sample_seq(42, [(-15, -15), (15, -15), (15, 15), (-15, 15)], (0.0, 0.0))
    assert s_a != s_tight
    # C4: Different seeds and assigned regions -> independent
    assert _sample_seq(42, poly_a, (0.0, 0.0)) != _sample_seq(101, poly_b, (95.0, -15.0))
    assert _sample_seq(101, poly_b, (95.0, -15.0)) != _sample_seq(2026, poly_c, (10.0, 80.0))
    # C5 & C6: Restarting or terminating one session does NOT affect peers
    sa = SBLPSessionManager("a_s1", 42)
    sb = SBLPSessionManager("b_s1", 101)
    sg = SBLPSessionManager("g_s1", 2026)
    sa.begin_goal(10.0, 0.0, 10.0, "levy", 1.0)
    sb.begin_goal(105.0, -15.0, 10.0, "levy", 1.0)
    sg.request_terminate("test_term", 2.0)
    assert sg.is_terminating_or_terminated is True
    assert sa.can_dispatch() is False  # busy, unaffected
    sa.on_goal_response(True, 1.1, action_uuid="a" * 32)
    sa.on_goal_result("SUCCEEDED", 5.0)
    assert sa.can_dispatch() is True
    assert sb.active_goal is not None


def test_coverage_and_diversity_math():
    poses = {
        "alpha": [{"src_sim_s": i * 0.5, "x": float(i), "y": 0.0, "yaw": 0.0} for i in range(21)],
        "beta": [{"src_sim_s": i * 0.5, "x": 95.0, "y": -15.0 + float(i) * 0.5, "yaw": 1.57} for i in range(21)],
        "gamma": [{"src_sim_s": i * 0.5, "x": 10.0 + float(i) * 0.4, "y": 80.0 + float(i) * 0.4, "yaw": 0.78} for i in range(21)],
    }
    cov1 = evaluate_robot_and_fleet_coverage(poses, DEFAULT_REGIONS, resolution_m=1.0)
    cov2 = evaluate_robot_and_fleet_coverage(poses, DEFAULT_REGIONS, resolution_m=2.0)
    assert cov1["fleet_union"]["inter_robot_overlap_m2"] == 0.0
    assert cov1["fleet_union"]["unique_fp_area_m2"] == pytest.approx(
        sum(cov1["per_robot"][b]["unique_fp_area_m2"] for b in ("alpha", "beta", "gamma")), abs=1e-6
    )
    assert cov1["per_robot"]["alpha"]["proximity_coverage_pct"]["5.0m"] > cov1["per_robot"]["alpha"]["fp_coverage_pct"]
    assert cov2["fleet_union"]["assigned_area_m2"] > 0.0
    div = compute_trajectory_diversity(poses)
    assert div["pairwise_translation_normalized_rmsd_m"]["alpha_beta"] > 5.0


# ── Clean Async 3-Robot Control (distinct wp counts: α=2, β=3, γ=1!) ────────
def _build_clean_async_3bot_v8(root: Path, *, with_fault: bool = False) -> Path:
    rd = root / "clean_async_v8"
    rd.mkdir(parents=True, exist_ok=True)
    specs = {
        "alpha": {"seed": 42, "eid": 1, "start": (0.0, 0.0), "wps": [(10.0, 0.0), (15.0, 5.0)]},
        "beta":  {"seed": 101, "eid": 2, "start": (95.0, -15.0), "wps": [(100.0, -15.0), (105.0, -10.0), (110.0, -15.0)]},
        "gamma": {"seed": 2026, "eid": 3, "start": (10.0, 80.0), "wps": [(20.0, 85.0)]},
    }
    poses_by_bot = {}
    uuid_i = 1
    for b, sp in specs.items():
        sx, sy = sp["start"]
        poses = [
            {"name": b, "entity_id": sp["eid"], "stamp_ns": int(round((10.0 + i * 0.2) * 1e9)),
             "src_sim_s": round(10.0 + i * 0.2, 4), "x": sx + min(5.0, i * 0.1), "y": sy, "yaw": 0.0}
            for i in range(60)
        ]
        poses_by_bot[b] = poses
        (rd / f"{b}_pose.jsonl").write_text("".join(json.dumps(p) + "\n" for p in poses))
        wmag = [[p["src_sim_s"], 0.3 if p["src_sim_s"] < 18.0 else 0.0] for p in poses]
        wcmp = [[t, {w: v for w in WLIST}] for t, v in wmag]

        evs = []
        acts = []
        for wi, (gx, gy) in enumerate(sp["wps"], start=1):
            wid = f"{b}_wp{wi}"
            uid = f"{uuid_i:032x}"; uuid_i += 1
            t_d = round(10.2 + (wi - 1) * 2.0, 2)
            t_r = round(t_d + 1.5, 2)
            ng = min(poses, key=lambda p: abs(p["src_sim_s"] - t_r))
            pe = round(math.hypot(ng["x"] - gx, ng["y"] - gy), 4)
            evs.extend([
                {"session_id": f"{b}_s1", "seed": sp["seed"], "wp_id": wid, "event": "DISPATCHED", "source": "levy", "target": [gx, gy], "sim_t_s": t_d},
                {"session_id": f"{b}_s1", "seed": sp["seed"], "wp_id": wid, "event": "ACCEPTED", "action_uuid": uid, "sim_t_s": round(t_d + 0.1, 2)},
                {"session_id": f"{b}_s1", "seed": sp["seed"], "wp_id": wid, "event": "SUCCEEDED", "action_uuid": uid, "sim_t_s": t_r},
            ])
            acts.append({"wp_id": wid, "action_uuid": uid, "source": "levy", "goal_xy": [gx, gy], "status": "SUCCEEDED", "phys_err_m": pe})
        (rd / f"{b}_sblp_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
        (rd / f"{b}_trace.json").write_text(json.dumps({
            "robot_id": b, "seed": sp["seed"], "polygon_version": 0,
            "cmd_auth_hist": [{"sim_t_s": 11.0, "publisher_count": 1}],
            "tf_provenance": [{"requested_sim_s": 11.0, "returned_sim_s": 11.0, "mode": "exact", "age_s": 0.0, "available": True}],
            "watchdog_hist": [{"sim_s": 11.0, "terminated": False, "verdict": "OK"}],
            "watchdog_all_ok": True,
            "reported_crossings": 0,
            "session_duration_sim_s": round(poses[-1]["src_sim_s"] - poses[0]["src_sim_s"], 4),
            "actions": acts,
            "wheel_mag_hist": wmag,
            "wheel_cmp_hist": wcmp,
            "final_stop_verified": True,
            "final_stop_request_sim_s": 18.2,
            "final_verified_stop_sim_s": 21.0,
        }))

    cov = evaluate_robot_and_fleet_coverage(poses_by_bot, DEFAULT_REGIONS, resolution_m=1.0)
    summ = {
        "exp_id": "synthetic_async_v8",
        "expected_robots": ["alpha", "beta", "gamma"],
        "expected_seeds": {"alpha": 42, "beta": 101, "gamma": 2026},
        "expected_polygon_versions": {"alpha": 0, "beta": 0, "gamma": 0},
        "regions": {k: [list(pt) for pt in v] for k, v in DEFAULT_REGIONS.items()},
        "coverage_summary": {"resolution_m": 1.0, "fleet_union_fp_pct": cov["fleet_union"]["fp_coverage_pct"]},
        "min_pair_clearance_m": {"alpha_beta": 94.75, "alpha_gamma": 79.657, "beta_gamma": 125.949},
        "fault_interruption": {"verified_interruption": True} if with_fault else None,
    }
    (rd / "summary.json").write_text(json.dumps(summ))
    return rd


def test_v8_clean_async_control(tmp_path: Path):
    rd = _build_clean_async_3bot_v8(tmp_path)
    res = verify_async_sblp_fleet_v8(rd)
    assert res["ok"] is True, res["errors"]
    assert res["robots"]["alpha"]["actions_dispatched"] == 2
    assert res["robots"]["beta"]["actions_dispatched"] == 3
    assert res["robots"]["gamma"]["actions_dispatched"] == 1


@pytest.mark.parametrize("mut_id,expected_tag", [
    (1, "missing_robot:gamma"),
    (2, "swapped_robot_trace"),
    (3, "seed_mismatch"),
    (4, "modified_waypoint_coords"),
    (5, "waypoint_gen_mismatch"),
    (6, "hardcoded_goal_as_sblp"),
    (7, "duplicate_action_uuid"),
    (8, "incorrect_cancel_response"),
    (9, "missing_terminal_result"),
    (10, "missing_stop_evidence"),
    (11, "incorrect_physical_error"),
    (12, "incorrect_coverage_pct"),
    (13, "nonmonotonic_pose_timestamp"),
    (14, "polygon_version_mismatch"),
    (15, "false_tf_exactness"),
    (16, "incorrect_pairwise_clearance"),
    (17, "unreported_boundary_crossing"),
    (18, "fabricated_watchdog_success"),
    (19, "session_duration_mismatch"),
    (20, "removed_sensor_interruption"),
])
def test_v8_rejects_all_20_mandatory_corruptions(tmp_path: Path, mut_id: int, expected_tag: str):
    rd = _build_clean_async_3bot_v8(tmp_path, with_fault=(mut_id == 20))
    s = json.loads((rd / "summary.json").read_text())
    ta = json.loads((rd / "alpha_trace.json").read_text())
    tb = json.loads((rd / "beta_trace.json").read_text())

    if mut_id == 1:
        (rd / "gamma_trace.json").unlink()
    elif mut_id == 2:
        ta["robot_id"] = "beta"
    elif mut_id == 3:
        ta["seed"] = 999
    elif mut_id == 4:
        ta["actions"][0]["goal_xy"] = [42.0, 42.0]
    elif mut_id == 5:
        ta["actions"].append(dict(ta["actions"][0], wp_id="fake_wp", action_uuid="f" * 32))
    elif mut_id == 6:
        ta["actions"][0]["source"] = "hardcoded_script"
    elif mut_id == 7:
        tb["actions"][0]["action_uuid"] = ta["actions"][0]["action_uuid"]
    elif mut_id == 8:
        ta["actions"][0]["status"] = "CANCELED"
        ta["actions"][0]["cancel_return_code"] = 99
        evs = [json.loads(l) for l in (rd / "alpha_sblp_events.jsonl").read_text().splitlines() if l.strip()]
        evs[2]["event"] = "CANCELED"
        (rd / "alpha_sblp_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
    elif mut_id == 9:
        ta["actions"][0]["status"] = "PENDING"
    elif mut_id == 10:
        ta["final_stop_verified"] = False
    elif mut_id == 11:
        ta["actions"][0]["phys_err_m"] = 0.01
    elif mut_id == 12:
        s["coverage_summary"]["fleet_union_fp_pct"] = 99.9
    elif mut_id == 13:
        ps = [json.loads(l) for l in (rd / "alpha_pose.jsonl").read_text().splitlines() if l.strip()]
        ps[10]["stamp_ns"] = ps[5]["stamp_ns"]
        (rd / "alpha_pose.jsonl").write_text("".join(json.dumps(p) + "\n" for p in ps))
    elif mut_id == 14:
        ta["polygon_version"] = 7
    elif mut_id == 15:
        ta["tf_provenance"][0]["returned_sim_s"] = 5.0
    elif mut_id == 16:
        s["min_pair_clearance_m"]["alpha_beta"] = 1.0
    elif mut_id == 17:
        ps = [json.loads(l) for l in (rd / "alpha_pose.jsonl").read_text().splitlines() if l.strip()]
        ps[20]["x"] = -40.0
        (rd / "alpha_pose.jsonl").write_text("".join(json.dumps(p) + "\n" for p in ps))
    elif mut_id == 18:
        ta["watchdog_hist"][0]["terminated"] = True
        ta["watchdog_all_ok"] = True
    elif mut_id == 19:
        ta["session_duration_sim_s"] = 999.0
    elif mut_id == 20:
        s["fault_interruption"] = None

    (rd / "summary.json").write_text(json.dumps(s))
    if mut_id != 1:
        (rd / "alpha_trace.json").write_text(json.dumps(ta))
    (rd / "beta_trace.json").write_text(json.dumps(tb))

    res = verify_async_sblp_fleet_v8(rd, require_sensor_interruption=(mut_id == 20))
    assert res["ok"] is False, f"Corruption #{mut_id} ({expected_tag}) was NOT rejected!"
    assert any(expected_tag in e for e in res["errors"]), f"#{mut_id}: expected '{expected_tag}' in {res['errors']}"
