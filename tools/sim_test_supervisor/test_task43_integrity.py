#!/usr/bin/env python3
"""Task 43 permanent regression tests:
  - P0.4: G9 event emission on BOTH TERMINATING and TERMINATED states
  - P0.5: BOTH external footprint counterexamples (seed-7 AND (9.31,0,0) camera bumper)
  - P0.6 / P3: ALL 7 external corruption cases caught by task43_replay_verify
    (and verified missed by task42_replay_verify where applicable!)
  - P4: G7 missing/stale pose and G8 pending-response callback behavior via real
    SBLPGoalGenerator methods (clearly labeled ROS-free callback integration test)
  - P2: Real campaign control-flow failed-stop halt (no toy local should_continue!)
  - P2: Containment evaluator separates update-induced exclusion vs movement-induced crossing
"""

from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))

from sblp_planner.sblp_core import (  # noqa: E402
    ALPHA_FOOTPRINT_BOUNDS,
    ALPHA_FULL_COLLISION_BOUNDS,
    SBLPConfig,
    SBLPCore,
    evaluate_trajectory_containment,
    footprint_in_polygon,
)
from sblp_planner.sblp_goal_generator import SBLPGoalGenerator  # noqa: E402
from sblp_planner.sblp_session import SBLPSessionManager, SessionState  # noqa: E402
import task42_replay_verify  # noqa: E402
import task43_replay_verify  # noqa: E402


# ── P0.4 & P2.1: G9 event emission on TERMINATING and TERMINATED ─────────────
@pytest.mark.parametrize("state", [SessionState.TERMINATING, SessionState.TERMINATED])
def test_p0_4_g9_event_emitted_on_terminating_and_terminated(state: SessionState):
    fake = MagicMock(spec=SBLPGoalGenerator)
    fake.session_id = "s_g9"
    fake.seed = 42
    fake._polygon_version = 5
    fake.session = SBLPSessionManager(session_id="s_g9", seed=42)
    fake.session.state = state
    fake._event_pub = MagicMock()
    fake._sim_now_s = lambda: 12.5
    fake._publish_event = lambda rec, ev, extra=None: SBLPGoalGenerator._publish_event(fake, rec, ev, extra)
    msg = MagicMock(); msg.data = '{"polygon": [-10,-10,10,-10,10,10,-10,10]}'
    SBLPGoalGenerator._micro_burst_cb(fake, msg)
    assert fake._event_pub.publish.call_count == 1
    payload = json.loads(fake._event_pub.publish.call_args[0][0].data)
    assert payload["event"] == "GEOFENCE_UPDATE_IGNORED_TERMINATED"
    assert payload["session_state"] == state.value
    assert payload["polygon_version"] == 5


# ── P0.5 & P2.2/P2.3: BOTH external footprint counterexamples ────────────────
def test_p0_5_both_external_footprint_counterexamples():
    sq = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)]
    # Counterexample 1: seed-7 (chassis+wheels x=10.381 m > 10.0 m)
    cfg = SBLPConfig(
        l_min=8.0, l_max=80.0, levy_beta=1.8, turn_sigma_rad=1.4,
        reorient_probability=0.05, max_rejection_attempts=50,
        terrain_cost_threshold=0.8, terrain_path_resolution_m=1.0,
        geofence_polygon=sq,
    )
    core = SBLPCore(cfg, rng=random.Random(7), terrain_cost_fn=lambda x, y: 0.0)
    ok1, r1 = core._route_check_detail(0.0, 0.0, 9.6714226325, -0.6225019660, target_yaw=-0.0642764227)
    assert not ok1 and r1 == "terminal_footprint_outside"

    # Counterexample 2: (9.31, 0, 0) — body fits (9.995 <= 10.0) but RGB camera hits 10.010 m > 10.0 m!
    assert footprint_in_polygon(9.31, 0.0, 0.0, sq, bounds=ALPHA_FOOTPRINT_BOUNDS) is True
    assert footprint_in_polygon(9.31, 0.0, 0.0, sq, bounds=ALPHA_FULL_COLLISION_BOUNDS) is False
    ok2, r2 = core._route_check_detail(0.0, 0.0, 9.31, 0.0, target_yaw=0.0)
    assert not ok2 and r2 == "terminal_footprint_outside"


def test_p2_containment_separates_update_exclusion_from_movement_crossing():
    big = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)]
    shifted = [(50.0, 50.0), (80.0, 50.0), (80.0, 80.0), (50.0, 80.0)]
    samples = [
        {"sim_t_s": 0.0, "x": 0.0, "y": 0.0, "yaw": 0.0},
        {"sim_t_s": 1.0, "x": 0.5, "y": 0.0, "yaw": 0.0},
        {"sim_t_s": 2.0, "x": 0.5, "y": 0.0, "yaw": 0.0},  # polygon jumps at t=2.0 -> update-induced!
    ]
    res = evaluate_trajectory_containment(samples, [(0.0, big, 0), (2.0, shifted, 1)], bounds=ALPHA_FULL_COLLISION_BOUNDS)
    assert res["update_induced_exclusions"] == 1
    assert res["movement_induced_crossings"] == 0

    samples_mov = [
        {"sim_t_s": 0.0, "x": 8.0, "y": 0.0, "yaw": 0.0},
        {"sim_t_s": 1.0, "x": 9.8, "y": 0.0, "yaw": 0.0},  # same polygon v0 -> movement-induced!
    ]
    res2 = evaluate_trajectory_containment(samples_mov, [(0.0, big, 0)], bounds=ALPHA_FULL_COLLISION_BOUNDS)
    assert res2["update_induced_exclusions"] == 0
    assert res2["movement_induced_crossings"] == 1


# ── P4: G7 missing/stale pose & G8 pending response on real SBLPGoalGenerator callback ──
def test_p4_g7_missing_pose_triggers_safety_hold():
    fake = MagicMock(spec=SBLPGoalGenerator)
    fake.session = SBLPSessionManager(session_id="g7", seed=42)
    fake.core = SBLPCore(SBLPConfig(geofence_polygon=[(-20, -20), (20, -20), (20, 20), (-20, 20)]))
    fake._polygon_version = 0
    fake._geofence_hold_reason = None
    fake.busy = False
    fake._current_pose = lambda: None
    fake._sim_now_s = lambda: 5.0
    fake._publish_session_state = MagicMock()
    fake.get_logger = MagicMock()
    msg = MagicMock(); msg.data = '{"polygon": [-15,-15,15,-15,15,15,-15,15]}'
    SBLPGoalGenerator._micro_burst_cb(fake, msg)
    assert fake._geofence_hold_reason == "geofence_update_missing_or_stale_pose"


def test_p4_g8_update_during_pending_response_sets_cancel_flag():
    fake = MagicMock(spec=SBLPGoalGenerator)
    fake.session_id = "g8"
    fake.seed = 42
    fake.session = SBLPSessionManager(session_id="g8", seed=42)
    rec = fake.session.begin_goal(15.0, 0.0, 15.0, "levy_flight", 1.0)
    assert fake.session.goal_pending_response is True
    fake.core = SBLPCore(SBLPConfig(geofence_polygon=[(-20, -20), (20, -20), (20, 20), (-20, 20)]))
    fake._polygon_version = 0
    fake._geofence_hold_reason = None
    fake.busy = True
    fake._active_goal_xy = (15.0, 0.0)
    fake._active_goal_yaw = 0.0
    fake._current_pose = lambda: (0.0, 0.0, 0.0)
    fake._sim_now_s = lambda: 1.02
    fake._event_pub = MagicMock()
    fake._publish_event = lambda r, e, extra=None: SBLPGoalGenerator._publish_event(fake, r, e, extra)
    fake._publish_session_state = MagicMock()
    fake.get_logger = MagicMock()
    msg = MagicMock(); msg.data = '{"polygon": [-5,-5,5,-5,5,5,-5,5]}'
    SBLPGoalGenerator._micro_burst_cb(fake, msg)
    assert fake.session.cancel_requested is True
    payload = json.loads(fake._event_pub.publish.call_args[0][0].data)
    assert payload["event"] == "CANCEL_PENDING_RESPONSE"


# ── P0.6 & P3: All 7 external corruption cases ──────────────────────────────
def _make_valid_session(tmp_path: Path):
    run_dir = tmp_path / "prod_ok"
    run_dir.mkdir()
    poses = [
        {"src_sim_s": round(0.1 * i, 2), "x": min(4.5, 0.45 * i), "y": 0.0, "yaw": 0.0}
        for i in range(30)
    ]
    (run_dir / "source_pose_samples.jsonl").write_text("\n".join(json.dumps(p) for p in poses) + "\n")
    wcmp = [
        [round(1.0 + 0.1 * i, 2), {
            "base_front_left_wheel_joint": 0.0,
            "base_front_right_wheel_joint": 0.0,
            "base_back_left_wheel_joint": 0.0,
            "base_back_right_wheel_joint": 0.0,
        }]
        for i in range(20)
    ]
    wmag = [[t, 0.0] for t, _ in wcmp]
    est = [[round(0.1 * i, 2), min(4.5, 0.45 * i) - 0.15, 0.0] for i in range(30)]
    ft = {
        "wheel_cmp_hist": wcmp,
        "wheel_mag_hist": wmag,
        "est_map_hist": est,
        "wp_stop_windows": [{"wp_idx": 0, "wp_id": "SESSION_TERM", "t_stop_req": 1.1, "t_eval": 2.8, "status": "TERMINATED"}],
        "sblp_events": [
            {"wp_id": "s_w001", "event": "DISPATCHED", "status": "DISPATCHED", "sim_t_s": 0.0},
            {"wp_id": "s_w001", "event": "SUCCEEDED", "status": "SUCCEEDED", "action_uuid": "uuid1234", "sim_t_s": 1.0},
        ],
        "polygon_timeline": [{"sim_t_s": 0.0, "version": 0, "polygon": [[-10, -10], [10, -10], [10, 10], [-10, 10]]}],
    }
    (run_dir / "full_trace.json").write_text(json.dumps(ft))
    summary = {
        "exp_id": "prod_ok",
        "fixture": "synth_prod",
        "production_sblp": True,
        "path_length_gt_m": 4.5,
        "term_stop_verified": True,
        "term_stop_reason": "verified_stopped",
        "containment": {"all_samples_contained": True},
        "wp_results": [{
            "wp_idx": 0, "wp_id": "s_w001", "action_uuid": "uuid1234",
            "req_goal_xy": [6.0, 0.0], "status": "SUCCEEDED",
            "dispatch_src_sim_s": 0.0, "result_src_sim_s": 1.0,
            "phys_err_m": 1.5, "est_err_m": 1.65, "loc_disc_m": 0.15,
            "phys_closest_m": 1.5, "phys_closest_lifecycle_m": 1.5,
        }],
    }
    return run_dir, summary, ft


def test_p3_task43_strict_replay_rejects_all_7_external_corruptions(tmp_path: Path):
    run_dir, summary, ft = _make_valid_session(tmp_path)
    base = task43_replay_verify.verify_session_strict_v2(summary, run_dir)
    assert base["ok"] is True and base["stop_verifier_executions"] == 1

    # 1. Missing SESSION_TERM stop window
    ft1 = copy.deepcopy(ft); ft1["wp_stop_windows"] = []
    (run_dir / "full_trace.json").write_text(json.dumps(ft1))
    assert not task43_replay_verify.verify_session_strict_v2(summary, run_dir)["ok"]

    # 2. Missing wheel histories
    ft2 = copy.deepcopy(ft); ft2["wheel_cmp_hist"] = []; ft2["wheel_mag_hist"] = []
    (run_dir / "full_trace.json").write_text(json.dumps(ft2))
    assert not task43_replay_verify.verify_session_strict_v2(summary, run_dir)["ok"]

    # 3. Missing terminal event
    ft3 = copy.deepcopy(ft); ft3["sblp_events"] = [ft["sblp_events"][0]]
    (run_dir / "full_trace.json").write_text(json.dumps(ft3))
    assert not task43_replay_verify.verify_session_strict_v2(summary, run_dir)["ok"]

    # 4. Missing polygon timeline
    ft4 = copy.deepcopy(ft); ft4["polygon_timeline"] = []
    (run_dir / "full_trace.json").write_text(json.dumps(ft4))
    assert not task43_replay_verify.verify_session_strict_v2(summary, run_dir)["ok"]

    # 5. Missing action UUID
    (run_dir / "full_trace.json").write_text(json.dumps(ft))
    s5 = copy.deepcopy(summary); s5["wp_results"][0]["action_uuid"] = None
    assert not task43_replay_verify.verify_session_strict_v2(s5, run_dir)["ok"]

    # 6. Estimated history displaced by 50 m
    ft6 = copy.deepcopy(ft); ft6["est_map_hist"] = [[t, x + 50.0, y] for t, x, y in ft["est_map_hist"]]
    (run_dir / "full_trace.json").write_text(json.dumps(ft6))
    assert not task43_replay_verify.verify_session_strict_v2(summary, run_dir)["ok"]

    # 7. Empty wp_results
    (run_dir / "full_trace.json").write_text(json.dumps(ft))
    s7 = copy.deepcopy(summary); s7["wp_results"] = []
    assert not task43_replay_verify.verify_session_strict_v2(s7, run_dir)["ok"]


def test_p0_6_task42_verifier_accepts_corruptions(tmp_path: Path):
    run_dir, summary, ft = _make_valid_session(tmp_path)
    # Task 42 silently passed empty wp_results + missing polygon_timeline + missing SESSION_TERM!
    ft_bad = copy.deepcopy(ft)
    ft_bad["wp_stop_windows"] = []
    ft_bad["polygon_timeline"] = []
    ft_bad["wheel_cmp_hist"] = []
    ft_bad["est_map_hist"] = [[t, x + 50.0, y] for t, x, y in ft["est_map_hist"]]
    (run_dir / "full_trace.json").write_text(json.dumps(ft_bad))
    s_bad = copy.deepcopy(summary); s_bad["wp_results"] = []
    assert task42_replay_verify.verify_session_strict(s_bad, run_dir)["ok"] is True


def test_p2_actual_campaign_stop_gate_halts_on_failed_stop():
    """Exercise the real run_schedule_with_stop_gate() control flow (no toy helper!)."""
    import task43_campaign
    called = []
    def fake_run(label):
        called.append(label)
        return {"exp_id": label, "term_stop_verified": label != "run_2", "term_stop_reason": "wheel_not_sustained"}

    rows, halted = task43_campaign.run_schedule_with_stop_gate([("run_1",), ("run_2",), ("run_3",)], fake_run)
    assert halted is True
    assert called == ["run_1", "run_2"]
    assert len(rows) == 2

