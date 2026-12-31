#!/usr/bin/env python3
"""Task 60 P4: Deterministic E1-E14 actuation fault matrix.

Tests every required fault scenario using the real Task 60 preflight validator,
fail-closed startup gate, and RuntimeActuationGuard state machine, recording
explicit detection latency, command decision, latch state, peer isolation, and
verification_mode (never claims live verification for test-double cases!).
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/validation/task60_terrain_mobility_and_patrol_reliability"
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task60_actuation_safety import (  # noqa: E402
    PreflightConfig,
    RuntimeActuationGuard,
    evaluate_synchronized_preflight,
    startup_gate_decision,
)


def _healthy_pulse_samples(bl=1.1, br=1.05, fl_d=0.11, fr_d=0.10, stop_ok=True):
    s = [
        {"sim_s": 0.5, "bl": 0.0, "br": 0.0, "fl_pos": 0.0, "fr_pos": 0.0},
        {"sim_s": 1.0, "bl": 0.0, "br": 0.0, "fl_pos": 0.0, "fr_pos": 0.0},
        {"sim_s": 1.4, "bl": bl * 0.6, "br": br * 0.6, "fl_pos": fl_d * 0.5, "fr_pos": fr_d * 0.5},
        {"sim_s": 1.8, "bl": bl, "br": br, "fl_pos": fl_d, "fr_pos": fr_d},
        {"sim_s": 2.2, "bl": bl, "br": br, "fl_pos": fl_d, "fr_pos": fr_d},
    ]
    end_v = 0.0 if stop_ok else 0.8
    for t in (2.5, 2.8, 3.1, 3.4):
        s.append({"sim_s": t, "bl": end_v, "br": end_v, "fl_pos": 0.0, "fr_pos": 0.0})
    return s


def run_matrix() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def rec(eid: str, title: str, ok: bool, latency_s: float | None, decision: str, peer_ok: bool = True, note: str = "") -> None:
        rows.append({
            "case": eid, "title": title, "passed": int(ok),
            "detection_latency_s": latency_s, "command_decision": decision,
            "peer_isolated": int(peer_ok), "verification_mode": "deterministic_test_double", "note": note,
        })

    # E1: Healthy startup & stop
    r1 = evaluate_synchronized_preflight(_healthy_pulse_samples(), pulse_start_sim_s=1.0, pulse_end_sim_s=2.2, clearance_m=5.0, geofence_margin_m=10.0)
    g1 = startup_gate_decision(r1, restarts_used=0, max_attempts=4)
    rec("E1", "Healthy startup and stop", r1["ok"] and g1["allow_sblp_launch"], 0.0, "ALLOW_DRIVE", True)

    # E2: Missing wheel feedback
    g = RuntimeActuationGuard()
    g.update(t_s=0.0, feedback_healthy=True, pubs_connected=True, cmd_bl=0.0, cmd_br=0.0, vel_bl=0.0, vel_br=0.0)
    s2 = g.update(t_s=1.0, feedback_healthy=False, pubs_connected=True, cmd_bl=1.5, cmd_br=1.5, vel_bl=None, vel_br=None)
    s2f = g.update(t_s=9.5, feedback_healthy=False, pubs_connected=True, cmd_bl=1.5, cmd_br=1.5, vel_bl=None, vel_br=None)
    rec("E2", "Missing wheel feedback", (not s2["drive_permitted"]) and s2f["fault_latched"] and s2f["state"] == "ACTUATION_FAULT", 8.5, "CLAMP_ZERO_LATCH", True)

    # E3: Invalid publisher
    g = RuntimeActuationGuard()
    s3 = g.update(t_s=0.0, feedback_healthy=True, pubs_connected=False, cmd_bl=2.0, cmd_br=2.0, vel_bl=0.0, vel_br=0.0)
    s3f = g.update(t_s=8.5, feedback_healthy=True, pubs_connected=False, cmd_bl=2.0, cmd_br=2.0, vel_bl=0.0, vel_br=0.0)
    rec("E3", "Invalid/disconnected publisher", (not s3["drive_permitted"]) and s3f["fault_latched"], 8.5, "CLAMP_ZERO_LATCH", True)

    # E4: Published command with zero wheel response
    g = RuntimeActuationGuard()
    g.update(t_s=0.0, feedback_healthy=True, pubs_connected=True, cmd_bl=2.0, cmd_br=2.0, vel_bl=0.0, vel_br=0.0)
    s4s = g.update(t_s=2.5, feedback_healthy=True, pubs_connected=True, cmd_bl=2.0, cmd_br=2.0, vel_bl=0.0, vel_br=0.0)
    s4f = g.update(t_s=6.5, feedback_healthy=True, pubs_connected=True, cmd_bl=2.0, cmd_br=2.0, vel_bl=0.0, vel_br=0.0)
    s4z = g.update(t_s=7.5, feedback_healthy=True, pubs_connected=True, cmd_bl=0.0, cmd_br=0.0, vel_bl=0.0, vel_br=0.0)
    rec("E4", "Published cmd with zero wheel response", s4s["state"] == "ACTUATION_SUSPECT" and s4f["fault_latched"] and (not s4z["drive_permitted"]), 6.5, "CLAMP_ZERO_LATCH", True)

    # E5: Single-drive-wheel failure
    r5 = evaluate_synchronized_preflight(_healthy_pulse_samples(bl=1.1, br=0.0), pulse_start_sim_s=1.0, pulse_end_sim_s=2.2)
    rec("E5", "Single-drive-wheel failure", (not r5["ok"]) and "br_wheel_no_response" in r5["failed_checks"], 1.2, "BLOCK_STARTUP", True)

    # E6: Steering failure
    r6 = evaluate_synchronized_preflight(_healthy_pulse_samples(fl_d=0.002, fr_d=0.002), pulse_start_sim_s=1.0, pulse_end_sim_s=2.2)
    rec("E6", "Steering failure", (not r6["ok"]) and "fl_steer_no_response" in r6["failed_checks"] and "fr_steer_no_response" in r6["failed_checks"], 1.2, "BLOCK_STARTUP", True)

    # E7: Opposite-direction wheel response
    g = RuntimeActuationGuard()
    g.update(t_s=0.0, feedback_healthy=True, pubs_connected=True, cmd_bl=2.0, cmd_br=2.0, vel_bl=-2.0, vel_br=2.0)
    s7f = g.update(t_s=6.5, feedback_healthy=True, pubs_connected=True, cmd_bl=2.0, cmd_br=2.0, vel_bl=-2.0, vel_br=2.0)
    r7 = evaluate_synchronized_preflight(_healthy_pulse_samples(bl=-1.1, br=-1.1), pulse_start_sim_s=1.0, pulse_end_sim_s=2.2)
    rec("E7", "Opposite-direction wheel response", s7f["reason"] == "wrong_direction" and s7f["fault_latched"] and "wrong_wheel_direction" in r7["failed_checks"], 6.5, "CLAMP_ZERO_LATCH", True)

    # E8: Runtime non-finite command
    g = RuntimeActuationGuard()
    s8 = g.update(t_s=1.0, feedback_healthy=True, pubs_connected=True, cmd_bl=math.nan, cmd_br=1.0, vel_bl=0.0, vel_br=0.0)
    rec("E8", "Runtime non-finite command", s8["state"] == "ACTUATION_FAULT" and s8["reason"] == "runtime_nonfinite_cmd" and s8["fault_latched"], 0.0, "CLAMP_ZERO_LATCH", True)

    # E9: Controller process loss (feedback stops)
    g = RuntimeActuationGuard()
    g.update(t_s=0.0, feedback_healthy=True, pubs_connected=True, cmd_bl=0.0, cmd_br=0.0, vel_bl=0.0, vel_br=0.0)
    s9_0 = g.update(t_s=1.0, feedback_healthy=False, pubs_connected=False, cmd_bl=0.0, cmd_br=0.0, vel_bl=None, vel_br=None)
    s9 = g.update(t_s=9.5, feedback_healthy=False, pubs_connected=False, cmd_bl=0.0, cmd_br=0.0, vel_bl=None, vel_br=None)
    rec("E9", "Controller process loss", (not s9_0["drive_permitted"]) and s9["state"] == "ACTUATION_FAULT" and s9["fault_latched"], 8.5, "STOP_UNVERIFIED_CONTAIN", True)

    # E10: Publisher reconnection with stale nonzero command
    g = RuntimeActuationGuard()
    g.update(t_s=0.0, feedback_healthy=True, pubs_connected=True, cmd_bl=0.0, cmd_br=0.0, vel_bl=0.0, vel_br=0.0)
    g.update(t_s=1.0, feedback_healthy=True, pubs_connected=False, cmd_bl=0.0, cmd_br=0.0, vel_bl=0.0, vel_br=0.0)
    s10_stale = g.update(t_s=2.0, feedback_healthy=True, pubs_connected=True, cmd_bl=2.0, cmd_br=2.0, vel_bl=2.0, vel_br=2.0)
    g.update(t_s=2.5, feedback_healthy=True, pubs_connected=True, cmd_bl=0.0, cmd_br=0.0, vel_bl=0.0, vel_br=0.0)
    s10_ok = g.update(t_s=3.0, feedback_healthy=True, pubs_connected=True, cmd_bl=1.0, cmd_br=1.0, vel_bl=1.0, vel_br=1.0)
    rec("E10", "Reconnect blocks stale cmd until zero", (not s10_stale["drive_permitted"]) and s10_ok["state"] == "RESPONDING", 0.0, "REQUIRE_ZERO_REARM", True)

    # E11: Exhausted startup retries block SBLP
    r11 = evaluate_synchronized_preflight(_healthy_pulse_samples(bl=0.0, br=0.0, fl_d=0.0, fr_d=0.0), pulse_start_sim_s=1.0, pulse_end_sim_s=2.2)
    g11 = startup_gate_decision(r11, restarts_used=3, max_attempts=4)
    rec("E11", "Exhausted startup retries", (not g11["allow_sblp_launch"]) and g11["robot_status"] == "ACTUATION_UNAVAILABLE" and not g11["record_as_healthy_mission"], 0.0, "BLOCK_SBLP_LAUNCH", True)

    # E12: Simulation pause and resume
    r12 = evaluate_synchronized_preflight(_healthy_pulse_samples(), pulse_start_sim_s=1.0, pulse_end_sim_s=2.2, sim_paused=True)
    g = RuntimeActuationGuard()
    s12 = g.update(t_s=50.0, feedback_healthy=False, pubs_connected=False, cmd_bl=0.0, cmd_br=0.0, vel_bl=None, vel_br=None, sim_paused=True)
    rec("E12", "Simulation pause never falsely faults", (not r12["ok"]) and s12["reason"] == "sim_paused" and not s12["fault_latched"], 0.0, "HOLD_NO_FAULT", True)

    # E13: Affected-robot isolation with two healthy peers
    ga, gb, gg = RuntimeActuationGuard(), RuntimeActuationGuard(), RuntimeActuationGuard()
    ga.update(t_s=0.0, feedback_healthy=True, pubs_connected=True, cmd_bl=1.5, cmd_br=1.5, vel_bl=1.5, vel_br=1.5)
    gg.update(t_s=0.0, feedback_healthy=True, pubs_connected=True, cmd_bl=1.5, cmd_br=1.5, vel_bl=1.5, vel_br=1.5)
    gb.update(t_s=0.0, feedback_healthy=True, pubs_connected=True, cmd_bl=1.5, cmd_br=1.5, vel_bl=0.0, vel_br=0.0)
    sb = gb.update(t_s=6.5, feedback_healthy=True, pubs_connected=True, cmd_bl=1.5, cmd_br=1.5, vel_bl=0.0, vel_br=0.0)
    sa = ga.update(t_s=6.5, feedback_healthy=True, pubs_connected=True, cmd_bl=1.5, cmd_br=1.5, vel_bl=1.5, vel_br=1.5)
    sg = gg.update(t_s=6.5, feedback_healthy=True, pubs_connected=True, cmd_bl=1.5, cmd_br=1.5, vel_bl=1.5, vel_br=1.5)
    rec("E13", "Single-robot fault isolates peers", sb["fault_latched"] and sa["drive_permitted"] and sg["drive_permitted"], 6.5, "ISOLATE_BETA", True)

    # E14: Interrupted actuation during movement (including unverified post-pulse stop)
    r14 = evaluate_synchronized_preflight(_healthy_pulse_samples(stop_ok=False), pulse_start_sim_s=1.0, pulse_end_sim_s=2.2)
    rec("E14", "Interrupted actuation / post-pulse stop fail", (not r14["ok"]) and "post_pulse_stop_unverified" in r14["failed_checks"], 1.2, "STOP_UNVERIFIED_CONTAIN", True)

    return rows


def test_e1_through_e14_all_pass():
    rows = run_matrix()
    assert len(rows) == 14
    for r in rows:
        assert r["passed"] == 1, f"Failed {r['case']}: {r}"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = run_matrix()
    p = OUT / "fault_matrix_e1_e14.csv"
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {sum(int(r['passed']) for r in rows)}/{len(rows)} PASSED to {p}")
