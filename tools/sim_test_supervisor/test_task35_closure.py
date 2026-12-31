#!/usr/bin/env python3
"""Task 35 P0 deterministic regression tests.

Covers EVERY targeted Task 34 closure defect:
  1. Causal duration-independent earliest stop verification across 2.0, 4.5, 7.5 s windows
     (plus transient-stop-then-motion case proving causal vs final streak distinction).
  2. Separated stop displacements (stop_req→rest, first_zero_cmd→rest, post-settlement,
     never mixing pre-zero motion, never zero-filling missing timestamps).
  3. Hardened strict Gazebo Pose_V parser:
       - `sec: junk`, `nsec: junk`, `sec: 1.5`
       - duplicate vector coordinate fields (`x: 1.0\n x: 2.0`)
       - multiple inline scalar fields (`x: 1.0 y: 2.0`, `sec: 1 nsec: 2`)
       - signed int64 nanosecond overflow (`sec: 9223372037`)
       - unexpected numeric fields in `stamp`, `position`, `orientation`
       - missing / malformed / duplicate entity IDs
       - repeated and reversed timestamp flagging + raw JSONL persistence
  4. Exact integer-nanosecond 10 ms post-termination dispatch boundary
     (`1.01 s - 1.00 s == 10_000_000 ns` -> `within_10ms`, NOT `after_10ms`!).
  5. Cancel-response receipt strictly separated from terminal CANCELED action result.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))

from nav_supervisor import REQUIRED_WHEELS  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver, parse_pose_v_strict  # noqa: E402
from task35_metrics import (  # noqa: E402
    bucket_post_term_dispatches_ns,
    compute_separated_displacements,
    extract_cancel_vs_terminal_times,
    find_earliest_verified_stop,
)


def _msg(stamp_body: str, pose_body: str) -> str:
    return f"header {{\n  stamp {{\n{stamp_body}\n  }}\n}}\npose {{\n{pose_body}\n}}\n"


def _pose(name="alpha", eid: int | str | None = 42, pos="x: 1.0\n    y: 2.0\n    z: 3.0", ori="w: 1.0") -> str:
    id_line = f"  id: {eid}\n" if eid is not None else ""
    p_blk = f"  position {{\n    {pos}\n  }}\n" if pos is not None else ""
    o_blk = f"  orientation {{\n    {ori}\n  }}\n" if ori is not None else ""
    return f'  name: "{name}"\n{id_line}{p_blk}{o_blk}'


def _make_decel_stop_stream(duration_s: float, dt: float = 0.1):
    """Identical motion profile:
      t in [0.0, 0.5): rolling forward at 0.5 m/s, wheels 2.0 rad/s (pre-rest motion)
      t >= 0.5: completely stationary at x=0.25 m, wheels 0.0 rad/s
    """
    n = int(round(duration_s / dt)) + 1
    wheel, wcomp, chassis = [], [], []
    for i in range(n):
        t = round(i * dt, 4)
        if t < 0.5:
            x = round(0.5 * t, 4)
            v = 2.0
        else:
            x = 0.25
            v = 0.0
        wheel.append((t, v))
        wcomp.append((t, {wn: v for wn in REQUIRED_WHEELS}))
        chassis.append((t, x, 0.0, 0.0))
    return wheel, wcomp, chassis


@pytest.mark.parametrize("duration_s", [2.0, 4.5, 7.5])
def test_01_causal_verification_independent_of_duration(duration_s):
    w, wc, c = _make_decel_stop_stream(duration_s)
    res = find_earliest_verified_stop(w, c, stop_request_t=0.0, eval_t=duration_s, wheel_complete_hist=wc)
    assert res["verified_stopped_at_final"] is True
    assert res["first_stationary_wheel_t_s"] == pytest.approx(0.5, abs=1e-6)
    assert res["final_stationary_interval_start_t_s"] == pytest.approx(0.5, abs=1e-6)
    assert res["earliest_causal_verified_t_s"] == pytest.approx(1.5, abs=1e-6)
    assert res["causal_verification_latency_s"] == pytest.approx(1.5, abs=1e-6)
    assert res["final_obs_t_s"] == pytest.approx(duration_s, abs=1e-6)


def test_02_causal_vs_final_streak_on_transient_false_stop():
    # Stops at [0.0, 1.3], moves briefly at 1.4..1.6, stops again at 1.7..3.5
    w, wc, c = [], [], []
    x = 0.0
    for i in range(36):
        t = round(i * 0.1, 4)
        moving = 1.4 <= t <= 1.6
        if moving:
            x = round(x + 0.2, 4)
        v = 1.5 if moving else 0.0
        w.append((t, v))
        wc.append((t, {wn: v for wn in REQUIRED_WHEELS}))
        c.append((t, x, 0.0, 0.0))
    res = find_earliest_verified_stop(w, c, stop_request_t=0.0, eval_t=3.5, wheel_complete_hist=wc)
    assert res["earliest_causal_verified_t_s"] == pytest.approx(1.0, abs=1e-6)
    assert res["final_streak_earliest_causal_verified_t_s"] == pytest.approx(2.7, abs=1e-6)
    assert res["final_stationary_interval_start_t_s"] == pytest.approx(1.7, abs=1e-6)


def test_03_separated_stop_displacements():
    chassis = [
        (0.0, 0.0, 0.0, 0.0),   # stop request
        (0.2, 0.12, 0.0, 0.0),  # first zero cmd
        (0.5, 0.20, 0.0, 0.0),  # physical rest
        (1.5, 0.205, 0.0, 0.0), # earliest verified stop
        (4.5, 0.21, 0.0, 0.0),  # final observation
    ]
    d = compute_separated_displacements(chassis, stop_request_t=0.0, first_zero_cmd_t=0.2, rest_t=0.5, verified_stop_t=1.5)
    assert d["stop_req_to_rest_disp_m"] == pytest.approx(0.20, abs=1e-4)
    assert d["first_zero_cmd_to_rest_disp_m"] == pytest.approx(0.08, abs=1e-4)
    assert d["post_settlement_disp_m"] == pytest.approx(0.01, abs=1e-4)
    assert d["post_verified_stop_disp_m"] == pytest.approx(0.005, abs=1e-4)
    assert d["legacy_stop_req_to_final_disp_m"] == pytest.approx(0.21, abs=1e-4)
    # Missing first_zero_cmd_t MUST remain None, never 0.0!
    d_miss = compute_separated_displacements(chassis, stop_request_t=0.0, first_zero_cmd_t=None, rest_t=0.5)
    assert d_miss["first_zero_cmd_to_rest_disp_m"] is None


def test_04_parser_rejects_malformed_seconds_and_nsec():
    for bad in ("    sec: junk", "    sec: 1.5", "    nsec: junk", "    sec: 1\n    nsec: 1e4"):
        rec, st = parse_pose_v_strict(_msg(bad, _pose()))
        assert rec is None and st.startswith("malformed_timestamp_")


def test_05_parser_rejects_duplicate_vector_coords():
    rec, st = parse_pose_v_strict(_msg("    sec: 1", _pose(pos="x: 1.0\n    x: 2.0\n    y: 0\n    z: 0")))
    assert rec is None and st == "position_duplicate_field_x"
    rec2, st2 = parse_pose_v_strict(_msg("    sec: 1", _pose(ori="w: 0.7\n    w: 1.0")))
    assert rec2 is None and st2 == "orientation_duplicate_field_w"


def test_06_parser_rejects_multiple_inline_scalar_fields():
    rec, st = parse_pose_v_strict(_msg("    sec: 1 nsec: 2", _pose()))
    assert rec is None and st == "multiple_inline_timestamp_fields_sec"
    rec2, st2 = parse_pose_v_strict(_msg("    sec: 1", _pose(pos="x: 1.0 y: 2.0 z: 3.0")))
    assert rec2 is None and st2 == "position_multiple_inline_fields_x"


def test_07_parser_rejects_int64_ns_overflow():
    rec, st = parse_pose_v_strict(_msg("    sec: 9223372037\n    nsec: 0", _pose()))
    assert rec is None and st == "timestamp_int64_overflow"
    # Just below max is valid:
    rec_ok, st_ok = parse_pose_v_strict(_msg("    sec: 9223372036\n    nsec: 854775807", _pose()))
    assert st_ok == "ok" and rec_ok["stamp_ns"] == (1 << 63) - 1


def test_08_parser_rejects_unexpected_numeric_fields():
    rec, st = parse_pose_v_strict(_msg("    sec: 1\n    extra: 99", _pose()))
    assert rec is None and st == "unexpected_timestamp_field_extra"
    rec2, st2 = parse_pose_v_strict(_msg("    sec: 1", _pose(pos="x: 1.0\n    y: 2.0\n    z: 3.0\n    w: 4.0")))
    assert rec2 is None and st2 == "position_unexpected_field_w"
    rec3, st3 = parse_pose_v_strict(_msg("    sec: 1", _pose(ori="w: 1.0\n    q: 0.5")))
    assert rec3 is None and st3 == "orientation_unexpected_field_q"


def test_09_parser_rejects_missing_or_invalid_entity_id():
    rec, st = parse_pose_v_strict(_msg("    sec: 1", _pose(eid=None)))
    assert rec is None and st == "missing_entity_id"
    rec2, st2 = parse_pose_v_strict(_msg("    sec: 1", _pose(eid="abc")))
    assert rec2 is None and st2 == "invalid_entity_id"


def test_10_observer_flags_dup_rev_and_persists_raw_jsonl(tmp_path):
    raw_path = tmp_path / "source_pose_samples.jsonl"
    obs = StrictGzPoseObserver(entity_name="alpha", raw_jsonl_path=raw_path)
    obs._ingest_block(_msg("    sec: 10\n    nsec: 0", _pose()))
    obs._ingest_block(_msg("    sec: 10\n    nsec: 0", _pose()))
    obs._ingest_block(_msg("    sec: 9\n    nsec: 500000000", _pose()))
    obs.stop()
    lines = [json.loads(ln) for ln in raw_path.read_text().splitlines()]
    assert len(lines) == 3
    assert [ln["ts_anomaly"] for ln in lines] == ["ok", "duplicate", "reversed"]
    assert obs.dup_src_ns == 1 and obs.rev_src_ns == 1


def test_11_exact_int64_ns_dispatch_10ms_boundary():
    # Reproduce classic IEEE-754 float bug: 1.01 - 1.00 = 0.010000000000000009 > 0.010!
    assert (1.01 - 1.00) > 0.010
    events = [
        {"event": "DISPATCHED", "recv_sim_rel_s": 1.00},
        {"event": "DISPATCHED", "recv_sim_rel_s": 1.01},
        {"event": "DISPATCHED", "recv_sim_rel_s": 1.010000001},
    ]
    b = bucket_post_term_dispatches_ns(events, term_req_t=1.00)
    assert b == {"at_term_eq": 1, "within_10ms": 1, "after_10ms": 1, "ambiguous": 1}


def test_12_cancel_response_strictly_separated_from_terminal_canceled():
    events_no_resp = [
        {"event": "CANCEL_REQUESTED", "recv_sim_rel_s": 4.00},
        {"event": "CANCELED", "recv_sim_rel_s": 4.18},
    ]
    r1 = extract_cancel_vs_terminal_times(events_no_resp)
    assert r1["cancel_req_t_s"] == pytest.approx(4.00)
    assert r1["cancel_resp_t_s"] is None
    assert r1["term_result_t_s"] == pytest.approx(4.18)
    assert r1["independently_coincident"] is False

    events_both = [
        {"event": "CANCEL_REQUESTED", "recv_sim_rel_s": 4.00},
        {"event": "CANCEL_RESPONSE", "recv_sim_rel_s": 4.04},
        {"event": "CANCELED", "recv_sim_rel_s": 4.18},
    ]
    r2 = extract_cancel_vs_terminal_times(events_both)
    assert r2["cancel_resp_t_s"] == pytest.approx(4.04)
    assert r2["term_result_t_s"] == pytest.approx(4.18)
    assert r2["independently_coincident"] is False
