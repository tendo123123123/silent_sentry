#!/usr/bin/env python3
"""Task 34 P1 & P3 deterministic tests (all 17 parser cases + timeline + dispatch buckets)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "sim_test_supervisor"))

from task34_source_pose_parser import StrictGzPoseObserver, parse_pose_v_strict  # noqa: E402


def _msg(stamp_body: str, pose_body: str) -> str:
    return f"header {{\n  stamp {{\n{stamp_body}\n  }}\n}}\npose {{\n{pose_body}\n}}\n"


def _pose(name="alpha", eid=42, pos="x: 1.0\n    y: 2.0\n    z: 3.0", ori="w: 1.0") -> str:
    p_blk = f"  position {{\n    {pos}\n  }}\n" if pos is not None else ""
    o_blk = f"  orientation {{\n    {ori}\n  }}\n" if ori is not None else ""
    return f'  name: "{name}"\n  id: {eid}\n{p_blk}{o_blk}'


def test_01_zero_sim_seconds_omitted():
    rec, st = parse_pose_v_strict(_msg("    nsec: 550000000", _pose()))
    assert st == "ok" and rec is not None
    assert rec["stamp_ns"] == 550_000_000
    assert rec["src_sim_s"] == pytest.approx(0.55)


def test_02_nonzero_nsec_only_does_not_match_sec_substring():
    # Old Task 33 regex matched `sec: 250000000` inside `nsec: 250000000`!
    rec, st = parse_pose_v_strict(_msg("    nsec: 250000000", _pose()))
    assert st == "ok" and rec["stamp_ns"] == 250_000_000


def test_03_whole_second_timestamp_omitted_nsec():
    rec, st = parse_pose_v_strict(_msg("    sec: 155000", _pose()))
    assert st == "ok" and rec["stamp_ns"] == 155_000_000_000_000


def test_04_large_simulation_time_exact_int_ns():
    rec, st = parse_pose_v_strict(_msg("    sec: 987654321\n    nsec: 123456789", _pose()))
    assert st == "ok" and rec["stamp_ns"] == 987_654_321_123_456_789


def test_05_missing_timestamp_rejected():
    rec, st = parse_pose_v_strict(f"header {{\n}}\npose {{\n{_pose()}\n}}\n")
    assert rec is None and st == "missing_timestamp"


def test_06_invalid_nanoseconds_rejected():
    rec, st = parse_pose_v_strict(_msg("    sec: 10\n    nsec: 1000000000", _pose()))
    assert rec is None and st == "invalid_nanoseconds"
    rec2, st2 = parse_pose_v_strict(_msg("    sec: 10\n    nsec: -5", _pose()))
    assert rec2 is None and st2 == "invalid_nanoseconds"


def test_07_missing_pose_and_position_rejected():
    rec, st = parse_pose_v_strict("header {\n  stamp {\n    sec: 1\n  }\n}\n")
    assert rec is None and st == "entity_not_found"
    rec2, st2 = parse_pose_v_strict(_msg("    sec: 1", _pose(pos=None)))
    assert rec2 is None and st2 == "missing_position_block"


def test_08_present_empty_position_is_valid_zero_origin():
    rec, st = parse_pose_v_strict(_msg("    sec: 1", _pose(pos="")))
    assert st == "ok" and (rec["x"], rec["y"], rec["z"]) == (0.0, 0.0, 0.0)


def test_09_missing_orientation_rejected():
    rec, st = parse_pose_v_strict(_msg("    sec: 1", _pose(ori=None)))
    assert rec is None and st == "missing_orientation_block"


def test_10_valid_omitted_zero_quaternion_components():
    rec, st = parse_pose_v_strict(_msg("    sec: 1", _pose(ori="z: 0.70710678\n    w: 0.70710678")))
    assert st == "ok" and rec["qx"] == 0.0 and rec["qy"] == 0.0
    assert math.degrees(rec["yaw"]) == pytest.approx(90.0, abs=1e-3)


def test_11_invalid_quaternion_norm_and_empty_orientation_rejected():
    rec, st = parse_pose_v_strict(_msg("    sec: 1", _pose(ori="")))
    assert rec is None and st == "invalid_quaternion_norm"
    rec2, st2 = parse_pose_v_strict(_msg("    sec: 1", _pose(ori="w: 2.0")))
    assert rec2 is None and st2 == "invalid_quaternion_norm"


def test_12_duplicate_and_reversed_timestamps_counted():
    obs = StrictGzPoseObserver(entity_name="alpha")
    obs._ingest_block(_msg("    sec: 10\n    nsec: 0", _pose()))
    obs._ingest_block(_msg("    sec: 10\n    nsec: 0", _pose()))
    obs._ingest_block(_msg("    sec: 9\n    nsec: 500000000", _pose()))
    assert obs.dup_src_ns == 1
    assert obs.rev_src_ns == 1


def test_13_non_finite_measurements_rejected():
    rec, st = parse_pose_v_strict(_msg("    sec: 1", _pose(pos="x: nan\n    y: 0\n    z: 0")))
    assert rec is None and st == "position_non_finite_x"
    rec2, st2 = parse_pose_v_strict(_msg("    sec: 1", _pose(pos="x: inf\n    y: 0\n    z: 0")))
    assert rec2 is None and st2 == "position_non_finite_x"


def test_14_multiple_entities_and_duplicate_entity_rejected():
    b_ok = (
        "header {\n  stamp {\n    sec: 5\n  }\n}\n"
        f"pose {{\n{_pose(name='other', eid=1)}\n}}\n"
        f"pose {{\n{_pose(name='alpha', eid=2, pos='x: 4.5\n    y: 1.0\n    z: 7.0')}\n}}\n"
    )
    rec, st = parse_pose_v_strict(b_ok, "alpha")
    assert st == "ok" and rec["x"] == pytest.approx(4.5) and rec["entity_id"] == 2

    b_amb = (
        "header {\n  stamp {\n    sec: 5\n  }\n}\n"
        f"pose {{\n{_pose(name='alpha', eid=2)}\n}}\n"
        f"pose {{\n{_pose(name='alpha', eid=3)}\n}}\n"
    )
    rec2, st2 = parse_pose_v_strict(b_amb, "alpha")
    assert rec2 is None and st2 == "ambiguous_duplicate_entity"


def test_15_truncated_message_rejected():
    rec, st = parse_pose_v_strict("header {\n  stamp {\n    sec: 5\n  }\npose {\n  name: \"alpha\"")
    assert rec is None and st == "truncated_message"


def test_16_despawn_and_respawn_tracked():
    obs = StrictGzPoseObserver(entity_name="alpha")
    obs._ingest_block(_msg("    sec: 1", _pose(eid=10)))
    obs._ingest_block(_msg("    sec: 2", _pose(name="other", eid=1)))
    obs._ingest_block(_msg("    sec: 3", _pose(eid=11)))
    assert obs.despawn_count == 1
    assert obs.respawn_count == 1


def test_17_observer_not_alive_reports_cleanly():
    obs = StrictGzPoseObserver(entity_name="alpha")
    assert obs.is_alive() is False
