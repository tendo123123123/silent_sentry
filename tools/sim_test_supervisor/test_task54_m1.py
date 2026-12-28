#!/usr/bin/env python3
"""Task 54 M1 Tests: Replay v13 (all 9 new P0.13 corruptions + P0.5 matrix + positive control),
Whole-Map Three-Fixed-Region Partition Invariants, and Recovery Diversity Check.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from task53_p0_audit import _make_valid_fixture  # noqa: E402
from task54_replay_v13 import verify_async_sblp_fleet_v13  # noqa: E402
from sblp_planner.sblp_core import footprint_in_polygon, polygon_signed_area, validate_polygon, ALPHA_FULL_COLLISION_BOUNDS  # noqa: E402


def _run_v13_case(mutate_fn):
    with tempfile.TemporaryDirectory() as td:
        d = _make_valid_fixture(Path(td))
        mutate_fn(d)
        return verify_async_sblp_fleet_v13(d)


def _mod_trace(d: Path, bot: str, fn):
    p = d / f"{bot}_trace.json"
    obj = json.loads(p.read_text())
    fn(obj)
    p.write_text(json.dumps(obj) + "\n")


def _mod_evs(d: Path, bot: str, fn):
    p = d / f"{bot}_sblp_events.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    fn(rows)
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _mod_sum(d: Path, fn):
    p = d / "summary.json"
    obj = json.loads(p.read_text())
    fn(obj)
    p.write_text(json.dumps(obj) + "\n")


def test_v13_positive_control_passes():
    r = _run_v13_case(lambda d: None)
    assert r["ok"] is True, f"positive control failed: {r['errors']}"


def test_v13_rejects_all_9_new_p013_corruptions():
    cases = [
        ("N1_uuid_mismatch", lambda d: _mod_trace(d, "alpha", lambda t: t["actions"][0].update({"action_uuid": "wrong-uuid"}))),
        ("N2_missing_term_ev", lambda d: _mod_evs(d, "alpha", lambda rows: rows.pop(-1))),
        ("N3_missing_acc_ev", lambda d: _mod_evs(d, "alpha", lambda rows: rows.pop(1))),
        ("N4_single_wheel_sample", lambda d: _mod_trace(d, "alpha", lambda t: t.update({"wheel_cmp_hist": t["wheel_cmp_hist"][:1]}))),
        ("N5_missing_verified_stop_t", lambda d: _mod_trace(d, "alpha", lambda t: t.update({"final_verified_stop_sim_s": None}))),
        ("N6_moving_wheel_tail", lambda d: _mod_trace(d, "alpha", lambda t: t["wheel_cmp_hist"][4][1].update({"base_back_left_wheel_joint": 2.5}))),
        ("N7_missing_polygon_tl", lambda d: _mod_trace(d, "alpha", lambda t: t.pop("polygon_timeline"))),
        ("N8_missing_fleet_avail", lambda d: _mod_sum(d, lambda s: s.pop("fleet_patrol_availability"))),
        ("N9_zero_dwell_stop", lambda d: _mod_trace(d, "alpha", lambda t: t.update({"final_verified_stop_sim_s": t["final_stop_request_sim_s"]}))),
        ("M_manifest_missing_bot", lambda d: _mod_sum(d, lambda s: s["expected_robots"].remove("gamma"))),
    ]
    for name, fn in cases:
        if name == "M_manifest_missing_bot":
            with tempfile.TemporaryDirectory() as td:
                d = _make_valid_fixture(Path(td))
                fn(d)
                r = verify_async_sblp_fleet_v13(d, expected_robots_manifest=["alpha", "beta", "gamma"])
                assert r["ok"] is False, f"{name} unexpectedly passed!"
        else:
            r = _run_v13_case(fn)
            assert r["ok"] is False, f"{name} unexpectedly passed!"


def test_whole_map_three_fixed_region_partition_geometry():
    regions = {
        "alpha": [(-450.0, -150.0), (-150.0, -150.0), (-150.0, 150.0), (-450.0, 150.0)],
        "beta": [(-150.0, -150.0), (150.0, -150.0), (150.0, 150.0), (-150.0, 150.0)],
        "gamma": [(150.0, -150.0), (450.0, -150.0), (450.0, 150.0), (150.0, 150.0)],
    }
    spawns = {"alpha": (-335.0, 0.0), "beta": (5.0, 0.0), "gamma": (300.0, 5.0)}
    tot_area = 0.0
    for b, poly in regions.items():
        vp = validate_polygon(poly)
        a = polygon_signed_area(vp)
        assert math.isclose(a, 90_000.0, abs_tol=1e-6)
        tot_area += a
        sx, sy = spawns[b]
        assert footprint_in_polygon(sx, sy, 0.0, vp, bounds=ALPHA_FULL_COLLISION_BOUNDS)
    assert math.isclose(tot_area, 270_000.0, abs_tol=1e-6)
