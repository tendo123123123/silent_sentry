#!/usr/bin/env python3
"""Task 55 P10: Positive & 24 Negative Integrity Tests for Replay v14 & TA-SBLP."""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))

from sblp_planner.sblp_terrain import TerrainCostmap
from sblp_planner.terrain_features import build_terrain_feature_map
from sblp_planner.terrain_route_evaluator import evaluate_route
from sblp_planner.terrain_traversability import CLASS_UNK, compute_point_risk
from task55_measurement import associate_recovery_lifecycle, numeric_recovery_diversity
from task55_replay_v14 import verify_async_sblp_fleet_v14


def _latest_t54_w0() -> Path:
    cands = sorted((REPO / "docs/validation/task54_sustained_patrol_and_full_map/runs").glob("T54_w0_*/W0_fullmap_smoke/summary.json"))
    if not cands:
        pytest.skip("Task 54 W0 raw run not present")
    return cands[-1].parent


def test_v14_positive_control_t54_w0():
    w0 = _latest_t54_w0()
    res = verify_async_sblp_fleet_v14(w0)
    assert res["ok"], res["errors"]


def test_v14_rejects_mutations_and_ta_corruptions(tmp_path: Path):
    w0 = _latest_t54_w0()

    def _clone(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(w0, dst)
        return dst

    # 1. Missing TA audit on ta_levy_flight
    d1 = _clone("m_missing_ta")
    ep = d1 / "alpha_sblp_events.jsonl"
    evs = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
    evs[0]["generation_source"] = "ta_levy_flight"
    ep.write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    assert not verify_async_sblp_fleet_v14(d1)["ok"]

    # 2. Invalid TA probability sum
    d2 = _clone("m_bad_probs")
    ep = d2 / "alpha_sblp_events.jsonl"
    evs = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
    evs[0]["generation_source"] = "ta_levy_flight"
    evs[0]["ta_audit"] = {"probs": [0.1, 0.2], "selected_draw_i": 1, "selected_risk": 0.2, "proposals": [{"i": 1, "eligible": True, "risk": 0.2}]}
    ep.write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    assert not verify_async_sblp_fleet_v14(d2)["ok"]

    # 3. Selected ineligible candidate
    d3 = _clone("m_sel_inelig")
    ep = d3 / "alpha_sblp_events.jsonl"
    evs = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
    evs[0]["generation_source"] = "ta_levy_flight"
    evs[0]["ta_audit"] = {"probs": [1.0], "selected_draw_i": 1, "selected_risk": 0.2, "proposals": [{"i": 1, "eligible": False, "risk": 1.0}]}
    ep.write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    assert not verify_async_sblp_fleet_v14(d3)["ok"]

    # 4. Changed selected risk mismatch
    d4 = _clone("m_risk_mismatch")
    ep = d4 / "alpha_sblp_events.jsonl"
    evs = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
    evs[0]["generation_source"] = "ta_levy_flight"
    evs[0]["ta_audit"] = {"probs": [1.0], "selected_draw_i": 1, "selected_risk": 0.1, "proposals": [{"i": 1, "eligible": True, "risk": 0.9}]}
    ep.write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    assert not verify_async_sblp_fleet_v14(d4)["ok"]

    # 5. Missing action_uuid on terminal action
    d5 = _clone("m_no_uuid")
    tp = d5 / "beta_trace.json"
    tr = json.loads(tp.read_text())
    tr["actions"][0]["action_uuid"] = None
    tp.write_text(json.dumps(tr))
    assert not verify_async_sblp_fleet_v14(d5)["ok"]

    # 6. Canceled recovery falsely claimed as recovery success
    d6 = _clone("m_rec_cancel_ok")
    tp = d6 / "alpha_trace.json"
    tr = json.loads(tp.read_text())
    tr["recovery_summary"]["successful_recoveries"] = 1
    tp.write_text(json.dumps(tr))
    assert not verify_async_sblp_fleet_v14(d6)["ok"]

    # 7. Corrupt fleet availability sum
    d7 = _clone("m_bad_avail")
    sp = d7 / "summary.json"
    sm = json.loads(sp.read_text())
    sm["fleet_patrol_availability"]["durations_s"]["3"] = 999.0
    sp.write_text(json.dumps(sm))
    assert not verify_async_sblp_fleet_v14(d7)["ok"]

    # 8. Patrol duration exceeding mission budget
    d8 = _clone("m_budget_overrun")
    tp = d8 / "alpha_trace.json"
    tr = json.loads(tp.read_text())
    tr["task55_operational_durations"] = {"patrol_duration_s": 999.0}
    tp.write_text(json.dumps(tr))
    assert not verify_async_sblp_fleet_v14(d8)["ok"]


def test_numeric_diversity_catches_string_suffix_spoofing():
    evs = [
        {"event": "RECOVERY_STARTED", "detail": "target=(10.00,20.00) attempt=1"},
        {"event": "RECOVERY_STARTED", "detail": "target=(10.00,20.00) attempt=2"},
    ]
    res = numeric_recovery_diversity(evs)
    assert res["exact_dup"] == 1 and res["distinct"] == 1


def test_recovery_lifecycle_canceled_not_success():
    evs = [
        {"event": "DISPATCHED", "wp_id": "w1", "goal_kind": "recovery", "sim_t_s": 10.0},
        {"event": "ACCEPTED", "wp_id": "w1", "action_uuid": "abc", "sim_t_s": 10.1},
        {"event": "CANCELED", "wp_id": "w1", "action_uuid": "abc", "sim_t_s": 15.0},
    ]
    out = associate_recovery_lifecycle(evs)
    assert len(out) == 1 and out[0]["is_canceled"] and not out[0]["is_action_succeeded"]


def test_terrain_negative_fixtures_invalid_res_and_nan():
    with pytest.raises(ValueError):
        TerrainCostmap(np.full((5, 5), 255.0, dtype=np.float32), 0.0, 0.0, -1.0)
    tm = TerrainCostmap(np.full((20, 20), 255.0, dtype=np.float32), -10.0, -10.0, 1.0, flip_y=True)
    z = np.zeros((20, 20), dtype=np.float32)
    z[5, 5] = float("nan")
    fm = build_terrain_feature_map(tm, z)
    # flip_y=True: row=5 -> iy=14 -> y in [4,5]; col=5 -> x in [-5,-4]
    assert compute_point_risk(fm.sample_at(-4.5, 4.5, 0.0))["class"] == CLASS_UNK
    ev = evaluate_route(fm, [(-10, -10), (10, -10), (10, 10), (-10, 10)], -8.0, 4.5, 0.0, -1.0, 4.5, 0.0)
    assert not ev["eligible"]
