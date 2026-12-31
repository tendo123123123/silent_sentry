#!/usr/bin/env python3
"""Deterministic regression tests for Task 21 P0 canonical event association."""

from __future__ import annotations

import json
from pathlib import Path

from tools.sim_test_supervisor.eval_se2 import (
    audit_event_associations,
    build_canonical_events,
)


def _write_run(d: Path, evals, corrs, fdiags, samples=None, t0_ns: int = 1_000_000_000) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "run_summary.json").write_text(json.dumps({"sim_t0_ns": t0_ns}))
    (d / "trn_eval_diags.jsonl").write_text("\n".join(json.dumps(x) for x in evals) + "\n")
    (d / "trn_corrections.jsonl").write_text("\n".join(json.dumps(x) for x in corrs) + "\n")
    (d / "fuser_correction_diags.jsonl").write_text("\n".join(json.dumps(x) for x in fdiags) + "\n")
    if samples is not None:
        (d / "samples.jsonl").write_text("\n".join(json.dumps(x) for x in samples) + "\n")
    return d


def _ev(eid, eval_ns, outcome="accepted", corr_pub_ns=None, grid_id=1):
    return {
        "eval_id": eid, "grid_id": grid_id, "grid_ns": eval_ns - 50_000_000,
        "src_ns": eval_ns, "eval_ns": eval_ns,
        "corr_id": eid if corr_pub_ns is not None else None,
        "corr_pub_ns": corr_pub_ns, "recv_sim_ns": eval_ns,
        "outcome": outcome, "mean_xyy": [1.0, 2.0, 0.0],
        "gt_at_recv": [1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
    }


def test_01_identical_timestamps_local_vs_trn(tmp_path: Path):
    t = 5_000_000_000
    d = _write_run(
        tmp_path,
        [_ev(1, t, "accepted", corr_pub_ns=t)],
        [{"src_ns": t}],
        [
            {"seq": 10, "src_ns": t, "recv_sim_ns": t, "src": "local", "trn_fac": False, "gated": False, "kf": 5},
            {"seq": 11, "src_ns": t, "recv_sim_ns": t, "src": "trn", "trn_fac": True, "gated": False, "kf": 6},
        ],
    )
    rows = build_canonical_events("r", d)
    assert len(rows) == 1
    assert rows[0]["fuser_outcome"] == "optimized"
    assert rows[0]["fuser_kf"] == 6
    assert rows[0]["fuser_src"] == "trn"
    assert rows[0]["assoc_status"] == "exact_pub_stamp"


def test_02_adjacent_clock_ticks_distinct_corr_pub_ns(tmp_path: Path):
    t = 6_000_000_000
    d = _write_run(
        tmp_path,
        [_ev(1, t, "accepted", corr_pub_ns=t), _ev(2, t, "accepted", corr_pub_ns=t + 1)],
        [{"src_ns": t}, {"src_ns": t + 1}],
        [
            {"seq": 1, "src_ns": t, "recv_sim_ns": t + 10_000_000, "src": "trn", "trn_fac": True, "gated": False, "kf": 1},
            {"seq": 2, "src_ns": t + 1, "recv_sim_ns": t + 20_000_000, "src": "trn", "trn_fac": False, "gated": True, "gate_reason": "mahal_innovation", "kf": None},
        ],
    )
    rows = build_canonical_events("r", d)
    assert [r["fuser_outcome"] for r in rows] == ["optimized", "mahal_gated"]
    assert rows[1]["fuser_gate_reason"] == "mahal_innovation"


def test_03_delayed_callback_joins_on_pub_stamp_not_recv(tmp_path: Path):
    t_pub = 7_000_000_000
    t_recv = t_pub + 450_000_000
    d = _write_run(
        tmp_path,
        [_ev(1, t_pub, "accepted", corr_pub_ns=t_pub)],
        [{"src_ns": t_pub}],
        [{"seq": 3, "src_ns": t_pub, "recv_sim_ns": t_recv, "src": "trn", "trn_fac": True, "gated": False, "kf": 9}],
    )
    rows = build_canonical_events("r", d)
    assert rows[0]["fuser_outcome"] == "optimized"
    assert rows[0]["fuser_recv_ns"] == t_recv


def test_04_simultaneous_local_and_rejected_trn(tmp_path: Path):
    t = 8_000_000_000
    d = _write_run(
        tmp_path,
        [_ev(1, t, "rejected_ambiguous_mode", corr_pub_ns=None)],
        [],
        [{"seq": 7, "src_ns": t, "recv_sim_ns": t, "src": "local", "trn_fac": False, "gated": False, "kf": 12}],
    )
    rows = build_canonical_events("r", d)
    aud = audit_event_associations(rows)
    assert rows[0]["fuser_outcome"] == "not_published"
    assert rows[0]["fuser_kf"] is None
    assert aud["rejected_incorrectly_joined_optimized"] == 0


def test_05_missing_diagnostics_preserved_explicitly(tmp_path: Path):
    t = 9_000_000_000
    d = _write_run(
        tmp_path,
        [_ev(1, t, "accepted", corr_pub_ns=t)],
        [{"src_ns": t}],
        [{"seq": 9, "src_ns": t + 99_000_000, "recv_sim_ns": t + 99_000_000, "src": "trn", "trn_fac": True, "gated": False, "kf": 4}],
    )
    rows = build_canonical_events("r", d)
    aud = audit_event_associations(rows)
    assert aud["accepted_no_fdiag"] == 1
    assert aud["unmatched_fuser_trn"] == 1


def test_06_duplicate_messages_flagged_ambiguous(tmp_path: Path):
    t = 10_000_000_000
    d = _write_run(
        tmp_path,
        [_ev(1, t, "accepted", corr_pub_ns=t)],
        [{"src_ns": t}],
        [
            {"seq": 1, "src_ns": t, "recv_sim_ns": t, "src": "trn", "trn_fac": True, "gated": False, "kf": 2},
            {"seq": 2, "src_ns": t, "recv_sim_ns": t + 1_000_000, "src": "trn", "trn_fac": True, "gated": False, "kf": 3},
        ],
    )
    rows = build_canonical_events("r", d)
    assert rows[0]["assoc_status"] == "ambiguous_duplicate_stamp"
    assert rows[0]["fuser_outcome"] == "ambiguous_duplicate_stamp"


def test_07_rejected_trn_with_legacy_same_stamp_fuser_trn(tmp_path: Path):
    t = 11_000_000_000
    d = _write_run(
        tmp_path,
        [_ev(1, t, "rejected_quality_or_residual", corr_pub_ns=None)],
        [],
        [{"seq": 1, "src_ns": t, "recv_sim_ns": t, "src": "trn", "trn_fac": True, "gated": False, "kf": 1}],
    )
    rows = build_canonical_events("r", d)
    aud = audit_event_associations(rows)
    assert aud["rejected_incorrectly_joined_optimized"] == 0
    assert aud["unmatched_fuser_trn"] == 1


def test_08_disabled_trn_factors_not_reported_as_optimized_trn(tmp_path: Path):
    t = 12_000_000_000
    d = _write_run(
        tmp_path,
        [_ev(1, t, "accepted", corr_pub_ns=t)],
        [{"src_ns": t}],
        [{"seq": 5, "src_ns": t, "recv_sim_ns": t, "src": "trn", "trn_fac": False, "gated": False, "kf": 8}],
    )
    rows = build_canonical_events("r", d)
    assert rows[0]["fuser_outcome"] == "trn_factor_disabled"
    assert audit_event_associations(rows)["accepted_trn_fac_disabled"] == 1


def test_09_out_of_order_delivery_matches_exact_key(tmp_path: Path):
    t1, t2 = 13_000_000_000, 13_500_000_000
    d = _write_run(
        tmp_path,
        [_ev(2, t2, "accepted", corr_pub_ns=t2), _ev(1, t1, "accepted", corr_pub_ns=t1)],
        [{"src_ns": t2}, {"src_ns": t1}],
        [
            {"seq": 2, "src_ns": t2, "recv_sim_ns": t2, "src": "trn", "trn_fac": True, "gated": False, "kf": 20},
            {"seq": 1, "src_ns": t1, "recv_sim_ns": t1 + 600_000_000, "src": "trn", "trn_fac": True, "gated": False, "kf": 19},
        ],
    )
    rows = build_canonical_events("r", d)
    by_id = {r["eval_id"]: r for r in rows}
    assert by_id[1]["fuser_kf"] == 19
    assert by_id[2]["fuser_kf"] == 20
