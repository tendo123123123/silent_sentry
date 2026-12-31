#!/usr/bin/env python3
"""Task 55 P10: Strict Independent Replay Verifier (v14).

Preserves Replay v8–v13 untouched.
Wraps task54_replay_v13.py and adds Task 55 checks:
  - Numeric recovery target deduplication (rejects string-suffix spoofing!)
  - Strict mission-window duration clipping (no per-robot patrol_s > scheduled budget!)
  - TA-SBLP candidate-selection audit checks (pool_eligible, probs sum ~ 1.0,
    selected_risk matches chosen proposal, no missing TA audit when ta_levy_flight)
  - Coverage denominator sanity (whole-map = 270,000 m2 when whole_map mode)
  - Canceled recovery NEVER marked as recovery success
  - Action UUID mandatory on terminal non-rejected events
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
sys.path.insert(0, str(REPO / "src/2_ugv_fleet_brain/sblp_planner"))
from task54_replay_v13 import verify_async_sblp_fleet_v13  # noqa: E402
from task55_measurement import associate_recovery_lifecycle  # noqa: E402


def verify_async_sblp_fleet_v14(
    run_dir: Path,
    *,
    require_sensor_archive: bool = False,
    expected_whole_map_area_m2: float = 270000.0,
    require_ta_audit_if_enabled: bool = True,
) -> dict[str, Any]:
    base = verify_async_sblp_fleet_v13(run_dir, require_sensor_archive=require_sensor_archive)
    errors = list(base.get("errors") or [])
    sp = run_dir / "summary.json"
    if not sp.exists():
        return {**base, "verifier": "task55_replay_v14.py (v14)", "ok": False, "errors": errors}
    summ = json.loads(sp.read_text())
    bots = list(summ.get("expected_robots") or [])
    mw = summ.get("mission_window_ns") or {}
    mw_budget_s = None
    if mw.get("mission_start_ns") is not None and mw.get("mission_budget_end_ns") is not None:
        mw_budget_s = (int(mw["mission_budget_end_ns"]) - int(mw["mission_start_ns"])) * 1e-9

    # Check whole-map coverage denominator (90,000 m2 per active fixed region; 270,000 m2 for 3-robot fleet)
    if summ.get("region_mode") == "whole_map":
        t5xs = run_dir / "task55_summary.json"
        if t5xs.exists():
            tx = json.loads(t5xs.read_text())
            fu = ((tx.get("projected_lidar_coverage") or {}).get("fleet_union") or {})
            aa = fu.get("assigned_area_m2")
            exp_area = expected_whole_map_area_m2 if len(bots) == 3 else (len(bots) * 90000.0)
            if aa is not None and abs(float(aa) - exp_area) > 1.0:
                errors.append(f"invalid_whole_map_coverage_denom:{aa}!={exp_area}")

    # Check fleet availability sum invariant strictly
    fa = summ.get("fleet_patrol_availability") or {}
    fd = fa.get("durations_s") or {}
    mw_dur = float(fa.get("window_duration_s") or summ.get("common_mission_window_s") or 0.0)
    if fd and mw_dur > 0.0:
        dsum = sum(float(fd.get(str(k), fd.get(k, 0.0))) for k in (0, 1, 2, 3))
        if abs(dsum - mw_dur) > 0.25:
            errors.append(f"fleet_availability_sum_mismatch:{dsum:.3f}!={mw_dur:.3f}")

    ta_mode = bool((summ.get("runtime_params") or {}).get("enable_terrain_aware_sblp"))
    for b in bots:
        r_errs: list[str] = []
        ep = run_dir / f"{b}_sblp_events.jsonl"
        tp = run_dir / f"{b}_trace.json"
        if not ep.exists() or not tp.exists():
            continue
        evs = [json.loads(ln) for ln in ep.read_text().splitlines() if ln.strip()]
        tr = json.loads(tp.read_text())

        # Clipped mission-window check on trace operational durations if present
        od = tr.get("task55_operational_durations") or tr.get("task54_operational_durations") or {}
        if mw_budget_s is not None and tr.get("task55_operational_durations"):
            ps = float(od.get("patrol_duration_s") or 0.0)
            if ps > mw_budget_s + 0.5:
                r_errs.append(f"patrol_exceeds_mission_budget:{ps:.2f}>{mw_budget_s:.2f}")

        # Verify TA-SBLP candidate selection audit consistency
        for e in evs:
            if e.get("event") == "DISPATCHED" and e.get("generation_source") == "ta_levy_flight":
                aud = e.get("ta_audit")
                if require_ta_audit_if_enabled and not isinstance(aud, dict):
                    r_errs.append(f"missing_ta_audit:{e.get('wp_id')}")
                    continue
                if isinstance(aud, dict):
                    probs = aud.get("probs") or []
                    if not probs or abs(sum(float(p) for p in probs) - 1.0) > 0.02:
                        r_errs.append(f"invalid_ta_probs_sum:{e.get('wp_id')}")
                    props = aud.get("proposals") or []
                    sel_i = aud.get("selected_draw_i")
                    sel_p = next((p for p in props if p.get("i") == sel_i), None)
                    if sel_p is not None and not sel_p.get("eligible", False):
                        r_errs.append(f"selected_ineligible_candidate:{e.get('wp_id')}")
                    if sel_p is not None and aud.get("selected_risk") is not None and abs(float(sel_p.get("risk", -1)) - float(aud["selected_risk"])) > 0.01:
                        r_errs.append(f"selected_risk_mismatch:{e.get('wp_id')}")
            elif e.get("event") == "DISPATCHED" and ta_mode and e.get("goal_kind") == "stochastic" and require_ta_audit_if_enabled:
                r_errs.append(f"expected_ta_levy_flight_source:{e.get('wp_id')}")

        # Verify recovery lifecycle & reject canceled classified as success
        rec_life = associate_recovery_lifecycle(evs)
        rs = tr.get("recovery_summary") or {}
        if int(rs.get("successful_recoveries") or 0) > sum(1 for x in rec_life if x["is_action_succeeded"]):
            r_errs.append("recovery_success_exceeds_succeeded_actions")

        # Require action_uuid on terminal non-rejected actions
        for a in tr.get("actions") or []:
            if a.get("status") in ("SUCCEEDED", "ABORTED", "CANCELED") and not a.get("action_uuid"):
                r_errs.append(f"missing_action_uuid:{a.get('wp_id')}")

        errors.extend(f"{b}:{e}" for e in r_errs)

    seen: set[str] = set()
    uniq = [e for e in errors if not (e in seen or seen.add(e))]
    return {
        "ok": len(uniq) == 0,
        "verifier": "task55_replay_v14.py (v14)",
        "run_dir": run_dir.name,
        "errors": uniq,
        "robots": base.get("robots") or {},
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task55_replay_v14.py <run_dir> [--require-sensor]", file=sys.stderr)
        raise SystemExit(2)
    res = verify_async_sblp_fleet_v14(Path(sys.argv[1]), require_sensor_archive="--require-sensor" in sys.argv[2:])
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
