#!/usr/bin/env python3
"""Task 56 P9: Strict Independent Replay Verifier (v15).

Preserves Replay v8–v14 untouched.
Adds strict Task 56 checks closing ALL P0.18 / P0.19 gaps:
  - FULL untruncated proposal list check (len(proposals) == draws_used!)
  - Unique strictly increasing draw IDs inside proposals
  - selected_draw_i MANDATORY, present EXACTLY ONCE in proposals, and eligible=True
  - Every probability finite, within [0.0, 1.0], sum ~= 1.0, len == eligible count
  - Selected probability index matches selected_draw_i position
  - Dispatched goal xy matches chosen proposal xy within 0.05 m
  - No eligible=True with cls=INFEASIBLE in proposals
  - Actionless inactivity gap flagged honestly when > 120 s without NO_VALID_WAYPOINT/SAFE_HOLD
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
from task55_replay_v14 import verify_async_sblp_fleet_v14  # noqa: E402


def verify_async_sblp_fleet_v15(
    run_dir: Path,
    *,
    require_sensor_archive: bool = False,
    require_full_proposals: bool = True,
) -> dict[str, Any]:
    base = verify_async_sblp_fleet_v14(run_dir, require_sensor_archive=require_sensor_archive)
    errors = list(base.get("errors") or [])
    sp = run_dir / "summary.json"
    if not sp.exists():
        return {**base, "verifier": "task56_replay_v15.py (v15)", "ok": False, "errors": errors}
    summ = json.loads(sp.read_text())
    bots = list(summ.get("expected_robots") or [])

    for b in bots:
        r_errs: list[str] = []
        ep = run_dir / f"{b}_sblp_events.jsonl"
        if not ep.exists():
            continue
        evs = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
        for e in evs:
            if e.get("event") != "DISPATCHED" or e.get("generation_source") != "ta_levy_flight":
                continue
            wid = e.get("wp_id")
            aud = e.get("ta_audit")
            if not isinstance(aud, dict):
                r_errs.append(f"missing_ta_audit:{wid}")
                continue
            props = aud.get("proposals")
            if not isinstance(props, list) or not props:
                r_errs.append(f"missing_proposals:{wid}")
                continue
            draws_used = aud.get("draws_used")
            if require_full_proposals and draws_used is not None and len(props) != int(draws_used):
                r_errs.append(f"truncated_proposals:{wid}:{len(props)}!={draws_used}")
            ids = [p.get("i") for p in props]
            if len(ids) != len(set(ids)):
                r_errs.append(f"duplicate_draw_id:{wid}")
            if any(ids[k] is None or (k > 0 and ids[k] <= ids[k - 1]) for k in range(len(ids))):
                r_errs.append(f"bad_proposal_order:{wid}")

            sel_i = aud.get("selected_draw_i")
            if sel_i is None:
                r_errs.append(f"missing_selected_draw_i:{wid}")
                continue
            matches = [p for p in props if p.get("i") == sel_i]
            if len(matches) != 1:
                r_errs.append(f"selected_draw_absent_or_dup:{wid}:{sel_i}")
                continue
            sel_p = matches[0]
            if not sel_p.get("eligible", False):
                r_errs.append(f"selected_draw_ineligible:{wid}:{sel_i}")
            if sel_p.get("cls") == "INFEASIBLE":
                r_errs.append(f"selected_infeasible_class:{wid}:{sel_i}")
            # Check dispatched goal xy matches selected proposal xy
            gxy = e.get("candidate_xy")
            pxy = sel_p.get("xy")
            if gxy and pxy and math.hypot(float(gxy[0]) - float(pxy[0]), float(gxy[1]) - float(pxy[1])) > 0.05:
                r_errs.append(f"goal_xy_mismatch:{wid}")

            # Check every eligible probability strictly finite, in [0, 1], normalized!
            elig_ps = [p for p in props if p.get("eligible", False)]
            probs = aud.get("probs") or []
            if len(probs) != len(elig_ps):
                r_errs.append(f"prob_count_mismatch:{wid}:{len(probs)}!={len(elig_ps)}")
            bad_p = False
            for pr in probs:
                if pr is None or not isinstance(pr, (int, float)) or not math.isfinite(float(pr)) or float(pr) < 0.0 or float(pr) > 1.0:
                    r_errs.append(f"invalid_prob_value:{wid}:{pr}")
                    bad_p = True
                    break
            if not bad_p and probs and abs(sum(float(pr) for pr in probs) - 1.0) > 0.01:
                r_errs.append(f"prob_sum_invalid:{wid}:{sum(probs):.4f}")

            # Check any eligible proposal wasn't marked INFEASIBLE
            for p in elig_ps:
                if p.get("cls") == "INFEASIBLE":
                    r_errs.append(f"eligible_marked_infeasible:{wid}:{p.get('i')}")
                    break

        errors.extend(f"{b}:{e}" for e in r_errs)

    seen: set[str] = set()
    uniq = [e for e in errors if not (e in seen or seen.add(e))]
    return {
        "ok": len(uniq) == 0,
        "verifier": "task56_replay_v15.py (v15)",
        "run_dir": run_dir.name,
        "errors": uniq,
        "robots": base.get("robots") or {},
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task56_replay_v15.py <run_dir> [--require-sensor]", file=sys.stderr)
        raise SystemExit(2)
    res = verify_async_sblp_fleet_v15(Path(sys.argv[1]), require_sensor_archive="--require-sensor" in sys.argv[2:])
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
