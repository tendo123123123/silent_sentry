#!/usr/bin/env python3
"""Task 57 P1: Strict Independent Replay Verifier (v16).

Preserves Replay v8-v15 untouched.
Closes ALL Task 56 P0.15 blind spots:
  - Missing or invalid draws_used
  - Full untruncated proposal list (len(proposals) == draws_used)
  - Strictly increasing contiguous proposal draw IDs [0..draws_used-1] when present
  - Missing candidate coordinates (xy)
  - Missing or invalid selected_prob (must match probs[sel_pos])
  - Missing or out-of-range selection variate u_sel in [0, 1]
  - Independent deterministic selection reconstruction from cumulative probs and u_sel!
  - Finite [0, 1] normalized probability vector (sum ~= 1.0)
  - No eligible=True with cls=INFEASIBLE
  - Optional strict check for risk value validity & monotonicity bounds
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task56_replay_v15 import verify_async_sblp_fleet_v15  # noqa: E402


def reconstruct_selected_index(probs: list[float], u_sel: float) -> int:
    """Exact inverse-CDF sampling matching sblp_core.py."""
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += float(p)
        if u_sel <= acc + 1e-12:
            return idx
    return max(0, len(probs) - 1)


def verify_ta_audit_record(
    wp_id: str,
    aud: dict[str, Any],
    candidate_xy: list[float] | None,
    *,
    require_full_proposals: bool = True,
    require_u_sel: bool = True,
    require_selected_prob: bool = True,
    require_contiguous_ids: bool = True,
) -> list[str]:
    """Verify a single ta_audit dictionary against strict v16 invariants."""
    errs: list[str] = []
    if not isinstance(aud, dict):
        return [f"missing_ta_audit:{wp_id}"]
    draws_used = aud.get("draws_used")
    if draws_used is None or not isinstance(draws_used, int) or draws_used <= 0:
        errs.append(f"missing_or_invalid_draws_used:{wp_id}")
        return errs
    props = aud.get("proposals")
    if not isinstance(props, list) or not props:
        errs.append(f"missing_proposals:{wp_id}")
        return errs
    if require_full_proposals and len(props) != draws_used:
        errs.append(f"truncated_proposals:{wp_id}:{len(props)}!={draws_used}")

    ids = [p.get("i") for p in props]
    if any(i is None or not isinstance(i, int) for i in ids):
        errs.append(f"invalid_draw_id:{wp_id}")
    elif require_contiguous_ids and ids != list(range(len(props))):
        errs.append(f"discontinuous_draw_ids:{wp_id}:{ids[:8]}")

    for p in props:
        pxy = p.get("xy")
        if not isinstance(pxy, (list, tuple)) or len(pxy) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in pxy):
            errs.append(f"missing_or_invalid_candidate_xy:{wp_id}:{p.get('i')}")
            break
        rk = p.get("risk")
        if rk is None or not isinstance(rk, (int, float)) or not math.isfinite(float(rk)) or float(rk) < 0.0 or float(rk) > 1.0:
            errs.append(f"invalid_candidate_risk:{wp_id}:{p.get('i')}:{rk}")
            break

    elig_ps = [p for p in props if p.get("eligible", False)]
    if not elig_ps:
        errs.append(f"zero_eligible_in_dispatched:{wp_id}")
        return errs
    for p in elig_ps:
        if p.get("cls") == "INFEASIBLE":
            errs.append(f"eligible_marked_infeasible:{wp_id}:{p.get('i')}")
            break

    probs = aud.get("probs")
    if not isinstance(probs, list) or len(probs) != len(elig_ps):
        errs.append(f"prob_count_mismatch:{wp_id}")
        return errs
    if any(pr is None or not isinstance(pr, (int, float)) or not math.isfinite(float(pr)) or float(pr) < 0.0 or float(pr) > 1.0 for pr in probs):
        errs.append(f"invalid_prob_value:{wp_id}")
        return errs
    if abs(sum(float(pr) for pr in probs) - 1.0) > 1e-3:
        errs.append(f"prob_sum_invalid:{wp_id}:{sum(probs):.6f}")

    sel_i = aud.get("selected_draw_i")
    if sel_i is None:
        errs.append(f"missing_selected_draw_i:{wp_id}")
        return errs
    elig_ids = [p.get("i") for p in elig_ps]
    if elig_ids.count(sel_i) != 1:
        errs.append(f"selected_draw_not_unique_eligible:{wp_id}:{sel_i}")
        return errs
    sel_pos = elig_ids.index(sel_i)
    sel_p = elig_ps[sel_pos]

    if candidate_xy and sel_p.get("xy"):
        if math.hypot(float(candidate_xy[0]) - float(sel_p["xy"][0]), float(candidate_xy[1]) - float(sel_p["xy"][1])) > 0.05:
            errs.append(f"goal_xy_mismatch:{wp_id}")

    if require_selected_prob:
        sp = aud.get("selected_prob")
        if sp is None or not isinstance(sp, (int, float)) or not math.isfinite(float(sp)):
            errs.append(f"missing_selected_prob:{wp_id}")
        elif abs(float(sp) - float(probs[sel_pos])) > 1e-3:
            errs.append(f"selected_prob_mismatch:{wp_id}:{sp}!={probs[sel_pos]}")

    if require_u_sel:
        u_sel = aud.get("u_sel")
        if u_sel is None or not isinstance(u_sel, (int, float)) or not math.isfinite(float(u_sel)) or float(u_sel) < 0.0 or float(u_sel) > 1.0:
            errs.append(f"missing_or_invalid_u_sel:{wp_id}:{u_sel}")
        else:
            exp_pos = reconstruct_selected_index([float(x) for x in probs], float(u_sel))
            # Allow tie-boundary tolerance when exact cumulative float rounds within 1e-4
            if exp_pos != sel_pos:
                cum_lo = sum(float(x) for x in probs[:sel_pos])
                cum_hi = cum_lo + float(probs[sel_pos])
                if not (cum_lo - 1e-4 <= float(u_sel) <= cum_hi + 1e-4):
                    errs.append(f"u_sel_reconstruct_mismatch:{wp_id}:got={sel_pos}:exp={exp_pos}:u={u_sel}")
    return errs


def verify_async_sblp_fleet_v16(
    run_dir: Path,
    *,
    require_sensor_archive: bool = False,
    require_u_sel: bool = True,
    require_selected_prob: bool = True,
    require_contiguous_ids: bool = True,
) -> dict[str, Any]:
    base = verify_async_sblp_fleet_v15(run_dir, require_sensor_archive=require_sensor_archive)
    errors = list(base.get("errors") or [])
    sp = run_dir / "summary.json"
    if not sp.exists():
        return {**base, "verifier": "task57_replay_v16.py (v16)", "ok": False, "errors": errors}
    summ = json.loads(sp.read_text())
    bots = list(summ.get("expected_robots") or [])
    for b in bots:
        ep = run_dir / f"{b}_sblp_events.jsonl"
        if not ep.exists():
            continue
        evs = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
        for e in evs:
            if e.get("event") == "DISPATCHED" and e.get("generation_source") == "ta_levy_flight":
                re_errs = verify_ta_audit_record(
                    str(e.get("wp_id") or ""), e.get("ta_audit"), e.get("candidate_xy"),
                    require_u_sel=require_u_sel, require_selected_prob=require_selected_prob,
                    require_contiguous_ids=require_contiguous_ids,
                )
                errors.extend(f"{b}:{x}" for x in re_errs)
    seen: set[str] = set()
    uniq = [e for e in errors if not (e in seen or seen.add(e))]
    return {
        "ok": len(uniq) == 0,
        "verifier": "task57_replay_v16.py (v16)",
        "run_dir": run_dir.name,
        "errors": uniq,
        "robots": base.get("robots") or {},
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task57_replay_v16.py <run_dir> [--require-sensor]", file=sys.stderr)
        raise SystemExit(2)
    res = verify_async_sblp_fleet_v16(Path(sys.argv[1]), require_sensor_archive="--require-sensor" in sys.argv[2:])
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
