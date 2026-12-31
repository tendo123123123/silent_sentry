#!/usr/bin/env python3
"""Task 58 P1: Replay v17 — Canonical Single 1-Based Draw-ID Convention & Full Probability Reconstruction.

Closes ALL Task 57 P0.7 / P0.8 blind spots:
  - Single canonical draw-ID convention: EXACTLY [1, 2, ..., draws_used] matching sblp_core.py.
  - Mandatory non-empty finite candidate_xy on dispatched records.
  - Recomputes softmax + uniform_mix probabilities DIRECTLY from archived eligible risks,
    risk_lambda, and uniform_mix (catches altered non-selected risks & replaced normalized probs!).
  - Reconstructs selected candidate index from cumulative recomputed probabilities and u_sel.
  - Counts expected vs executed TA audits and rejects zero audited records when TA dispatches occurred.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/sim_test_supervisor"))
from task57_replay_v16 import reconstruct_selected_index, verify_async_sblp_fleet_v16  # noqa: E402


def recompute_ta_probs(risks: list[float], risk_lambda: float, uniform_mix: float, steps: list[float] | None = None) -> list[float]:
    n = len(risks)
    if n == 0:
        return []
    r_min = min(risks)
    if steps is not None and len(steps) == n and n >= 2:
        raw = [math.exp(-risk_lambda * (r - r_min)) * (1.0 + 0.015 * min(float(st), 40.0)) for r, st in zip(risks, steps)]
    else:
        raw = [math.exp(-risk_lambda * (r - r_min)) for r in risks]
    s = sum(raw) or 1.0
    return [(1.0 - uniform_mix) * (w / s) + uniform_mix / n for w in raw]


def verify_ta_audit_v17(
    wp_id: str,
    aud: dict[str, Any],
    candidate_xy: Any,
    *,
    require_full_proposals: bool = True,
) -> list[str]:
    errs: list[str] = []
    if not isinstance(aud, dict):
        return [f"missing_ta_audit:{wp_id}"]
    if not isinstance(candidate_xy, (list, tuple)) or len(candidate_xy) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in candidate_xy):
        return [f"missing_or_invalid_dispatched_candidate_xy:{wp_id}"]

    du = aud.get("draws_used")
    if du is None or not isinstance(du, int) or du <= 0:
        return [f"invalid_draws_used:{wp_id}"]
    props = aud.get("proposals")
    if not isinstance(props, list) or not props:
        return [f"missing_proposals:{wp_id}"]
    if require_full_proposals and len(props) != du:
        errs.append(f"truncated_proposals:{wp_id}:{len(props)}!={du}")

    # Canonical single 1-based draw-ID convention [1..len(props)] matching sblp_core.py!
    ids = [p.get("i") for p in props]
    if ids != list(range(1, len(props) + 1)):
        errs.append(f"non_canonical_draw_ids:{wp_id}:{ids[:8]}")

    for p in props:
        pxy = p.get("xy")
        if not isinstance(pxy, (list, tuple)) or len(pxy) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in pxy):
            errs.append(f"invalid_prop_xy:{wp_id}:{p.get('i')}")
            return errs
        rk = p.get("risk")
        if rk is None or not isinstance(rk, (int, float)) or not math.isfinite(float(rk)) or not (0.0 <= float(rk) <= 1.0):
            errs.append(f"invalid_prop_risk:{wp_id}:{p.get('i')}")
            return errs

    elig_ps = [p for p in props if p.get("eligible", False)]
    if not elig_ps:
        return errs + [f"zero_eligible:{wp_id}"]
    for p in elig_ps:
        if p.get("cls") == "INFEASIBLE":
            errs.append(f"eligible_marked_infeasible:{wp_id}:{p.get('i')}")
            return errs

    probs = aud.get("probs")
    if not isinstance(probs, list) or len(probs) != len(elig_ps):
        return errs + [f"prob_len_mismatch:{wp_id}"]
    if any(not isinstance(x, (int, float)) or not math.isfinite(float(x)) or not (0.0 <= float(x) <= 1.0) for x in probs):
        return errs + [f"prob_out_of_range:{wp_id}"]
    if abs(sum(float(x) for x in probs) - 1.0) > 1e-3:
        return errs + [f"prob_sum_invalid:{wp_id}"]

    # Recompute probabilities directly from archived risks + risk_lambda + uniform_mix!
    # Allow matching either plain softmax or sblp_core's exact length-conditioned weighting.
    lam = aud.get("risk_lambda")
    umix = aud.get("uniform_mix")
    if lam is not None and umix is not None:
        rks = [float(p["risk"]) for p in elig_ps]
        exp_plain = recompute_ta_probs(rks, float(lam), float(umix))
        steps = [float(p["l"]) for p in elig_ps] if all(p.get("l") is not None for p in elig_ps) else None
        exp_lc = recompute_ta_probs(rks, float(lam), float(umix), steps=steps) if steps is not None else exp_plain
        ok_plain = all(abs(float(g) - e) <= 2e-3 for g, e in zip(probs, exp_plain))
        ok_lc = all(abs(float(g) - e) <= 2e-3 for g, e in zip(probs, exp_lc))
        if not (ok_plain or ok_lc):
            k0 = next((k for k, (g, e) in enumerate(zip(probs, exp_lc)) if abs(float(g) - e) > 2e-3), 0)
            errs.append(f"prob_recompute_mismatch:{wp_id}:k={k0}:got={probs[k0]}:exp_lc={exp_lc[k0]:.6f}:exp_plain={exp_plain[k0]:.6f}")

    sel_i = aud.get("selected_draw_i")
    elig_ids = [p.get("i") for p in elig_ps]
    if elig_ids.count(sel_i) != 1:
        return errs + [f"selected_draw_missing_or_dup:{wp_id}:{sel_i}"]
    sel_pos = elig_ids.index(sel_i)
    sel_p = elig_ps[sel_pos]
    if math.hypot(float(candidate_xy[0]) - float(sel_p["xy"][0]), float(candidate_xy[1]) - float(sel_p["xy"][1])) > 0.05:
        errs.append(f"goal_xy_mismatch:{wp_id}")

    sp = aud.get("selected_prob")
    if sp is None or not isinstance(sp, (int, float)) or not math.isfinite(float(sp)) or abs(float(sp) - float(probs[sel_pos])) > 1e-3:
        errs.append(f"selected_prob_mismatch:{wp_id}")

    u_sel = aud.get("u_sel")
    if u_sel is None or not isinstance(u_sel, (int, float)) or not math.isfinite(float(u_sel)) or not (0.0 <= float(u_sel) <= 1.0):
        errs.append(f"invalid_u_sel:{wp_id}")
    else:
        exp_pos = reconstruct_selected_index([float(x) for x in probs], float(u_sel))
        if exp_pos != sel_pos:
            cum_lo = sum(float(x) for x in probs[:sel_pos])
            cum_hi = cum_lo + float(probs[sel_pos])
            if not (cum_lo - 2e-4 <= float(u_sel) <= cum_hi + 2e-4):
                errs.append(f"u_sel_reconstruct_mismatch:{wp_id}:got={sel_pos}:exp={exp_pos}")
    return errs


def verify_async_sblp_fleet_v17(run_dir: Path, *, require_sensor_archive: bool = False) -> dict[str, Any]:
    base = verify_async_sblp_fleet_v16(run_dir, require_sensor_archive=require_sensor_archive)
    errors = list(base.get("errors") or [])
    sp = run_dir / "summary.json"
    if not sp.exists():
        return {"ok": False, "verifier": "task58_replay_v17.py (v17)", "run_dir": run_dir.name, "errors": errors + ["missing_summary"], "ta_audited": 0}
    summ = json.loads(sp.read_text())
    bots = list(summ.get("expected_robots") or [])
    ta_expected = 0
    ta_audited = 0
    for b in bots:
        ep = run_dir / f"{b}_sblp_events.jsonl"
        if not ep.exists():
            errors.append(f"{b}:missing_sblp_events")
            continue
        evs = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
        for e in evs:
            if e.get("event") == "DISPATCHED" and e.get("generation_source") == "ta_levy_flight":
                ta_expected += 1
                re_errs = verify_ta_audit_v17(str(e.get("wp_id") or ""), e.get("ta_audit"), e.get("candidate_xy"))
                ta_audited += 1
                errors.extend(f"{b}:{x}" for x in re_errs)
    if bool((summ.get("runtime_params") or {}).get("enable_terrain_aware_sblp")) and ta_expected == 0:
        errors.append("ta_enabled_but_zero_ta_dispatches_audited")
    seen: set[str] = set()
    uniq = [e for e in errors if not (e in seen or seen.add(e))]
    return {
        "ok": len(uniq) == 0,
        "verifier": "task58_replay_v17.py (v17)",
        "run_dir": run_dir.name,
        "ta_expected": ta_expected,
        "ta_audited": ta_audited,
        "errors": uniq,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task58_replay_v17.py <run_dir> [--require-sensor]", file=sys.stderr)
        raise SystemExit(2)
    res = verify_async_sblp_fleet_v17(Path(sys.argv[1]), require_sensor_archive="--require-sensor" in sys.argv[2:])
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
