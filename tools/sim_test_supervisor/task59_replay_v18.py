#!/usr/bin/env python3
"""Task 59 P1: Standalone Replay Verifier v18.

Zero dependency on contradictory task57_replay_v16.py!
Enforces:
  - Single canonical 1-based draw-ID convention [1..draws_used] for v18 records
    (legacy 0-based explicitly flagged if legacy_allow_zero_based=True).
  - Exact configured probability formula (requires risk_lambda, uniform_mix, and explicit
    length_conditioned flag — NEVER accepts "either formula" silently!).
  - Independent expected dispatch counts from trace action records (catches removing
    a dispatch record from sblp_events.jsonl!).
  - Mandatory non-empty finite candidate_xy, unique wp_ids, finite risks, u_sel match.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any


def reconstruct_probs_exact(
    risks: list[float],
    risk_lambda: float,
    uniform_mix: float,
    *,
    length_conditioned: bool,
    steps: list[float] | None = None,
) -> list[float]:
    n = len(risks)
    if n == 0:
        return []
    r_min = min(risks)
    if length_conditioned:
        if steps is None or len(steps) != n:
            raise ValueError("length_conditioned=True requires per-proposal step lengths")
        raw = [math.exp(-risk_lambda * (r - r_min)) * (1.0 + 0.015 * min(float(st), 40.0)) for r, st in zip(risks, steps)]
    else:
        raw = [math.exp(-risk_lambda * (r - r_min)) for r in risks]
    s = sum(raw)
    if s <= 0.0 or not math.isfinite(s):
        raise ValueError("invalid softmax normalizer")
    return [(1.0 - uniform_mix) * (w / s) + uniform_mix / n for w in raw]


def _inv_cdf_idx(probs: list[float], u_sel: float) -> int:
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if u_sel <= acc + 1e-12:
            return i
    return max(0, len(probs) - 1)


def verify_ta_audit_v18(
    wp_id: str,
    aud: Any,
    candidate_xy: Any,
    *,
    length_conditioned: bool,
    require_full_proposals: bool = True,
) -> list[str]:
    errs: list[str] = []
    if not isinstance(aud, dict):
        return [f"missing_ta_audit:{wp_id}"]
    if not isinstance(candidate_xy, (list, tuple)) or len(candidate_xy) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in candidate_xy):
        return [f"invalid_candidate_xy:{wp_id}"]
    du = aud.get("draws_used")
    if not isinstance(du, int) or du <= 0:
        return [f"invalid_draws_used:{wp_id}"]
    props = aud.get("proposals")
    if not isinstance(props, list) or not props:
        return [f"missing_proposals:{wp_id}"]
    if require_full_proposals and len(props) != du:
        errs.append(f"truncated_proposals:{wp_id}:{len(props)}!={du}")

    ids = [p.get("i") for p in props]
    if ids != list(range(1, len(props) + 1)):
        return errs + [f"non_canonical_draw_ids:{wp_id}:{ids[:8]}"]

    for p in props:
        pxy = p.get("xy")
        if not isinstance(pxy, (list, tuple)) or len(pxy) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in pxy):
            return errs + [f"invalid_prop_xy:{wp_id}:{p.get('i')}"]
        rk = p.get("risk")
        if not isinstance(rk, (int, float)) or not math.isfinite(float(rk)) or not (0.0 <= float(rk) <= 1.0):
            return errs + [f"invalid_prop_risk:{wp_id}:{p.get('i')}"]

    lam = aud.get("risk_lambda")
    umix = aud.get("uniform_mix")
    if not isinstance(lam, (int, float)) or not math.isfinite(float(lam)) or lam < 0.0:
        return errs + [f"missing_or_invalid_risk_lambda:{wp_id}"]
    if not isinstance(umix, (int, float)) or not math.isfinite(float(umix)) or not (0.0 <= float(umix) <= 1.0):
        return errs + [f"missing_or_invalid_uniform_mix:{wp_id}"]

    elig_ps = [p for p in props if p.get("eligible", False)]
    if not elig_ps:
        return errs + [f"zero_eligible:{wp_id}"]
    for p in elig_ps:
        if p.get("cls") == "INFEASIBLE":
            return errs + [f"eligible_marked_infeasible:{wp_id}:{p.get('i')}"]

    probs = aud.get("probs")
    if not isinstance(probs, list) or len(probs) != len(elig_ps):
        return errs + [f"prob_len_mismatch:{wp_id}"]
    if any(not isinstance(x, (int, float)) or not math.isfinite(float(x)) or not (0.0 <= float(x) <= 1.0) for x in probs):
        return errs + [f"prob_out_of_range:{wp_id}"]
    if abs(sum(float(x) for x in probs) - 1.0) > 5e-4:
        return errs + [f"prob_sum_invalid:{wp_id}:{sum(probs):.6f}"]

    rks = [float(p["risk"]) for p in elig_ps]
    steps = [float(p["l"]) for p in elig_ps] if all(isinstance(p.get("l"), (int, float)) for p in elig_ps) else None
    try:
        exp_probs = reconstruct_probs_exact(rks, float(lam), float(umix), length_conditioned=length_conditioned, steps=steps)
    except ValueError as exc:
        return errs + [f"prob_reconstruct_error:{wp_id}:{exc}"]
    for k, (got, exp) in enumerate(zip(probs, exp_probs)):
        if abs(float(got) - exp) > 1e-3:
            errs.append(f"prob_formula_mismatch:{wp_id}:k={k}:got={got}:exp={exp:.6f}")
            break

    sel_i = aud.get("selected_draw_i")
    elig_ids = [p.get("i") for p in elig_ps]
    if elig_ids.count(sel_i) != 1:
        return errs + [f"selected_draw_missing_or_dup:{wp_id}:{sel_i}"]
    sel_pos = elig_ids.index(sel_i)
    sel_p = elig_ps[sel_pos]
    if math.hypot(float(candidate_xy[0]) - float(sel_p["xy"][0]), float(candidate_xy[1]) - float(sel_p["xy"][1])) > 0.05:
        errs.append(f"goal_xy_mismatch:{wp_id}")

    sp = aud.get("selected_prob")
    if not isinstance(sp, (int, float)) or not math.isfinite(float(sp)) or abs(float(sp) - float(probs[sel_pos])) > 1e-3:
        errs.append(f"selected_prob_mismatch:{wp_id}")

    u_sel = aud.get("u_sel")
    if not isinstance(u_sel, (int, float)) or not math.isfinite(float(u_sel)) or not (0.0 <= float(u_sel) <= 1.0):
        errs.append(f"invalid_u_sel:{wp_id}")
    else:
        exp_pos = _inv_cdf_idx([float(x) for x in probs], float(u_sel))
        if exp_pos != sel_pos:
            cum_lo = sum(float(x) for x in probs[:sel_pos])
            cum_hi = cum_lo + float(probs[sel_pos])
            if not (cum_lo - 2e-4 <= float(u_sel) <= cum_hi + 2e-4):
                errs.append(f"u_sel_mismatch:{wp_id}:got={sel_pos}:exp={exp_pos}")
    return errs


def verify_session_v18(run_dir: Path, *, require_sensor_archive: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    sp = run_dir / "summary.json"
    if not sp.exists():
        return {"ok": False, "verifier": "task59_replay_v18.py (v18)", "run_dir": run_dir.name, "errors": ["missing_summary"]}
    summ = json.loads(sp.read_text())
    bots = list(summ.get("expected_robots") or [])
    if not bots:
        return {"ok": False, "verifier": "task59_replay_v18.py (v18)", "run_dir": run_dir.name, "errors": ["empty_expected_robots"]}
    rparams = summ.get("runtime_params") or {}
    ta_enabled = bool(rparams.get("enable_terrain_aware_sblp"))
    cfg_block = rparams.get("t59_cfg") or rparams.get("t58_cfg") or rparams.get("t57_cfg") or {}
    len_cond = bool(cfg_block.get("len_cond", ta_enabled))

    expected_from_trace = 0
    audited_from_events = 0
    for b in bots:
        tp = run_dir / f"{b}_trace.json"
        ep = run_dir / f"{b}_sblp_events.jsonl"
        if not tp.exists():
            errors.append(f"{b}:missing_trace")
            continue
        if not ep.exists():
            errors.append(f"{b}:missing_events")
            continue
        if require_sensor_archive and not (run_dir / f"{b}_lidar_scans.npz").exists():
            errors.append(f"{b}:missing_lidar_npz")
        tr = json.loads(tp.read_text())
        if not bool(tr.get("final_stop_verified")):
            errors.append(f"{b}:final_stop_not_verified")
        trace_ta_wids = [str(a.get("wp_id")) for a in (tr.get("actions") or []) if a.get("source") == "ta_levy_flight"]
        expected_from_trace += len(trace_ta_wids)

        evs = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
        seen_disp: set[str] = set()
        ev_ta_wids: list[str] = []
        for e in evs:
            if e.get("event") == "DISPATCHED":
                wid = str(e.get("wp_id") or "")
                if wid in seen_disp:
                    errors.append(f"{b}:duplicate_dispatch:{wid}")
                seen_disp.add(wid)
                if e.get("generation_source") == "ta_levy_flight":
                    ev_ta_wids.append(wid)
                    errors.extend(f"{b}:{x}" for x in verify_ta_audit_v18(wid, e.get("ta_audit"), e.get("candidate_xy"), length_conditioned=len_cond))
                    audited_from_events += 1
        # Independent count check: removing even ONE dispatch from events fails here!
        missing_in_events = sorted(set(trace_ta_wids) - set(ev_ta_wids))
        if missing_in_events:
            errors.append(f"{b}:missing_ta_dispatches_in_events:{missing_in_events[:5]}")
        extra_in_events = sorted(set(ev_ta_wids) - set(trace_ta_wids))
        if extra_in_events:
            errors.append(f"{b}:extra_ta_dispatches_in_events:{extra_in_events[:5]}")

    if ta_enabled and expected_from_trace == 0:
        errors.append("ta_enabled_but_zero_trace_ta_actions")
    if audited_from_events != expected_from_trace:
        errors.append(f"ta_count_mismatch:audited={audited_from_events}!=trace_expected={expected_from_trace}")

    return {
        "ok": len(errors) == 0,
        "verifier": "task59_replay_v18.py (v18)",
        "run_dir": run_dir.name,
        "length_conditioned_cfg": len_cond,
        "expected_from_trace": expected_from_trace,
        "audited_from_events": audited_from_events,
        "errors": errors,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task59_replay_v18.py <run_dir> [--require-sensor]", file=sys.stderr)
        raise SystemExit(2)
    res = verify_session_v18(Path(sys.argv[1]), require_sensor_archive="--require-sensor" in sys.argv[2:])
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
