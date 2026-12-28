#!/usr/bin/env python3
"""Task 54 P4.3: Strict Independent Replay Verifier (v13).

Preserves v8-v12 completely untouched.
Rejects ALL 16 Task 53 P0.5 corruptions PLUS ALL 9 newly identified Task 54 P0.13
corruptions & additional integrity checks:
  N1. Action UUID mismatch between trace and event log.
  N2. Missing terminal event for dispatched/trace action.
  N3. Missing acceptance event for non-rejected action.
  N4. Single wheel-state sample (sustained interval required!).
  N5. Missing final_verified_stop_sim_s when final_stop_verified=True.
  N6. Moving wheel within claimed stationarity interval / tail.
  N7. Missing polygon_timeline.
  N8. Missing fleet_patrol_availability in summary.json.
  N9. Verified stop timestamp == stop request timestamp (zero sustained dwell!).
  + Duplicate acceptance / terminal events, non-monotonic event order (accept < dispatch,
    terminal < accept), missing command evidence, missing expected robot vs external
    manifest, empty expected evidence files.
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
from task53_replay_verify import REQUIRED_WHEELS, _load_jsonl, verify_async_sblp_fleet_v12  # noqa: E402


def verify_async_sblp_fleet_v13(
    run_dir: Path,
    *,
    expected_robots_manifest: list[str] | None = None,
    require_sensor_archive: bool = False,
    min_sustained_stop_s: float = 0.20,
    min_wheel_samples: int = 2,
    wheel_stop_thresh_rads: float = 0.05,
    max_gap_ns: int = 250_000_000,
) -> dict[str, Any]:
    # First run full v12 independent checks
    base = verify_async_sblp_fleet_v12(
        run_dir,
        require_sensor_archive=require_sensor_archive,
        max_gap_ns=max_gap_ns,
        wheel_stop_thresh_rads=wheel_stop_thresh_rads,
    )
    errors = list(base.get("errors") or [])
    s_path = run_dir / "summary.json"
    if not s_path.exists():
        return {**base, "verifier": "task54_replay_v13.py (v13)", "ok": False, "errors": errors}
    summ = json.loads(s_path.read_text())
    bots = list(summ.get("expected_robots") or [])

    # External campaign manifest robot check
    if expected_robots_manifest is not None:
        missing = sorted(set(expected_robots_manifest) - set(bots))
        if missing:
            errors.append(f"manifest_missing_robots:{missing}")

    # N8: Mandatory fleet_patrol_availability
    if not isinstance(summ.get("fleet_patrol_availability"), dict) or not summ["fleet_patrol_availability"].get("durations_s"):
        errors.append("missing_fleet_patrol_availability")

    for b in bots:
        r_errs: list[str] = []
        tp = run_dir / f"{b}_trace.json"
        ep = run_dir / f"{b}_sblp_events.jsonl"
        pp = run_dir / f"{b}_pose.jsonl"
        for fp, tag in ((pp, "pose"), (tp, "trace"), (ep, "sblp_events")):
            if not fp.exists() or fp.stat().st_size == 0:
                r_errs.append(f"empty_or_missing_{tag}_file")
        if r_errs:
            errors.extend(f"{b}:{e}" for e in r_errs)
            continue

        tr = json.loads(tp.read_text())
        evs = _load_jsonl(ep)

        # N7: Mandatory polygon_timeline
        ptl = tr.get("polygon_timeline")
        if not isinstance(ptl, list) or len(ptl) == 0:
            r_errs.append("missing_polygon_timeline")

        # Event maps + duplicate & ordering checks
        ev_disp: dict[str, dict[str, Any]] = {}
        ev_acc: dict[str, dict[str, Any]] = {}
        ev_term: dict[str, dict[str, Any]] = {}
        for e in evs:
            wid = e.get("wp_id")
            if not wid:
                continue
            name = e.get("event")
            if name == "DISPATCHED":
                if wid in ev_disp:
                    r_errs.append(f"duplicate_dispatch_event:{wid}")
                ev_disp[wid] = e
            elif name == "ACCEPTED":
                if wid in ev_acc:
                    r_errs.append(f"duplicate_acceptance_event:{wid}")
                ev_acc[wid] = e
            elif name in ("SUCCEEDED", "ABORTED", "CANCELED", "REJECTED"):
                if wid in ev_term:
                    r_errs.append(f"duplicate_terminal_event:{wid}")
                ev_term[wid] = e

        for a in tr.get("actions") or []:
            wid = a.get("wp_id")
            st = a.get("status")
            uid = a.get("action_uuid")
            if wid not in ev_disp:
                r_errs.append(f"missing_dispatch_event:{wid}")
            # N3: Missing acceptance event for non-rejected action
            if st != "REJECTED" and wid not in ev_acc:
                r_errs.append(f"missing_acceptance_event:{wid}")
            # N2: Missing terminal event
            if wid not in ev_term:
                r_errs.append(f"missing_terminal_event:{wid}")
            # N1: Event UUID == trace UUID
            if wid in ev_acc and ev_acc[wid].get("action_uuid") and uid and ev_acc[wid]["action_uuid"] != uid:
                r_errs.append(f"event_uuid_mismatch_accept:{wid}")
            if wid in ev_term and ev_term[wid].get("action_uuid") and uid and ev_term[wid]["action_uuid"] != uid:
                r_errs.append(f"event_uuid_mismatch_term:{wid}")
            # Chronological event ordering
            if wid in ev_disp and wid in ev_acc:
                td, ta = ev_disp[wid].get("sim_t_s"), ev_acc[wid].get("sim_t_s")
                if td is not None and ta is not None and float(ta) < float(td) - 1e-6:
                    r_errs.append(f"accept_before_dispatch:{wid}")
            if wid in ev_acc and wid in ev_term:
                ta, tt = ev_acc[wid].get("sim_t_s"), ev_term[wid].get("sim_t_s")
                if ta is not None and tt is not None and float(tt) < float(ta) - 1e-6:
                    r_errs.append(f"terminal_before_accept:{wid}")

        # N4, N5, N6, N9: Strict sustained causal stop verification
        sr_s = tr.get("final_stop_request_sim_s")
        vs_s = tr.get("final_verified_stop_sim_s")
        if tr.get("final_stop_verified"):
            # N5: Mandatory final_verified_stop_sim_s
            if vs_s is None:
                r_errs.append("missing_final_verified_stop_sim_s")
            elif sr_s is not None:
                # N9: Verified stop strictly AFTER stop request (sustained dwell!)
                if float(vs_s) <= float(sr_s) + 1e-6:
                    r_errs.append(f"zero_dwell_verified_stop:{vs_s}<={sr_s}")
                elif (float(vs_s) - float(sr_s)) < min_sustained_stop_s - 1e-6:
                    r_errs.append(f"insufficient_sustained_stop_dwell:{float(vs_s)-float(sr_s):.4f}<{min_sustained_stop_s}")
            wc = tr.get("wheel_cmp_hist") or []
            if sr_s is not None:
                post_w = [
                    (float(t), wm) for t, wm in wc
                    if float(t) >= float(sr_s)
                    and (vs_s is None or float(t) <= float(vs_s) + 1e-6)
                    and isinstance(wm, dict)
                    and all(wn in wm and wm[wn] is not None and math.isfinite(float(wm[wn])) for wn in REQUIRED_WHEELS)
                ]
                # N4: Require >= min_wheel_samples within [sr_s, vs_s] (never post-verified samples!)
                if len(post_w) < min_wheel_samples:
                    r_errs.append(f"insufficient_causal_wheel_samples:{len(post_w)}<{min_wheel_samples}")
                # N6: ALL wheel samples in the final sustained window must be stationary
                tail_w = post_w[-min(5, len(post_w)):] if post_w else []
                for tw, wm in tail_w:
                    mx = max(abs(float(wm[wn])) for wn in REQUIRED_WHEELS)
                    if mx > wheel_stop_thresh_rads:
                        r_errs.append(f"moving_wheel_in_stop_interval:t={tw:.3f},w={mx:.4f}")
                        break

        errors.extend(f"{b}:{e}" for e in r_errs)

    # Deduplicate errors preserving order
    seen: set[str] = set()
    uniq_errs = []
    for e in errors:
        if e not in seen:
            seen.add(e)
            uniq_errs.append(e)
    return {
        "ok": len(uniq_errs) == 0,
        "verifier": "task54_replay_v13.py (v13)",
        "run_dir": run_dir.name,
        "errors": uniq_errs,
        "robots": base.get("robots") or {},
        "max_pair_sync_gap_s": base.get("max_pair_sync_gap_s") or {},
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task54_replay_v13.py <run_dir> [--require-sensor]", file=sys.stderr)
        raise SystemExit(2)
    res = verify_async_sblp_fleet_v13(Path(sys.argv[1]), require_sensor_archive="--require-sensor" in sys.argv[2:])
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
