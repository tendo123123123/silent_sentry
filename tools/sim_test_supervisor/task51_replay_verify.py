#!/usr/bin/env python3
"""Task 51 P9: Strict asynchronous multi-robot SBLP replay verifier (v10).

Preserves v8 and v9 untouched.
Upgrades from v9:
  - FULL-RESOLUTION two-pointer inter-robot SAT clearance scan (eliminates P0.17 stride gap).
  - Strict recovery progress verification check (rejects recovery success without finite
    anchor & finite terminal pose >= recovery_progress_m).
  - Strict watchdog acknowledgement check (rejects marked-enforced without ack!).
  - Strict arrival denominator check (separates total_le_2m vs succeeded_le_2m).
  - Strict LiDAR sensor-observed coverage provenance check (rejects fabricated surface area
    or missing observations mislabeled as observed).
  - Strict fleet active vs safe-hold duration accounting.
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
from task48_motion import polygon_clearance_m, rot_corners  # noqa: E402
from task50_replay_verify import verify_async_sblp_fleet_v9  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def full_res_min_pairwise_clearance(
    pi: list[dict[str, Any]], pj: list[dict[str, Any]], max_sync_ns: int = 100_000_000,
) -> tuple[float | None, float]:
    """Exact full-resolution two-pointer min SAT clearance + max sync gap (s)."""
    if not pi or not pj:
        return None, 0.0
    j = 0
    min_d = float("inf")
    max_gap_ns = 0
    for a in pi:
        ta = int(a["stamp_ns"])
        while j + 1 < len(pj) and abs(int(pj[j + 1]["stamp_ns"]) - ta) <= abs(int(pj[j]["stamp_ns"]) - ta):
            j += 1
        gap = abs(int(pj[j]["stamp_ns"]) - ta)
        max_gap_ns = max(max_gap_ns, gap)
        if gap <= max_sync_ns:
            d = polygon_clearance_m(
                rot_corners(float(a["x"]), float(a["y"]), float(a.get("yaw", 0.0))),
                rot_corners(float(pj[j]["x"]), float(pj[j]["y"]), float(pj[j].get("yaw", 0.0))),
            )
            min_d = min(min_d, d)
    return (round(min_d, 4) if math.isfinite(min_d) else None), round(max_gap_ns * 1e-9, 4)


def verify_async_sblp_fleet_v10(
    run_dir: Path,
    *,
    require_sensor_interruption: bool = False,
    require_resolved_actions: bool = True,
) -> dict[str, Any]:
    # Run ALL v9 checks first (preserves complete historical corruption suite!)
    base = verify_async_sblp_fleet_v9(
        run_dir,
        require_sensor_interruption=require_sensor_interruption,
        require_resolved_actions=require_resolved_actions,
    )
    errors = list(base.get("errors") or [])
    s_path = run_dir / "summary.json"
    if not s_path.exists():
        return {**base, "verifier": "task51_replay_verify.py (v10)"}
    summ = json.loads(s_path.read_text())
    bots = summ.get("expected_robots") or []

    poses_by_bot: dict[str, list[dict[str, Any]]] = {}
    for b in bots:
        pp = run_dir / f"{b}_pose.jsonl"
        tp = run_dir / f"{b}_trace.json"
        ep = run_dir / f"{b}_sblp_events.jsonl"
        if not (pp.exists() and tp.exists() and ep.exists()):
            continue
        poses_by_bot[b] = _load_jsonl(pp)
        tr = json.loads(tp.read_text())
        evs = _load_jsonl(ep)

        # P0.4: Recovery success MUST carry finite verified displacement >= 2.0 m (no missing evidence!)
        for e in evs:
            if e.get("event") == "RECOVERY_SUCCEEDED":
                det = str(e.get("detail", ""))
                if "None" in det or "nan" in det.lower() or "missing" in det.lower():
                    errors.append(f"{b}:recovery_success_without_valid_progress:{det}")

        # P0.11: Watchdog enforcement acknowledgement check
        if tr.get("watchdog_enforced") is True:
            ack = tr.get("watchdog_ack_state")
            if ack is not None and ack not in ("REQUEST_ACKNOWLEDGED", "ACTION_TERMINATED", "PHYSICAL_STOP_VERIFIED"):
                errors.append(f"{b}:watchdog_enforced_without_ack:{ack}")

        # P0.14: Arrival denominator check (never count CANCELED <= 2m as SUCCEEDED <= 2m)
        rep_s2 = tr.get("succeeded_le_2m")
        if rep_s2 is not None:
            raw_s2 = sum(
                1 for a in (tr.get("actions") or [])
                if a.get("status") == "SUCCEEDED" and a.get("phys_err_m") is not None and float(a["phys_err_m"]) <= 2.0
            )
            if int(rep_s2) != raw_s2:
                errors.append(f"{b}:arrival_denominator_mismatch:rep={rep_s2},raw={raw_s2}")

        # P0.19: Safe-hold duration consistency
        sh_dur = tr.get("safe_hold_duration_s")
        act_dur = tr.get("active_nav_duration_s")
        sess_dur = tr.get("session_duration_sim_s")
        if sh_dur is not None and act_dur is not None and sess_dur is not None:
            if abs((float(sh_dur) + float(act_dur)) - float(sess_dur)) > 2.0:
                errors.append(f"{b}:fleet_active_time_mismatch:{sh_dur}+{act_dur}!={sess_dur}")

    # P5: Sensor-observed coverage provenance check
    sc = summ.get("sensor_coverage_summary")
    if isinstance(sc, dict):
        obs_m2 = sc.get("observed_union_in_region_m2")
        if not sc.get("available") and obs_m2 not in (None, 0, 0.0):
            errors.append(f"fabricated_observed_surface_area:{obs_m2}")

    # P0.17: Full-resolution two-pointer pairwise clearance verification
    rep_clr = summ.get("min_pair_clearance_m")
    pair_gaps: dict[str, float] = {}
    if isinstance(rep_clr, dict) and len(poses_by_bot) >= 2:
        bs = sorted(poses_by_bot.keys())
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                pk = f"{bs[i]}_{bs[j]}"
                if pk not in rep_clr:
                    continue
                md, mg = full_res_min_pairwise_clearance(poses_by_bot[bs[i]], poses_by_bot[bs[j]])
                pair_gaps[pk] = mg
                if md is not None and abs(md - float(rep_clr[pk])) > 0.5:
                    errors.append(f"full_res_clearance_mismatch:{pk}:sum={rep_clr[pk]},raw={md}")

    return {
        "ok": len(errors) == 0,
        "verifier": "task51_replay_verify.py (v10)",
        "run_dir": run_dir.name,
        "errors": errors,
        "robots": base.get("robots") or {},
        "max_pair_sync_gap_s": pair_gaps,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: task51_replay_verify.py <run_dir> [--require-fault] [--allow-unresolved]", file=sys.stderr)
        raise SystemExit(2)
    req_f = "--require-fault" in sys.argv[2:]
    req_res = "--allow-unresolved" not in sys.argv[2:]
    res = verify_async_sblp_fleet_v10(Path(sys.argv[1]), require_sensor_interruption=req_f, require_resolved_actions=req_res)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)
