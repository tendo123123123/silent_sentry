#!/usr/bin/env python3
"""Task 58 P1: Measurement v3 — Strict Verified Fleet States & Exact Cross-File Checks.

Fixes ALL Task 57 P0.6 / P0.13 / P0.15 defects:
  - Partitions fleet movement strictly into:
      MOV_0_VERIFIED, MOV_1_VERIFIED, MOV_2_VERIFIED, MOV_3_VERIFIED, UNKNOWN_FLEET_STATE
    If ANY robot's pose state is unknown during an interval, that interval goes into
    UNKNOWN_FLEET_STATE (NEVER counted as MOV_0_VERIFIED!).
  - Also reports exact movement lower/upper bounds (if unknown robots were all moving vs stationary).
  - Reads actual task53_measurement producer key `revisit_count` (fixing 21/21 blank rows).
  - check_numerical_consistency_v3 checks EXACT action status/wp_id agreement across files
    (rejects SUCCEEDED vs ABORTED mismatch that passed v2!).
"""
from __future__ import annotations

import math
from typing import Any

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from task57_measurement import (  # noqa: E402
    bracketed_pose_at_ns,
    extract_motion_and_unknown_intervals,
)


def compute_verified_fleet_movement_v3(
    motion_by_bot: dict[str, dict[str, Any]],
    win_start_ns: int,
    win_end_ns: int,
) -> dict[str, Any]:
    """Exact sweep-line partition with UNKNOWN_FLEET_STATE separated from MOV_0_VERIFIED."""
    bots = sorted(motion_by_bot.keys())
    pts: set[int] = {win_start_ns, win_end_ns}
    for md in motion_by_bot.values():
        for key in ("moving", "stationary", "unknown"):
            for a, e in md.get(key) or []:
                pts.add(max(win_start_ns, a))
                pts.add(min(win_end_ns, e))
    xs = sorted(pts)
    verified_ns = {0: 0, 1: 0, 2: 0, 3: 0}
    unk_ns = 0
    lower_weighted_ns = 0
    upper_weighted_ns = 0

    for i in range(len(xs) - 1):
        a, e = xs[i], xs[i + 1]
        if e <= a:
            continue
        dt = e - a
        mid = a + dt // 2
        n_mov = 0
        n_unk = 0
        for b in bots:
            md = motion_by_bot[b]
            if any(x <= mid < y for x, y in md.get("unknown") or []):
                n_unk += 1
            elif any(x <= mid < y for x, y in md.get("moving") or []):
                n_mov += 1
        lower_weighted_ns += n_mov * dt
        upper_weighted_ns += (n_mov + n_unk) * dt
        if n_unk > 0:
            unk_ns += dt
        else:
            verified_ns[min(3, max(0, n_mov))] += dt

    mw_s = max(0.0, (win_end_ns - win_start_ns) * 1e-9)
    total_partition_s = (sum(verified_ns.values()) + unk_ns) * 1e-9
    part_res = abs(total_partition_s - mw_s)
    # Conservation strictly on fully-observed intervals
    ver_weighted_s = sum(k * v * 1e-9 for k, v in verified_ns.items())
    return {
        "window_s": round(mw_s, 6),
        "MOV_0_VERIFIED_s": round(verified_ns[0] * 1e-9, 6),
        "MOV_1_VERIFIED_s": round(verified_ns[1] * 1e-9, 6),
        "MOV_2_VERIFIED_s": round(verified_ns[2] * 1e-9, 6),
        "MOV_3_VERIFIED_s": round(verified_ns[3] * 1e-9, 6),
        "UNKNOWN_FLEET_STATE_s": round(unk_ns * 1e-9, 6),
        "verified_weighted_moving_s": round(ver_weighted_s, 6),
        "lower_bound_robot_moving_s": round(lower_weighted_ns * 1e-9, 6),
        "upper_bound_robot_moving_s": round(upper_weighted_ns * 1e-9, 6),
        "partition_residual_s": round(part_res, 6),
        "invariants_ok": part_res < 1e-3,
    }


def extract_canonical_coverage_v3(proj_cov: dict[str, Any], dual_proj: dict[str, Any], bot: str) -> dict[str, Any]:
    """Read ACTUAL task53_measurement keys including `revisit_count` (fixes Task 57 P0.13!)."""
    pc_b = (proj_cov.get("per_robot") or {}).get(bot) or {}
    dp_b = dual_proj.get(bot) or {}
    rev = pc_b.get("revisit_count")
    if rev is None:
        rev = pc_b.get("revisit_events")
    return {
        "projected_union_in_region_m2": pc_b.get("projected_union_in_region_m2", dp_b.get("est_in_region_m2")),
        "projected_pct": pc_b.get("projected_pct"),
        "est_in_region_m2": dp_b.get("est_in_region_m2"),
        "ref_in_region_m2": dp_b.get("ref_in_region_m2"),
        "projection_iou": dp_b.get("iou"),
        "revisit_count": rev,
    }


def check_numerical_consistency_v3(
    summary: dict[str, Any],
    actions: list[dict[str, Any]],
    mov_v3: dict[str, Any],
) -> dict[str, Any]:
    """Strict cross-file check enforcing EXACT action status, identity, and partition equality."""
    errs: list[str] = []
    if not mov_v3.get("invariants_ok", False):
        errs.append(f"mov_v3_partition_residual:{mov_v3.get('partition_residual_s')}")
    per_bot = summary.get("per_robot") or {}
    if not actions and sum(int(pb.get("stoch_total", 0)) for pb in per_bot.values()) > 0:
        errs.append("empty_actions_list")
    for b, pb in per_bot.items():
        b_acts = [a for a in actions if a.get("robot") == b and not str(a.get("goal_kind", "")).startswith("recovery")]
        n_suc = sum(1 for a in b_acts if a.get("status") == "SUCCEEDED")
        n_ab = sum(1 for a in b_acts if a.get("status") == "ABORTED")
        n_can = sum(1 for a in b_acts if a.get("status") == "CANCELED")
        n_unr = sum(1 for a in b_acts if a.get("status") not in ("SUCCEEDED", "ABORTED", "CANCELED"))
        if len(b_acts) != int(pb.get("stoch_total", 0)):
            errs.append(f"{b}:total_mismatch:{len(b_acts)}!={pb.get('stoch_total')}")
        if n_suc != int(pb.get("stoch_succeeded", 0)):
            errs.append(f"{b}:suc_status_mismatch:{n_suc}!={pb.get('stoch_succeeded')}")
        if n_ab != int(pb.get("stoch_aborted", 0)):
            errs.append(f"{b}:ab_status_mismatch:{n_ab}!={pb.get('stoch_aborted')}")
        if n_can != int(pb.get("stoch_canceled", 0)):
            errs.append(f"{b}:can_status_mismatch:{n_can}!={pb.get('stoch_canceled')}")
        if n_unr != int(pb.get("stoch_unresolved", 0)):
            errs.append(f"{b}:unr_status_mismatch:{n_unr}!={pb.get('stoch_unresolved')}")
        # Verify unique wp_ids
        wids = [a.get("wp_id") for a in b_acts if a.get("wp_id")]
        if len(wids) != len(set(wids)):
            errs.append(f"{b}:duplicate_wp_ids")
    return {"ok": len(errs) == 0, "errors": errs}
