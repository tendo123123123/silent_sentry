#!/usr/bin/env python3
"""Task 37 P2: Explicit stationary experiment validity & resume-provenance guards."""

from __future__ import annotations

import math
from typing import Any


def evaluate_run_validity(rec: dict[str, Any]) -> tuple[bool, list[str]]:
    """Return (is_valid, list_of_explicit_failure_reasons) for a stationary Gazebo capture."""
    reasons: list[str] = []
    tol = float(rec.get("xy_tol_m", 0.25))
    req = rec.get("requested_xy")
    if rec.get("spawn_returncode") != 0:
        reasons.append(f"spawn_failed_rc_{rec.get('spawn_returncode')}")
    if not rec.get("spawn_success_logged"):
        reasons.append("spawn_unconfirmed")

    for tag in ("settled_xy", "acquisition_xy", "final_xy"):
        xy = rec.get(tag)
        if req is None or xy is None or len(xy) != 2 or not all(math.isfinite(float(v)) for v in xy):
            reasons.append(f"missing_{tag}")
            continue
        err = math.hypot(float(xy[0]) - float(req[0]), float(xy[1]) - float(req[1]))
        if err > tol:
            reasons.append(f"{tag}_mismatch_{err:.4f}m")

    eids = rec.get("unique_entity_ids") or []
    if len(eids) == 0:
        reasons.append("missing_entity_id")
    elif len(eids) > 1:
        reasons.append(f"multiple_entity_ids_{len(eids)}")
    if int(rec.get("despawn_count", 0)) > 0:
        reasons.append(f"unexpected_despawn_{rec.get('despawn_count')}")
    if int(rec.get("respawn_count", 0)) > 0:
        reasons.append(f"unexpected_respawn_{rec.get('respawn_count')}")
    if int(rec.get("dup_src_ns", 0)) > 0:
        reasons.append(f"dup_source_stamp_{rec.get('dup_src_ns')}")
    if int(rec.get("rev_src_ns", 0)) > 0:
        reasons.append(f"rev_source_stamp_{rec.get('rev_src_ns')}")
    if int(rec.get("matched_group_count", 0)) < 1:
        reasons.append("missing_matched_telemetry")
    if not rec.get("removal_confirmed_true"):
        reasons.append("removal_unconfirmed")
    if not rec.get("absent_after_removal"):
        reasons.append("entity_present_after_removal")
    return (len(reasons) == 0), reasons


def validate_resume_summary(
    summary: dict[str, Any],
    expected_commit: str,
    expected_xy: tuple[float, float],
    xy_tol_m: float = 0.25,
) -> tuple[bool, str]:
    if not summary.get("valid"):
        return False, "previous_summary_invalid"
    if summary.get("code_commit") != expected_commit:
        return False, "commit_mismatch"
    req = summary.get("requested_xy")
    if not req or math.hypot(float(req[0]) - expected_xy[0], float(req[1]) - expected_xy[1]) > 1e-4:
        return False, "requested_xy_mismatch"
    settled = summary.get("settled_xy")
    if not settled or math.hypot(float(settled[0]) - expected_xy[0], float(settled[1]) - expected_xy[1]) > xy_tol_m:
        return False, "settled_xy_mismatch"
    return True, "ok"
