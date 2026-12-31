#!/usr/bin/env python3
"""Task 59 P1: Canonical Measurement v4 (No Empty->0 Telemetry, Explicit REJECTED vs UNRESOLVED)."""
from __future__ import annotations

import math
from typing import Any


def max_wheel_speed_or_none(wheel_mag_hist: list[Any] | None) -> float | None:
    """Return finite max wheel angular speed (rad/s), or None when telemetry is missing/empty.

    Fixes Task 58 P0.5: missing wheel_mag_hist MUST remain None (unavailable), never 0.0!
    """
    if not wheel_mag_hist:
        return None
    vals = []
    for item in wheel_mag_hist:
        try:
            v = float(item[1]) if isinstance(item, (list, tuple)) else float(item)
            if math.isfinite(v):
                vals.append(v)
        except Exception:  # noqa: BLE001
            continue
    return max(vals) if vals else None


def classify_action_status_counts(actions: list[dict[str, Any]]) -> dict[str, int]:
    """Explicitly separate REJECTED from truly UNRESOLVED actions (fixes Task 58 P0.12!)."""
    out = {"total": 0, "succeeded": 0, "aborted": 0, "canceled": 0, "rejected": 0, "unresolved": 0}
    for a in actions:
        if str(a.get("goal_kind", "")).startswith("recovery"):
            continue
        out["total"] += 1
        st = str(a.get("status") or "")
        if st == "SUCCEEDED":
            out["succeeded"] += 1
        elif st == "ABORTED":
            out["aborted"] += 1
        elif st == "CANCELED":
            out["canceled"] += 1
        elif st == "REJECTED":
            out["rejected"] += 1
        else:
            out["unresolved"] += 1
    return out


def classify_zero_motion_cause(
    *,
    max_wheel_rad_s: float | None,
    n_cmd_vel: int | None,
    path_m: float,
    emcon_clamp_count: int | None = None,
) -> str:
    """Distinguish missing telemetry, no command, EMCON clamp, actuation drop, and wheel spin."""
    if max_wheel_rad_s is None:
        return "TELEMETRY_UNAVAILABLE"
    if path_m >= 0.05:
        return "MOVED"
    if n_cmd_vel is None or n_cmd_vel == 0:
        return "NO_COMMAND_ISSUED"
    if emcon_clamp_count is not None and emcon_clamp_count > 0:
        return "EMCON_CLAMP_ACTIVE"
    if max_wheel_rad_s >= 0.10:
        return "WHEEL_SPIN_OR_BLOCKED"
    return "ACTUATION_DROP_SUSPECTED"
