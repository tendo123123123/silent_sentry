#!/usr/bin/env python3
"""
terrain_traversability.py — Consistent interpretable terrain risk model (Task 56 P5.3).
=========================================================================================
Fixes Task 55 P0.15: NEVER emits semantic contradictions like eligible=True with
class=INFEASIBLE. Reconciles hard limits with empirical Task 55 P1 evidence:
  - hard_max_uphill_deg = 26.83 (matches costmap occ=0.80 quadratic ramp!)
  - Graded directional risk distinguishes uphill (>20 deg steep penalty), downhill,
    and cross-slope without double-counting slope inside roughness!
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from sblp_planner.sblp_terrain import is_cost_traversable

CLASS_LOW = "LOW_RISK"
CLASS_MOD = "MODERATE_RISK"
CLASS_HIGH = "HIGH_RISK"
CLASS_INF = "INFEASIBLE"
CLASS_UNK = "UNKNOWN"


@dataclass
class TraversabilityConfig:
    lethal_cost_threshold: float = 0.80
    # Reconciled with Task 55 P1 (P06 22.5 deg PASS, P07 25.85 deg FAIL) & costmap ramp (26.83 deg)
    hard_max_uphill_deg: float = 26.83
    hard_max_downhill_deg: float = 26.83
    hard_max_cross_slope_deg: float = 22.0
    ref_uphill_deg: float = 20.0
    ref_downhill_deg: float = 22.0
    ref_cross_slope_deg: float = 18.0
    ref_roughness_m: float = 0.25   # calibrated for DETRENDED residual RMS roughness!
    ref_corridor_width_m: float = 4.0
    w_long_slope: float = 0.24
    w_cross_slope: float = 0.18
    w_roughness: float = 0.10
    w_terrain_cost: float = 0.14
    w_bottleneck: float = 0.10
    w_approach: float = 0.12
    w_exit: float = 0.12
    low_risk_max: float = 0.30
    mod_risk_max: float = 0.65


def _clamp01(v: float) -> float:
    return 1.0 if not math.isfinite(v) else max(0.0, min(1.0, v))


def compute_point_risk(feat: dict, cfg: TraversabilityConfig | None = None) -> dict:
    c = cfg or TraversabilityConfig()
    if not feat.get("valid", False):
        return {"class": CLASS_UNK, "risk": 1.0, "hard_reject": True, "reason": "unknown_or_oob_terrain", "components": {}}
    cost = float(feat["cost"])
    ls = float(feat["long_slope_deg"])
    cs = abs(float(feat["cross_slope_deg"]))
    rough = float(feat["roughness_3m"])
    cwidth = float(feat.get("corridor_width_m", 0.0))
    if not all(math.isfinite(v) for v in (cost, ls, cs, rough, cwidth)):
        return {"class": CLASS_UNK, "risk": 1.0, "hard_reject": True, "reason": "non_finite_feature", "components": {}}
    if not is_cost_traversable(cost, c.lethal_cost_threshold):
        return {"class": CLASS_INF, "risk": 1.0, "hard_reject": True, "reason": "terrain_lethal", "components": {"cost": cost}}
    if ls > c.hard_max_uphill_deg:
        return {"class": CLASS_INF, "risk": 1.0, "hard_reject": True, "reason": "uphill_slope_exceeded", "components": {"long_slope_deg": ls}}
    if -ls > c.hard_max_downhill_deg:
        return {"class": CLASS_INF, "risk": 1.0, "hard_reject": True, "reason": "downhill_slope_exceeded", "components": {"long_slope_deg": ls}}
    if cs > c.hard_max_cross_slope_deg:
        return {"class": CLASS_INF, "risk": 1.0, "hard_reject": True, "reason": "cross_slope_exceeded", "components": {"cross_slope_deg": cs}}

    long_r = _clamp01(ls / c.ref_uphill_deg) if ls >= 0.0 else _clamp01((-ls) / c.ref_downhill_deg)
    cross_r = _clamp01(cs / c.ref_cross_slope_deg)
    rough_r = _clamp01(rough / c.ref_roughness_m)
    cost_r = _clamp01(cost / max(1e-6, c.lethal_cost_threshold))
    bot_r = _clamp01(1.0 - cwidth / max(1e-6, c.ref_corridor_width_m))

    w_sum = c.w_long_slope + c.w_cross_slope + c.w_roughness + c.w_terrain_cost + c.w_bottleneck
    risk = _clamp01((c.w_long_slope * long_r + c.w_cross_slope * cross_r + c.w_roughness * rough_r + c.w_terrain_cost * cost_r + c.w_bottleneck * bot_r) / max(1e-9, w_sum))
    cls = CLASS_LOW if risk <= c.low_risk_max else (CLASS_MOD if risk <= c.mod_risk_max else CLASS_HIGH)
    return {
        "class": cls, "risk": risk, "hard_reject": False, "reason": "ok",
        "components": {
            "long_slope_risk": round(long_r, 5), "cross_slope_risk": round(cross_r, 5),
            "roughness_risk": round(rough_r, 5), "terrain_cost_risk": round(cost_r, 5),
            "bottleneck_risk": round(bot_r, 5),
        },
    }


def combine_route_risk(
    *,
    long_slope_risk: float,
    cross_slope_risk: float,
    roughness_risk: float,
    terrain_cost_risk: float,
    bottleneck_risk: float,
    approach_risk: float,
    exit_risk: float,
    memory_risk: float = 0.0,
    cfg: TraversabilityConfig | None = None,
) -> float:
    c = cfg or TraversabilityConfig()
    w_tot = c.w_long_slope + c.w_cross_slope + c.w_roughness + c.w_terrain_cost + c.w_bottleneck + c.w_approach + c.w_exit
    base = (
        c.w_long_slope * _clamp01(long_slope_risk)
        + c.w_cross_slope * _clamp01(cross_slope_risk)
        + c.w_roughness * _clamp01(roughness_risk)
        + c.w_terrain_cost * _clamp01(terrain_cost_risk)
        + c.w_bottleneck * _clamp01(bottleneck_risk)
        + c.w_approach * _clamp01(approach_risk)
        + c.w_exit * _clamp01(exit_risk)
    ) / max(1e-9, w_tot)
    return _clamp01(base + 0.35 * _clamp01(memory_risk))
