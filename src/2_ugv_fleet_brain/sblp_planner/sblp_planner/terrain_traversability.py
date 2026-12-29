#!/usr/bin/env python3
"""
terrain_traversability.py — Interpretable vehicle-specific terrain risk model.
==============================================================================
Classifies directional terrain suitability into:
  LOW_RISK | MODERATE_RISK | HIGH_RISK | INFEASIBLE | UNKNOWN

Design invariants:
  - Missing / non-finite / out-of-bounds terrain ALWAYS classifies as UNKNOWN
    (never silently treated as LOW_RISK / free).
  - Hard rejection is reserved for established geometric impossibility, lethal
    costmap cells, or exceeding configured hard physical limits.
  - Graded directional risk combines uphill slope, downhill slope, lateral
    (cross) slope, roughness, terrain cost, bottleneck clearance, approach turn
    geometry, and exit space.
  - Output risk is an interpretable [0..1] cost score, NOT an uncalibrated
    probability claim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


CLASS_LOW = "LOW_RISK"
CLASS_MOD = "MODERATE_RISK"
CLASS_HIGH = "HIGH_RISK"
CLASS_INF = "INFEASIBLE"
CLASS_UNK = "UNKNOWN"


@dataclass
class TraversabilityConfig:
    """Interpretable weights & thresholds (calibrated from P1 vehicle capability)."""
    # Hard rejection gates
    lethal_cost_threshold: float = 0.80
    hard_max_uphill_deg: float = 24.0
    hard_max_downhill_deg: float = 26.0
    hard_max_cross_slope_deg: float = 20.0
    # Graded normalization scales (risk reaches 1.0 at these scales)
    ref_uphill_deg: float = 20.0
    ref_downhill_deg: float = 22.0
    ref_cross_slope_deg: float = 16.0
    ref_roughness_m: float = 0.60
    ref_corridor_width_m: float = 4.0
    # Component weights (summing to ~1.0 when all active)
    w_long_slope: float = 0.25
    w_cross_slope: float = 0.20
    w_roughness: float = 0.12
    w_terrain_cost: float = 0.15
    w_bottleneck: float = 0.10
    w_approach: float = 0.10
    w_exit: float = 0.08
    # Risk class boundaries
    low_risk_max: float = 0.30
    mod_risk_max: float = 0.60


def _clamp01(v: float) -> float:
    if not math.isfinite(v):
        return 1.0
    return max(0.0, min(1.0, v))


def compute_point_risk(
    feat: dict,
    cfg: TraversabilityConfig | None = None,
) -> dict:
    """Evaluate directional risk & class for a single ``TerrainFeatureMap.sample_at`` dict."""
    c = cfg or TraversabilityConfig()
    if not feat.get("valid", False):
        return {
            "class": CLASS_UNK,
            "risk": 1.0,
            "hard_reject": True,
            "reason": "unknown_or_oob_terrain",
            "components": {},
        }
    cost = float(feat["cost"])
    ls = float(feat["long_slope_deg"])
    cs = abs(float(feat["cross_slope_deg"]))
    rough = float(feat["roughness_3m"])
    cwidth = float(feat.get("corridor_width_m", 0.0))

    if not all(math.isfinite(v) for v in (cost, ls, cs, rough, cwidth)):
        return {
            "class": CLASS_UNK, "risk": 1.0, "hard_reject": True,
            "reason": "non_finite_feature", "components": {},
        }

    # Hard physical / map-lethal checks
    if cost > c.lethal_cost_threshold:
        return {"class": CLASS_INF, "risk": 1.0, "hard_reject": True, "reason": "terrain_lethal", "components": {"cost": cost}}
    if ls > c.hard_max_uphill_deg:
        return {"class": CLASS_INF, "risk": 1.0, "hard_reject": True, "reason": "uphill_slope_exceeded", "components": {"long_slope_deg": ls}}
    if -ls > c.hard_max_downhill_deg:
        return {"class": CLASS_INF, "risk": 1.0, "hard_reject": True, "reason": "downhill_slope_exceeded", "components": {"long_slope_deg": ls}}
    if cs > c.hard_max_cross_slope_deg:
        return {"class": CLASS_INF, "risk": 1.0, "hard_reject": True, "reason": "cross_slope_exceeded", "components": {"cross_slope_deg": cs}}

    # Asymmetric directional longitudinal risk (uphill penalized slightly higher than equal downhill)
    long_r = _clamp01(ls / c.ref_uphill_deg) if ls >= 0.0 else _clamp01((-ls) / c.ref_downhill_deg)
    cross_r = _clamp01(cs / c.ref_cross_slope_deg)
    rough_r = _clamp01(rough / c.ref_roughness_m)
    cost_r = _clamp01(cost / max(1e-6, c.lethal_cost_threshold))
    bot_r = _clamp01(1.0 - cwidth / max(1e-6, c.ref_corridor_width_m))

    w_sum = c.w_long_slope + c.w_cross_slope + c.w_roughness + c.w_terrain_cost + c.w_bottleneck
    risk = (
        c.w_long_slope * long_r
        + c.w_cross_slope * cross_r
        + c.w_roughness * rough_r
        + c.w_terrain_cost * cost_r
        + c.w_bottleneck * bot_r
    ) / max(1e-9, w_sum)
    risk = _clamp01(risk)

    cls = CLASS_LOW if risk <= c.low_risk_max else (CLASS_MOD if risk <= c.mod_risk_max else CLASS_HIGH)
    return {
        "class": cls,
        "risk": risk,
        "hard_reject": False,
        "reason": "ok",
        "components": {
            "long_slope_risk": round(long_r, 5),
            "cross_slope_risk": round(cross_r, 5),
            "roughness_risk": round(rough_r, 5),
            "terrain_cost_risk": round(cost_r, 5),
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
    cfg: TraversabilityConfig | None = None,
) -> float:
    """Weighted linear risk in [0, 1] used by TA-SBLP softmax candidate selection."""
    c = cfg or TraversabilityConfig()
    w_tot = (
        c.w_long_slope + c.w_cross_slope + c.w_roughness + c.w_terrain_cost
        + c.w_bottleneck + c.w_approach + c.w_exit
    )
    val = (
        c.w_long_slope * _clamp01(long_slope_risk)
        + c.w_cross_slope * _clamp01(cross_slope_risk)
        + c.w_roughness * _clamp01(roughness_risk)
        + c.w_terrain_cost * _clamp01(terrain_cost_risk)
        + c.w_bottleneck * _clamp01(bottleneck_risk)
        + c.w_approach * _clamp01(approach_risk)
        + c.w_exit * _clamp01(exit_risk)
    ) / max(1e-9, w_tot)
    return _clamp01(val)
