#!/usr/bin/env python3
"""
traversal_memory.py — Bounded per-robot directional traversal experience memory (Task 56 P7).
=============================================================================================
Zero ML, zero shared fleet memory, zero simulator ground truth.
Design invariants:
  - Stores only runtime-observable estimated map pose, heading, timestamp,
    failure class, confidence, and action UUID.
  - Only physical mobility failure classes (TERRAIN_TRACTION_FAILURE, OBSTACLE_BLOCKED,
    NO_FEASIBLE_ARC, INSUFFICIENT_TURNING_SPACE) incur approach risk penalties.
    ACTION_CANCELED and LOCALIZATION_UNRELIABLE NEVER penalize terrain!
  - Exponential time decay (default half-life 180 s, hard TTL 600 s, max 128 entries).
  - Subsequent successful traversal along a similar corridor reduces prior penalty.
  - Resets cleanly between independent experimental sessions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

FAILURE_PENALIZED_CLASSES = frozenset({
    "TERRAIN_TRACTION_FAILURE",
    "OBSTACLE_BLOCKED",
    "NO_FEASIBLE_ARC",
    "INSUFFICIENT_TURNING_SPACE",
    "INSUFFICIENT_PROGRESS",
    "SUSPECTED_WHEEL_SPIN",
})

FAILURE_NON_TERRAIN_CLASSES = frozenset({
    "LOCALIZATION_UNRELIABLE",
    "LOCALIZATION_UNCERTAIN",
    "SENSOR_UNAVAILABLE",
    "STALE_SENSOR",
    "ACTION_CANCELED",
    "CANCELED",
    "GEOFENCE_RESTRICTED",
    "TEMPORARY_OBSTRUCTION",
    "UNKNOWN",
    "UNKNOWN_FAILURE",
})

SUCCESS_VERIFIED_CLASS = "VERIFIED_PROGRESS"


@dataclass
class ExperienceEntry:
    x: float
    y: float
    heading_rad: float
    sim_t_s: float
    outcome: str               # "FAILURE" | "SUCCESS"
    failure_class: str         # one of FAILURE_* or "NONE"
    confidence: float = 1.0
    action_uuid: str = ""
    progress_m: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class TraversalMemory:
    def __init__(
        self,
        *,
        max_entries: int = 128,
        ttl_s: float = 600.0,
        half_life_s: float = 180.0,
        spatial_radius_m: float = 5.0,
        heading_sigma_rad: float = 0.9,
        max_penalty: float = 0.85,
    ):
        self.max_entries = max(1, int(max_entries))
        self.ttl_s = max(1.0, float(ttl_s))
        self.half_life_s = max(1.0, float(half_life_s))
        self.spatial_radius_m = max(0.5, float(spatial_radius_m))
        self.heading_sigma_rad = max(0.1, float(heading_sigma_rad))
        self.max_penalty = max(0.0, min(1.0, float(max_penalty)))
        self.entries: list[ExperienceEntry] = []
        self.update_log: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.entries.clear()
        self.update_log.clear()

    def _prune(self, now_s: float) -> None:
        if not math.isfinite(now_s):
            return
        self.entries = [e for e in self.entries if (now_s - e.sim_t_s) <= self.ttl_s and (now_s >= e.sim_t_s - 1.0)]
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]

    def record_failure(
        self,
        x: float, y: float, heading_rad: float, sim_t_s: float,
        failure_class: str,
        *,
        confidence: float = 1.0,
        action_uuid: str = "",
        progress_m: float = 0.0,
    ) -> bool:
        """Record a runtime failure event. Returns True if it incurs terrain/approach penalty."""
        if not all(math.isfinite(v) for v in (x, y, heading_rad, sim_t_s, confidence)):
            return False
        self._prune(sim_t_s)
        fc = str(failure_class or "UNKNOWN")
        penalized = fc in FAILURE_PENALIZED_CLASSES
        e = ExperienceEntry(
            x=float(x), y=float(y), heading_rad=float(heading_rad),
            sim_t_s=float(sim_t_s), outcome="FAILURE", failure_class=fc,
            confidence=max(0.0, min(1.0, float(confidence))),
            action_uuid=str(action_uuid or ""), progress_m=float(progress_m),
        )
        self.entries.append(e)
        self._prune(sim_t_s)
        self.update_log.append({
            "sim_t_s": round(sim_t_s, 3), "outcome": "FAILURE", "failure_class": fc,
            "penalized": penalized, "xy": [round(x, 3), round(y, 3)],
            "heading_rad": round(heading_rad, 4), "action_uuid": str(action_uuid or ""),
            "memory_size": len(self.entries),
        })
        return penalized

    def record_success(
        self,
        x: float, y: float, heading_rad: float, sim_t_s: float,
        *,
        confidence: float = 1.0,
        action_uuid: str = "",
        progress_m: float = 0.0,
    ) -> None:
        if not all(math.isfinite(v) for v in (x, y, heading_rad, sim_t_s, confidence)):
            return
        self._prune(sim_t_s)
        self.entries.append(ExperienceEntry(
            x=float(x), y=float(y), heading_rad=float(heading_rad),
            sim_t_s=float(sim_t_s), outcome="SUCCESS", failure_class="NONE",
            confidence=max(0.0, min(1.0, float(confidence))),
            action_uuid=str(action_uuid or ""), progress_m=float(progress_m),
        ))
        self._prune(sim_t_s)
        self.update_log.append({
            "sim_t_s": round(sim_t_s, 3), "outcome": "SUCCESS", "failure_class": "NONE",
            "penalized": False, "xy": [round(x, 3), round(y, 3)],
            "heading_rad": round(heading_rad, 4), "action_uuid": str(action_uuid or ""),
            "memory_size": len(self.entries),
        })

    def directional_penalty(self, x: float, y: float, heading_rad: float, now_s: float) -> float:
        """Compute bounded decaying directional penalty in [0, max_penalty].

        Alternative approach headings (>~90 deg away) incur much lower penalty,
        allowing safe re-approach from a different direction while avoiding repeated
        identical dead-end pushes. Successful traversals subtract penalty!
        """
        if not all(math.isfinite(v) for v in (x, y, heading_rad, now_s)):
            return 0.0
        self._prune(now_s)
        score = 0.0
        for e in self.entries:
            dt = max(0.0, now_s - e.sim_t_s)
            if dt > self.ttl_s:
                continue
            d = math.hypot(x - e.x, y - e.y)
            if d > self.spatial_radius_m * 2.0:
                continue
            ang_d = abs(math.atan2(math.sin(heading_rad - e.heading_rad), math.cos(heading_rad - e.heading_rad)))
            w_spatial = math.exp(-0.5 * (d / self.spatial_radius_m) ** 2)
            w_heading = math.exp(-0.5 * (ang_d / self.heading_sigma_rad) ** 2)
            w_time = 0.5 ** (dt / self.half_life_s)
            w = w_spatial * w_heading * w_time * e.confidence
            if e.outcome == "FAILURE" and e.failure_class in FAILURE_PENALIZED_CLASSES:
                score += 0.45 * w
            elif e.outcome == "SUCCESS":
                score -= 0.40 * w
        return max(0.0, min(self.max_penalty, score))
