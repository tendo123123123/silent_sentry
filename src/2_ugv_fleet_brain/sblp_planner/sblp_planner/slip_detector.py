#!/usr/bin/env python3
"""
slip_detector.py — Evidence-driven GT-free straight-line immobilization & wheel-spin
detector (Task 56 P2).
=====================================================================================
States:
  NORMAL | SUSPECTED_SLIP | CONFIRMED_IMMOBILIZATION | INSUFFICIENT_EVIDENCE |
  RECOVERING | RELEASED

Invariants:
  - NEVER treats zero IMU acceleration during constant-velocity travel as a stall!
  - NEVER relies on the same wheel odometry being audited as the sole motion source.
  - When independent displacement (e.g., LiDAR scan-matching / TRN / map delta) is
    unavailable or stale, reports INSUFFICIENT_EVIDENCE (never fabricates a stall!).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

STATE_NORMAL = "NORMAL"
STATE_SUSPECTED = "SUSPECTED_SLIP"
STATE_CONFIRMED = "CONFIRMED_IMMOBILIZATION"
STATE_INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
STATE_RECOVERING = "RECOVERING"
STATE_RELEASED = "RELEASED"


@dataclass
class SlipDetectorConfig:
    min_cmd_v_mps: float = 0.12
    min_wheel_v_mps: float = 0.10
    min_indep_progress_ratio: float = 0.25   # indep_v / wheel_v below this -> slip!
    suspect_dwell_s: float = 1.5
    confirm_dwell_s: float = 3.5
    release_dwell_s: float = 1.5
    max_indep_age_s: float = 1.5


class StraightLineSlipDetector:
    def __init__(self, cfg: SlipDetectorConfig | None = None):
        self.cfg = cfg or SlipDetectorConfig()
        self.state = STATE_NORMAL
        self._slip_accum_s = 0.0
        self._ok_accum_s = 0.0
        self._last_t_s: float | None = None

    def reset(self) -> None:
        self.state = STATE_NORMAL
        self._slip_accum_s = 0.0
        self._ok_accum_s = 0.0
        self._last_t_s = None

    def update(
        self,
        *,
        sim_t_s: float,
        cmd_v_mps: float,
        wheel_v_mps: float,
        indep_v_mps: float | None,
        indep_age_s: float | None,
        indep_valid: bool = True,
    ) -> dict:
        c = self.cfg
        if not all(math.isfinite(v) for v in (sim_t_s, cmd_v_mps, wheel_v_mps)):
            self.state = STATE_INSUFFICIENT
            return {"state": self.state, "slip_ratio": None, "wheel_reliable": False}

        dt = 0.0 if self._last_t_s is None else max(0.0, min(2.0, sim_t_s - self._last_t_s))
        self._last_t_s = sim_t_s

        commanded = abs(cmd_v_mps) >= c.min_cmd_v_mps
        spinning = abs(wheel_v_mps) >= c.min_wheel_v_mps

        # If robot is genuinely stationary / not commanded, reset cleanly (no false positives!)
        if not commanded and not spinning:
            self._slip_accum_s = 0.0
            self._ok_accum_s += dt
            if self.state in (STATE_CONFIRMED, STATE_SUSPECTED):
                self.state = STATE_RELEASED if self._ok_accum_s >= c.release_dwell_s else STATE_RECOVERING
            else:
                self.state = STATE_NORMAL
            return {"state": self.state, "slip_ratio": 0.0, "wheel_reliable": True}

        # Require fresh independent motion estimate to accuse straight-line wheel spin!
        if (not indep_valid) or (indep_v_mps is None) or (not math.isfinite(indep_v_mps)) or (indep_age_s is None) or (indep_age_s > c.max_indep_age_s) or (indep_age_s < -0.5):
            self.state = STATE_INSUFFICIENT
            return {"state": self.state, "slip_ratio": None, "wheel_reliable": True}

        ref_v = max(abs(wheel_v_mps), abs(cmd_v_mps))
        ratio = max(0.0, float(indep_v_mps)) / max(1e-6, ref_v)
        slip_ratio = max(0.0, min(1.0, 1.0 - ratio))
        is_slipping = (commanded or spinning) and (ratio < c.min_indep_progress_ratio)

        if is_slipping:
            self._ok_accum_s = 0.0
            self._slip_accum_s += dt
            if self._slip_accum_s >= c.confirm_dwell_s:
                self.state = STATE_CONFIRMED
            elif self._slip_accum_s >= c.suspect_dwell_s:
                self.state = STATE_SUSPECTED
        else:
            self._slip_accum_s = 0.0
            self._ok_accum_s += dt
            if self.state in (STATE_CONFIRMED, STATE_SUSPECTED, STATE_RECOVERING):
                if self._ok_accum_s >= c.release_dwell_s:
                    self.state = STATE_RELEASED
                else:
                    self.state = STATE_RECOVERING
            else:
                self.state = STATE_NORMAL

        return {
            "state": self.state,
            "slip_ratio": round(slip_ratio, 4),
            "progress_ratio": round(ratio, 4),
            "wheel_reliable": self.state != STATE_CONFIRMED,
            "slip_accum_s": round(self._slip_accum_s, 3),
        }
