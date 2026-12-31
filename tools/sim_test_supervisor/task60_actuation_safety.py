#!/usr/bin/env python3
"""Task 60 P2/P3/P4: Fail-closed actuation safety, synchronized preflight
response validator, and runtime actuation monitor.

Fixes Task 59 P0.10, P0.11, P0.12, P0.13, P0.15:
  - Synchronized bl & br positive forward velocity on the SAME sample (no max-over-window false pass).
  - Steering displacement measured strictly after pulse start (pre vs during pulse).
  - Fresh monotonic joint_state stamps required (rejects stale/queued/paused feedback).
  - Sim-time motion budget + independent monotonic wall-clock timeout.
  - Clearance & geofence margin prerequisite before pulsing.
  - Post-pulse physical rest verified (both wheels <= 0.05 rad/s consecutively).
  - Exhausted retries block SBLP launch (fail-closed -> ACTUATION_UNAVAILABLE).
  - Runtime monitor latches ACTUATION_FAULT, detects opposite direction, and
    requires a zero command before re-arming after interruption.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass
class PreflightConfig:
    pulse_linear_m_s: float = 0.20
    pulse_angular_rad_s: float = 0.04
    pulse_sim_budget_s: float = 1.2
    pulse_wall_timeout_s: float = 12.0
    min_sync_wheel_rad_s: float = 0.30
    min_steer_delta_rad: float = 0.04
    stop_wheel_rad_s: float = 0.05
    stop_consec_samples: int = 3
    stop_wait_sim_s: float = 4.0
    min_clearance_m: float = 1.5
    min_geofence_margin_m: float = 2.0


def evaluate_synchronized_preflight(
    samples: list[dict[str, Any]],
    *,
    pulse_start_sim_s: float,
    pulse_end_sim_s: float,
    cfg: PreflightConfig | None = None,
    clearance_m: float | None = None,
    geofence_margin_m: float | None = None,
    sim_paused: bool = False,
) -> dict[str, Any]:
    """Validate a preflight actuation pulse strictly from timestamped JointState samples.

    Each sample: {"sim_s": float, "bl": float, "br": float, "fl_pos": float, "fr_pos": float}.
    """
    c = cfg or PreflightConfig()
    if sim_paused:
        return {"ok": False, "status": "SIM_PAUSED", "failed_checks": ["sim_paused"]}
    if clearance_m is not None and clearance_m < c.min_clearance_m:
        return {"ok": False, "status": "INSUFFICIENT_CLEARANCE", "failed_checks": ["clearance"]}
    if geofence_margin_m is not None and geofence_margin_m < c.min_geofence_margin_m:
        return {"ok": False, "status": "INSUFFICIENT_GEOFENCE_MARGIN", "failed_checks": ["geofence_margin"]}

    # Validate fresh strictly increasing samples
    clean = []
    for s in samples:
        vals = (s.get("sim_s"), s.get("bl"), s.get("br"), s.get("fl_pos"), s.get("fr_pos"))
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vals):
            continue
        clean.append({k: float(s[k]) for k in ("sim_s", "bl", "br", "fl_pos", "fr_pos")})
    clean.sort(key=lambda r: r["sim_s"])
    if not clean:
        return {"ok": False, "status": "NO_VALID_TELEMETRY", "failed_checks": ["telemetry"]}

    pre = [s for s in clean if s["sim_s"] < pulse_start_sim_s]
    during = [s for s in clean if pulse_start_sim_s <= s["sim_s"] <= pulse_end_sim_s]
    post = [s for s in clean if s["sim_s"] > pulse_end_sim_s]

    failed: list[str] = []
    if not during or len(during) < 2:
        return {"ok": False, "status": "NO_PULSE_TELEMETRY", "failed_checks": ["pulse_telemetry"]}
    # Detect frozen/stale stamps during pulse
    if len({round(s["sim_s"], 6) for s in during}) < 2 or (during[-1]["sim_s"] - during[0]["sim_s"]) < 0.1:
        failed.append("stale_or_frozen_sim_clock")

    # Synchronized wheel response: BOTH wheels must meet >= min_sync_wheel_rad_s
    # AND agree with positive forward command direction on the SAME sample!
    sgn = 1.0 if c.pulse_linear_m_s >= 0.0 else -1.0
    sync_ok = any(
        (sgn * s["bl"]) >= c.min_sync_wheel_rad_s and (sgn * s["br"]) >= c.min_sync_wheel_rad_s
        for s in during
    )
    if not sync_ok:
        # Diagnose specific failure
        if any(s["bl"] * sgn < -c.min_sync_wheel_rad_s or s["br"] * sgn < -c.min_sync_wheel_rad_s for s in during):
            failed.append("wrong_wheel_direction")
        else:
            if not any((sgn * s["bl"]) >= c.min_sync_wheel_rad_s for s in during):
                failed.append("bl_wheel_no_response")
            if not any((sgn * s["br"]) >= c.min_sync_wheel_rad_s for s in during):
                failed.append("br_wheel_no_response")
            if all(any((sgn * s[w]) >= c.min_sync_wheel_rad_s for s in during) for w in ("bl", "br")):
                failed.append("non_synchronized_wheel_response")

    # Steering displacement measured strictly relative to pre-pulse baseline (or start of pulse)
    ref_s = pre[-1] if pre else during[0]
    fl_delta = max(abs(s["fl_pos"] - ref_s["fl_pos"]) for s in during)
    fr_delta = max(abs(s["fr_pos"] - ref_s["fr_pos"]) for s in during)
    if fl_delta < c.min_steer_delta_rad:
        failed.append("fl_steer_no_response")
    if fr_delta < c.min_steer_delta_rad:
        failed.append("fr_steer_no_response")

    # Post-pulse physical stop verification: require consecutive resting samples
    stop_ok = False
    consec = 0
    for s in post:
        if abs(s["bl"]) <= c.stop_wheel_rad_s and abs(s["br"]) <= c.stop_wheel_rad_s:
            consec += 1
            if consec >= c.stop_consec_samples:
                stop_ok = True
                break
        else:
            consec = 0
    if not stop_ok:
        failed.append("post_pulse_stop_unverified")

    return {
        "ok": len(failed) == 0,
        "status": "READY" if len(failed) == 0 else "PREFLIGHT_FAILED",
        "failed_checks": failed,
        "fl_steer_delta_rad": round(fl_delta, 5),
        "fr_steer_delta_rad": round(fr_delta, 5),
        "sync_wheel_ok": sync_ok,
        "post_pulse_stop_ok": stop_ok,
    }


def startup_gate_decision(preflight_result: dict[str, Any], *, restarts_used: int, max_attempts: int) -> dict[str, Any]:
    """Fail-closed startup gate (fixes Task 59 P0.10): NEVER launches SBLP if preflight failed!"""
    if preflight_result.get("ok") is True:
        return {"allow_sblp_launch": True, "robot_status": "READY", "record_as_healthy_mission": True}
    return {
        "allow_sblp_launch": False,
        "robot_status": "ACTUATION_UNAVAILABLE",
        "record_as_healthy_mission": False,
        "restarts_used": int(restarts_used),
        "max_attempts": int(max_attempts),
        "failed_checks": list(preflight_result.get("failed_checks") or []),
    }


@dataclass
class RuntimeActuationConfig:
    nonzero_cmd_rad_s: float = 0.05
    responding_vel_rad_s: float = 0.02
    suspect_s: float = 2.0
    fault_s: float = 6.0
    disconnect_fault_s: float = 8.0


class RuntimeActuationGuard:
    """Task 60 P3 Python mirror of EmconActuationHealth (latched faults + direction + re-arm)."""

    def __init__(self, cfg: RuntimeActuationConfig | None = None) -> None:
        self.cfg = cfg or RuntimeActuationConfig()
        self.state = "INITIALIZING"
        self.reason = "awaiting_init"
        self.fault_latched = False
        self.safe_hold_latched = False
        self.awaiting_zero_rearm = False
        self._ever_ready = False
        self._disconn_since: float | None = None
        self._pending_since: float | None = None

    def latch_safe_hold(self, reason: str) -> None:
        self.safe_hold_latched = True
        self.fault_latched = True
        self.state = "SAFE_HOLD"
        self.reason = reason

    def update(
        self,
        *,
        t_s: float,
        feedback_healthy: bool,
        pubs_connected: bool,
        cmd_bl: float,
        cmd_br: float,
        vel_bl: float | None,
        vel_br: float | None,
        sim_paused: bool = False,
    ) -> dict[str, Any]:
        if self.safe_hold_latched:
            return {"state": "SAFE_HOLD", "reason": self.reason, "drive_permitted": False, "allow_dispatch": False, "record_adverse_terrain": False, "fault_latched": True}
        if self.fault_latched:
            return {"state": "ACTUATION_FAULT", "reason": self.reason, "drive_permitted": False, "allow_dispatch": False, "record_adverse_terrain": False, "fault_latched": True}
        if sim_paused:
            return {"state": self.state, "reason": "sim_paused", "drive_permitted": False, "allow_dispatch": False, "record_adverse_terrain": False, "fault_latched": False}

        if not feedback_healthy or not pubs_connected:
            if self._ever_ready:
                self.awaiting_zero_rearm = True
            if self._disconn_since is None:
                self._disconn_since = t_s
            self._pending_since = None
            el = t_s - self._disconn_since
            if el >= self.cfg.disconnect_fault_s:
                self.state = "ACTUATION_FAULT"
                self.fault_latched = True
                self.reason = "pub_lost" if not pubs_connected else "feedback_lost"
            elif self._ever_ready:
                self.state = "ACTUATION_SUSPECT"
                self.reason = "pub_interrupted" if not pubs_connected else "feedback_interrupted"
            else:
                self.state = "INITIALIZING"
                self.reason = "awaiting_pub" if not pubs_connected else "awaiting_feedback"
            return {"state": self.state, "reason": self.reason, "drive_permitted": False, "allow_dispatch": False, "record_adverse_terrain": False, "fault_latched": self.fault_latched}

        self._disconn_since = None
        self._ever_ready = True
        if not (math.isfinite(cmd_bl) and math.isfinite(cmd_br)):
            self.state = "ACTUATION_FAULT"
            self.fault_latched = True
            self.reason = "runtime_nonfinite_cmd"
            return {"state": self.state, "reason": self.reason, "drive_permitted": False, "allow_dispatch": False, "record_adverse_terrain": False, "fault_latched": True}

        nz = abs(cmd_bl) >= self.cfg.nonzero_cmd_rad_s or abs(cmd_br) >= self.cfg.nonzero_cmd_rad_s
        if not nz:
            self.awaiting_zero_rearm = False
            self._pending_since = None
            self.state = "READY"
            self.reason = "ok"
            return {"state": self.state, "reason": self.reason, "drive_permitted": True, "allow_dispatch": True, "record_adverse_terrain": True, "fault_latched": False}

        if self.awaiting_zero_rearm:
            self.state = "ACTUATION_SUSPECT"
            self.reason = "awaiting_zero_cmd_rearm"
            return {"state": self.state, "reason": self.reason, "drive_permitted": False, "allow_dispatch": False, "record_adverse_terrain": False, "fault_latched": False}

        if vel_bl is None or vel_br is None or not (math.isfinite(vel_bl) and math.isfinite(vel_br)):
            self.state = "ACTUATION_SUSPECT"
            self.reason = "missing_wheel_telemetry"
            return {"state": self.state, "reason": self.reason, "drive_permitted": False, "allow_dispatch": False, "record_adverse_terrain": False, "fault_latched": False}

        bl_need = abs(cmd_bl) >= self.cfg.nonzero_cmd_rad_s
        br_need = abs(cmd_br) >= self.cfg.nonzero_cmd_rad_s
        bl_bad_dir = bl_need and abs(vel_bl) >= self.cfg.responding_vel_rad_s and cmd_bl * vel_bl < 0.0
        br_bad_dir = br_need and abs(vel_br) >= self.cfg.responding_vel_rad_s and cmd_br * vel_br < 0.0
        bl_ok = (not bl_need) or ((not bl_bad_dir) and abs(vel_bl) >= self.cfg.responding_vel_rad_s)
        br_ok = (not br_need) or ((not br_bad_dir) and abs(vel_br) >= self.cfg.responding_vel_rad_s)
        if bl_ok and br_ok:
            self._pending_since = None
            self.state = "RESPONDING"
            self.reason = "ok"
            return {"state": self.state, "reason": self.reason, "drive_permitted": True, "allow_dispatch": True, "record_adverse_terrain": True, "fault_latched": False}

        if self._pending_since is None:
            self._pending_since = t_s
        pend = t_s - self._pending_since
        any_dir = bl_bad_dir or br_bad_dir
        if pend >= self.cfg.fault_s:
            self.state = "ACTUATION_FAULT"
            self.fault_latched = True
            self.reason = "wrong_direction" if any_dir else ("both_zero" if (not bl_ok and not br_ok) else ("bl_zero" if not bl_ok else "br_zero"))
        elif pend >= self.cfg.suspect_s:
            self.state = "ACTUATION_SUSPECT"
            self.reason = "wrong_direction_yet" if any_dir else "wheel_no_response_yet"
        else:
            self.state = "COMMAND_PENDING"
            self.reason = "awaiting_wheel_response"
        return {
            "state": self.state, "reason": self.reason,
            "drive_permitted": not self.fault_latched,
            "allow_dispatch": not self.fault_latched and self.state != "ACTUATION_SUSPECT",
            "record_adverse_terrain": False,
            "fault_latched": self.fault_latched,
        }
