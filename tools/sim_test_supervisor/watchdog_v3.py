"""Simulation Watchdog v3 — reversal-safe progress and settling-aware stop verification.

Strictly isolated from production ROS packages. Ground-truth pose is consumed
solely by this independent simulation test supervisor for safety and evaluation.

Fixes confirmed Task 15 defects in v2 (`watchdog.py`, retained for comparison):
  - Defect A: Forward-to-reverse transitions no longer false-trip `IMMOBILIZED`
    because direction flips reset the short progress window while a separate
    bounded oscillation guard catches stuck oscillation without progress.
  - Defect B: Post-stop wheel verification separates the initial deceleration
    transient, settling duration, first verified stationary window, residual
    velocity, and explicit timeout, requiring consecutive fresh finite samples.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Deque, List, Optional, Sequence, Tuple


class TerminationReasonV3(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    IMMOBILIZED = "immobilized"
    OSCILLATING_NO_PROGRESS = "oscillating_no_progress"
    MISSING_TELEMETRY = "missing_telemetry"
    STALE_TELEMETRY = "stale_telemetry"
    SIM_PAUSED = "sim_paused"
    SIM_CLOCK_RESET = "sim_clock_reset"
    TIMEOUT = "timeout"
    INTERRUPTED = "interrupted"
    EXCEPTION = "exception"


@dataclass(frozen=True)
class WatchdogConfigV3:
    max_wall_duration_s: float = 120.0
    max_sim_duration_s: float = 120.0
    planned_sim_duration_s: Optional[float] = None
    cmd_linear_threshold: float = 0.05
    cmd_angular_threshold: float = 0.05
    min_displacement_m: float = 0.15
    min_cumulative_disp_m: float = 0.15
    min_yaw_change_rad: float = 0.05
    physical_motion_speed_thresh_mps: float = 0.05
    physical_motion_yaw_rate_thresh_rad_s: float = 0.03
    immobilization_window_s: float = 4.0
    oscillation_window_s: float = 12.0
    oscillation_min_span_m: float = 0.30
    max_reversals_without_progress: int = 2
    # Task 50 P5.2: optional minimum elapsed duration before flagging oscillation
    # (0.0 preserves exact Task 15-49 unit-test semantics; campaign uses >= 10.0s).
    oscillation_min_elapsed_s: float = 0.0
    telemetry_timeout_s: float = 2.5
    sim_pause_timeout_s: float = 3.0
    startup_grace_s: float = 1.0


@dataclass(frozen=True)
class TelemetrySampleV3:
    wall_s: float
    sim_s: Optional[float]
    gt_x: Optional[float]
    gt_y: Optional[float]
    gt_yaw: Optional[float]
    cmd_v: float
    cmd_w: float
    telemetry_seq: int
    wheel_velocities_rad_s: Optional[Tuple[float, ...]] = None
    joint_seq: Optional[int] = None


@dataclass(frozen=True)
class CleanupReportV3:
    zero_cmd_attempts: int = 0
    zero_cmd_successes: int = 0
    zero_cmd_failures: int = 0
    cleanup_errors: Tuple[str, ...] = ()


@dataclass(frozen=True)
class WheelStopReportV3:
    verified: bool
    status: str
    detail: str
    stop_cmd_wall_s: Optional[float] = None
    stop_cmd_sim_s: Optional[float] = None
    initial_max_wheel_vel_rad_s: Optional[float] = None
    settling_duration_s: Optional[float] = None
    first_stationary_sim_s: Optional[float] = None
    final_residual_wheel_vel_rad_s: Optional[float] = None
    stop_timeout_s: float = 4.0
    fresh_samples: int = 0
    consecutive_stationary_samples: int = 0
    # Task 22 P0: sustained final stationary evidence + independent chassis stoppage
    wheel_verified: bool = False
    wheel_status: str = "not_evaluated"
    renewed_motion_after_stop: bool = False
    chassis_verified: Optional[bool] = None
    chassis_status: str = "not_evaluated"
    chassis_net_disp_m: Optional[float] = None
    chassis_cum_disp_m: Optional[float] = None
    chassis_max_speed_mps: Optional[float] = None
    chassis_final_speed_mps: Optional[float] = None
    chassis_yaw_change_deg: Optional[float] = None
    chassis_fresh_samples: int = 0
    chassis_consecutive_stationary_samples: int = 0


@dataclass(frozen=True)
class WatchdogStatusV3:
    terminated: bool
    reason: TerminationReasonV3
    detail: str
    detection_wall_s: Optional[float] = None
    detection_sim_s: Optional[float] = None
    window_start_sim_s: Optional[float] = None
    physical_stall_onset_sim_s: Optional[float] = None
    window_latency_s: Optional[float] = None
    physical_stall_latency_s: Optional[float] = None
    cumulative_disp_in_window_m: Optional[float] = None
    net_disp_in_window_m: Optional[float] = None
    direction_reversals_seen: int = 0
    cleanup: Optional[CleanupReportV3] = None
    wheel_stop: Optional[WheelStopReportV3] = None


def _is_finite(val: Optional[float]) -> bool:
    return val is not None and math.isfinite(val)


def _angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _cmd_direction(cmd_v: float, thresh: float) -> int:
    if cmd_v >= thresh:
        return 1
    if cmd_v <= -thresh:
        return -1
    return 0


def _evaluate_chassis_stoppage_v3(
    samples: Sequence[TelemetrySampleV3],
    stop_cmd_sim_s: Optional[float],
    baseline_sim_s: Optional[float],
    chassis_speed_threshold_mps: float = 0.05,
    chassis_yaw_rate_threshold_rad_s: float = 0.03,
    min_consecutive_stationary_samples: int = 3,
    stop_timeout_s: float = 4.0,
) -> dict:
    """Evaluate chassis stoppage independently of wheel angular velocity."""
    last_seq: Optional[int] = None
    last_sim: Optional[float] = baseline_sim_s
    prev_pose: Optional[Tuple[float, float, float, float]] = None
    first_pose: Optional[Tuple[float, float, float]] = None
    last_pose: Optional[Tuple[float, float, float]] = None
    fresh_n = 0
    had_invalid = False
    cum_disp = 0.0
    max_speed = 0.0
    final_speed: Optional[float] = None
    streak = 0
    ever_stationary = False
    renewed_after_stop = False
    timed_out = False

    for s in samples:
        if not (_is_finite(s.sim_s) and _is_finite(s.gt_x) and _is_finite(s.gt_y) and _is_finite(s.gt_yaw)):
            had_invalid = True
            streak = 0
            continue
        seq_fresh = last_seq is None or s.telemetry_seq != last_seq
        sim_fresh = last_sim is None or float(s.sim_s) > float(last_sim) + 1e-9
        if not (seq_fresh and sim_fresh):
            continue
        sim_s = float(s.sim_s)
        if stop_cmd_sim_s is not None and (sim_s - stop_cmd_sim_s) > stop_timeout_s:
            timed_out = True
            break
        last_seq = s.telemetry_seq
        last_sim = sim_s
        gx, gy, gyaw = float(s.gt_x), float(s.gt_y), float(s.gt_yaw)
        if first_pose is None:
            first_pose = (gx, gy, gyaw)
        last_pose = (gx, gy, gyaw)
        fresh_n += 1

        if prev_pose is not None:
            pt, px, py, pyaw = prev_pose
            dt = sim_s - pt
            if dt > 1e-6:
                step = math.hypot(gx - px, gy - py)
                spd = step / dt
                yr = abs(_angle_diff(gyaw, pyaw)) / dt
                cum_disp += step
                if spd > max_speed:
                    max_speed = spd
                final_speed = spd
                if spd <= chassis_speed_threshold_mps and yr <= chassis_yaw_rate_threshold_rad_s:
                    streak += 1
                    if streak >= min_consecutive_stationary_samples:
                        ever_stationary = True
                else:
                    if ever_stationary:
                        renewed_after_stop = True
                    streak = 0
        prev_pose = (sim_s, gx, gy, gyaw)

    net_disp = math.hypot(last_pose[0] - first_pose[0], last_pose[1] - first_pose[1]) if (first_pose and last_pose) else None
    yaw_chg_deg = math.degrees(_angle_diff(last_pose[2], first_pose[2])) if (first_pose and last_pose) else None

    if fresh_n == 0:
        return {
            "verified": False,
            "status": "missing_or_invalid_telemetry" if had_invalid else "stale_telemetry",
            "net_disp": None, "cum_disp": None, "max_speed": None, "final_speed": None,
            "yaw_chg_deg": None, "fresh_n": 0, "streak": 0, "renewed": False,
        }
    if fresh_n < (min_consecutive_stationary_samples + 1):
        return {
            "verified": False,
            "status": "missing_or_invalid_telemetry" if had_invalid else "stale_telemetry",
            "net_disp": net_disp, "cum_disp": cum_disp, "max_speed": max_speed,
            "final_speed": final_speed, "yaw_chg_deg": yaw_chg_deg,
            "fresh_n": fresh_n, "streak": streak, "renewed": renewed_after_stop,
        }
    if streak >= min_consecutive_stationary_samples:
        return {
            "verified": True,
            "status": "verified_stopped",
            "net_disp": net_disp, "cum_disp": cum_disp, "max_speed": max_speed,
            "final_speed": final_speed, "yaw_chg_deg": yaw_chg_deg,
            "fresh_n": fresh_n, "streak": streak, "renewed": renewed_after_stop,
        }
    if renewed_after_stop:
        st = "renewed_motion_after_stop"
    elif timed_out:
        st = "stop_verification_timeout"
    else:
        st = "chassis_still_moving"
    return {
        "verified": False,
        "status": st,
        "net_disp": net_disp, "cum_disp": cum_disp, "max_speed": max_speed,
        "final_speed": final_speed, "yaw_chg_deg": yaw_chg_deg,
        "fresh_n": fresh_n, "streak": streak, "renewed": renewed_after_stop,
    }


def verify_wheel_stoppage_v3(
    samples: Sequence[TelemetrySampleV3],
    stop_cmd_wall_s: Optional[float],
    stop_cmd_sim_s: Optional[float],
    baseline_joint_seq: Optional[int] = None,
    baseline_sim_s: Optional[float] = None,
    wheel_vel_threshold_rad_s: float = 0.05,
    min_consecutive_stationary_samples: int = 3,
    stop_timeout_s: float = 4.0,
    require_chassis_stop: bool = False,
    chassis_speed_threshold_mps: float = 0.05,
    chassis_yaw_rate_threshold_rad_s: float = 0.03,
) -> WheelStopReportV3:
    """Verify settling and sustained FINAL wheel (and optionally chassis) stoppage.

    Task 22 P0 fix: does NOT latch an earlier brief stationary window if subsequent
    samples show renewed wheel or chassis movement. Reports wheel and chassis
    stoppage independently while preserving all existing WheelStopReportV3 fields.
    """
    if not samples:
        return WheelStopReportV3(
            verified=False,
            status="missing_or_invalid_telemetry",
            detail="no post-stop telemetry samples collected",
            stop_cmd_wall_s=stop_cmd_wall_s,
            stop_cmd_sim_s=stop_cmd_sim_s,
            stop_timeout_s=stop_timeout_s,
            wheel_verified=False,
            wheel_status="missing_or_invalid_telemetry",
            chassis_verified=False if require_chassis_stop else None,
            chassis_status="missing_or_invalid_telemetry" if require_chassis_stop else "not_evaluated",
        )

    last_jseq = baseline_joint_seq
    last_sim = baseline_sim_s
    fresh_valid = 0
    had_invalid = False
    initial_peak: Optional[float] = None
    last_residual: Optional[float] = None
    streak = 0
    streak_start_sim: Optional[float] = None
    verified_start_sim: Optional[float] = None
    verified_settling: Optional[float] = None
    ever_verified_wheel = False
    renewed_wheel_motion = False
    timed_out = False

    for s in samples:
        if not _is_finite(s.sim_s):
            had_invalid = True
            streak = 0
            streak_start_sim = None
            continue
        if s.wheel_velocities_rad_s is None or len(s.wheel_velocities_rad_s) == 0:
            had_invalid = True
            streak = 0
            streak_start_sim = None
            continue
        if not all(_is_finite(v) for v in s.wheel_velocities_rad_s):
            had_invalid = True
            streak = 0
            streak_start_sim = None
            continue

        jseq_fresh = s.joint_seq is not None and (last_jseq is None or s.joint_seq != last_jseq)
        sim_fresh = last_sim is None or float(s.sim_s) > float(last_sim) + 1e-9
        if not (jseq_fresh and sim_fresh):
            continue

        sim_s = float(s.sim_s)
        if stop_cmd_sim_s is not None and (sim_s - stop_cmd_sim_s) > stop_timeout_s:
            timed_out = True
            break

        last_jseq = s.joint_seq
        last_sim = sim_s
        fresh_valid += 1
        max_v = max(abs(v) for v in s.wheel_velocities_rad_s)
        if initial_peak is None or max_v > initial_peak:
            initial_peak = max_v
        last_residual = max_v

        if max_v <= wheel_vel_threshold_rad_s:
            if streak == 0:
                streak_start_sim = sim_s
            streak += 1
            if streak >= min_consecutive_stationary_samples:
                ever_verified_wheel = True
                verified_start_sim = streak_start_sim
                if stop_cmd_sim_s is not None and verified_start_sim is not None:
                    verified_settling = max(0.0, verified_start_sim - stop_cmd_sim_s)
        else:
            if ever_verified_wheel:
                renewed_wheel_motion = True
            streak = 0
            streak_start_sim = None
            verified_start_sim = None
            verified_settling = None

    # Wheel stoppage requires sustained FINAL stationary streak (not a past brief stop).
    if fresh_valid == 0:
        wheel_verified = False
        wheel_status = "missing_or_invalid_telemetry" if had_invalid else "stale_telemetry"
        wheel_detail = "no fresh valid finite wheel telemetry received after stop command"
    elif fresh_valid < min_consecutive_stationary_samples:
        wheel_verified = False
        wheel_status = "missing_or_invalid_telemetry" if had_invalid else "stale_telemetry"
        wheel_detail = f"only {fresh_valid} fresh valid sample(s) (< {min_consecutive_stationary_samples})"
    elif streak >= min_consecutive_stationary_samples and verified_start_sim is not None:
        wheel_verified = True
        wheel_status = "verified_stopped"
        wheel_detail = (
            f"settled in {verified_settling:.3f}s; "
            f"final |wheel_vel|={last_residual:.4f} rad/s across {fresh_valid} fresh samples"
            if verified_settling is not None
            else f"final |wheel_vel|={last_residual:.4f} rad/s across {fresh_valid} fresh samples"
        )
    elif renewed_wheel_motion:
        wheel_verified = False
        wheel_status = "renewed_motion_after_stop"
        wheel_detail = (
            f"wheels stopped briefly then resumed moving "
            f"(final |wheel_vel|={last_residual:.4f} rad/s, tail_streak={streak})"
        )
    elif timed_out:
        wheel_verified = False
        wheel_status = "stop_verification_timeout"
        wheel_detail = (
            f"wheels not stationary before {stop_timeout_s:.2f}s timeout "
            f"(final |wheel_vel|={last_residual:.4f} rad/s)"
        )
    else:
        wheel_verified = False
        wheel_status = "wheels_still_moving"
        wheel_detail = (
            f"final consecutive stationary={streak} < {min_consecutive_stationary_samples}; "
            f"final |wheel_vel|={last_residual:.4f} rad/s"
        )

    # Evaluate chassis stoppage independently whenever requested or pose data is available.
    ch = _evaluate_chassis_stoppage_v3(
        samples,
        stop_cmd_sim_s=stop_cmd_sim_s,
        baseline_sim_s=baseline_sim_s,
        chassis_speed_threshold_mps=chassis_speed_threshold_mps,
        chassis_yaw_rate_threshold_rad_s=chassis_yaw_rate_threshold_rad_s,
        min_consecutive_stationary_samples=min_consecutive_stationary_samples,
        stop_timeout_s=stop_timeout_s,
    )
    any_renewed = renewed_wheel_motion or bool(ch["renewed"])

    if require_chassis_stop:
        overall_verified = wheel_verified and bool(ch["verified"])
        if overall_verified:
            overall_status = "verified_stopped"
            overall_detail = f"{wheel_detail}; chassis_net={ch['net_disp']:.4f}m"
        elif not wheel_verified:
            overall_status = wheel_status
            overall_detail = f"{wheel_detail}; chassis={ch['status']}"
        else:
            overall_status = str(ch["status"])
            overall_detail = f"wheels stopped but chassis={ch['status']} (net={ch['net_disp']}, final_spd={ch['final_speed']})"
    else:
        overall_verified = wheel_verified
        overall_status = wheel_status
        overall_detail = wheel_detail

    return WheelStopReportV3(
        verified=overall_verified,
        status=overall_status,
        detail=overall_detail,
        stop_cmd_wall_s=stop_cmd_wall_s,
        stop_cmd_sim_s=stop_cmd_sim_s,
        initial_max_wheel_vel_rad_s=initial_peak,
        settling_duration_s=verified_settling if wheel_verified else None,
        first_stationary_sim_s=verified_start_sim if wheel_verified else None,
        final_residual_wheel_vel_rad_s=last_residual,
        stop_timeout_s=stop_timeout_s,
        fresh_samples=fresh_valid,
        consecutive_stationary_samples=streak,
        wheel_verified=wheel_verified,
        wheel_status=wheel_status,
        renewed_motion_after_stop=any_renewed,
        chassis_verified=bool(ch["verified"]),
        chassis_status=str(ch["status"]),
        chassis_net_disp_m=ch["net_disp"],
        chassis_cum_disp_m=ch["cum_disp"],
        chassis_max_speed_mps=ch["max_speed"],
        chassis_final_speed_mps=ch["final_speed"],
        chassis_yaw_change_deg=ch["yaw_chg_deg"],
        chassis_fresh_samples=int(ch["fresh_n"]),
        chassis_consecutive_stationary_samples=int(ch["streak"]),
    )


class SimulationWatchdogV3:
    """Reversal-safe, anti-oscillation simulation watchdog with independent timeouts."""

    def __init__(self, config: Optional[WatchdogConfigV3] = None) -> None:
        self.cfg = config or WatchdogConfigV3()
        self._start_wall_s: Optional[float] = None
        self._start_sim_s: Optional[float] = None
        self._last_sim_s: Optional[float] = None
        self._last_sim_advance_wall_s: Optional[float] = None
        self._last_seq: Optional[int] = None
        self._last_seq_wall_s: Optional[float] = None
        self._missing_since_wall_s: Optional[float] = None

        self._active_cmd_dir: int = 0
        self._motion_cmd_start_sim_s: Optional[float] = None
        self._window: Deque[Tuple[float, float, float, float]] = deque()
        self._osc_window: Deque[Tuple[float, float, float]] = deque()
        self._reversal_times: Deque[float] = deque()
        self._total_reversals: int = 0

        self._last_moving_sample: Optional[Tuple[float, float, float, float]] = None
        self._physical_stall_onset_sim_s: Optional[float] = None
        self._terminal_status: Optional[WatchdogStatusV3] = None

    @property
    def status(self) -> WatchdogStatusV3:
        if self._terminal_status is not None:
            return self._terminal_status
        return WatchdogStatusV3(terminated=False, reason=TerminationReasonV3.RUNNING, detail="ok")

    def _terminate(
        self,
        reason: TerminationReasonV3,
        detail: str,
        sample: TelemetrySampleV3,
        window_start_sim_s: Optional[float] = None,
        physical_stall_onset_sim_s: Optional[float] = None,
        cum_disp: Optional[float] = None,
        net_disp: Optional[float] = None,
    ) -> WatchdogStatusV3:
        win_lat = (
            max(0.0, float(sample.sim_s) - window_start_sim_s)
            if (window_start_sim_s is not None and _is_finite(sample.sim_s))
            else None
        )
        phys_lat = (
            max(0.0, float(sample.sim_s) - physical_stall_onset_sim_s)
            if (physical_stall_onset_sim_s is not None and _is_finite(sample.sim_s))
            else None
        )
        self._terminal_status = WatchdogStatusV3(
            terminated=True,
            reason=reason,
            detail=detail,
            detection_wall_s=sample.wall_s,
            detection_sim_s=float(sample.sim_s) if _is_finite(sample.sim_s) else None,
            window_start_sim_s=window_start_sim_s,
            physical_stall_onset_sim_s=physical_stall_onset_sim_s,
            window_latency_s=win_lat,
            physical_stall_latency_s=phys_lat,
            cumulative_disp_in_window_m=cum_disp,
            net_disp_in_window_m=net_disp,
            direction_reversals_seen=self._total_reversals,
        )
        return self._terminal_status

    def force_terminate(
        self,
        reason: TerminationReasonV3,
        detail: str,
        wall_s: float,
        sim_s: Optional[float] = None,
    ) -> WatchdogStatusV3:
        if self._terminal_status is not None:
            return self._terminal_status
        self._terminal_status = WatchdogStatusV3(
            terminated=True,
            reason=reason,
            detail=detail,
            detection_wall_s=wall_s,
            detection_sim_s=float(sim_s) if _is_finite(sim_s) else None,
            direction_reversals_seen=self._total_reversals,
        )
        return self._terminal_status

    def _reset_short_window(self) -> None:
        self._window.clear()
        self._motion_cmd_start_sim_s = None
        self._last_moving_sample = None
        self._physical_stall_onset_sim_s = None

    def _reset_all_motion(self) -> None:
        self._reset_short_window()
        self._osc_window.clear()
        self._reversal_times.clear()
        self._active_cmd_dir = 0

    def reset_for_new_goal(self) -> None:
        """Reset per-goal progress/oscillation windows without clearing fatal/safety termination."""
        if self._terminal_status is not None and self._terminal_status.reason in (
            TerminationReasonV3.MISSING_TELEMETRY,
            TerminationReasonV3.STALE_TELEMETRY,
            TerminationReasonV3.SIM_PAUSED,
            TerminationReasonV3.SIM_CLOCK_RESET,
            TerminationReasonV3.TIMEOUT,
            TerminationReasonV3.INTERRUPTED,
            TerminationReasonV3.EXCEPTION,
        ):
            return
        self._terminal_status = None
        self._reset_all_motion()

    def _update_physical_stall_onset(
        self, sim_s: float, gt_x: float, gt_y: float, gt_yaw: float, cmd_linear_active: bool
    ) -> None:
        if self._last_moving_sample is None:
            self._last_moving_sample = (sim_s, gt_x, gt_y, gt_yaw)
            return
        pt, px, py, pyaw = self._last_moving_sample
        dt = sim_s - pt
        if dt <= 1e-6:
            return
        speed = math.hypot(gt_x - px, gt_y - py) / dt
        yaw_rate = abs(_angle_diff(gt_yaw, pyaw)) / dt
        moving = (
            speed >= self.cfg.physical_motion_speed_thresh_mps
            if cmd_linear_active
            else yaw_rate >= self.cfg.physical_motion_yaw_rate_thresh_rad_s
        )
        if moving:
            self._last_moving_sample = (sim_s, gt_x, gt_y, gt_yaw)
            self._physical_stall_onset_sim_s = None
        elif self._physical_stall_onset_sim_s is None:
            self._physical_stall_onset_sim_s = pt

    def update(self, sample: TelemetrySampleV3) -> WatchdogStatusV3:
        if self._terminal_status is not None:
            return self._terminal_status

        if self._start_wall_s is None:
            self._start_wall_s = sample.wall_s

        # 1. Independent wall-clock timeout (always active even with missing sim clock).
        if sample.wall_s - self._start_wall_s >= self.cfg.max_wall_duration_s:
            return self._terminate(
                TerminationReasonV3.TIMEOUT,
                f"wall duration {sample.wall_s - self._start_wall_s:.2f}s >= {self.cfg.max_wall_duration_s:.2f}s",
                sample,
            )

        # 2. Missing / non-finite telemetry check.
        valid = (
            _is_finite(sample.sim_s)
            and _is_finite(sample.gt_x)
            and _is_finite(sample.gt_y)
            and _is_finite(sample.gt_yaw)
        )
        if not valid:
            if self._missing_since_wall_s is None:
                self._missing_since_wall_s = sample.wall_s
            gap = sample.wall_s - self._missing_since_wall_s
            if gap >= self.cfg.telemetry_timeout_s:
                return self._terminate(
                    TerminationReasonV3.MISSING_TELEMETRY,
                    f"missing/non-finite telemetry for {gap:.2f}s >= {self.cfg.telemetry_timeout_s:.2f}s",
                    sample,
                )
            return self.status
        self._missing_since_wall_s = None

        # 3. Stale telemetry sequence check.
        if self._last_seq is None or sample.telemetry_seq != self._last_seq:
            self._last_seq = sample.telemetry_seq
            self._last_seq_wall_s = sample.wall_s
        elif self._last_seq_wall_s is not None:
            stale_s = sample.wall_s - self._last_seq_wall_s
            if stale_s >= self.cfg.telemetry_timeout_s:
                return self._terminate(
                    TerminationReasonV3.STALE_TELEMETRY,
                    f"telemetry seq {sample.telemetry_seq} stale for {stale_s:.2f}s >= {self.cfg.telemetry_timeout_s:.2f}s",
                    sample,
                )

        sim_s = float(sample.sim_s)
        gt_x = float(sample.gt_x)
        gt_y = float(sample.gt_y)
        gt_yaw = float(sample.gt_yaw)

        # 4. Simulation clock reset & pause checks.
        if self._start_sim_s is None:
            self._start_sim_s = sim_s
            self._last_sim_s = sim_s
            self._last_sim_advance_wall_s = sample.wall_s
        else:
            if self._last_sim_s is not None and sim_s < self._last_sim_s - 1e-6:
                return self._terminate(
                    TerminationReasonV3.SIM_CLOCK_RESET,
                    f"sim clock jumped backward from {self._last_sim_s:.3f}s to {sim_s:.3f}s",
                    sample,
                )
            if self._last_sim_s is not None and sim_s > self._last_sim_s + 1e-9:
                self._last_sim_s = sim_s
                self._last_sim_advance_wall_s = sample.wall_s
            elif self._last_sim_advance_wall_s is not None:
                paused_s = sample.wall_s - self._last_sim_advance_wall_s
                if paused_s >= self.cfg.sim_pause_timeout_s:
                    return self._terminate(
                        TerminationReasonV3.SIM_PAUSED,
                        f"sim clock stalled at {self._last_sim_s:.3f}s for {paused_s:.2f}s wall",
                        sample,
                    )

        # 5. Scheduled completion (distinct from unexpected timeout).
        if (
            self.cfg.planned_sim_duration_s is not None
            and sim_s - self._start_sim_s >= self.cfg.planned_sim_duration_s
        ):
            return self._terminate(
                TerminationReasonV3.COMPLETED,
                f"scheduled sim duration {sim_s - self._start_sim_s:.2f}s >= {self.cfg.planned_sim_duration_s:.2f}s",
                sample,
            )

        # 6. Independent simulation-clock hard timeout.
        if sim_s - self._start_sim_s >= self.cfg.max_sim_duration_s:
            return self._terminate(
                TerminationReasonV3.TIMEOUT,
                f"sim duration {sim_s - self._start_sim_s:.2f}s >= {self.cfg.max_sim_duration_s:.2f}s",
                sample,
            )

        # 7. Intentional stationary periods reset progress windows cleanly.
        cmd_linear_active = abs(sample.cmd_v) >= self.cfg.cmd_linear_threshold
        cmd_angular_active = abs(sample.cmd_w) >= self.cfg.cmd_angular_threshold
        if not (cmd_linear_active or cmd_angular_active):
            self._reset_all_motion()
            return self.status

        # 8. Track direction flips for reversal-safe assessment + anti-oscillation guard.
        new_dir = _cmd_direction(sample.cmd_v, self.cfg.cmd_linear_threshold)
        if new_dir != 0 and self._active_cmd_dir != 0 and new_dir != self._active_cmd_dir:
            self._reset_short_window()
            self._reversal_times.append(sim_s)
            self._total_reversals += 1
        if new_dir != 0:
            self._active_cmd_dir = new_dir

        # Update longer oscillation bounding-box window.
        self._osc_window.append((sim_s, gt_x, gt_y))
        while len(self._osc_window) >= 2 and (sim_s - self._osc_window[1][0]) >= self.cfg.oscillation_window_s:
            self._osc_window.popleft()
        while self._reversal_times and (sim_s - self._reversal_times[0]) > self.cfg.oscillation_window_s:
            self._reversal_times.popleft()

        if len(self._osc_window) >= 2:
            xs = [p[1] for p in self._osc_window]
            ys = [p[2] for p in self._osc_window]
            bbox_span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            osc_elapsed = sim_s - self._osc_window[0][0]
            if (
                len(self._reversal_times) >= self.cfg.max_reversals_without_progress
                and osc_elapsed >= self.cfg.oscillation_min_elapsed_s
                and bbox_span < self.cfg.oscillation_min_span_m
            ):
                return self._terminate(
                    TerminationReasonV3.OSCILLATING_NO_PROGRESS,
                    (
                        f"{len(self._reversal_times)} direction reversals within {osc_elapsed:.2f}s "
                        f"with bbox span={bbox_span:.4f}m (<{self.cfg.oscillation_min_span_m:.2f}m)"
                    ),
                    sample,
                    window_start_sim_s=self._osc_window[0][0],
                    net_disp=bbox_span,
                )

        # 9. Short per-direction progress window with startup grace.
        if self._motion_cmd_start_sim_s is None:
            self._motion_cmd_start_sim_s = sim_s
        if sim_s - self._motion_cmd_start_sim_s < self.cfg.startup_grace_s:
            return self.status

        self._update_physical_stall_onset(sim_s, gt_x, gt_y, gt_yaw, cmd_linear_active)
        self._window.append((sim_s, gt_x, gt_y, gt_yaw))
        while len(self._window) >= 2 and (sim_s - self._window[1][0]) >= self.cfg.immobilization_window_s:
            self._window.popleft()

        win_t0, x0, y0, yaw0 = self._window[0]
        if sim_s - win_t0 < self.cfg.immobilization_window_s:
            return self.status

        net_disp = math.hypot(gt_x - x0, gt_y - y0)
        cum_disp = 0.0
        for (_, ax, ay, _), (_, bx, by, _) in zip(self._window, list(self._window)[1:]):
            cum_disp += math.hypot(bx - ax, by - ay)
        yaw_change = abs(_angle_diff(gt_yaw, yaw0))

        if cmd_linear_active:
            progress_ok = net_disp >= self.cfg.min_displacement_m and cum_disp >= self.cfg.min_cumulative_disp_m
        else:
            progress_ok = yaw_change >= self.cfg.min_yaw_change_rad

        if not progress_ok:
            # Distinguish pure oscillation (large cumulative motion, tiny net span) from stall.
            if cmd_linear_active and cum_disp >= self.cfg.min_cumulative_disp_m and net_disp < self.cfg.min_displacement_m:
                reason = TerminationReasonV3.OSCILLATING_NO_PROGRESS
            else:
                reason = TerminationReasonV3.IMMOBILIZED
            phys_onset = self._physical_stall_onset_sim_s if self._physical_stall_onset_sim_s is not None else win_t0
            return self._terminate(
                reason,
                (
                    f"commanded (v={sample.cmd_v:.2f}, w={sample.cmd_w:+.2f}) for {sim_s - win_t0:.2f}s: "
                    f"net={net_disp:.4f}m, cum={cum_disp:.4f}m, |dyaw|={math.degrees(yaw_change):.2f}deg"
                ),
                sample,
                window_start_sim_s=win_t0,
                physical_stall_onset_sim_s=phys_onset,
                cum_disp=cum_disp,
                net_disp=net_disp,
            )

        return self.status


def run_supervised_loop_v3(
    watchdog: SimulationWatchdogV3,
    poll_fn: Callable[[], TelemetrySampleV3],
    publish_cmd_fn: Callable[[float, float], None],
    zero_cmd_fn: Callable[[], None],
    should_stop_fn: Callable[[], bool] = lambda: False,
    zero_repeats: int = 6,
    sleep_fn: Callable[[float], None] = time.sleep,
    tick_s: float = 0.05,
    on_sample_fn: Optional[Callable[[TelemetrySampleV3, WatchdogStatusV3], None]] = None,
    post_stop_max_samples: int = 40,
    post_stop_sleep_s: float = 0.1,
    stop_timeout_s: float = 4.0,
    wheel_vel_threshold_rad_s: float = 0.05,
    min_consecutive_stationary_samples: int = 3,
) -> WatchdogStatusV3:
    """Supervised loop preserving primary failure reason and verifying wheel settling."""
    last_sample: Optional[TelemetrySampleV3] = None
    final_status: Optional[WatchdogStatusV3] = None
    attempts = 0
    successes = 0
    failures = 0
    cleanup_errors: List[str] = []
    stop_cmd_wall_s: Optional[float] = None
    stop_cmd_sim_s: Optional[float] = None
    wheel_stop: Optional[WheelStopReportV3] = None

    try:
        while True:
            if should_stop_fn():
                wall_s = last_sample.wall_s if last_sample is not None else time.monotonic()
                sim_s = last_sample.sim_s if last_sample is not None else None
                final_status = watchdog.force_terminate(
                    TerminationReasonV3.INTERRUPTED,
                    "interrupted by caller/signal",
                    wall_s=wall_s,
                    sim_s=sim_s,
                )
                break

            sample = poll_fn()
            last_sample = sample
            status = watchdog.update(sample)
            if on_sample_fn is not None:
                on_sample_fn(sample, status)

            if status.terminated:
                final_status = status
                break

            publish_cmd_fn(sample.cmd_v, sample.cmd_w)
            sleep_fn(tick_s)
    except KeyboardInterrupt:
        wall_s = last_sample.wall_s if last_sample is not None else time.monotonic()
        sim_s = last_sample.sim_s if last_sample is not None else None
        final_status = watchdog.force_terminate(
            TerminationReasonV3.INTERRUPTED,
            "KeyboardInterrupt received",
            wall_s=wall_s,
            sim_s=sim_s,
        )
    except Exception as exc:
        wall_s = last_sample.wall_s if last_sample is not None else time.monotonic()
        sim_s = last_sample.sim_s if last_sample is not None else None
        final_status = watchdog.force_terminate(
            TerminationReasonV3.EXCEPTION,
            f"{type(exc).__name__}: {exc}",
            wall_s=wall_s,
            sim_s=sim_s,
        )
    finally:
        stop_cmd_wall_s = time.monotonic()
        stop_cmd_sim_s = last_sample.sim_s if (last_sample is not None and _is_finite(last_sample.sim_s)) else None
        for _ in range(max(1, zero_repeats)):
            attempts += 1
            try:
                zero_cmd_fn()
                successes += 1
            except Exception as exc:
                failures += 1
                cleanup_errors.append(f"{type(exc).__name__}: {exc}")

        if post_stop_max_samples > 0:
            collected: List[TelemetrySampleV3] = []
            base_jseq = last_sample.joint_seq if last_sample is not None else None
            base_sim = last_sample.sim_s if last_sample is not None else None
            for _ in range(post_stop_max_samples):
                sleep_fn(post_stop_sleep_s)
                try:
                    s = poll_fn()
                except Exception as exc:
                    cleanup_errors.append(f"post_stop_poll: {type(exc).__name__}: {exc}")
                    break
                collected.append(s)
                if (
                    stop_cmd_sim_s is not None
                    and _is_finite(s.sim_s)
                    and (float(s.sim_s) - stop_cmd_sim_s) > stop_timeout_s
                ):
                    break
            wheel_stop = verify_wheel_stoppage_v3(
                collected,
                stop_cmd_wall_s=stop_cmd_wall_s,
                stop_cmd_sim_s=stop_cmd_sim_s,
                baseline_joint_seq=base_jseq,
                baseline_sim_s=base_sim,
                wheel_vel_threshold_rad_s=wheel_vel_threshold_rad_s,
                min_consecutive_stationary_samples=min_consecutive_stationary_samples,
                stop_timeout_s=stop_timeout_s,
                require_chassis_stop=True,
            )

    if final_status is None:
        final_status = watchdog.status

    return replace(
        final_status,
        cleanup=CleanupReportV3(
            zero_cmd_attempts=attempts,
            zero_cmd_successes=successes,
            zero_cmd_failures=failures,
            cleanup_errors=tuple(cleanup_errors),
        ),
        wheel_stop=wheel_stop,
    )
