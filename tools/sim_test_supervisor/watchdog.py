"""Reusable simulation-only watchdog and supervised experiment runner.

Strictly isolated from production ROS packages. Ground-truth pose is consumed
only by this test supervisor for evaluation and emergency test termination.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable, Deque, Optional, Sequence, Tuple


class TerminationReason(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    IMMOBILIZED = "immobilized"
    MISSING_TELEMETRY = "missing_telemetry"
    STALE_TELEMETRY = "stale_telemetry"
    SIM_PAUSED = "sim_paused"
    SIM_CLOCK_RESET = "sim_clock_reset"
    TIMEOUT = "timeout"
    INTERRUPTED = "interrupted"
    EXCEPTION = "exception"


@dataclass(frozen=True)
class WatchdogConfig:
    max_duration_s: float = 120.0
    planned_duration_s: Optional[float] = None
    cmd_linear_threshold: float = 0.05
    cmd_angular_threshold: float = 0.05
    min_displacement_m: float = 0.15
    min_yaw_change_rad: float = 0.05
    physical_motion_speed_thresh_mps: float = 0.05
    physical_motion_yaw_rate_thresh_rad_s: float = 0.03
    immobilization_window_s: float = 5.0
    telemetry_timeout_s: float = 2.0
    sim_pause_timeout_s: float = 3.0
    startup_grace_s: float = 1.0


@dataclass(frozen=True)
class TelemetrySample:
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
class CleanupReport:
    zero_cmd_attempts: int = 0
    zero_cmd_successes: int = 0
    zero_cmd_failures: int = 0
    last_error: Optional[str] = None


@dataclass(frozen=True)
class WheelStopVerification:
    verified: bool
    status: str
    detail: str
    max_abs_wheel_vel_rad_s: Optional[float] = None
    fresh_samples: int = 0


@dataclass(frozen=True)
class WatchdogStatus:
    terminated: bool
    reason: TerminationReason
    detail: str
    detection_wall_s: Optional[float] = None
    detection_sim_s: Optional[float] = None
    window_start_sim_s: Optional[float] = None
    physical_stall_onset_sim_s: Optional[float] = None
    stall_onset_sim_s: Optional[float] = None  # backward-compatible alias of window_start_sim_s
    termination_latency_s: Optional[float] = None
    physical_stall_latency_s: Optional[float] = None
    cleanup: Optional[CleanupReport] = None
    wheel_stop: Optional[WheelStopVerification] = None


def _is_finite(val: Optional[float]) -> bool:
    return val is not None and math.isfinite(val)


def _angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def verify_wheel_stoppage(
    samples: Sequence[TelemetrySample],
    baseline_joint_seq: Optional[int] = None,
    baseline_sim_s: Optional[float] = None,
    wheel_vel_threshold_rad_s: float = 0.05,
    min_fresh_samples: int = 2,
) -> WheelStopVerification:
    """Verify physical wheel stoppage using fresh, finite simulator joint telemetry.

    Missing, non-finite, stale, or non-advancing telemetry NEVER verifies stoppage.
    """
    if not samples:
        return WheelStopVerification(
            verified=False,
            status="missing_telemetry",
            detail="no post-termination telemetry samples collected",
            fresh_samples=0,
        )

    last_jseq = baseline_joint_seq
    last_sim = baseline_sim_s
    fresh_valid = 0
    max_abs_vel = 0.0
    had_invalid = False

    for s in samples:
        if not _is_finite(s.sim_s):
            had_invalid = True
            continue
        if s.wheel_velocities_rad_s is None or len(s.wheel_velocities_rad_s) == 0:
            had_invalid = True
            continue
        if not all(_is_finite(v) for v in s.wheel_velocities_rad_s):
            had_invalid = True
            continue

        jseq_fresh = s.joint_seq is not None and (last_jseq is None or s.joint_seq != last_jseq)
        sim_fresh = last_sim is None or float(s.sim_s) > float(last_sim) + 1e-9
        if not (jseq_fresh and sim_fresh):
            continue

        last_jseq = s.joint_seq
        last_sim = float(s.sim_s)
        fresh_valid += 1
        max_abs_vel = max(max_abs_vel, max(abs(v) for v in s.wheel_velocities_rad_s))

    if fresh_valid < min_fresh_samples:
        reason = "missing_or_invalid_telemetry" if had_invalid else "stale_telemetry"
        return WheelStopVerification(
            verified=False,
            status=reason,
            detail=f"only {fresh_valid} fresh valid telemetry sample(s) (< {min_fresh_samples})",
            max_abs_wheel_vel_rad_s=max_abs_vel if fresh_valid > 0 else None,
            fresh_samples=fresh_valid,
        )

    if max_abs_vel > wheel_vel_threshold_rad_s:
        return WheelStopVerification(
            verified=False,
            status="wheels_still_moving",
            detail=f"max |wheel_vel|={max_abs_vel:.4f} rad/s > {wheel_vel_threshold_rad_s:.4f} rad/s",
            max_abs_wheel_vel_rad_s=max_abs_vel,
            fresh_samples=fresh_valid,
        )

    return WheelStopVerification(
        verified=True,
        status="verified_stopped",
        detail=f"{fresh_valid} fresh samples with max |wheel_vel|={max_abs_vel:.4f} rad/s",
        max_abs_wheel_vel_rad_s=max_abs_vel,
        fresh_samples=fresh_valid,
    )


class SimulationWatchdog:
    """Evaluates telemetry against safety/liveness rules on each supervisor tick."""

    def __init__(self, config: Optional[WatchdogConfig] = None) -> None:
        self.cfg = config or WatchdogConfig()
        self._start_wall_s: Optional[float] = None
        self._start_sim_s: Optional[float] = None
        self._last_sim_s: Optional[float] = None
        self._last_sim_advance_wall_s: Optional[float] = None
        self._last_seq: Optional[int] = None
        self._last_seq_wall_s: Optional[float] = None
        self._missing_since_wall_s: Optional[float] = None
        self._motion_cmd_start_sim_s: Optional[float] = None
        self._window: Deque[Tuple[float, float, float, float]] = deque()
        self._last_moving_sample: Optional[Tuple[float, float, float, float]] = None
        self._physical_stall_onset_sim_s: Optional[float] = None
        self._terminal_status: Optional[WatchdogStatus] = None

    @property
    def status(self) -> WatchdogStatus:
        if self._terminal_status is not None:
            return self._terminal_status
        return WatchdogStatus(terminated=False, reason=TerminationReason.RUNNING, detail="ok")

    def _terminate(
        self,
        reason: TerminationReason,
        detail: str,
        sample: TelemetrySample,
        window_start_sim_s: Optional[float] = None,
        physical_stall_onset_sim_s: Optional[float] = None,
    ) -> WatchdogStatus:
        win_latency = None
        if window_start_sim_s is not None and _is_finite(sample.sim_s):
            win_latency = max(0.0, float(sample.sim_s) - window_start_sim_s)
        phys_latency = None
        if physical_stall_onset_sim_s is not None and _is_finite(sample.sim_s):
            phys_latency = max(0.0, float(sample.sim_s) - physical_stall_onset_sim_s)
        self._terminal_status = WatchdogStatus(
            terminated=True,
            reason=reason,
            detail=detail,
            detection_wall_s=sample.wall_s,
            detection_sim_s=sample.sim_s if _is_finite(sample.sim_s) else None,
            window_start_sim_s=window_start_sim_s,
            physical_stall_onset_sim_s=physical_stall_onset_sim_s,
            stall_onset_sim_s=window_start_sim_s,
            termination_latency_s=win_latency,
            physical_stall_latency_s=phys_latency,
        )
        return self._terminal_status

    def force_terminate(
        self,
        reason: TerminationReason,
        detail: str,
        wall_s: float,
        sim_s: Optional[float] = None,
    ) -> WatchdogStatus:
        if self._terminal_status is not None:
            return self._terminal_status
        self._terminal_status = WatchdogStatus(
            terminated=True,
            reason=reason,
            detail=detail,
            detection_wall_s=wall_s,
            detection_sim_s=sim_s if _is_finite(sim_s) else None,
        )
        return self._terminal_status

    def _reset_motion_window(self) -> None:
        self._motion_cmd_start_sim_s = None
        self._window.clear()
        self._last_moving_sample = None
        self._physical_stall_onset_sim_s = None

    def _update_physical_stall_onset(
        self, sim_s: float, gt_x: float, gt_y: float, gt_yaw: float, cmd_linear_active: bool
    ) -> None:
        """Independently track when physical GT motion stopped advancing."""
        if self._last_moving_sample is None:
            self._last_moving_sample = (sim_s, gt_x, gt_y, gt_yaw)
            return

        prev_t, prev_x, prev_y, prev_yaw = self._last_moving_sample
        dt = sim_s - prev_t
        if dt <= 1e-6:
            return
        speed = math.hypot(gt_x - prev_x, gt_y - prev_y) / dt
        yaw_rate = abs(_angle_diff(gt_yaw, prev_yaw)) / dt
        physically_moving = (
            speed >= self.cfg.physical_motion_speed_thresh_mps
            if cmd_linear_active
            else yaw_rate >= self.cfg.physical_motion_yaw_rate_thresh_rad_s
        )
        if physically_moving:
            self._last_moving_sample = (sim_s, gt_x, gt_y, gt_yaw)
            self._physical_stall_onset_sim_s = None
        elif self._physical_stall_onset_sim_s is None:
            self._physical_stall_onset_sim_s = prev_t

    def update(self, sample: TelemetrySample) -> WatchdogStatus:
        if self._terminal_status is not None:
            return self._terminal_status

        if self._start_wall_s is None:
            self._start_wall_s = sample.wall_s

        # 1. Hard wall-time bound always enforced even without valid sim clock/GT.
        if sample.wall_s - self._start_wall_s >= self.cfg.max_duration_s:
            return self._terminate(
                TerminationReason.TIMEOUT,
                f"wall duration {sample.wall_s - self._start_wall_s:.2f}s >= {self.cfg.max_duration_s:.2f}s",
                sample,
            )

        # 2. Missing / non-finite telemetry check.
        telemetry_valid = (
            _is_finite(sample.sim_s)
            and _is_finite(sample.gt_x)
            and _is_finite(sample.gt_y)
            and _is_finite(sample.gt_yaw)
        )
        if not telemetry_valid:
            if self._missing_since_wall_s is None:
                self._missing_since_wall_s = sample.wall_s
            gap = sample.wall_s - self._missing_since_wall_s
            if gap >= self.cfg.telemetry_timeout_s:
                return self._terminate(
                    TerminationReason.MISSING_TELEMETRY,
                    f"missing or non-finite telemetry for {gap:.2f}s >= {self.cfg.telemetry_timeout_s:.2f}s",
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
                    TerminationReason.STALE_TELEMETRY,
                    f"telemetry seq {sample.telemetry_seq} stale for {stale_s:.2f}s >= {self.cfg.telemetry_timeout_s:.2f}s",
                    sample,
                )

        sim_s = float(sample.sim_s)
        gt_x = float(sample.gt_x)
        gt_y = float(sample.gt_y)
        gt_yaw = float(sample.gt_yaw)

        # 4. Simulation clock reset and pause checks.
        if self._start_sim_s is None:
            self._start_sim_s = sim_s
            self._last_sim_s = sim_s
            self._last_sim_advance_wall_s = sample.wall_s
        else:
            if self._last_sim_s is not None and sim_s < self._last_sim_s - 1e-6:
                return self._terminate(
                    TerminationReason.SIM_CLOCK_RESET,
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
                        TerminationReason.SIM_PAUSED,
                        f"sim clock stalled at {self._last_sim_s:.3f}s for {paused_s:.2f}s wall >= {self.cfg.sim_pause_timeout_s:.2f}s",
                        sample,
                    )

        # 5. Scheduled completion (distinct from unexpected timeout!).
        if self.cfg.planned_duration_s is not None and sim_s - self._start_sim_s >= self.cfg.planned_duration_s:
            return self._terminate(
                TerminationReason.COMPLETED,
                f"scheduled sim duration {sim_s - self._start_sim_s:.2f}s >= {self.cfg.planned_duration_s:.2f}s",
                sample,
            )

        # 6. Hard sim-time duration bound (unexpected timeout).
        if sim_s - self._start_sim_s >= self.cfg.max_duration_s:
            return self._terminate(
                TerminationReason.TIMEOUT,
                f"sim duration {sim_s - self._start_sim_s:.2f}s >= {self.cfg.max_duration_s:.2f}s",
                sample,
            )

        # 7. Immobilization check ONLY while non-zero motion command is active.
        cmd_linear_active = abs(sample.cmd_v) >= self.cfg.cmd_linear_threshold
        cmd_angular_active = abs(sample.cmd_w) >= self.cfg.cmd_angular_threshold
        if not (cmd_linear_active or cmd_angular_active):
            self._reset_motion_window()
            return self.status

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
        yaw_change = abs(_angle_diff(gt_yaw, yaw0))
        linear_ok = net_disp >= self.cfg.min_displacement_m
        yaw_ok = yaw_change >= self.cfg.min_yaw_change_rad

        moving_as_commanded = linear_ok if cmd_linear_active else yaw_ok
        if not moving_as_commanded:
            phys_onset = self._physical_stall_onset_sim_s if self._physical_stall_onset_sim_s is not None else win_t0
            return self._terminate(
                TerminationReason.IMMOBILIZED,
                (
                    f"commanded (v={sample.cmd_v:.2f}, w={sample.cmd_w:+.2f}) for "
                    f"{sim_s - win_t0:.2f}s with disp={net_disp:.4f}m (<{self.cfg.min_displacement_m:.2f}m) "
                    f"and |dyaw|={math.degrees(yaw_change):.2f}deg"
                ),
                sample,
                window_start_sim_s=win_t0,
                physical_stall_onset_sim_s=phys_onset,
            )

        return self.status


def run_supervised_loop(
    watchdog: SimulationWatchdog,
    poll_fn: Callable[[], TelemetrySample],
    publish_cmd_fn: Callable[[float, float], None],
    zero_cmd_fn: Callable[[], None],
    should_stop_fn: Callable[[], bool] = lambda: False,
    zero_repeats: int = 5,
    sleep_fn: Callable[[float], None] = time.sleep,
    tick_s: float = 0.05,
    on_sample_fn: Optional[Callable[[TelemetrySample, WatchdogStatus], None]] = None,
    post_stop_samples: int = 0,
    post_stop_sleep_s: float = 0.1,
) -> WatchdogStatus:
    """Run a command/telemetry loop with guaranteed zero-command cleanup and verification."""
    last_sample: Optional[TelemetrySample] = None
    final_status: Optional[WatchdogStatus] = None
    attempts = 0
    successes = 0
    failures = 0
    last_err: Optional[str] = None
    wheel_stop: Optional[WheelStopVerification] = None

    try:
        while True:
            if should_stop_fn():
                wall_s = last_sample.wall_s if last_sample is not None else time.monotonic()
                sim_s = last_sample.sim_s if last_sample is not None else None
                final_status = watchdog.force_terminate(
                    TerminationReason.INTERRUPTED,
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
            TerminationReason.INTERRUPTED,
            "KeyboardInterrupt received",
            wall_s=wall_s,
            sim_s=sim_s,
        )
    except Exception as exc:
        wall_s = last_sample.wall_s if last_sample is not None else time.monotonic()
        sim_s = last_sample.sim_s if last_sample is not None else None
        final_status = watchdog.force_terminate(
            TerminationReason.EXCEPTION,
            f"{type(exc).__name__}: {exc}",
            wall_s=wall_s,
            sim_s=sim_s,
        )
    finally:
        for _ in range(max(1, zero_repeats)):
            attempts += 1
            try:
                zero_cmd_fn()
                successes += 1
            except Exception as exc:
                failures += 1
                last_err = f"{type(exc).__name__}: {exc}"

        if post_stop_samples > 0:
            collected = []
            base_jseq = last_sample.joint_seq if last_sample is not None else None
            base_sim = last_sample.sim_s if last_sample is not None else None
            for _ in range(post_stop_samples):
                sleep_fn(post_stop_sleep_s)
                try:
                    collected.append(poll_fn())
                except Exception:
                    break
            wheel_stop = verify_wheel_stoppage(
                collected,
                baseline_joint_seq=base_jseq,
                baseline_sim_s=base_sim,
            )

    if final_status is None:
        final_status = watchdog.status

    return replace(
        final_status,
        cleanup=CleanupReport(
            zero_cmd_attempts=attempts,
            zero_cmd_successes=successes,
            zero_cmd_failures=failures,
            last_error=last_err,
        ),
        wheel_stop=wheel_stop,
    )
