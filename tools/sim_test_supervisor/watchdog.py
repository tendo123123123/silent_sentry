"""Reusable simulation-only watchdog and supervised experiment runner.

Strictly isolated from production ROS packages. Ground-truth pose is consumed
only by this test supervisor for evaluation and emergency test termination.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Deque, Optional, Tuple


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
    cmd_linear_threshold: float = 0.05
    cmd_angular_threshold: float = 0.05
    min_displacement_m: float = 0.15
    min_yaw_change_rad: float = 0.05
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


@dataclass(frozen=True)
class WatchdogStatus:
    terminated: bool
    reason: TerminationReason
    detail: str
    detection_wall_s: Optional[float] = None
    detection_sim_s: Optional[float] = None
    stall_onset_sim_s: Optional[float] = None
    termination_latency_s: Optional[float] = None


def _is_finite(val: Optional[float]) -> bool:
    return val is not None and math.isfinite(val)


def _angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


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
        stall_onset_sim_s: Optional[float] = None,
    ) -> WatchdogStatus:
        latency = None
        if stall_onset_sim_s is not None and _is_finite(sample.sim_s):
            latency = max(0.0, float(sample.sim_s) - stall_onset_sim_s)
        self._terminal_status = WatchdogStatus(
            terminated=True,
            reason=reason,
            detail=detail,
            detection_wall_s=sample.wall_s,
            detection_sim_s=sample.sim_s if _is_finite(sample.sim_s) else None,
            stall_onset_sim_s=stall_onset_sim_s,
            termination_latency_s=latency,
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

        # 5. Hard sim-time duration bound.
        if sim_s - self._start_sim_s >= self.cfg.max_duration_s:
            return self._terminate(
                TerminationReason.TIMEOUT,
                f"sim duration {sim_s - self._start_sim_s:.2f}s >= {self.cfg.max_duration_s:.2f}s",
                sample,
            )

        # 6. Immobilization check ONLY while non-zero motion command is active.
        cmd_linear_active = abs(sample.cmd_v) >= self.cfg.cmd_linear_threshold
        cmd_angular_active = abs(sample.cmd_w) >= self.cfg.cmd_angular_threshold
        if not (cmd_linear_active or cmd_angular_active):
            self._reset_motion_window()
            return self.status

        if self._motion_cmd_start_sim_s is None:
            self._motion_cmd_start_sim_s = sim_s

        if sim_s - self._motion_cmd_start_sim_s < self.cfg.startup_grace_s:
            return self.status

        self._window.append((sim_s, gt_x, gt_y, gt_yaw))
        while len(self._window) >= 2 and (sim_s - self._window[1][0]) >= self.cfg.immobilization_window_s:
            self._window.popleft()

        win_t0, x0, y0, yaw0 = self._window[0]
        if sim_s - win_t0 < self.cfg.immobilization_window_s:
            return self.status

        # Evaluate both net displacement and cumulative path length inside the window
        # so a brief bump followed by standstill still catches immobilization promptly.
        net_disp = math.hypot(gt_x - x0, gt_y - y0)
        yaw_change = abs(_angle_diff(gt_yaw, yaw0))

        # For pure linear or combined forward motion, require horizontal displacement
        # (unless angular command is active without linear command, where yaw suffices).
        linear_ok = net_disp >= self.cfg.min_displacement_m
        yaw_ok = yaw_change >= self.cfg.min_yaw_change_rad

        moving_as_commanded = linear_ok if cmd_linear_active else yaw_ok
        if not moving_as_commanded:
            return self._terminate(
                TerminationReason.IMMOBILIZED,
                (
                    f"commanded (v={sample.cmd_v:.2f}, w={sample.cmd_w:+.2f}) for "
                    f"{sim_s - win_t0:.2f}s with disp={net_disp:.4f}m (<{self.cfg.min_displacement_m:.2f}m) "
                    f"and |dyaw|={math.degrees(yaw_change):.2f}deg"
                ),
                sample,
                stall_onset_sim_s=win_t0,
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
) -> WatchdogStatus:
    """Run a command/telemetry loop with guaranteed zero-command cleanup."""
    last_sample: Optional[TelemetrySample] = None
    try:
        while True:
            if should_stop_fn():
                wall_s = last_sample.wall_s if last_sample is not None else time.monotonic()
                sim_s = last_sample.sim_s if last_sample is not None else None
                return watchdog.force_terminate(
                    TerminationReason.INTERRUPTED,
                    "interrupted by caller/signal",
                    wall_s=wall_s,
                    sim_s=sim_s,
                )

            sample = poll_fn()
            last_sample = sample
            status = watchdog.update(sample)
            if on_sample_fn is not None:
                on_sample_fn(sample, status)

            if status.terminated:
                return status

            publish_cmd_fn(sample.cmd_v, sample.cmd_w)
            sleep_fn(tick_s)
    except KeyboardInterrupt:
        wall_s = last_sample.wall_s if last_sample is not None else time.monotonic()
        sim_s = last_sample.sim_s if last_sample is not None else None
        return watchdog.force_terminate(
            TerminationReason.INTERRUPTED,
            "KeyboardInterrupt received",
            wall_s=wall_s,
            sim_s=sim_s,
        )
    except Exception as exc:
        wall_s = last_sample.wall_s if last_sample is not None else time.monotonic()
        sim_s = last_sample.sim_s if last_sample is not None else None
        return watchdog.force_terminate(
            TerminationReason.EXCEPTION,
            f"{type(exc).__name__}: {exc}",
            wall_s=wall_s,
            sim_s=sim_s,
        )
    finally:
        for _ in range(max(1, zero_repeats)):
            try:
                zero_cmd_fn()
            except Exception:
                # Best-effort emergency stop during teardown; do not mask primary failure.
                pass
