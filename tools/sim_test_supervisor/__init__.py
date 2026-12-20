"""Isolated simulation-only experiment watchdog and supervisor.

NEVER imported by localization, TRN, navigation, planning, or estimation nodes.
Uses evaluation-only Gazebo ground truth strictly to detect immobilization and
enforce safe bounded experiment termination with guaranteed zero-command cleanup.
"""

from .watchdog import (
    CleanupReport,
    SimulationWatchdog,
    TelemetrySample,
    TerminationReason,
    WatchdogConfig,
    WatchdogStatus,
    WheelStopVerification,
    run_supervised_loop,
    verify_wheel_stoppage,
)

__all__ = [
    "CleanupReport",
    "SimulationWatchdog",
    "TelemetrySample",
    "TerminationReason",
    "WatchdogConfig",
    "WatchdogStatus",
    "WheelStopVerification",
    "run_supervised_loop",
    "verify_wheel_stoppage",
]
