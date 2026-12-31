"""Isolated simulation-only experiment watchdogs and supervisors (v2 & v3).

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
from .watchdog_v3 import (
    CleanupReportV3,
    SimulationWatchdogV3,
    TelemetrySampleV3,
    TerminationReasonV3,
    WatchdogConfigV3,
    WatchdogStatusV3,
    WheelStopReportV3,
    run_supervised_loop_v3,
    verify_wheel_stoppage_v3,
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
    "CleanupReportV3",
    "SimulationWatchdogV3",
    "TelemetrySampleV3",
    "TerminationReasonV3",
    "WatchdogConfigV3",
    "WatchdogStatusV3",
    "WheelStopReportV3",
    "run_supervised_loop_v3",
    "verify_wheel_stoppage_v3",
]
