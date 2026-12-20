"""Task 14 deterministic regression tests for watchdog v2 measurement fixes."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sim_test_supervisor import (
    SimulationWatchdog,
    TelemetrySample,
    TerminationReason,
    WatchdogConfig,
    run_supervised_loop,
    verify_wheel_stoppage,
)


def test_A_separate_window_start_and_physical_stall_onset():
    """Physical stall at t=4.0s must be reported separately from window start."""
    cfg = WatchdogConfig(
        max_duration_s=30.0,
        immobilization_window_s=4.0,
        startup_grace_s=0.5,
        min_displacement_m=0.15,
        physical_motion_speed_thresh_mps=0.05,
    )
    wd = SimulationWatchdog(cfg)
    st = None
    for i in range(40):
        t = i * 0.25
        # Moves freely at 0.4 m/s until t=4.0s, then stops dead at x=1.6.
        x = 0.4 * t if t <= 4.0 else 1.6
        s = TelemetrySample(t, 100.0 + t, x, 0.0, 0.0, 0.4, 0.0, i)
        res = wd.update(s)
        if res.terminated:
            st = res
            break
    assert st is not None
    assert st.reason == TerminationReason.IMMOBILIZED
    assert st.window_start_sim_s is not None
    assert st.physical_stall_onset_sim_s is not None
    assert st.detection_sim_s is not None
    # Physical stall onset should be at ~104.0s (t=4.0s), distinct from window start.
    assert abs(st.physical_stall_onset_sim_s - 104.0) <= 0.3
    assert st.window_start_sim_s != st.physical_stall_onset_sim_s or st.physical_stall_latency_s >= 3.5
    assert st.physical_stall_latency_s is not None
    assert st.termination_latency_s is not None


def test_B_cleanup_reports_actual_attempts_successes_and_failures():
    wd = SimulationWatchdog(WatchdogConfig(max_duration_s=5.0, planned_duration_s=1.0))
    calls = [0]

    def zero_fn():
        calls[0] += 1
        if calls[0] in (2, 4):
            raise RuntimeError(f"pub fail {calls[0]}")

    idx = [0]

    def poll():
        i = idx[0]
        idx[0] += 1
        return TelemetrySample(i * 0.5, 10.0 + i * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, i)

    st = run_supervised_loop(
        wd,
        poll_fn=poll,
        publish_cmd_fn=lambda v, w: None,
        zero_cmd_fn=zero_fn,
        zero_repeats=5,
        sleep_fn=lambda _: None,
    )
    assert st.cleanup is not None
    assert st.cleanup.zero_cmd_attempts == 5
    assert st.cleanup.zero_cmd_successes == 3
    assert st.cleanup.zero_cmd_failures == 2
    assert "pub fail 4" in (st.cleanup.last_error or "")


def test_C_wheel_stoppage_verified_vs_still_moving():
    stopped = [
        TelemetrySample(1.0, 10.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1, (0.01, -0.01), 101),
        TelemetrySample(1.1, 10.4, 0.0, 0.0, 0.0, 0.0, 0.0, 2, (0.0, 0.0), 102),
    ]
    res_ok = verify_wheel_stoppage(stopped, baseline_joint_seq=100, baseline_sim_s=10.0)
    assert res_ok.verified is True
    assert res_ok.status == "verified_stopped"
    assert res_ok.fresh_samples == 2

    moving = [
        TelemetrySample(1.0, 10.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1, (1.2, 1.2), 101),
        TelemetrySample(1.1, 10.4, 0.0, 0.0, 0.0, 0.0, 0.0, 2, (0.8, 0.8), 102),
    ]
    res_mv = verify_wheel_stoppage(moving, baseline_joint_seq=100, baseline_sim_s=10.0)
    assert res_mv.verified is False
    assert res_mv.status == "wheels_still_moving"


def test_D_completed_distinguished_from_timeout():
    wd_ok = SimulationWatchdog(WatchdogConfig(planned_duration_s=2.0, max_duration_s=10.0))
    for i in range(6):
        st = wd_ok.update(TelemetrySample(i * 0.5, 50.0 + i * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, i))
        if st.terminated:
            break
    assert st.reason == TerminationReason.COMPLETED

    wd_to = SimulationWatchdog(WatchdogConfig(planned_duration_s=None, max_duration_s=2.0))
    for i in range(6):
        st2 = wd_to.update(TelemetrySample(i * 0.5, 50.0 + i * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, i))
        if st2.terminated:
            break
    assert st2.reason == TerminationReason.TIMEOUT


def test_E_stale_missing_nonfinite_cannot_verify_stoppage():
    # Empty
    assert verify_wheel_stoppage([], baseline_joint_seq=10, baseline_sim_s=5.0).verified is False
    # Stale joint_seq
    stale = [
        TelemetrySample(1.0, 5.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1, (0.0, 0.0), 10),
        TelemetrySample(1.1, 5.4, 0.0, 0.0, 0.0, 0.0, 0.0, 2, (0.0, 0.0), 10),
    ]
    res_stale = verify_wheel_stoppage(stale, baseline_joint_seq=10, baseline_sim_s=5.0)
    assert res_stale.verified is False
    assert res_stale.status == "stale_telemetry"
    # Non-finite wheel velocities
    bad = [
        TelemetrySample(1.0, 5.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1, (math.nan, 0.0), 11),
        TelemetrySample(1.1, 5.4, 0.0, 0.0, 0.0, 0.0, 0.0, 2, (0.0, math.inf), 12),
    ]
    res_bad = verify_wheel_stoppage(bad, baseline_joint_seq=10, baseline_sim_s=5.0)
    assert res_bad.verified is False
    assert res_bad.status == "missing_or_invalid_telemetry"
    # Missing wheel velocities
    missing = [
        TelemetrySample(1.0, 5.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1, None, 11),
        TelemetrySample(1.1, 5.4, 0.0, 0.0, 0.0, 0.0, 0.0, 2, None, 12),
    ]
    res_miss = verify_wheel_stoppage(missing, baseline_joint_seq=10, baseline_sim_s=5.0)
    assert res_miss.verified is False
    assert res_miss.status == "missing_or_invalid_telemetry"
