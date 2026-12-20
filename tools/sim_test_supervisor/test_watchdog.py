"""Deterministic regression tests for tools.sim_test_supervisor.watchdog."""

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
)


def _cfg(**overrides) -> WatchdogConfig:
    base = dict(
        max_duration_s=30.0,
        cmd_linear_threshold=0.05,
        cmd_angular_threshold=0.05,
        min_displacement_m=0.15,
        min_yaw_change_rad=0.05,
        immobilization_window_s=4.0,
        telemetry_timeout_s=2.0,
        sim_pause_timeout_s=3.0,
        startup_grace_s=1.0,
    )
    base.update(overrides)
    return WatchdogConfig(**base)


def test_normal_simulated_movement():
    wd = SimulationWatchdog(_cfg())
    for i in range(40):
        t = i * 0.5
        s = TelemetrySample(wall_s=t, sim_s=100.0 + t, gt_x=0.4 * t, gt_y=0.0, gt_yaw=0.0, cmd_v=0.4, cmd_w=0.0, telemetry_seq=i)
        st = wd.update(s)
        assert not st.terminated
        assert st.reason == TerminationReason.RUNNING


def test_intentional_stationary_intervals():
    wd = SimulationWatchdog(_cfg(max_duration_s=60.0))
    for i in range(80):
        t = i * 0.5
        s = TelemetrySample(wall_s=t, sim_s=10.0 + t, gt_x=2.0, gt_y=1.0, gt_yaw=0.2, cmd_v=0.0, cmd_w=0.0, telemetry_seq=i)
        st = wd.update(s)
        assert not st.terminated


def test_immobilization_during_commanded_movement():
    wd = SimulationWatchdog(_cfg())
    # Move freely for 3s, then stall at x=1.2 while cmd_v=0.45 continues.
    triggered = None
    for i in range(40):
        t = i * 0.5
        x = 0.4 * t if t <= 3.0 else 1.2
        s = TelemetrySample(wall_s=t, sim_s=50.0 + t, gt_x=x, gt_y=0.0, gt_yaw=0.0, cmd_v=0.45, cmd_w=0.0, telemetry_seq=i)
        st = wd.update(s)
        if st.terminated:
            triggered = st
            break
    assert triggered is not None
    assert triggered.reason == TerminationReason.IMMOBILIZED
    assert triggered.stall_onset_sim_s is not None
    assert triggered.termination_latency_s is not None
    assert math.isclose(triggered.termination_latency_s, 4.0, abs_tol=0.6)


def test_missing_telemetry_and_nonfinite():
    wd = SimulationWatchdog(_cfg(telemetry_timeout_s=2.0))
    assert not wd.update(TelemetrySample(0.0, 1.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0)).terminated
    assert not wd.update(TelemetrySample(1.0, 2.0, math.nan, 0.0, 0.0, 0.4, 0.0, 1)).terminated
    st = wd.update(TelemetrySample(3.1, 4.1, None, 0.0, 0.0, 0.4, 0.0, 2))
    assert st.terminated
    assert st.reason == TerminationReason.MISSING_TELEMETRY


def test_stale_telemetry():
    wd = SimulationWatchdog(_cfg(telemetry_timeout_s=2.0))
    assert not wd.update(TelemetrySample(0.0, 1.0, 0.0, 0.0, 0.0, 0.4, 0.0, 10)).terminated
    assert not wd.update(TelemetrySample(1.5, 2.5, 0.6, 0.0, 0.0, 0.4, 0.0, 10)).terminated
    st = wd.update(TelemetrySample(2.1, 3.1, 0.8, 0.0, 0.0, 0.4, 0.0, 10))
    assert st.terminated
    assert st.reason == TerminationReason.STALE_TELEMETRY


def test_sim_pause():
    wd = SimulationWatchdog(_cfg(sim_pause_timeout_s=3.0, telemetry_timeout_s=10.0))
    assert not wd.update(TelemetrySample(0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)).terminated
    assert not wd.update(TelemetrySample(2.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1)).terminated
    st = wd.update(TelemetrySample(3.1, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2))
    assert st.terminated
    assert st.reason == TerminationReason.SIM_PAUSED


def test_sim_clock_reset():
    wd = SimulationWatchdog(_cfg())
    assert not wd.update(TelemetrySample(0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)).terminated
    st = wd.update(TelemetrySample(0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
    assert st.terminated
    assert st.reason == TerminationReason.SIM_CLOCK_RESET


def test_experiment_timeout():
    wd = SimulationWatchdog(_cfg(max_duration_s=5.0))
    assert not wd.update(TelemetrySample(0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)).terminated
    st = wd.update(TelemetrySample(5.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
    assert st.terminated
    assert st.reason == TerminationReason.TIMEOUT


def test_interrupted_execution_and_no_post_failure_cmd():
    wd = SimulationWatchdog(_cfg())
    cmds = []
    zeros = []
    idx = [0]

    def poll():
        i = idx[0]
        idx[0] += 1
        return TelemetrySample(i * 0.5, 10.0 + i * 0.5, 0.2 * i, 0.0, 0.0, 0.4, 0.0, i)

    st = run_supervised_loop(
        wd,
        poll_fn=poll,
        publish_cmd_fn=lambda v, w: cmds.append((v, w)),
        zero_cmd_fn=lambda: zeros.append((0.0, 0.0)),
        should_stop_fn=lambda: idx[0] >= 3,
        zero_repeats=4,
        sleep_fn=lambda _: None,
    )
    assert st.terminated
    assert st.reason == TerminationReason.INTERRUPTED
    assert len(cmds) == 3
    assert len(zeros) == 4


def test_guaranteed_cleanup_after_exception():
    wd = SimulationWatchdog(_cfg())
    cmds = []
    zeros = []
    idx = [0]

    def poll():
        i = idx[0]
        idx[0] += 1
        if i == 2:
            raise RuntimeError("sensor bridge failure")
        return TelemetrySample(i * 0.5, 10.0 + i * 0.5, 0.2 * i, 0.0, 0.0, 0.4, 0.0, i)

    st = run_supervised_loop(
        wd,
        poll_fn=poll,
        publish_cmd_fn=lambda v, w: cmds.append((v, w)),
        zero_cmd_fn=lambda: zeros.append((0.0, 0.0)),
        zero_repeats=5,
        sleep_fn=lambda _: None,
    )
    assert st.terminated
    assert st.reason == TerminationReason.EXCEPTION
    assert "RuntimeError" in st.detail
    assert len(cmds) == 2
    assert len(zeros) == 5


def test_no_commands_continue_after_immobilization():
    wd = SimulationWatchdog(_cfg(immobilization_window_s=3.0, startup_grace_s=0.5))
    cmds = []
    zeros = []
    idx = [0]

    def poll():
        i = idx[0]
        idx[0] += 1
        return TelemetrySample(i * 0.5, 20.0 + i * 0.5, 0.0, 0.0, 0.0, 0.45, 0.0, i)

    st = run_supervised_loop(
        wd,
        poll_fn=poll,
        publish_cmd_fn=lambda v, w: cmds.append((v, w)),
        zero_cmd_fn=lambda: zeros.append((0.0, 0.0)),
        zero_repeats=5,
        sleep_fn=lambda _: None,
    )
    assert st.terminated
    assert st.reason == TerminationReason.IMMOBILIZED
    assert len(zeros) == 5
    # Once immobilized, no further command should be published.
    assert len(cmds) < idx[0]
