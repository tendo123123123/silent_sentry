"""Task 16 automated regression suite for SimulationWatchdogV3 (20+ scenarios).

Also explicitly demonstrates both confirmed Task 15 defects failing against v2
and passing against v3.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sim_test_supervisor import (
    SimulationWatchdog,
    SimulationWatchdogV3,
    TelemetrySample,
    TelemetrySampleV3,
    TerminationReason,
    TerminationReasonV3,
    WatchdogConfig,
    WatchdogConfigV3,
    run_supervised_loop_v3,
    verify_wheel_stoppage,
    verify_wheel_stoppage_v3,
)


def _cfg(**kw) -> WatchdogConfigV3:
    base = dict(
        max_wall_duration_s=100.0,
        max_sim_duration_s=100.0,
        planned_sim_duration_s=None,
        immobilization_window_s=4.0,
        oscillation_window_s=12.0,
        oscillation_min_span_m=0.30,
        max_reversals_without_progress=2,
        min_displacement_m=0.15,
        min_cumulative_disp_m=0.15,
        startup_grace_s=0.5,
        telemetry_timeout_s=2.0,
        sim_pause_timeout_s=3.0,
    )
    base.update(kw)
    return WatchdogConfigV3(**base)


def test_01_continuous_forward_movement():
    wd = SimulationWatchdogV3(_cfg())
    for i in range(40):
        t = i * 0.5
        assert not wd.update(TelemetrySampleV3(t, 10.0 + t, 0.3 * t, 0.0, 0.0, 0.3, 0.0, i)).terminated


def test_02_continuous_reverse_movement():
    wd = SimulationWatchdogV3(_cfg())
    for i in range(40):
        t = i * 0.5
        assert not wd.update(TelemetrySampleV3(t, 10.0 + t, -0.3 * t, 0.0, 0.0, -0.3, 0.0, i)).terminated


def test_03_forward_to_reverse_transition_no_false_trip_and_v2_defect_demo():
    # Build identical forward (0..4s) then reverse (4..8s) trajectory crossing back to x=0.
    traj = []
    for i in range(33):
        t = i * 0.25
        if t <= 4.0:
            x, v = 0.25 * t, 0.25
        else:
            x, v = 1.0 - 0.25 * (t - 4.0), -0.25
        traj.append((t, x, v, i))

    # Demonstrate v2 falsely trips IMMOBILIZED on the reversal!
    wd2 = SimulationWatchdog(WatchdogConfig(max_duration_s=30.0, immobilization_window_s=4.0, startup_grace_s=0.5, min_displacement_m=0.15))
    v2_tripped = any(wd2.update(TelemetrySample(t, 10.0 + t, x, 0.0, 0.0, v, 0.0, i)).terminated for t, x, v, i in traj)
    assert v2_tripped, "expected v2 to false-trip on forward-to-reverse transition"

    # Demonstrate v3 completes cleanly without false immobilization!
    wd3 = SimulationWatchdogV3(_cfg())
    for t, x, v, i in traj:
        st = wd3.update(TelemetrySampleV3(t, 10.0 + t, x, 0.0, 0.0, v, 0.0, i))
        assert not st.terminated, f"v3 falsely tripped at t={t}: {st}"


def test_04_reverse_to_forward_transition():
    wd = SimulationWatchdogV3(_cfg())
    for i in range(33):
        t = i * 0.25
        if t <= 4.0:
            x, v = -0.25 * t, -0.25
        else:
            x, v = -1.0 + 0.25 * (t - 4.0), 0.25
        assert not wd.update(TelemetrySampleV3(t, 5.0 + t, x, 0.0, 0.0, v, 0.0, i)).terminated


def test_05_commanded_stationary_period():
    wd = SimulationWatchdogV3(_cfg())
    for i in range(60):
        t = i * 0.5
        assert not wd.update(TelemetrySampleV3(t, 1.0 + t, 0.0, 0.0, 0.0, 0.0, 0.0, i)).terminated


def test_06_genuine_immobilization():
    wd = SimulationWatchdogV3(_cfg())
    st = None
    for i in range(30):
        t = i * 0.5
        st = wd.update(TelemetrySampleV3(t, 20.0 + t, 0.0, 0.0, 0.0, 0.45, 0.0, i))
        if st.terminated:
            break
    assert st is not None and st.reason == TerminationReasonV3.IMMOBILIZED


def test_07_movement_followed_by_immobilization():
    wd = SimulationWatchdogV3(_cfg())
    st = None
    for i in range(40):
        t = i * 0.25
        x = 0.45 * t if t <= 3.0 else 1.35
        st = wd.update(TelemetrySampleV3(t, 50.0 + t, x, 0.0, 0.0, 0.45, 0.0, i))
        if st.terminated:
            break
    assert st is not None and st.reason == TerminationReasonV3.IMMOBILIZED
    assert st.physical_stall_onset_sim_s is not None
    assert abs(st.physical_stall_onset_sim_s - 53.0) <= 0.3


def test_08_oscillation_near_fixed_location_caught():
    wd = SimulationWatchdogV3(_cfg(oscillation_window_s=10.0, oscillation_min_span_m=0.30, max_reversals_without_progress=2))
    st = None
    for i in range(60):
        t = i * 0.25
        # Rapid reversals stuck within +/-0.05 m (bbox span = 0.10 m < 0.30 m).
        v = 0.25 if (i // 4) % 2 == 0 else -0.25
        x = 0.05 * (1.0 if v > 0 else -1.0)
        st = wd.update(TelemetrySampleV3(t, 10.0 + t, x, 0.0, 0.0, v, 0.0, i))
        if st.terminated:
            break
    assert st is not None and st.reason == TerminationReasonV3.OSCILLATING_NO_PROGRESS


def test_09_temporary_acceleration_transient():
    wd = SimulationWatchdogV3(_cfg(startup_grace_s=1.0))
    for i in range(30):
        t = i * 0.25
        # Zero displacement during first 0.75 s acceleration lag, then smooth 0.4 m/s.
        x = 0.0 if t < 0.75 else 0.4 * (t - 0.75)
        assert not wd.update(TelemetrySampleV3(t, 10.0 + t, x, 0.0, 0.0, 0.4, 0.0, i)).terminated


def test_10_wheel_deceleration_after_zero_cmd_v2_vs_v3():
    decel_samples = [
        TelemetrySampleV3(10.1, 10.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1, (1.50, 1.50), 101),
        TelemetrySampleV3(10.2, 10.2, 0.0, 0.0, 0.0, 0.0, 0.0, 2, (0.60, 0.60), 102),
        TelemetrySampleV3(10.3, 10.3, 0.0, 0.0, 0.0, 0.0, 0.0, 3, (0.02, 0.02), 103),
        TelemetrySampleV3(10.4, 10.4, 0.0, 0.0, 0.0, 0.0, 0.0, 4, (0.00, 0.00), 104),
        TelemetrySampleV3(10.5, 10.5, 0.0, 0.0, 0.0, 0.0, 0.0, 5, (0.00, 0.00), 105),
    ]
    # Demonstrate v2 fails because it checks max across initial deceleration tick!
    v2_samples = [TelemetrySample(s.wall_s, s.sim_s, 0, 0, 0, 0, 0, s.telemetry_seq, s.wheel_velocities_rad_s, s.joint_seq) for s in decel_samples]
    assert verify_wheel_stoppage(v2_samples, baseline_joint_seq=100, baseline_sim_s=10.0).verified is False

    # Demonstrate v3 separates transient peak, settling duration, and verifies steady stop!
    rep = verify_wheel_stoppage_v3(
        decel_samples, stop_cmd_wall_s=10.0, stop_cmd_sim_s=10.0,
        baseline_joint_seq=100, baseline_sim_s=10.0,
    )
    assert rep.verified is True
    assert rep.status == "verified_stopped"
    assert math.isclose(rep.initial_max_wheel_vel_rad_s, 1.50, abs_tol=1e-6)
    assert math.isclose(rep.first_stationary_sim_s, 10.3, abs_tol=1e-6)
    assert math.isclose(rep.settling_duration_s, 0.3, abs_tol=1e-6)
    assert rep.final_residual_wheel_vel_rad_s == 0.0


def test_11_persistent_wheel_rotation_after_zero_cmd():
    samples = [
        TelemetrySampleV3(10.0 + i * 0.2, 10.0 + i * 0.2, 0, 0, 0, 0, 0, i, (1.2, 1.2), 100 + i)
        for i in range(1, 10)
    ]
    rep = verify_wheel_stoppage_v3(samples, 10.0, 10.0, baseline_joint_seq=100, baseline_sim_s=10.0, stop_timeout_s=1.0)
    assert rep.verified is False
    assert rep.status == "stop_verification_timeout"


def test_12_missing_joint_telemetry():
    samples = [TelemetrySampleV3(10.1 + i * 0.1, 10.1 + i * 0.1, 0, 0, 0, 0, 0, i, None, 100 + i) for i in range(5)]
    rep = verify_wheel_stoppage_v3(samples, 10.0, 10.0, baseline_joint_seq=100, baseline_sim_s=10.0)
    assert rep.verified is False
    assert rep.status == "missing_or_invalid_telemetry"


def test_13_repeated_stale_joint_telemetry():
    samples = [TelemetrySampleV3(10.1 + i * 0.1, 10.1 + i * 0.1, 0, 0, 0, 0, 0, i, (0.0, 0.0), 100) for i in range(5)]
    rep = verify_wheel_stoppage_v3(samples, 10.0, 10.0, baseline_joint_seq=100, baseline_sim_s=10.0)
    assert rep.verified is False
    assert rep.status == "stale_telemetry"


def test_14_nonfinite_sensor_values():
    wd = SimulationWatchdogV3(_cfg(telemetry_timeout_s=2.0))
    assert not wd.update(TelemetrySampleV3(0.0, 1.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0)).terminated
    assert not wd.update(TelemetrySampleV3(1.0, 2.0, math.nan, 0.0, 0.0, 0.3, 0.0, 1)).terminated
    st = wd.update(TelemetrySampleV3(3.1, 4.1, math.inf, 0.0, 0.0, 0.3, 0.0, 2))
    assert st.reason == TerminationReasonV3.MISSING_TELEMETRY


def test_15_simulation_pause():
    wd = SimulationWatchdogV3(_cfg(sim_pause_timeout_s=3.0, telemetry_timeout_s=10.0))
    assert not wd.update(TelemetrySampleV3(0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)).terminated
    st = wd.update(TelemetrySampleV3(3.5, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
    assert st.reason == TerminationReasonV3.SIM_PAUSED


def test_16_simulation_reset():
    wd = SimulationWatchdogV3(_cfg())
    assert not wd.update(TelemetrySampleV3(0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)).terminated
    st = wd.update(TelemetrySampleV3(0.5, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
    assert st.reason == TerminationReasonV3.SIM_CLOCK_RESET


def test_17_wall_time_timeout_independent_of_sim_clock():
    wd = SimulationWatchdogV3(_cfg(max_wall_duration_s=5.0, max_sim_duration_s=100.0))
    assert not wd.update(TelemetrySampleV3(0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)).terminated
    st = wd.update(TelemetrySampleV3(5.1, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
    assert st.reason == TerminationReasonV3.TIMEOUT


def test_18_sigint_interruption():
    wd = SimulationWatchdogV3(_cfg())
    idx = [0]
    zeros = [0]
    st = run_supervised_loop_v3(
        wd,
        poll_fn=lambda: TelemetrySampleV3(idx[0] * 0.2, 10.0 + idx[0] * 0.2, idx[0] * 0.1, 0, 0, 0.2, 0, idx.__setitem__(0, idx[0] + 1) or idx[0]),
        publish_cmd_fn=lambda v, w: None,
        zero_cmd_fn=lambda: zeros.__setitem__(0, zeros[0] + 1),
        should_stop_fn=lambda: idx[0] >= 3,
        zero_repeats=4,
        sleep_fn=lambda _: None,
        post_stop_max_samples=0,
    )
    assert st.reason == TerminationReasonV3.INTERRUPTED
    assert st.cleanup.zero_cmd_attempts == 4
    assert st.cleanup.zero_cmd_successes == 4


def test_19_exception_during_command_publication():
    wd = SimulationWatchdogV3(_cfg())
    idx = [0]

    def pub(_v, _w):
        raise RuntimeError("cmd pub exploded")

    st = run_supervised_loop_v3(
        wd,
        poll_fn=lambda: TelemetrySampleV3(idx[0] * 0.2, 10.0 + idx[0] * 0.2, 0, 0, 0, 0.2, 0, idx.__setitem__(0, idx[0] + 1) or idx[0]),
        publish_cmd_fn=pub,
        zero_cmd_fn=lambda: None,
        zero_repeats=3,
        sleep_fn=lambda _: None,
        post_stop_max_samples=0,
    )
    assert st.reason == TerminationReasonV3.EXCEPTION
    assert "cmd pub exploded" in st.detail
    assert st.cleanup.zero_cmd_attempts == 3
    assert st.cleanup.zero_cmd_successes == 3


def test_20_exception_during_cleanup_preserves_primary_failure_reason():
    wd = SimulationWatchdogV3(_cfg(immobilization_window_s=2.0, startup_grace_s=0.5))
    idx = [0]

    def poll():
        i = idx[0]
        idx[0] += 1
        return TelemetrySampleV3(i * 0.5, 20.0 + i * 0.5, 0.0, 0.0, 0.0, 0.45, 0.0, i)

    def bad_zero():
        raise IOError("zero pub broken")

    st = run_supervised_loop_v3(
        wd,
        poll_fn=poll,
        publish_cmd_fn=lambda v, w: None,
        zero_cmd_fn=bad_zero,
        zero_repeats=4,
        sleep_fn=lambda _: None,
        post_stop_max_samples=0,
    )
    # Primary reason MUST stay IMMOBILIZED, NOT be masked by cleanup IOError!
    assert st.reason == TerminationReasonV3.IMMOBILIZED
    assert st.cleanup.zero_cmd_attempts == 4
    assert st.cleanup.zero_cmd_successes == 0
    assert st.cleanup.zero_cmd_failures == 4
    assert len(st.cleanup.cleanup_errors) == 4
