"""Deterministic synthetic regression tests (Task 02 Part 4).

All expected mathematical values are derived analytically, independent of
any historical Silent Sentry runs.
"""

from __future__ import annotations

import math
import pathlib
import pytest

from silent_sentry_eval import (
    ClockDomainMismatchError,
    ClockResetError,
    EvalWindow,
    FrameMismatchError,
    OverwriteRefusedError,
    PoseSample,
    SchemaError,
    TrajectoryStream,
    align_and_evaluate,
    write_report,
)


def _stream(
    name: str,
    rows: list[tuple[float | None, float | None, float | None]],
    *,
    frame_id: str = "map",
    child_frame_id: str = "base_footprint",
    clock_domain: str = "sim",
    receive_offset_s: float = 0.0,
) -> TrajectoryStream:
    samples = [
        PoseSample(
            source_time_s=t,
            receive_time_s=(t + receive_offset_s) if t is not None else None,
            x=x,
            y=y,
            frame_id=frame_id,
            child_frame_id=child_frame_id,
        )
        for t, x, y in rows
    ]
    return TrajectoryStream(
        name=name,
        frame_id=frame_id,
        child_frame_id=child_frame_id,
        clock_domain=clock_domain,  # type: ignore[arg-type]
        samples=tuple(samples),
    )


def test_01_identical_trajectories():
    """Expected: all errors = 0.0, ref length = 10.0 m, coverage = 1.0."""
    pts = [(float(i), float(i), 0.0) for i in range(11)]
    r = align_and_evaluate(_stream("ref", pts), _stream("est", pts))
    assert r.horizontal_rmse_m == pytest.approx(0.0, abs=1e-12)
    assert r.mean_abs_error_m == pytest.approx(0.0, abs=1e-12)
    assert r.median_error_m == pytest.approx(0.0, abs=1e-12)
    assert r.max_error_m == pytest.approx(0.0, abs=1e-12)
    assert r.p95_error_m == pytest.approx(0.0, abs=1e-12)
    assert r.final_error_m == pytest.approx(0.0, abs=1e-12)
    assert r.reference_length_m == pytest.approx(10.0, abs=1e-12)
    assert r.valid_sample_count == 11
    assert r.missing_sample_count == 0
    assert r.time_coverage_fraction == pytest.approx(1.0, abs=1e-12)


def test_02_constant_positional_offset():
    """Offset (+3, +4) -> exact Euclidean error 5.0 m everywhere."""
    ref = _stream("ref", [(float(i), float(i), 0.0) for i in range(6)])
    est = _stream("est", [(float(i), float(i) + 3.0, 4.0) for i in range(6)])
    r = align_and_evaluate(ref, est)
    for val in (
        r.horizontal_rmse_m,
        r.mean_abs_error_m,
        r.median_error_m,
        r.max_error_m,
        r.p95_error_m,
        r.final_error_m,
    ):
        assert val == pytest.approx(5.0, abs=1e-12)
    assert r.reference_length_m == pytest.approx(5.0, abs=1e-12)
    assert r.valid_sample_count == 6


def test_03_known_linear_drift():
    """Error e(t) = t for t in {0, 1, 2, 3, 4}:
    MAE = 2.0, median = 2.0, max = 4.0, final = 4.0,
    RMSE = sqrt((0+1+4+9+16)/5) = sqrt(6) ≈ 2.4494897428,
    p95 (linear interp idx=0.95*4=3.8) = 3.8.
    """
    ref = _stream("ref", [(float(t), float(t), 0.0) for t in range(5)])
    est = _stream("est", [(float(t), float(t), float(t)) for t in range(5)])
    r = align_and_evaluate(ref, est)
    assert r.mean_abs_error_m == pytest.approx(2.0, abs=1e-12)
    assert r.median_error_m == pytest.approx(2.0, abs=1e-12)
    assert r.max_error_m == pytest.approx(4.0, abs=1e-12)
    assert r.final_error_m == pytest.approx(4.0, abs=1e-12)
    assert r.horizontal_rmse_m == pytest.approx(math.sqrt(6.0), abs=1e-12)
    assert r.p95_error_m == pytest.approx(3.8, abs=1e-12)


def test_04_missing_observations():
    """Missing XY or timestamp must NOT be substituted with 0.0."""
    ref = _stream("ref", [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 2.0, 0.0), (3.0, 3.0, 0.0)])
    est = _stream(
        "est",
        [(0.0, 0.0, 1.0), (1.0, None, 0.0), (None, 2.0, 0.0), (3.0, 3.0, 1.0)],
    )
    r = align_and_evaluate(ref, est)
    assert r.valid_sample_count == 2
    assert r.missing_estimate_xy_count == 1
    assert r.missing_timestamp_count == 1
    assert r.missing_sample_count == 2
    assert r.horizontal_rmse_m == pytest.approx(1.0, abs=1e-12)
    assert r.time_coverage_fraction == pytest.approx(1.0, abs=1e-12)


def test_05_duplicate_timestamps():
    """Default policy raises SchemaError; keep_first/keep_last select deterministically."""
    ref = _stream("ref", [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0)])
    est = _stream("est", [(0.0, 0.0, 0.0), (1.0, 1.0, 2.0), (1.0, 1.0, 6.0)])
    with pytest.raises(SchemaError, match="duplicate"):
        align_and_evaluate(ref, est, duplicate_policy="error")

    r_first = align_and_evaluate(ref, est, duplicate_policy="keep_first")
    assert r_first.duplicate_timestamp_count == 1
    assert r_first.final_error_m == pytest.approx(2.0, abs=1e-12)

    r_last = align_and_evaluate(ref, est, duplicate_policy="keep_last")
    assert r_last.duplicate_timestamp_count == 1
    assert r_last.final_error_m == pytest.approx(6.0, abs=1e-12)


def test_06_out_of_order_observations():
    """Swapped arrival order [0, 1, 3, 2, 4] is sorted, counted, and matches exactly."""
    ref = _stream("ref", [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 2.0, 0.0), (3.0, 3.0, 0.0), (4.0, 4.0, 0.0)])
    est = _stream("est", [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (3.0, 3.0, 0.0), (2.0, 2.0, 0.0), (4.0, 4.0, 0.0)])
    r = align_and_evaluate(ref, est)
    assert r.out_of_order_count == 1
    assert r.valid_sample_count == 5
    assert r.horizontal_rmse_m == pytest.approx(0.0, abs=1e-12)
    assert any("out-of-order" in w for w in r.warnings)


def test_07_different_sampling_frequencies():
    """Ref at 1 Hz along x=2t, est at 2 Hz with exact offset +0.5 m in y.
    Linear interpolation yields 0.5 m exact error; nearest-neighbor yields
    hypot(1.0, 0.5) at midpoints (0.5, 1.5, 2.5, 3.5) with max_time_diff_s=0.5.
    """
    ref = _stream("ref", [(float(t), 2.0 * t, 0.0) for t in range(5)])
    est = _stream("est", [(0.5 * k, float(k), 0.5) for k in range(9)])

    r_lin = align_and_evaluate(
        ref, est, alignment_mode="linear_interpolate", max_time_diff_s=0.5
    )
    assert r_lin.valid_sample_count == 9
    assert r_lin.horizontal_rmse_m == pytest.approx(0.5, abs=1e-12)

    r_near = align_and_evaluate(
        ref, est, alignment_mode="nearest", max_time_diff_s=0.5
    )
    expected_mid = math.hypot(1.0, 0.5)
    expected_rmse = math.sqrt((5 * 0.5**2 + 4 * expected_mid**2) / 9.0)
    assert r_near.valid_sample_count == 9
    assert r_near.horizontal_rmse_m == pytest.approx(expected_rmse, abs=1e-12)


def test_08_simulation_clock_reset():
    """Backward jump > 5.0 s raises ClockResetError to avoid smearing across epochs."""
    ref = _stream("ref", [(100.0, 0.0, 0.0), (101.0, 1.0, 0.0), (0.0, 2.0, 0.0), (1.0, 3.0, 0.0)])
    est = _stream("est", [(100.0, 0.0, 0.0), (101.0, 1.0, 0.0)])
    with pytest.raises(ClockResetError):
        align_and_evaluate(ref, est)


def test_09_incompatible_coordinate_frames_and_clocks():
    """Must reject map vs odom, mismatched child_frame_id, and sim vs wall."""
    map_s = _stream("map", [(0.0, 0.0, 0.0)], frame_id="map", clock_domain="sim")
    odom_s = _stream("odom", [(0.0, 0.0, 0.0)], frame_id="odom", clock_domain="sim")
    child_s = _stream("child", [(0.0, 0.0, 0.0)], frame_id="map", child_frame_id="base_link")
    wall_s = _stream("wall", [(0.0, 0.0, 0.0)], frame_id="map", clock_domain="wall")

    with pytest.raises(FrameMismatchError):
        align_and_evaluate(map_s, odom_s)
    with pytest.raises(FrameMismatchError):
        align_and_evaluate(map_s, child_s)
    with pytest.raises(ClockDomainMismatchError):
        align_and_evaluate(map_s, wall_s)
    with pytest.raises(ClockDomainMismatchError):
        align_and_evaluate(map_s, map_s, window=EvalWindow(clock_domain="wall", start_s=0.0, end_s=1.0))


def test_10_empty_recordings():
    """Empty streams yield valid_sample_count=0 and None for undefined error metrics (never 0.0)."""
    r = align_and_evaluate(_stream("ref", []), _stream("est", []))
    assert r.valid_sample_count == 0
    assert r.horizontal_rmse_m is None
    assert r.mean_abs_error_m is None
    assert r.median_error_m is None
    assert r.max_error_m is None
    assert r.p95_error_m is None
    assert r.final_error_m is None
    assert r.reference_length_m is None
    assert r.time_coverage_fraction is None


def test_11_different_evaluation_windows():
    """Window [2.0, 4.0] slices e(t)=t to {2,3,4}:
    RMSE = sqrt((4+9+16)/3) = sqrt(29/3), ref length = 2.0, coverage = 1.0.
    Window [0.0, 10.0] gives coverage = 4.0/10.0 = 0.4.
    """
    ref = _stream("ref", [(float(t), float(t), 0.0) for t in range(5)])
    est = _stream("est", [(float(t), float(t), float(t)) for t in range(5)])

    r_sub = align_and_evaluate(ref, est, window=EvalWindow("sim", start_s=2.0, end_s=4.0))
    assert r_sub.valid_sample_count == 3
    assert r_sub.horizontal_rmse_m == pytest.approx(math.sqrt(29.0 / 3.0), abs=1e-12)
    assert r_sub.reference_length_m == pytest.approx(2.0, abs=1e-12)
    assert r_sub.time_coverage_fraction == pytest.approx(1.0, abs=1e-12)

    r_wide = align_and_evaluate(ref, est, window=EvalWindow("sim", start_s=0.0, end_s=10.0))
    assert r_wide.valid_sample_count == 5
    assert r_wide.time_coverage_fraction == pytest.approx(0.4, abs=1e-12)


def test_12_attempted_output_overwrite(tmp_path: pathlib.Path):
    """write_report must refuse to overwrite an existing output file."""
    target = tmp_path / "eval_report.json"
    write_report({"first": True}, target)
    with pytest.raises(OverwriteRefusedError):
        write_report({"second": True}, target)
    assert '"first": true' in target.read_text(encoding="utf-8")


# --- Task 03 additional independent regression tests (13-24) ---


def test_13_nonuniform_sampling_intervals():
    """Ref at t=[0.0, 0.2, 1.5, 4.0] along x=2t, y=0; est at same times with y=[0, 1, 2, 3].
    Errors = [0, 1, 2, 3], RMSE = sqrt((0+1+4+9)/4) = sqrt(3.5), MAE = 1.5,
    median = 1.5, p95 = 0.85*3 + 0.15*2 = 2.85, ref_length = 8.0, max_gap = 2.5 s.
    """
    ts = [0.0, 0.2, 1.5, 4.0]
    ref = _stream("ref", [(t, 2.0 * t, 0.0) for t in ts])
    est = _stream("est", [(t, 2.0 * t, float(i)) for i, t in enumerate(ts)])
    r = align_and_evaluate(ref, est, max_time_diff_s=0.25)
    assert r.valid_sample_count == 4
    assert r.reference_length_m == pytest.approx(8.0, abs=1e-12)
    assert r.horizontal_rmse_m == pytest.approx(math.sqrt(3.5), abs=1e-12)
    assert r.mean_abs_error_m == pytest.approx(1.5, abs=1e-12)
    assert r.median_error_m == pytest.approx(1.5, abs=1e-12)
    assert r.p95_error_m == pytest.approx(2.85, abs=1e-12)
    assert r.max_reference_gap_s == pytest.approx(2.5, abs=1e-12)
    assert r.max_matched_gap_s == pytest.approx(2.5, abs=1e-12)


def test_14_single_valid_observation():
    """Single valid sample: all error stats equal its Euclidean error (5.0 m),
    reference_length_m = 0.0, max gaps = None, coverage = 1.0 (zero-span window)
    or 0.0 (positive-span window).
    """
    ref = _stream("ref", [(2.0, 1.0, 2.0)])
    est = _stream("est", [(2.0, 4.0, 6.0)])
    r = align_and_evaluate(ref, est)
    assert r.valid_sample_count == 1
    assert r.horizontal_rmse_m == pytest.approx(5.0, abs=1e-12)
    assert r.mean_abs_error_m == pytest.approx(5.0, abs=1e-12)
    assert r.median_error_m == pytest.approx(5.0, abs=1e-12)
    assert r.p95_error_m == pytest.approx(5.0, abs=1e-12)
    assert r.max_error_m == pytest.approx(5.0, abs=1e-12)
    assert r.final_error_m == pytest.approx(5.0, abs=1e-12)
    assert r.reference_length_m == pytest.approx(0.0, abs=1e-12)
    assert r.max_reference_gap_s is None
    assert r.max_matched_gap_s is None
    assert r.time_coverage_fraction == pytest.approx(1.0, abs=1e-12)

    r_win = align_and_evaluate(ref, est, window=EvalWindow("sim", 0.0, 10.0))
    assert r_win.time_coverage_fraction == pytest.approx(0.0, abs=1e-12)


def test_15_all_observations_missing():
    """All XY values missing -> valid=0, missing=6, undefined metrics strictly None."""
    ref = _stream("ref", [(0.0, None, None), (1.0, None, None), (2.0, None, None)])
    est = _stream("est", [(0.0, None, None), (1.0, None, None), (2.0, None, None)])
    r = align_and_evaluate(ref, est)
    assert r.valid_sample_count == 0
    assert r.missing_reference_xy_count == 3
    assert r.missing_estimate_xy_count == 3
    assert r.missing_sample_count == 6
    assert r.horizontal_rmse_m is None
    assert r.reference_length_m is None
    assert r.time_coverage_fraction is None


def test_16_nan_and_infinities_and_strict_json(tmp_path: pathlib.Path):
    """NaN, +inf, -inf in coordinates or timestamps convert to None; strict JSON rejects raw NaN/Inf."""
    ref = _stream(
        "ref",
        [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 2.0, 0.0), (3.0, 3.0, 0.0), (4.0, 4.0, 0.0)],
    )
    est = _stream(
        "est",
        [
            (0.0, 0.0, 0.0),
            (1.0, math.nan, 0.0),
            (2.0, math.inf, 0.0),
            (3.0, -math.inf, 0.0),
            (math.inf, 4.0, 0.0),
        ],
    )
    r = align_and_evaluate(ref, est)
    assert r.valid_sample_count == 1
    assert r.missing_estimate_xy_count == 3
    assert r.missing_timestamp_count == 1
    assert r.missing_sample_count == 4
    assert r.horizontal_rmse_m == pytest.approx(0.0, abs=1e-12)

    out_ok = write_report(r, tmp_path / "strict_ok.json")
    assert "NaN" not in out_ok.read_text(encoding="utf-8")
    assert "Infinity" not in out_ok.read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        write_report({"bad": float("nan")}, tmp_path / "strict_bad_nan.json")
    with pytest.raises(ValueError):
        write_report({"bad": float("inf")}, tmp_path / "strict_bad_inf.json")


def test_17_large_gap_in_continuous_trajectory():
    """Ref/est have points at t=[0, 1, 10, 11] (9 s gap).
    Chord reference_length = 1 + 9 + 1 = 11.0 m, max_ref_gap = 9.0 s, max_matched_gap = 9.0 s,
    endpoint span coverage = 1.0, and explicit gap warnings must be emitted.
    """
    ts = [0.0, 1.0, 10.0, 11.0]
    ref = _stream("ref", [(t, t, 0.0) for t in ts])
    est = _stream("est", [(0.0, 0.0, 1.0), (1.0, 1.0, 1.0), (5.0, 5.0, 1.0), (10.0, 10.0, 1.0), (11.0, 11.0, 1.0)])
    r = align_and_evaluate(ref, est, alignment_mode="linear_interpolate", max_time_diff_s=0.25)
    assert r.valid_sample_count == 4
    assert r.unmatched_estimate_count == 1  # t=5.0 must NOT be interpolated across 9 s gap
    assert r.reference_length_m == pytest.approx(11.0, abs=1e-12)
    assert r.max_reference_gap_s == pytest.approx(9.0, abs=1e-12)
    assert r.max_matched_gap_s == pytest.approx(9.0, abs=1e-12)
    assert r.time_coverage_fraction == pytest.approx(1.0, abs=1e-12)
    assert any("chord distances across the gap" in w for w in r.warnings)
    assert any("endpoint span only" in w for w in r.warnings)


def test_18_exact_window_boundary_samples():
    """Window [1.0, 3.0] is closed on both ends: includes t=1.0 and t=3.0, excludes 0.999 and 3.001."""
    pts = [(0.999, 0.0, 10.0), (1.0, 1.0, 2.0), (2.0, 2.0, 2.0), (3.0, 3.0, 2.0), (3.001, 4.0, 10.0)]
    ref = _stream("ref", [(t, t, 0.0) for t, _, _ in pts])
    est = _stream("est", pts)
    r = align_and_evaluate(ref, est, window=EvalWindow("sim", start_s=1.0, end_s=3.0))
    assert r.valid_sample_count == 3
    assert r.matched_time_start_s == pytest.approx(1.0, abs=1e-12)
    assert r.matched_time_end_s == pytest.approx(3.0, abs=1e-12)
    assert r.horizontal_rmse_m == pytest.approx(2.0, abs=1e-12)
    assert r.max_error_m == pytest.approx(2.0, abs=1e-12)


def test_19_conflicting_duplicate_observations():
    """Conflicting XY at identical timestamp t=2.0 raises on 'error' and selects deterministically otherwise."""
    ref = _stream("ref", [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    est = _stream("est", [(0.0, 0.0, 0.0), (2.0, 3.0, 4.0), (2.0, 6.0, 8.0)])
    with pytest.raises(SchemaError, match="duplicate"):
        align_and_evaluate(ref, est, duplicate_policy="error")
    r_first = align_and_evaluate(ref, est, duplicate_policy="keep_first")
    r_last = align_and_evaluate(ref, est, duplicate_policy="keep_last")
    assert r_first.duplicate_timestamp_count == 1
    assert r_last.duplicate_timestamp_count == 1
    assert r_first.final_error_m == pytest.approx(5.0, abs=1e-12)
    assert r_last.final_error_m == pytest.approx(10.0, abs=1e-12)


def test_20_repeated_evaluation_identical_inputs():
    """Three repeated evaluations of identical inputs produce identical report dicts."""
    ref = _stream("ref", [(float(t), float(t), 0.0) for t in range(10)])
    est = _stream("est", [(float(t), float(t) + 0.1 * t, 0.2) for t in range(10)])
    outputs = [align_and_evaluate(ref, est).to_dict() for _ in range(3)]
    assert outputs[0] == outputs[1] == outputs[2]


def test_21_different_valid_sample_populations():
    """Two estimates with different missing subsets report distinct valid/missing counts and RMSE."""
    ref = _stream("ref", [(float(t), float(t), 0.0) for t in range(5)])
    est_a = _stream("est_a", [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2.0, 2.0, 1.0), (3.0, 3.0, 1.0), (4.0, 4.0, 1.0)])
    est_b = _stream("est_b", [(0.0, 0.0, 0.0), (1.0, None, None), (2.0, None, None), (3.0, 3.0, 2.0), (4.0, 4.0, 2.0)])
    ra = align_and_evaluate(ref, est_a)
    rb = align_and_evaluate(ref, est_b)
    assert ra.valid_sample_count == 5 and ra.missing_sample_count == 0
    assert rb.valid_sample_count == 3 and rb.missing_sample_count == 2
    assert ra.horizontal_rmse_m == pytest.approx(math.sqrt(4.0 / 5.0), abs=1e-12)
    assert rb.horizontal_rmse_m == pytest.approx(math.sqrt(8.0 / 3.0), abs=1e-12)


def test_22_known_analytical_percentiles():
    """Verify exact linear-interpolation (type-7) percentiles on analytical vectors."""
    from silent_sentry_eval.metrics import percentile_linear

    assert percentile_linear([], 95.0) is None
    assert percentile_linear([42.0], 95.0) == pytest.approx(42.0, abs=1e-12)
    assert percentile_linear([10.0, 20.0], 25.0) == pytest.approx(12.5, abs=1e-12)
    assert percentile_linear([10.0, 20.0], 95.0) == pytest.approx(19.5, abs=1e-12)
    # 0..20 (n=21): idx = q/100 * 20 -> exact integers for multiples of 5%
    vec = [float(i) for i in range(21)]
    assert percentile_linear(vec, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert percentile_linear(vec, 50.0) == pytest.approx(10.0, abs=1e-12)
    assert percentile_linear(vec, 95.0) == pytest.approx(19.0, abs=1e-12)
    assert percentile_linear(vec, 100.0) == pytest.approx(20.0, abs=1e-12)


def test_23_missing_reference_observations():
    """Missing ref XY is counted; linear interpolation refuses to bridge > 2*max_time_diff_s
    but will bridge a smaller gap (documented limitation verified explicitly).
    """
    # Gap of 2.0 s across missing t=1.0 (> 2 * 0.25 = 0.5 s) -> est at t=1.0 unmatched
    ref_wide = _stream("ref", [(0.0, 0.0, 0.0), (1.0, None, None), (2.0, 2.0, 0.0)])
    est = _stream("est", [(0.0, 0.0, 0.0), (1.0, 1.0, 0.5), (2.0, 2.0, 0.0)])
    r_wide = align_and_evaluate(ref_wide, est, max_time_diff_s=0.25)
    assert r_wide.missing_reference_xy_count == 1
    assert r_wide.unmatched_estimate_count == 1
    assert r_wide.valid_sample_count == 2
    assert r_wide.missing_sample_count == 2

    # Same missing ref sample when max_time_diff_s=1.0 bridges t=0..2 (documented limitation)
    r_bridge = align_and_evaluate(ref_wide, est, max_time_diff_s=1.0)
    assert r_bridge.missing_reference_xy_count == 1
    assert r_bridge.unmatched_estimate_count == 0
    assert r_bridge.valid_sample_count == 3
    assert r_bridge.horizontal_rmse_m == pytest.approx(math.sqrt(0.25 / 3.0), abs=1e-12)


def test_24_incompatible_child_frames_and_no_source_fallback():
    """Child-frame mismatch raises FrameMismatchError; missing source_time_s must NOT
    silently fall back to receive_time_s.
    """
    ref_ok = _stream("ref", [(0.0, 0.0, 0.0)], child_frame_id="base_footprint")
    est_bad_child = _stream("est", [(0.0, 0.0, 0.0)], child_frame_id="lidar_link")
    with pytest.raises(FrameMismatchError, match="child_frame_id"):
        align_and_evaluate(ref_ok, est_bad_child)

    # Valid receive_time_s, missing source_time_s
    recv_only_ref = TrajectoryStream(
        name="ref_recv",
        frame_id="map",
        child_frame_id="base_footprint",
        clock_domain="sim",
        samples=(PoseSample(source_time_s=None, receive_time_s=1.0, x=0.0, y=0.0),),
    )
    recv_only_est = TrajectoryStream(
        name="est_recv",
        frame_id="map",
        child_frame_id="base_footprint",
        clock_domain="sim",
        samples=(PoseSample(source_time_s=None, receive_time_s=1.0, x=0.0, y=0.0),),
    )
    r = align_and_evaluate(recv_only_ref, recv_only_est, time_field="source_time_s")
    assert r.valid_sample_count == 0
    assert r.missing_timestamp_count == 2
    assert r.horizontal_rmse_m is None

