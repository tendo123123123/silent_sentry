"""Generic offline trajectory alignment and metric computation.

Assumptions documented explicitly:
- Horizontal error is 2D Euclidean distance in the declared frame's XY plane.
- Alignment uses explicit timestamps; streams are never assumed synchronized.
- Duplicate timestamps are handled by explicit policy ('error', 'keep_first', 'keep_last').
- Out-of-order observations are counted and sorted by timestamp before evaluation.
- Backward timestamp jumps exceeding `clock_reset_threshold_s` raise ClockResetError
  unless `allow_clock_reset=True`, preventing silent mixing across simulation epochs.
- Missing/non-finite observations are counted as missing and never replaced with 0.0.
- Linear interpolation (when enabled) never extrapolates outside reference endpoints
  and never spans across a gap larger than `max_time_diff_s`.
- p95 uses linear interpolation between order statistics: idx = 0.95 * (n - 1).
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from .schema import (
    ClockDomainMismatchError,
    ClockResetError,
    EvalReport,
    EvalWindow,
    FrameMismatchError,
    PoseSample,
    SchemaError,
    TrajectoryStream,
)

DuplicatePolicy = Literal["error", "keep_first", "keep_last"]
AlignmentMode = Literal["nearest", "linear_interpolate"]
TimeField = Literal["source_time_s", "receive_time_s"]


def percentile_linear(values: list[float], q: float) -> Optional[float]:
    """Compute percentile q in [0, 100] with linear interpolation (type 7 / NumPy default)."""
    if not values:
        return None
    if not (0.0 <= q <= 100.0):
        raise SchemaError(f"Percentile q must be in [0, 100], got {q}")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (q / 100.0) * (len(s) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _prepare_stream(
    stream: TrajectoryStream,
    *,
    time_field: TimeField,
    window: Optional[EvalWindow],
    duplicate_policy: DuplicatePolicy,
    clock_reset_threshold_s: float,
    allow_clock_reset: bool,
) -> dict[str, object]:
    """Validate ordering, clock monotonicity, missing data, duplicates, and windowing."""
    missing_ts = 0
    missing_xy = 0
    timed_valid: list[tuple[float, PoseSample]] = []
    out_of_order = 0
    clock_resets = 0

    prev_arrival_t: Optional[float] = None
    for s in stream.samples:
        t = s.timestamp(time_field)
        if t is None:
            missing_ts += 1
            if not s.has_xy():
                missing_xy += 1
            continue
        if prev_arrival_t is not None:
            dt = t - prev_arrival_t
            if dt < -clock_reset_threshold_s:
                clock_resets += 1
                if not allow_clock_reset:
                    raise ClockResetError(
                        f"Stream {stream.name!r} clock jumped backwards by {-dt:.3f} s "
                        f"({prev_arrival_t:.3f} -> {t:.3f}); threshold={clock_reset_threshold_s:.3f} s"
                    )
            elif dt < 0.0:
                out_of_order += 1
        prev_arrival_t = t

        if window is not None and not window.contains(t):
            continue
        if not s.has_xy():
            missing_xy += 1
            continue
        timed_valid.append((t, s))

    # Stable sort by timestamp
    timed_valid.sort(key=lambda pair: pair[0])

    # Duplicate handling
    dup_count = 0
    deduped: list[tuple[float, PoseSample]] = []
    i = 0
    while i < len(timed_valid):
        j = i + 1
        while j < len(timed_valid) and timed_valid[j][0] == timed_valid[i][0]:
            j += 1
        if j - i > 1:
            dup_count += j - i - 1
            if duplicate_policy == "error":
                raise SchemaError(
                    f"Stream {stream.name!r} has {j - i} samples with duplicate "
                    f"{time_field}={timed_valid[i][0]}"
                )
            if duplicate_policy == "keep_first":
                deduped.append(timed_valid[i])
            elif duplicate_policy == "keep_last":
                deduped.append(timed_valid[j - 1])
            else:
                raise SchemaError(f"Unknown duplicate_policy: {duplicate_policy!r}")
        else:
            deduped.append(timed_valid[i])
        i = j

    return {
        "entries": deduped,
        "missing_ts": missing_ts,
        "missing_xy": missing_xy,
        "out_of_order": out_of_order,
        "duplicates": dup_count,
        "clock_resets": clock_resets,
    }


def _match_nearest(
    ref_entries: list[tuple[float, PoseSample]],
    t: float,
    max_time_diff_s: float,
) -> Optional[tuple[float, PoseSample]]:
    if not ref_entries:
        return None
    # Binary search
    lo, hi = 0, len(ref_entries)
    while lo < hi:
        mid = (lo + hi) // 2
        if ref_entries[mid][0] < t:
            lo = mid + 1
        else:
            hi = mid
    candidates = []
    if lo < len(ref_entries):
        candidates.append(ref_entries[lo])
    if lo > 0:
        candidates.append(ref_entries[lo - 1])
    best = min(candidates, key=lambda pair: abs(pair[0] - t))
    if abs(best[0] - t) <= max_time_diff_s:
        return best
    return None


def _match_linear(
    ref_entries: list[tuple[float, PoseSample]],
    t: float,
    max_time_diff_s: float,
) -> Optional[tuple[float, float]]:
    if not ref_entries:
        return None
    lo, hi = 0, len(ref_entries)
    while lo < hi:
        mid = (lo + hi) // 2
        if ref_entries[mid][0] < t:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(ref_entries) and ref_entries[lo][0] == t:
        s = ref_entries[lo][1]
        assert s.x is not None and s.y is not None
        return (s.x, s.y)
    if lo == 0 or lo == len(ref_entries):
        # Strictly refuse extrapolation beyond reference endpoints
        return None
    t0, s0 = ref_entries[lo - 1]
    t1, s1 = ref_entries[lo]
    if (t1 - t0) <= 0.0:
        return None
    if min(t - t0, t1 - t) > max_time_diff_s:
        return None
    if (t1 - t0) > 2.0 * max_time_diff_s:
        return None
    alpha = (t - t0) / (t1 - t0)
    assert s0.x is not None and s0.y is not None and s1.x is not None and s1.y is not None
    return (s0.x + alpha * (s1.x - s0.x), s0.y + alpha * (s1.y - s0.y))


def align_and_evaluate(
    reference: TrajectoryStream,
    estimate: TrajectoryStream,
    *,
    window: Optional[EvalWindow] = None,
    time_field: TimeField = "source_time_s",
    alignment_mode: AlignmentMode = "linear_interpolate",
    max_time_diff_s: float = 0.25,
    duplicate_policy: DuplicatePolicy = "error",
    clock_reset_threshold_s: float = 5.0,
    allow_clock_reset: bool = False,
) -> EvalReport:
    """Align `estimate` against `reference` and compute generic 2D trajectory metrics."""
    if reference.frame_id != estimate.frame_id:
        raise FrameMismatchError(
            f"Reference frame_id={reference.frame_id!r} != estimate frame_id={estimate.frame_id!r}"
        )
    if reference.child_frame_id != estimate.child_frame_id:
        raise FrameMismatchError(
            f"Reference child_frame_id={reference.child_frame_id!r} "
            f"!= estimate child_frame_id={estimate.child_frame_id!r}"
        )
    if reference.clock_domain != estimate.clock_domain:
        raise ClockDomainMismatchError(
            f"Reference clock_domain={reference.clock_domain!r} "
            f"!= estimate clock_domain={estimate.clock_domain!r}"
        )
    if window is not None and window.clock_domain != reference.clock_domain:
        raise ClockDomainMismatchError(
            f"Window clock_domain={window.clock_domain!r} "
            f"!= stream clock_domain={reference.clock_domain!r}"
        )
    if max_time_diff_s < 0.0 or not math.isfinite(max_time_diff_s):
        raise SchemaError(f"max_time_diff_s must be finite and >= 0, got {max_time_diff_s!r}")
    if alignment_mode not in ("nearest", "linear_interpolate"):
        raise SchemaError(f"Unknown alignment_mode: {alignment_mode!r}")

    ref_prep = _prepare_stream(
        reference,
        time_field=time_field,
        window=window,
        duplicate_policy=duplicate_policy,
        clock_reset_threshold_s=clock_reset_threshold_s,
        allow_clock_reset=allow_clock_reset,
    )
    est_prep = _prepare_stream(
        estimate,
        time_field=time_field,
        window=window,
        duplicate_policy=duplicate_policy,
        clock_reset_threshold_s=clock_reset_threshold_s,
        allow_clock_reset=allow_clock_reset,
    )

    ref_entries: list[tuple[float, PoseSample]] = ref_prep["entries"]  # type: ignore[assignment]
    est_entries: list[tuple[float, PoseSample]] = est_prep["entries"]  # type: ignore[assignment]

    warnings: list[str] = []
    if time_field == "receive_time_s":
        warnings.append(
            "Aligned using receive_time_s (recorder/arrival time), not source_time_s."
        )
    if reference.provenance.get("asynchronous_sampling") or estimate.provenance.get(
        "asynchronous_sampling"
    ):
        warnings.append(
            "Input stream was sampled asynchronously; inter-topic skew may inflate or mask error."
        )
    out_of_order_total = int(ref_prep["out_of_order"]) + int(est_prep["out_of_order"])  # type: ignore[arg-type]
    dup_total = int(ref_prep["duplicates"]) + int(est_prep["duplicates"])  # type: ignore[arg-type]
    reset_total = int(ref_prep["clock_resets"]) + int(est_prep["clock_resets"])  # type: ignore[arg-type]
    if out_of_order_total:
        warnings.append(f"Sorted {out_of_order_total} out-of-order observation(s).")
    if dup_total:
        warnings.append(
            f"Resolved {dup_total} duplicate timestamp(s) using policy={duplicate_policy!r}."
        )
    if reset_total:
        warnings.append(
            f"Detected {reset_total} clock reset(s) with allow_clock_reset=True; "
            "timestamp sorting may interleave samples from distinct epochs."
        )

    # Reference path length and max inter-sample gap inside evaluated window
    ref_length: Optional[float] = None
    max_ref_gap: Optional[float] = None
    if len(ref_entries) >= 2:
        total = 0.0
        gaps = []
        for (ta, a), (tb, b) in zip(ref_entries, ref_entries[1:]):
            assert a.x is not None and a.y is not None and b.x is not None and b.y is not None
            total += math.hypot(b.x - a.x, b.y - a.y)
            gaps.append(tb - ta)
        ref_length = total
        max_ref_gap = max(gaps)
        if max_ref_gap > 2.0 * max_time_diff_s:
            warnings.append(
                f"Reference trajectory contains a gap of {max_ref_gap:.3f} s "
                f"(> 2 * max_time_diff_s={2.0 * max_time_diff_s:.3f} s); "
                "reference_length_m sums chord distances across the gap."
            )
    elif len(ref_entries) == 1:
        ref_length = 0.0

    errors: list[float] = []
    matched_times: list[float] = []
    unmatched_est = 0

    for t, es in est_entries:
        assert es.x is not None and es.y is not None
        if alignment_mode == "nearest":
            hit = _match_nearest(ref_entries, t, max_time_diff_s)
            if hit is None:
                unmatched_est += 1
                continue
            rs = hit[1]
            assert rs.x is not None and rs.y is not None
            rx, ry = rs.x, rs.y
        else:
            pt = _match_linear(ref_entries, t, max_time_diff_s)
            if pt is None:
                unmatched_est += 1
                continue
            rx, ry = pt
        errors.append(math.hypot(es.x - rx, es.y - ry))
        matched_times.append(t)

    valid_count = len(errors)
    missing_ref_xy = int(ref_prep["missing_xy"])  # type: ignore[arg-type]
    missing_est_xy = int(est_prep["missing_xy"])  # type: ignore[arg-type]
    missing_ts = int(ref_prep["missing_ts"]) + int(est_prep["missing_ts"])  # type: ignore[arg-type]
    missing_total = missing_ref_xy + missing_est_xy + missing_ts + unmatched_est

    if valid_count == 0:
        rmse = mae = med = max_e = p95 = final_e = None
        t_start = t_end = coverage = max_matched_gap = None
        warnings.append("No valid matched samples available for metric computation.")
    else:
        rmse = math.sqrt(sum(e * e for e in errors) / valid_count)
        mae = sum(errors) / valid_count
        med = percentile_linear(errors, 50.0)
        max_e = max(errors)
        p95 = percentile_linear(errors, 95.0)
        final_e = errors[-1]
        t_start = matched_times[0]
        t_end = matched_times[-1]
        max_matched_gap = (
            max(tb - ta for ta, tb in zip(matched_times, matched_times[1:]))
            if valid_count >= 2
            else None
        )
        if max_matched_gap is not None and max_matched_gap > 2.0 * max_time_diff_s:
            warnings.append(
                f"Matched observations contain an internal gap of {max_matched_gap:.3f} s; "
                "time_coverage_fraction reflects endpoint span only."
            )

        # Coverage relative to declared window span, or reference span when no window is given
        if window is not None and window.start_s is not None and window.end_s is not None:
            expected_span = window.end_s - window.start_s
        elif len(ref_entries) >= 2:
            expected_span = ref_entries[-1][0] - ref_entries[0][0]
        else:
            expected_span = 0.0
        if expected_span > 0.0:
            coverage = min(1.0, max(0.0, (t_end - t_start) / expected_span))
        else:
            coverage = 1.0 if valid_count > 0 else 0.0

    return EvalReport(
        reference_name=reference.name,
        estimate_name=estimate.name,
        frame_id=reference.frame_id,
        child_frame_id=reference.child_frame_id,
        clock_domain=reference.clock_domain,
        time_field=time_field,
        alignment_mode=alignment_mode,
        max_time_diff_s=max_time_diff_s,
        duplicate_policy=duplicate_policy,
        window_start_s=window.start_s if window is not None else None,
        window_end_s=window.end_s if window is not None else None,
        horizontal_rmse_m=rmse,
        mean_abs_error_m=mae,
        median_error_m=med,
        max_error_m=max_e,
        p95_error_m=p95,
        final_error_m=final_e,
        reference_length_m=ref_length,
        valid_sample_count=valid_count,
        missing_sample_count=missing_total,
        time_coverage_fraction=coverage,
        matched_time_start_s=t_start,
        matched_time_end_s=t_end,
        out_of_order_count=out_of_order_total,
        duplicate_timestamp_count=dup_total,
        unmatched_estimate_count=unmatched_est,
        missing_reference_xy_count=missing_ref_xy,
        missing_estimate_xy_count=missing_est_xy,
        missing_timestamp_count=missing_ts,
        clock_reset_count=reset_total,
        max_reference_gap_s=max_ref_gap,
        max_matched_gap_s=max_matched_gap,
        warnings=tuple(warnings),
        provenance={
            "reference": reference.provenance,
            "estimate": estimate.provenance,
        },
    )
