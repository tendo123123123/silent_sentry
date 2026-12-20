"""Explicit data schema and typed errors for offline evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal, Optional

ClockDomain = Literal["sim", "wall"]


class EvaluationError(Exception):
    """Base error for evaluation framework violations."""


class FrameMismatchError(EvaluationError):
    """Raised when comparing streams with incompatible coordinate frames."""


class ClockDomainMismatchError(EvaluationError):
    """Raised when mixing simulation time and wall time."""


class ClockResetError(EvaluationError):
    """Raised when a stream exhibits a non-monotonic clock reset."""


class OverwriteRefusedError(EvaluationError):
    """Raised when writing an output would overwrite an existing artifact."""


class SchemaError(EvaluationError):
    """Raised when required metadata or schema fields are invalid."""


def _clean_float(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


@dataclass(frozen=True)
class PoseSample:
    """Single pose observation with explicit source and receive timestamps.

    Missing or non-finite values are stored as None — never substituted with 0.0.
    """

    source_time_s: Optional[float]
    receive_time_s: Optional[float]
    x: Optional[float]
    y: Optional[float]
    z: Optional[float] = None
    yaw_rad: Optional[float] = None
    frame_id: Optional[str] = None
    child_frame_id: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_time_s", _clean_float(self.source_time_s))
        object.__setattr__(self, "receive_time_s", _clean_float(self.receive_time_s))
        object.__setattr__(self, "x", _clean_float(self.x))
        object.__setattr__(self, "y", _clean_float(self.y))
        object.__setattr__(self, "z", _clean_float(self.z))
        object.__setattr__(self, "yaw_rad", _clean_float(self.yaw_rad))

    def timestamp(self, time_field: Literal["source_time_s", "receive_time_s"]) -> Optional[float]:
        if time_field == "source_time_s":
            return self.source_time_s
        if time_field == "receive_time_s":
            return self.receive_time_s
        raise SchemaError(f"Unsupported time_field: {time_field!r}")

    def has_xy(self) -> bool:
        return self.x is not None and self.y is not None


@dataclass(frozen=True)
class EvalWindow:
    """Explicit evaluation interval in a single declared clock domain."""

    clock_domain: ClockDomain
    start_s: Optional[float] = None
    end_s: Optional[float] = None

    def __post_init__(self) -> None:
        if self.clock_domain not in ("sim", "wall"):
            raise SchemaError(f"Invalid clock_domain: {self.clock_domain!r}")
        if self.start_s is not None and not math.isfinite(self.start_s):
            raise SchemaError(f"start_s must be finite or None, got {self.start_s!r}")
        if self.end_s is not None and not math.isfinite(self.end_s):
            raise SchemaError(f"end_s must be finite or None, got {self.end_s!r}")
        if (
            self.start_s is not None
            and self.end_s is not None
            and self.end_s < self.start_s
        ):
            raise SchemaError(
                f"EvalWindow end_s ({self.end_s}) must be >= start_s ({self.start_s})"
            )

    def contains(self, t: float) -> bool:
        if self.start_s is not None and t < self.start_s:
            return False
        if self.end_s is not None and t > self.end_s:
            return False
        return True


@dataclass(frozen=True)
class TrajectoryStream:
    """Named sequence of pose observations sharing one frame and clock domain."""

    name: str
    frame_id: str
    child_frame_id: str
    clock_domain: ClockDomain
    samples: tuple[PoseSample, ...]
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise SchemaError("TrajectoryStream.name must be non-empty")
        if not self.frame_id:
            raise SchemaError("TrajectoryStream.frame_id must be explicit and non-empty")
        if not self.child_frame_id:
            raise SchemaError(
                "TrajectoryStream.child_frame_id must be explicit and non-empty"
            )
        if self.clock_domain not in ("sim", "wall"):
            raise SchemaError(f"Invalid clock_domain: {self.clock_domain!r}")
        object.__setattr__(self, "samples", tuple(self.samples))
        for idx, s in enumerate(self.samples):
            if s.frame_id is not None and s.frame_id != self.frame_id:
                raise FrameMismatchError(
                    f"Stream {self.name!r} sample {idx} frame_id={s.frame_id!r} "
                    f"!= stream frame_id={self.frame_id!r}"
                )
            if s.child_frame_id is not None and s.child_frame_id != self.child_frame_id:
                raise FrameMismatchError(
                    f"Stream {self.name!r} sample {idx} child_frame_id={s.child_frame_id!r} "
                    f"!= stream child_frame_id={self.child_frame_id!r}"
                )


@dataclass(frozen=True)
class EvalReport:
    """Structured evaluation result; missing/undefined metrics are strictly None."""

    reference_name: str
    estimate_name: str
    frame_id: str
    child_frame_id: str
    clock_domain: ClockDomain
    time_field: str
    alignment_mode: str
    max_time_diff_s: float
    duplicate_policy: str
    window_start_s: Optional[float]
    window_end_s: Optional[float]
    horizontal_rmse_m: Optional[float]
    mean_abs_error_m: Optional[float]
    median_error_m: Optional[float]
    max_error_m: Optional[float]
    p95_error_m: Optional[float]
    final_error_m: Optional[float]
    reference_length_m: Optional[float]
    valid_sample_count: int
    missing_sample_count: int
    time_coverage_fraction: Optional[float]
    matched_time_start_s: Optional[float]
    matched_time_end_s: Optional[float]
    out_of_order_count: int
    duplicate_timestamp_count: int
    unmatched_estimate_count: int
    missing_reference_xy_count: int
    missing_estimate_xy_count: int
    missing_timestamp_count: int
    clock_reset_count: int
    max_reference_gap_s: Optional[float] = None
    max_matched_gap_s: Optional[float] = None
    warnings: tuple[str, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data
