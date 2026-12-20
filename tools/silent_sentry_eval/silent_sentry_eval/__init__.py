"""Reusable offline trajectory evaluation package for Silent Sentry."""

from .schema import (
    ClockDomainMismatchError,
    ClockResetError,
    EvalReport,
    EvalWindow,
    FrameMismatchError,
    OverwriteRefusedError,
    PoseSample,
    SchemaError,
    TrajectoryStream,
)
from .metrics import align_and_evaluate, percentile_linear
from .io import load_legacy_csv, make_unique_output_dir, write_report

__all__ = [
    "ClockDomainMismatchError",
    "ClockResetError",
    "EvalReport",
    "EvalWindow",
    "FrameMismatchError",
    "OverwriteRefusedError",
    "PoseSample",
    "SchemaError",
    "TrajectoryStream",
    "align_and_evaluate",
    "load_legacy_csv",
    "make_unique_output_dir",
    "percentile_linear",
    "write_report",
]
