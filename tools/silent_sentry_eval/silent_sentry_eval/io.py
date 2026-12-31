"""Read-only historical CSV loaders and overwrite-safe report writers."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import gzip
import json
import pathlib
from typing import Literal, Optional
import uuid

from .schema import (
    ClockDomain,
    EvalReport,
    OverwriteRefusedError,
    PoseSample,
    SchemaError,
    TrajectoryStream,
)


def _parse_optional_float(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    return float(s)


def make_unique_output_dir(base_dir: pathlib.Path | str, run_tag: str) -> pathlib.Path:
    """Create a guaranteed-new timestamped output directory."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_id = uuid.uuid4().hex[:8]
    out = pathlib.Path(base_dir) / f"{run_tag}_{stamp}_{short_id}"
    if out.exists():
        raise OverwriteRefusedError(f"Output directory already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)
    return out


def write_report(
    report: EvalReport | dict,
    output_path: pathlib.Path | str,
) -> pathlib.Path:
    """Write JSON output strictly refusing to overwrite any existing file."""
    path = pathlib.Path(output_path)
    if path.exists():
        raise OverwriteRefusedError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict() if isinstance(report, EvalReport) else report
    # Exclusive create ('x') prevents race-condition overwrites; allow_nan=False enforces strict JSON
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False, allow_nan=False)
        f.write("\n")
    return path


def load_stream_json(json_path: pathlib.Path | str) -> TrajectoryStream:
    """Load an explicit TrajectoryStream from a JSON file."""
    path = pathlib.Path(json_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in ("name", "frame_id", "child_frame_id", "clock_domain", "samples"):
        if key not in raw:
            raise SchemaError(f"Stream JSON {path} missing required key {key!r}")
    samples = []
    for idx, row in enumerate(raw["samples"]):
        if not isinstance(row, dict):
            raise SchemaError(f"Stream JSON {path} sample {idx} must be an object")
        samples.append(
            PoseSample(
                source_time_s=row.get("source_time_s"),
                receive_time_s=row.get("receive_time_s"),
                x=row.get("x"),
                y=row.get("y"),
                z=row.get("z"),
                yaw_rad=row.get("yaw_rad"),
                frame_id=row.get("frame_id"),
                child_frame_id=row.get("child_frame_id"),
            )
        )
    return TrajectoryStream(
        name=raw["name"],
        frame_id=raw["frame_id"],
        child_frame_id=raw["child_frame_id"],
        clock_domain=raw["clock_domain"],
        samples=tuple(samples),
        provenance=dict(raw.get("provenance", {"source_path": str(path)})),
    )


def load_legacy_csv(
    csv_path: pathlib.Path | str,
    *,
    stream_kind: Literal["gt", "map", "filtered_odom"],
    clock_domain: ClockDomain = "sim",
    frame_id: Optional[str] = None,
    child_frame_id: str = "base_footprint",
) -> TrajectoryStream:
    """Read a legacy validation trajectory CSV[.gz] without altering it.

    Explicitly separates what each legacy column actually contains:
    - `gt`: `/ground_truth/pose` (geometry_msgs/Pose; no message header stamp!)
    - `map`: TF lookup `map -> base_footprint` at latest available time
    - `filtered_odom`: `/odometry/filtered` (NOT raw `/terramechanic_odom`!)
    """
    path = pathlib.Path(csv_path)
    if stream_kind == "gt":
        x_col, y_col, z_col = "gt_x", "gt_y", "gt_z"
        default_frame = "map"
        name = "gazebo_ground_truth"
    elif stream_kind == "map":
        x_col, y_col, z_col = "map_x", "map_y", None
        default_frame = "map"
        name = "estimated_map_tf"
    elif stream_kind == "filtered_odom":
        x_col, y_col, z_col = "odom_x", "odom_y", None
        default_frame = "odom"
        name = "filtered_odometry_local"
    else:
        raise SchemaError(f"Unknown stream_kind: {stream_kind!r}")

    resolved_frame = frame_id if frame_id is not None else default_frame
    opener = gzip.open if path.suffix == ".gz" else open

    samples: list[PoseSample] = []
    with opener(path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if clock_domain == "sim":
            t_col = "sim_s"
        else:
            if "wall_s" not in fieldnames:
                raise SchemaError(f"CSV {path} has no 'wall_s' column for wall clock_domain")
            t_col = "wall_s"
        if x_col not in fieldnames or y_col not in fieldnames:
            raise SchemaError(f"CSV {path} missing columns {x_col!r}/{y_col!r}")

        has_wall = "wall_s" in fieldnames
        for row in reader:
            t_val = _parse_optional_float(row.get(t_col))
            recv_val = _parse_optional_float(row.get("wall_s")) if has_wall else None
            samples.append(
                PoseSample(
                    source_time_s=None,  # legacy recorder did NOT save per-message header stamps
                    receive_time_s=t_val if clock_domain == "sim" else recv_val,
                    x=_parse_optional_float(row.get(x_col)),
                    y=_parse_optional_float(row.get(y_col)),
                    z=_parse_optional_float(row.get(z_col)) if z_col else None,
                    frame_id=resolved_frame,
                    child_frame_id=child_frame_id,
                )
            )

    notes = [
        "Legacy 2 Hz recorder sampled latest cached messages asynchronously.",
        "Per-message header timestamps were NOT recorded; only recorder clock time is available.",
    ]
    if stream_kind == "filtered_odom":
        notes.append(
            "Column odom_x/odom_y stores /odometry/filtered (fuser continuous odom), "
            "NOT raw /terramechanic_odom."
        )
    if stream_kind == "gt":
        notes.append(
            "/ground_truth/pose is geometry_msgs/Pose with no message header timestamp."
        )

    return TrajectoryStream(
        name=name,
        frame_id=resolved_frame,
        child_frame_id=child_frame_id,
        clock_domain=clock_domain,
        samples=tuple(samples),
        provenance={
            "source_path": str(path),
            "stream_kind": stream_kind,
            "legacy_time_column": t_col,
            "asynchronous_sampling": True,
            "missing_source_timestamps": True,
            "notes": notes,
        },
    )
