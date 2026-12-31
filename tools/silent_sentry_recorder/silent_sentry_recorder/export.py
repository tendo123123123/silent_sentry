"""Export adapter converting recorder JSONL streams into silent_sentry_eval v0.1.0 JSON."""

from __future__ import annotations

import json
import math
import pathlib
from typing import Optional


def _quat_to_yaw(ori: dict) -> Optional[float]:
    vals = (ori.get("x"), ori.get("y"), ori.get("z"), ori.get("w"))
    if any(v is None for v in vals):
        return None
    x, y, z, w = (float(v) for v in vals)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def export_topic_to_eval_json(
    *,
    recording_dir: pathlib.Path | str,
    topic: str,
    output_path: pathlib.Path | str,
    stream_name: Optional[str] = None,
    frame_id: Optional[str] = None,
    child_frame_id: Optional[str] = None,
) -> pathlib.Path:
    """Export one recorded pose topic to frozen silent_sentry_eval v0.1.0 JSON format.

    Refuses to overwrite existing output files (`open(..., 'x')`) and enforces
    strict RFC 8259 JSON (`allow_nan=False`).
    """
    rec_dir = pathlib.Path(recording_dir)
    out = pathlib.Path(output_path)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing export: {out}")

    manifest = json.loads((rec_dir / "manifest.json").read_text(encoding="utf-8"))
    clock_domain = manifest["clock_config"]["clock_domain"]
    obs_path = rec_dir / "observations.jsonl"

    samples = []
    detected_frames: set[str] = set()
    detected_child_frames: set[str] = set()
    provenance_set: set[str] = set()
    msg_types: set[str] = set()
    missing_count = 0

    with obs_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["topic"] != topic:
                continue
            msg_types.add(rec["msg_type"])
            provenance_set.add(rec["timestamp_provenance"])
            if rec.get("frame_id"):
                detected_frames.add(rec["frame_id"])
            if rec.get("child_frame_id"):
                detected_child_frames.add(rec["child_frame_id"])
            if rec.get("is_missing_data"):
                missing_count += 1

            pose = rec["values"].get("pose")
            if pose is None:
                raise ValueError(
                    f"Topic {topic!r} message type {rec['msg_type']!r} has no pose field"
                )
            pos = pose["position"]
            ori = pose["orientation"]
            samples.append(
                {
                    "source_time_s": rec["source_time_s"],
                    "receive_time_s": rec["ros_receive_time_s"],
                    "x": pos["x"],
                    "y": pos["y"],
                    "z": pos["z"],
                    "yaw_rad": _quat_to_yaw(ori),
                    "frame_id": frame_id if frame_id is not None else rec.get("frame_id"),
                    "child_frame_id": (
                        child_frame_id
                        if child_frame_id is not None
                        else rec.get("child_frame_id")
                    ),
                }
            )

    if frame_id is not None:
        resolved_frame = frame_id
    elif len(detected_frames) == 1:
        resolved_frame = next(iter(detected_frames))
    else:
        raise ValueError(
            f"Ambiguous or missing frame_id for topic {topic!r}: {sorted(detected_frames)}; "
            "pass explicit frame_id."
        )

    if child_frame_id is not None:
        resolved_child = child_frame_id
    elif len(detected_child_frames) == 1:
        resolved_child = next(iter(detected_child_frames))
    else:
        raise ValueError(
            f"Ambiguous or missing child_frame_id for topic {topic!r}: {sorted(detected_child_frames)}; "
            "pass explicit child_frame_id."
        )

    payload = {
        "name": stream_name or f"{manifest['recording_id']}:{topic}",
        "frame_id": resolved_frame,
        "child_frame_id": resolved_child,
        "clock_domain": clock_domain,
        "provenance": {
            "recording_id": manifest["recording_id"],
            "topic": topic,
            "msg_types": sorted(msg_types),
            "timestamp_provenances": sorted(provenance_set),
            "shutdown_status": manifest["shutdown_status"],
            "missing_data_count": missing_count,
            "asynchronous_sampling": True,
            "exporter": "silent_sentry_recorder.export v0.1.0",
        },
        "samples": samples,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as ef:
        json.dump(payload, ef, indent=2, allow_nan=False)
        ef.write("\n")
    return out
