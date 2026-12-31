"""Machine-readable historical evidence inventory generator (read-only)."""

from __future__ import annotations

import csv
import gzip
import hashlib
import pathlib
from typing import Any

# Known provenance & limitations keyed by experiment prefix
EXPERIMENT_METADATA: dict[str, dict[str, Any]] = {
    "20261021_reactive_sblp": {
        "status": "diagnostic_checkpoint",
        "provenance": "Oct 21 reactive APF + SBLP terrain check run (four-launch stack).",
        "limitations": [
            "No per-stack logs, metrics.json, or wall_s column saved.",
            "Random patrol seed (-1); not comparable A/B against other routes.",
            "odom_x/odom_y stores /odometry/filtered, not /terramechanic_odom.",
        ],
    },
    "20261021_gui_5min": {
        "status": "completed_failed_patrol",
        "provenance": "Oct 21 5-min visual patrol run with Gazebo GUI before arc-avoidance fix.",
        "limitations": [
            "No metrics.json or wall_s column saved.",
            "2/19 goals succeeded; 16 aborted after obstacle stop-envelope deadlock.",
            "Async 2 Hz sampling without per-message header timestamps.",
        ],
    },
    "20261021_ackermann_arcs": {
        "status": "completed_with_large_loc_error",
        "provenance": "Oct 21 fixed-goal (12,0) + patrol run with swept Ackermann arcs.",
        "limitations": [
            "No wall_s column saved.",
            "Max pose error 21.06 m; action success did not reflect physical arrival.",
            "Async 2 Hz sampling without per-message header timestamps.",
        ],
    },
    "20261022_trn/diagnostic_geometry": {
        "status": "completed_short_diagnostic",
        "provenance": "Oct 22 short run (88.5 s sim) exposing doubled TF roll/pitch tilt.",
        "limitations": [
            "No metrics.json or wall_s column saved.",
            "Predates frame_geometry.hpp fix.",
        ],
    },
    "20261022_trn/latest_run": {
        "status": "completed_patrol_followup",
        "provenance": "Oct 22 follow-up 5-min patrol (99.36 m in 300 s wall slice; 100.89 m full CSV).",
        "limitations": [
            "README cites 1.98 m map distance for succeeded goal; metrics.json records 1.9955 m.",
            "Predates persistent height-residual particle filter rebuild (16:00-16:01).",
            "Uncompressed logs; async 2 Hz sampling; no source header timestamps.",
            "No git SHA, param dump, or seed saved.",
        ],
    },
    "20261022_trn/posterior_test/first_attempt": {
        "status": "aborted_startup_check",
        "provenance": "Oct 22 startup check (15:56:49-15:57:28), predating 16:00-16:01 rebuilds.",
        "limitations": [
            "Stationary drift 0.53 m -> 6.62 m over 29.5 s sim while odom stayed (0,0).",
            "No 05_sblp.log or samples.jsonl saved.",
            "Revised persistent-filter full run is missing and unrecoverable.",
        ],
    },
    "20261022_trn": {
        "status": "completed_patrol_metadata_overwritten",
        "provenance": "Oct 22 first geometry-fixed 5-min patrol (108.31 m in 300 s wall slice; 108.32 m full CSV).",
        "limitations": [
            "Top-level metrics.json was overwritten by latest_run/metrics.json (identical SHA-256).",
            "Top-level localization.png is suspected overwritten (no original copy remains).",
            "Predates persistent height-residual particle filter rebuild.",
            "Async 2 Hz sampling; no source header timestamps; no git SHA/param dump.",
        ],
    },
}


def _classify_experiment(rel_path: str) -> str:
    for prefix in sorted(EXPERIMENT_METADATA.keys(), key=len, reverse=True):
        if rel_path == prefix or rel_path.startswith(prefix + "/"):
            return prefix
    return "audit_or_other"


def _csv_time_range(path: pathlib.Path) -> dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if not rows:
            return {"row_count": 0}
        out: dict[str, Any] = {"row_count": len(rows), "columns": list(rows[0].keys())}
        for col in ("sim_s", "wall_s"):
            if col in rows[0]:
                vals = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
                if vals:
                    out[f"{col}_start"] = vals[0]
                    out[f"{col}_end"] = vals[-1]
                    out[f"{col}_span"] = vals[-1] - vals[0]
        return out
    except Exception as exc:
        return {"error": str(exc)}


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_inventory(
    validation_dir: pathlib.Path | str,
    *,
    exclude_prefixes: tuple[str, ...] = ("reconciliation_", "evidence_inventory"),
) -> dict[str, Any]:
    """Scan validation directory read-only and build machine-readable inventory."""
    root = pathlib.Path(validation_dir).resolve()
    files: list[dict[str, Any]] = []
    by_hash: dict[str, list[str]] = {}

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if any(rel.startswith(prefix) for prefix in exclude_prefixes):
            continue
        digest = _sha256(p)
        exp_id = _classify_experiment(rel)
        meta = EXPERIMENT_METADATA.get(exp_id, {})
        entry: dict[str, Any] = {
            "relative_path": rel,
            "size_bytes": p.stat().st_size,
            "sha256": digest,
            "experiment_id": exp_id,
            "experiment_status": meta.get("status", "unknown"),
            "provenance": meta.get("provenance", "Audit/supporting artifact."),
            "limitations": list(meta.get("limitations", [])),
            "time_range": None,
        }
        if p.name.endswith(".csv") or p.name.endswith(".csv.gz"):
            entry["time_range"] = _csv_time_range(p)
        files.append(entry)
        by_hash.setdefault(digest, []).append(rel)

    duplicates = [
        {"sha256": h, "paths": paths}
        for h, paths in sorted(by_hash.items())
        if len(paths) > 1
    ]

    suspected_overwrites = [
        {
            "path": "20261022_trn/metrics.json",
            "overwritten_by": "20261022_trn/latest_run/metrics.json",
            "evidence": "Confirmed exact SHA-256 duplicate (f82c22bb8a1a...); summarize.py hardcodes out=Path('docs/validation/20261022_trn').",
            "confirmed": True,
        },
        {
            "path": "20261022_trn/localization.png",
            "overwritten_by": "20261022_trn/latest_run run of summarize.py",
            "evidence": "Suspected overwritten alongside metrics.json by summarize.py:27; no original PNG remains to confirm.",
            "confirmed": False,
        },
    ]

    return {
        "validation_root": str(root),
        "file_count": len(files),
        "exact_duplicates": duplicates,
        "suspected_overwritten_artifacts": suspected_overwrites,
        "files": files,
    }
