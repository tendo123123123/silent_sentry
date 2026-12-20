"""Offline reconciliation of historical validation recordings (read-only)."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from .io import load_legacy_csv
from .metrics import align_and_evaluate
from .schema import EvalWindow

# Previously reported metrics from repo READMEs / metrics.json for side-by-side reconciliation
REPORTED_BASELINES: dict[str, dict[str, Any]] = {
    "20261021_reactive_sblp/validation_trajectory.csv.gz": {
        "label": "reactive_sblp_validation",
        "reported_note": "Diagnostic checkpoint; no metrics.json saved.",
    },
    "20261021_reactive_sblp/terrain_fixed_trajectory.csv.gz": {
        "label": "reactive_sblp_terrain_fixed",
        "reported_note": "Diagnostic checkpoint; no metrics.json saved.",
    },
    "20261021_gui_5min/trajectory.csv.gz": {
        "label": "gui_5min",
        "reported_note": "2/19 goals succeeded; no metrics.json saved.",
    },
    "20261021_ackermann_arcs/trajectory.csv.gz": {
        "label": "ackermann_arcs",
        "reported_max_error_m": 21.059450810290603,
        "reported_sim_s": 245.5,
        "reported_note": "From 20261021_ackermann_arcs/metrics.json (full CSV).",
    },
    "20261022_trn/diagnostic_geometry/trajectory.csv.gz": {
        "label": "diagnostic_geometry",
        "reported_distance_m": 28.28,
        "reported_max_error_m": 2.87,
        "reported_sim_s": 88.5,
        "reported_note": "From 20261022_trn/README.md (full CSV).",
    },
    "20261022_trn/trajectory.csv.gz": {
        "label": "geometry_patrol_108m",
        "reported_distance_m": 108.31,
        "reported_rmse_m": 2.38,
        "reported_max_error_m": 4.00,
        "reported_final_error_m": 1.99,
        "reported_filtered_odom_rmse_m": 2.62,
        "reported_filtered_odom_max_m": 3.74,
        "window_from_start_wall": "20261022_trn/test_start_wall.txt",
        "reported_note": "README reports 300 s wall-time slice; top-level metrics.json was overwritten by latest_run.",
    },
    "20261022_trn/latest_run/trajectory.csv": {
        "label": "followup_patrol_99m",
        "reported_distance_m": 99.36089339609245,
        "reported_rmse_m": 4.079396737990828,
        "reported_max_error_m": 6.974439169185872,
        "reported_median_error_m": 3.6111291167209467,
        "reported_final_error_m": 6.657436502887074,
        "reported_filtered_odom_rmse_m": 4.874488344561993,
        "reported_filtered_odom_max_m": 6.918699045841149,
        "reported_note": "latest_run/metrics.json (300 s wall slice); README mislabels filtered odom as 'raw odometry' and cites 1.98 m vs metrics.json 1.9955 m.",
    },
    "20261022_trn/posterior_test/first_attempt/trajectory.csv": {
        "label": "posterior_first_attempt_aborted",
        "reported_note": "Aborted startup check (29.5 s sim, stationary); predates 16:00-16:01 rebuilds.",
    },
}


def reconcile_historical(validation_dir: pathlib.Path | str) -> dict[str, Any]:
    """Recompute full-recording and windowed metrics across all saved CSVs."""
    root = pathlib.Path(validation_dir).resolve()
    results: list[dict[str, Any]] = []

    for rel, meta in REPORTED_BASELINES.items():
        csv_path = root / rel
        if not csv_path.exists():
            results.append({"relative_path": rel, "status": "missing"})
            continue

        gt_sim = load_legacy_csv(csv_path, stream_kind="gt", clock_domain="sim")
        map_sim = load_legacy_csv(csv_path, stream_kind="map", clock_domain="sim")
        # Explicit assumption label when evaluating continuous odom-frame track against map GT
        fodom_sim = load_legacy_csv(
            csv_path,
            stream_kind="filtered_odom",
            clock_domain="sim",
            frame_id="map",
        )
        fodom_sim.provenance["frame_alignment_assumption"] = (
            "Evaluated continuous /odometry/filtered (native frame 'odom') against GT "
            "assuming zero initial map->odom offset (legacy diagnostic comparison only; "
            "NOT raw /terramechanic_odom)."
        )

        # Full recording in sim_s (using receive_time_s explicitly because legacy CSVs lack source stamps)
        full_map = align_and_evaluate(
            gt_sim,
            map_sim,
            time_field="receive_time_s",
            alignment_mode="nearest",
            max_time_diff_s=0.0,
        )
        full_fodom = align_and_evaluate(
            gt_sim,
            fodom_sim,
            time_field="receive_time_s",
            alignment_mode="nearest",
            max_time_diff_s=0.0,
        )

        entry: dict[str, Any] = {
            "relative_path": rel,
            "label": meta["label"],
            "reported": {k: v for k, v in meta.items() if k != "window_from_start_wall"},
            "full_recording_sim": {
                "estimated_map_tf": full_map.to_dict(),
                "filtered_odometry_local_spawn_aligned": full_fodom.to_dict(),
            },
            "windowed_300s_wall": None,
        }

        # Reconstruct 300 s wall-time slice when wall_s + start file are present
        if "window_from_start_wall" in meta:
            start_file = root / meta["window_from_start_wall"]
            if start_file.exists():
                start_w = float(start_file.read_text(encoding="utf-8").strip())
                win = EvalWindow(clock_domain="wall", start_s=start_w, end_s=start_w + 300.0)
                gt_wall = load_legacy_csv(csv_path, stream_kind="gt", clock_domain="wall")
                map_wall = load_legacy_csv(csv_path, stream_kind="map", clock_domain="wall")
                fodom_wall = load_legacy_csv(
                    csv_path,
                    stream_kind="filtered_odom",
                    clock_domain="wall",
                    frame_id="map",
                )
                fodom_wall.provenance["frame_alignment_assumption"] = (
                    "Evaluated continuous /odometry/filtered (native frame 'odom') against GT "
                    "assuming zero initial map->odom offset (legacy diagnostic comparison only; "
                    "NOT raw /terramechanic_odom)."
                )
                entry["windowed_300s_wall"] = {
                    "window_source": str(meta["window_from_start_wall"]),
                    "estimated_map_tf": align_and_evaluate(
                        gt_wall,
                        map_wall,
                        window=win,
                        time_field="receive_time_s",
                        alignment_mode="nearest",
                        max_time_diff_s=0.0,
                    ).to_dict(),
                    "filtered_odometry_local_spawn_aligned": align_and_evaluate(
                        gt_wall,
                        fodom_wall,
                        window=win,
                        time_field="receive_time_s",
                        alignment_mode="nearest",
                        max_time_diff_s=0.0,
                    ).to_dict(),
                }
        elif rel == "20261022_trn/latest_run/trajectory.csv":
            # Check what the unrecovered start_wall offset produced by noting metrics.json span
            mj = json.loads((root / "20261022_trn/latest_run/metrics.json").read_text())
            entry["windowed_300s_wall"] = {
                "status": "cannot_reconstruct_exact_window_start",
                "reason": (
                    "latest_run/ has no saved test_start_wall.txt; metrics.json reports "
                    f"recorded_wall_s={mj['recorded_wall_s']:.3f}s ({mj['ground_truth_distance_m']:.2f} m) "
                    "vs full CSV 311.0 s (100.89 m)."
                ),
            }

        results.append(entry)

    return {
        "validation_root": str(root),
        "measurement_caveats": [
            "All legacy CSVs lack per-message source header timestamps; alignment uses legacy recorder time (receive_time_s).",
            "Legacy CSV column odom_x/odom_y stores /odometry/filtered, NOT raw /terramechanic_odom; labels corrected in this report.",
            "Missing /ground_truth/pose timestamps cannot be inferred retroactively.",
            "Revised persistent-filter full run is missing and cannot be reconstructed.",
        ],
        "recordings": results,
    }
