# Silent Sentry Research Tooling (`tools/`)

Standalone measurement infrastructure, isolated from `src/` ROS 2 packages.

## Packages

| Package | Version | Purpose | Runtime deps |
|---|---|---|---|
| `silent_sentry_eval/` | `0.1.0` (frozen) | Offline trajectory evaluation, SHA-256 evidence inventory, legacy metric reconciliation. | Python ≥ 3.10 stdlib only (no ROS/Gazebo). |
| `silent_sentry_recorder/` | `0.1.0` | Async per-message ROS 2 JSONL recorder, manifest writer, export adapter to `silent_sentry_eval`, synthetic publishers. | Python ≥ 3.10 + ROS 2 Jazzy (`rclpy`, `geometry_msgs`, `nav_msgs`, `std_msgs`, `rosgraph_msgs`). |

Test dependency: `pytest`.

## Install

```bash
# Offline evaluator (isolated venv, no ROS needed)
python3 -m venv .venv_eval
.venv_eval/bin/pip install --no-cache-dir ./tools/silent_sentry_eval

# ROS 2 recorder (requires sourced Jazzy overlay; use --no-build-isolation if offline)
source /opt/ros/jazzy/setup.bash
pip install --no-deps --no-build-isolation ./tools/silent_sentry_recorder
```

Or run directly from repo root with `PYTHONPATH`.

## CLI Examples

```bash
# Evaluate two explicit JSON trajectory streams
PYTHONPATH=tools/silent_sentry_eval python3 -m silent_sentry_eval eval \
  --reference /path/to/ref.json --estimate /path/to/est.json \
  --output-dir /path/to/out --run-tag exp_a

# Read-only historical inventory / reconciliation
PYTHONPATH=tools/silent_sentry_eval python3 -m silent_sentry_eval inventory \
  --validation-dir docs/validation --output-dir /path/to/out
PYTHONPATH=tools/silent_sentry_eval python3 -m silent_sentry_eval reconcile \
  --validation-dir docs/validation --output-dir /path/to/out

# Record ROS 2 topics asynchronously (strict RFC 8259 JSONL + manifest.json)
source /opt/ros/jazzy/setup.bash
PYTHONPATH="tools/silent_sentry_recorder:$PYTHONPATH" \
  python3 -m silent_sentry_recorder record \
    --output-dir /path/to/recordings --run-tag run1 --use-sim-time \
    --topic /ground_truth/pose:geometry_msgs/Pose \
    --topic /odometry/filtered:nav_msgs/Odometry

# Export one recorded topic to silent_sentry_eval JSON format
PYTHONPATH="tools/silent_sentry_recorder:$PYTHONPATH" \
  python3 -m silent_sentry_recorder export \
    --recording-dir /path/to/recordings/<recording_id> \
    --topic /odometry/filtered \
    --output /path/to/exports/filtered_odom.json
```

## Recorder → Evaluator Workflow

1. `silent_sentry_recorder record` writes `<output_dir>/<run_tag>_<UTC>_<id>/{observations.jsonl,manifest.json}`. Refuses existing dirs (`RecordingExistsError`).
2. `silent_sentry_recorder export` converts one pose topic (`PoseStamped`, `Pose`, or `Odometry`) to `silent_sentry_eval` JSON, keeping `null` missing values, timestamps, frames, clock domain, and provenance. Refuses overwrites.
3. `silent_sentry_eval eval` compares two exported streams in the same `frame_id`, `child_frame_id`, and `clock_domain`. Refuses overwrites.

## Input / Output Formats

- **Recorder JSONL (`observations.jsonl`):** One object per received message with `recorder_seq`, `topic`, `msg_type`, `source_time_s`, `ros_receive_time_s`, `ros_clock_domain`, `monotonic_receive_time_s`, `frame_id`, `child_frame_id`, `timestamp_provenance`, `is_missing_data`, `missing_fields`, `values`.
- **Recorder manifest (`manifest.json`):** `recording_id`, UTC start/end, git revision/dirty status, config, ROS distro, Python/OS info, clock config, per-topic counts and first/last timestamps, `shutdown_status` (`clean`/`interrupted`/`error`), SHA-256 checksums.
- **Evaluator JSON stream:** `name`, `frame_id`, `child_frame_id`, `clock_domain` (`sim`|`wall`), `provenance`, `samples[]` (`source_time_s`, `receive_time_s`, `x`, `y`, `z`, `yaw_rad`, `frame_id`, `child_frame_id`).
- **Evaluator report (`eval_report.json`):** Horizontal XY RMSE, MAE, median, max, p95 (linear R-7), final error, reference length, valid/missing counts, endpoint span coverage, `max_reference_gap_s`, `max_matched_gap_s`, warnings, provenance.
- Strict RFC 8259 JSON (`allow_nan=False`); non-finite values serialize as `null`, never `0.0`.

## Timestamp Semantics

- `source_time_s`: message `header.stamp` (`header_stamp` / `header_stamp_zero`) or `rosgraph_msgs/Clock` (`clock_msg`); `null` (`unstamped_message`) for `Pose` and `Float64`.
- `ros_receive_time_s`: recorder ROS clock at callback (`sim` when `--use-sim-time`, else `wall`).
- `monotonic_receive_time_s`: OS monotonic clock at callback (immune to paused/reset sim clocks).
- Evaluator aligns on `source_time_s` by default; never silently falls back to `receive_time_s`.

## Measurement Limitations

- Recorder supports 5 message types only (`PoseStamped`, `Pose`, `Odometry`, `Float64`, `Clock`); no `TF`, `LocalDEM`, `PointCloud2`, or `ros2 param dump` capture yet.
- Evaluator computes 2D XY error only (not `z` or `yaw_rad`).
- `reference_length_m` sums chords across gaps; `time_coverage_fraction` measures endpoint span only (gap warnings emitted when `gap > 2 * max_time_diff_s`).
- With large `max_time_diff_s`, linear interpolation can bridge an explicit missing reference point inside `(t0, t1)`.
- Zero-loss benchmark (`500/500 @ 100 Hz`) covers one reliable localhost `PoseStamped` topic only.

## Synthetic Tests

```bash
./tools/run_tests.sh
```

Runs 24 offline evaluator tests + 13 synthetic ROS 2 recorder tests (isolated `ROS_DOMAIN_ID`s 97–100, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`).
