# Task 04 — Generic ROS 2 Scientific Data Recorder Validation

**Date:** 2026-12-20  
**Scope:** Standalone ROS 2 scientific recorder, synthetic ROS 2 publishers, export adapter for frozen `silent_sentry_eval` v0.1.0, and load benchmark. No application nodes, estimator math, navigation, communications, terrain matching, historical evidence, or `tools/silent_sentry_eval/` files were modified. No operational simulation was launched and no Git commits/staging were executed.

---

## 1. Part 1 — Preserving Completed Evaluation Work & Portability Check

### Portability finding on generated reconciliation JSON artifacts (verified)

Both generated JSON artifacts under `docs/validation/reconciliation_20261220/` contain **machine-specific absolute paths**:
- `evidence_inventory_20261219T191757Z_85bdb2f2/evidence_inventory.json:2`: `"validation_root": "/home/sailesh/silent_sentry/docs/validation"`
- `reconciliation_20261219T191757Z_12b9fd98/historical_reconciliation.json:2` and repeated `"source_path"` fields: `"/home/sailesh/silent_sentry/docs/validation/..."`

**Recommendation:** Exclude those two generated JSON files from staging until regenerated with relative paths. Keep `tools/silent_sentry_eval/` frozen at v0.1.0.

### Proposed explicit staging command (NOT executed)

```bash
git add \
  tools/silent_sentry_eval/pyproject.toml \
  tools/silent_sentry_eval/silent_sentry_eval/__init__.py \
  tools/silent_sentry_eval/silent_sentry_eval/__main__.py \
  tools/silent_sentry_eval/silent_sentry_eval/inventory.py \
  tools/silent_sentry_eval/silent_sentry_eval/io.py \
  tools/silent_sentry_eval/silent_sentry_eval/metrics.py \
  tools/silent_sentry_eval/silent_sentry_eval/reconcile.py \
  tools/silent_sentry_eval/silent_sentry_eval/schema.py \
  tools/silent_sentry_eval/tests/test_eval_framework.py \
  docs/validation/REPRODUCIBILITY_AUDIT.md \
  docs/validation/MEASUREMENT_VALIDATION.md \
  docs/validation/EVALUATION_FRAMEWORK_REVIEW.md
```

*(Optionally stage `tools/silent_sentry_recorder/` and `docs/validation/RECORDER_VALIDATION.md` in a separate commit after review. Keep `gz.rviz`, `docs/validation/2026102*`, `localization_dataset_*`, `reconciliation_20261220/`, `AGENTS.md`, `frames_2026-09-19_11.54.55.*`, and `skills-lock.json` excluded.)*

---

## 2. Recorder Architecture (`tools/silent_sentry_recorder/`)

Completely separated from `tools/silent_sentry_eval/` (frozen v0.1.0) and `src/` (17 ROS 2 packages):

| File | Responsibility |
|---|---|
| `pyproject.toml` | Standalone package metadata (`silent-sentry-recorder` v0.1.0, `silent-sentry-recorder` CLI entrypoint). |
| `silent_sentry_recorder/recorder.py` | Asynchronous per-message ROS 2 recorder writing strict RFC 8259 JSONL (`observations.jsonl`, `allow_nan=False`) + `manifest.json` with SHA-256 checksums, overwrite refusal (`mkdir(exist_ok=False)` + `open(..., 'x')`), and clean/interrupted shutdown handling. |
| `silent_sentry_recorder/export.py` | Read-only export adapter converting one recorded pose topic into frozen `silent_sentry_eval` v0.1.0 JSON format while preserving timestamps, frame IDs, clock domain, `null` missing values, and provenance. |
| `silent_sentry_recorder/synthetic_pubs.py` | Independent synthetic ROS 2 publisher CLI covering all 12 test scenarios + export pair + load benchmark. |
| `silent_sentry_recorder/__main__.py` | CLI (`record`, `export`). |
| `tests/test_recorder_synthetic.py` | 13 end-to-end tests using independent publisher subprocesses on isolated `ROS_DOMAIN_ID`s (97–100) with `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`. |

### Supported message types

- `geometry_msgs/PoseStamped` (stamped; `header.frame_id`)
- `geometry_msgs/Pose` (unstamped → `source_time_s: null`, `timestamp_provenance: "unstamped_message"`)
- `nav_msgs/Odometry` (stamped; `header.frame_id`, `child_frame_id`)
- `std_msgs/Float64` (unstamped → `source_time_s: null`, `timestamp_provenance: "unstamped_message"`)
- `rosgraph_msgs/Clock` (`source_time_s` = `clock`, `timestamp_provenance: "clock_msg"`)

Every message is written individually on arrival with `recorder_seq`, `topic`, `msg_type`, `source_time_s`, `ros_receive_time_s`, `ros_clock_domain`, `monotonic_receive_time_s`, `frame_id`, `child_frame_id`, `timestamp_provenance`, `is_missing_data`, `missing_fields`, and `values`. Non-finite floats (`NaN`, `+Inf`, `-Inf`) become JSON `null` and are listed in `missing_fields`.

---

## 3. Synthetic Timestamp Experiments & Export Verification (13/13 Passed)

Executed via:
```bash
source /opt/ros/jazzy/setup.bash && \
PYTHONPATH="tools/silent_sentry_recorder:tools/silent_sentry_eval:$PYTHONPATH" \
python3 -m pytest tools/silent_sentry_recorder/tests/ -v
```
Result: **13 passed, 0 failed, 0 skipped in 28.23 s**.

| # | Scenario | Independent check | Result |
|---|---|---|---|
| 1 | Uniform publication (20 Hz, 20 msgs) | Exact count `20`, contiguous `recorder_seq 0..19`, `clean` shutdown, valid SHA-256 | PASS |
| 2 | Multi-rate async (`20 Hz` PoseStamped, `10 Hz` Odometry, `5 Hz` Float64) | Counts `20 / 10 / 5`, `35` individual async rows (no synthetic merging) | PASS |
| 3 | Artificial delivery delays (`0.02..0.25 s`) | Source `dt=0.1 s` intact; `max(monotonic_dt) > 0.18 s` preserved | PASS |
| 4 | Paused sim clock (`use_sim_time=true`, `/clock=12.5 s`) | `clock_domain="sim"`, `ros_receive_time_s==12.5` for all 6 msgs, monotonic time strictly advances | PASS |
| 5 | Simulation clock reset (`100→100.5→101→0→0.5→1.0`) | All 6 msgs preserved across reset without drop/crash | PASS |
| 6 | Unstamped messages (`Pose`, `Float64`) | `source_time_s=null`, `timestamp_provenance="unstamped_message"`, `unstamped_count=5` each | PASS |
| 7 | Duplicate source timestamps (`t=5.0` ×3) | All 3 distinct `x=[1,2,3]` recorded with separate `recorder_seq` | PASS |
| 8 | Out-of-order source timestamps (`[1,2,4,3,5]`) | Preserved in arrival order (`recorder_seq 0..4`) without reordering | PASS |
| 9 | Missing/`NaN`/`+Inf`/`-Inf` observations | Converted to `null`, `is_missing_data=true`, `missing_data_count=3`, strict RFC 8259 JSON | PASS |
| 10 | Graceful interruption (`SIGINT`) | Exit code `0`, `shutdown_status="interrupted"`, `interrupt_signal="SIGINT"`, manifest + SHA-256 written | PASS |
| 11 | Unexpected publisher termination (`SIGKILL`) | Recorder survived, exited `clean` on idle timeout with all msgs received prior to kill | PASS |
| 12 | Existing directory collision | Raises `RecordingExistsError`; sentinel file untouched | PASS |
| 13 | Export → frozen `silent_sentry_eval` v0.1.0 | Synthetic linear drift `e(t)=t` (`t=0..4`): `RMSE=√6`, `MAE=2.0`, `median=2.0`, `p95=3.8`, `max=4.0`, `final=4.0`, `valid=5` (exact to `1e-12`), provenance preserved | PASS |

### Defects caught & fixed during verification

1. **Real recorder defect (`recorder.py`, Test 10):** `rclpy.init()` installs its own C-level `SIGINT` handler *after* early `signal.signal()` calls, raising `ExternalShutdownException` instead of executing clean interrupted manifest finalization. Fixed by registering `SIGINT`/`SIGTERM` handlers **after** `rclpy.init()` and catching `ExternalShutdownException` cleanly as `shutdown_status="interrupted"`.
2. **Test timing race (`test_recorder_synthetic.py`, Test 11):** Fixed `time.sleep(0.8)` fired `SIGKILL` before DDS discovery finished in one run (`0` messages). Replaced with deterministic polling waiting for `>= 3` recorded lines before sending `SIGINT`/`SIGKILL`.

*(Note: Initial pytest run omitted `:$PYTHONPATH` when invoking `pytest`, stripping Jazzy `site-packages`; rerunning with `:$PYTHONPATH` resolved imports immediately.)*

---

## 4. Synthetic Load & Resource Report (Part 6)

**Test conditions:** Isolated `ROS_DOMAIN_ID=101`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, single reliable `geometry_msgs/PoseStamped` topic (`/synth/load`), **500 messages published at 100 Hz** (5.0 s nominal), recorder `duration_s=10.0`, `idle_timeout_s=0.8`, wall clock mode.

| Metric | Measured value |
|---|---:|
| Known messages published (publisher-side) | **500** |
| Messages received & written | **500** |
| Observed recording loss | **0** |
| Total wall elapsed (incl. startup + 0.8 s idle) | `7.164 s` |
| Recorder CPU time (user / sys / total) | `1.305 s` / `0.139 s` / `1.444 s` |
| Recorder CPU (% of wall, single core) | `20.15%` |
| Peak RSS (`ru_maxrss`) | `63,360 KiB` (`61.88 MiB`) |
| `observations.jsonl` size | `250,259 B` (`500.5 B/msg`) |
| Total recording dir size (incl. `manifest.json`) | `252,318 B` |
| Mean source `dt` vs. mean monotonic receive `dt` | `10.000 ms` vs. `9.999 ms` |
| Inter-arrival discrepancy `|mono_dt - src_dt|` (mean / max) | `0.054 ms` / `1.409 ms` |

> **Scope caveat:** Zero message loss was measured for **this single 100 Hz `PoseStamped` topic over localhost reliable DDS**. Do not extrapolate zero-loss behavior to `best_effort` QoS, high-bandwidth `PointCloud2`, or heavily loaded multi-node simulations without independent publisher-side counters.

---

## 5. Example Recording Manifest (from 100 Hz benchmark)

```json
{
  "recording_id": "perf_100hz_20261219T211643Z_9ff6d8c7",
  "utc_start": "2026-12-19T21:16:43.163214+00:00",
  "utc_end": "2026-12-19T21:16:49.744289+00:00",
  "git": {
    "revision": "0b56a252917ec362b87350344404335567a928db",
    "dirty": true,
    "status_short": [
      "M src/2_ugv_fleet_brain/bot_description/config/gz.rviz",
      "?? AGENTS.md",
      "?? docs/validation/",
      "?? frames_2026-09-19_11.54.55.gv",
      "?? frames_2026-09-19_11.54.55.pdf",
      "?? localization_dataset_20260611_181521/",
      "?? localization_dataset_20260701_223342/",
      "?? localization_dataset_20260702_192953/",
      "?? skills-lock.json",
      "?? tools/"
    ]
  },
  "recorder_config": {
    "node_name": "silent_sentry_recorder",
    "use_sim_time": false,
    "duration_s": 10.0,
    "idle_timeout_s": 0.8,
    "qos_reliability": "reliable",
    "topics": [
      {
        "topic": "/synth/load",
        "msg_type": "geometry_msgs/PoseStamped",
        "qos_depth": 100
      }
    ]
  },
  "ros_distro": "jazzy",
  "python_version": "3.12.3",
  "os_info": {
    "platform": "Linux-6.8.0-155-generic-x86_64-with-glibc2.39",
    "system": "Linux",
    "release": "6.8.0-155-generic",
    "machine": "x86_64"
  },
  "clock_config": {
    "use_sim_time": false,
    "clock_domain": "wall"
  },
  "per_topic_stats": {
    "/synth/load": {
      "msg_type": "geometry_msgs/PoseStamped",
      "count": 500,
      "first_source_time_s": 1000.0,
      "last_source_time_s": 1004.99,
      "first_ros_receive_time_s": 1797715003.9290159,
      "last_ros_receive_time_s": 1797715008.9186285,
      "first_monotonic_receive_time_s": 370980.479998301,
      "last_monotonic_receive_time_s": 370985.469624345,
      "missing_data_count": 0,
      "unstamped_count": 0
    }
  },
  "total_messages_received": 500,
  "shutdown_status": "clean",
  "interrupt_signal": null,
  "error": null,
  "files": {
    "observations.jsonl": {
      "size_bytes": 250259,
      "sha256": "5214e217fa9d92a289365c6e577ada3fcc24f0d2d08b77837445467f7a2bd832"
    }
  }
}
```

---

## 6. Exact Reproduction Commands

```bash
# Run all 13 synthetic ROS 2 recorder + export tests
source /opt/ros/jazzy/setup.bash
PYTHONPATH="tools/silent_sentry_recorder:tools/silent_sentry_eval:$PYTHONPATH" \
  python3 -m pytest tools/silent_sentry_recorder/tests/ -v

# Example standalone record + export CLI usage (synthetic/operational topics)
PYTHONPATH="tools/silent_sentry_recorder:$PYTHONPATH" \
  python3 -m silent_sentry_recorder record \
    --output-dir /tmp/my_recordings --run-tag demo --use-sim-time \
    --topic /ground_truth/pose:geometry_msgs/Pose \
    --topic /odometry/filtered:nav_msgs/Odometry

PYTHONPATH="tools/silent_sentry_recorder:$PYTHONPATH" \
  python3 -m silent_sentry_recorder export \
    --recording-dir /tmp/my_recordings/<recording_id> \
    --topic /odometry/filtered \
    --output /tmp/my_exports/filtered_odom.json
```

---

## 7. Verified Results, Defects & Unresolved Issues

- **Verified:** All 13 synthetic ROS 2 tests pass; exported data integrates cleanly with frozen `silent_sentry_eval` v0.1.0 with exact analytical agreement (`RMSE=√6`); 100 Hz synthetic load captured `500/500` messages with `0` loss and strict RFC 8259 JSON; `manifest.json` contains zero machine-specific paths; `tools/silent_sentry_eval/` untouched; no application code or historical evidence modified.
- **Defects fixed:** `rclpy.init()` `SIGINT` handler overwrite (`ExternalShutdownException` caught + signal registration reordered); Test 11 startup discovery race.
- **Unresolved issues / next phase:**
  - High-rate / `best_effort` / `PointCloud2` / `LocalDEM` / `TF` message types are not yet supported in `silent_sentry_recorder` (currently supports the 5 requested scalar/pose/clock types only).
  - Real `map → base_footprint` TF lookup capture and `ros2 param dump` snapshot are not yet integrated for full operational simulation runs.
  - Reconciliation JSON artifacts under `docs/validation/reconciliation_20261220/` still contain `/home/sailesh/...` absolute paths (excluded from proposed staging command).

*Stopped after synthetic verification per Task 04 scope.*
