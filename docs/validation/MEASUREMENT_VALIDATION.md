# Task 02 — Measurement Integrity and Reproducibility Validation

**Date:** 2026-12-20  
**Scope:** Offline evaluation infrastructure only. No estimator algorithms, navigation behaviour, controller parameters, terrain matching, communications, historical validation evidence, or test assertions were modified. No operational simulation was launched.

---

## 1. Reusable Offline Evaluation Package

Created standalone pure-Python (stdlib-only, zero ROS runtime dependencies) package at [`tools/silent_sentry_eval/`](../../tools/silent_sentry_eval/):

| File | Responsibility |
|---|---|
| `pyproject.toml` | Package & pytest configuration (`silent-sentry-eval` v0.1.0). |
| `silent_sentry_eval/schema.py` | `PoseSample`, `TrajectoryStream`, `EvalWindow`, `EvalReport`, and typed errors (`FrameMismatchError`, `ClockDomainMismatchError`, `ClockResetError`, `OverwriteRefusedError`, `SchemaError`). |
| `silent_sentry_eval/metrics.py` | Explicit stream validation, alignment (`nearest` / `linear_interpolate`), windowing, duplicate/ordering/clock-reset handling, and all 10 required metrics. |
| `silent_sentry_eval/io.py` | Read-only legacy CSV loader (`load_legacy_csv`) and overwrite-refusing JSON writer (`write_report` using mode `'x'`, `make_unique_output_dir`). |
| `silent_sentry_eval/inventory.py` | Read-only SHA-256 inventory generator (`docs/validation/`). |
| `silent_sentry_eval/reconcile.py` | Offline full-recording vs. windowed metric reconciliation across all 8 legacy CSVs. |
| `silent_sentry_eval/__main__.py` | CLI entrypoint (`inventory`, `reconcile`). |
| `tests/test_eval_framework.py` | 12 deterministic synthetic regression tests derived analytically. |

### Documented Assumptions

1. Horizontal position error is 2D Euclidean distance in the declared frame's XY plane.
2. Streams must declare matching `frame_id`, `child_frame_id`, and `clock_domain` (`"sim"` or `"wall"`); `EvalWindow.clock_domain` must also match. Mismatches raise explicit errors.
3. `source_time_s` and `receive_time_s` are stored separately. Alignment defaults to `source_time_s`; legacy CSVs lacking source header stamps require explicit `time_field="receive_time_s"`, automatically emitting warnings.
4. Missing or non-finite values (`None`, `NaN`, `Inf`, blank CSV fields) are stored as `None` and counted in `missing_sample_count` — **never** replaced with `0.0`.
5. Empty/zero-match evaluations return `None` for all error metrics, reference length, and time coverage — **never** `0.0`.
6. Duplicate timestamps default to raising `SchemaError` (`duplicate_policy="error"`); `"keep_first"` and `"keep_last"` resolve deterministically and record `duplicate_timestamp_count`.
7. Out-of-order observations (`dt < 0` with `|dt| <= clock_reset_threshold_s`, default `5.0 s`) are counted in `out_of_order_count` and stably sorted. Larger backward jumps raise `ClockResetError` unless `allow_clock_reset=True`.
8. Linear interpolation never extrapolates beyond reference endpoints and refuses to bridge gaps where `min(t - t0, t1 - t) > max_time_diff_s` or `(t1 - t0) > 2 * max_time_diff_s`.
9. `p95_error_m` and `median_error_m` use linear interpolation between order statistics (`idx = (q / 100) * (n - 1)`, NumPy type-7 convention).
10. Output directories are created uniquely (`<tag>_<UTC>_<uuid8>`) with `mkdir(exist_ok=False)`, and `write_report` uses exclusive open `'x'` to prevent accidental overwrites.

---

## 2. Synthetic Regression Tests (12/12 Passed)

Executed with `PYTHONPATH=tools/silent_sentry_eval python3 -m pytest tools/silent_sentry_eval/tests/ -v` (**12 passed, 0 failed, 0 skipped in 0.11 s**).

| # | Test case | Analytical expected result | Observed result |
|---|---|---|---|
| 1 | Identical trajectories (`x=t`, `t=0..10`) | All errors = `0.0 m`, ref len = `10.0 m`, coverage = `1.0`, valid = `11` | PASS (exact to `1e-12`) |
| 2 | Constant offset `(+3, +4)` (`t=0..5`) | All error stats = `5.0 m`, ref len = `5.0 m`, valid = `6` | PASS (exact to `1e-12`) |
| 3 | Linear drift `e(t)=t` (`t=0..4`) | MAE = `2.0`, med = `2.0`, max = `4.0`, final = `4.0`, RMSE = `√6 ≈ 2.44949`, p95 = `3.8` | PASS (exact to `1e-12`) |
| 4 | Missing observations (`None` x, `None` t) | Valid = `2`, missing = `2` (`1` XY + `1` ts), RMSE = `1.0 m`, no zero substitution | PASS |
| 5 | Duplicate timestamps | `error` raises `SchemaError`; `keep_first` final = `2.0 m`, `keep_last` final = `6.0 m`, `dup_count=1` | PASS |
| 6 | Out-of-order `[0,1,3,2,4]` | `out_of_order_count=1`, sorted cleanly, RMSE = `0.0 m`, warning emitted | PASS |
| 7 | Different rates (1 Hz ref `x=2t`, 2 Hz est `+0.5 y`) | Linear interp RMSE = `0.5 m`; nearest RMSE = `√((5·0.25 + 4·1.25)/9)` | PASS (exact to `1e-12`) |
| 8 | Simulation clock reset (`100→101→0→1`) | Raises `ClockResetError` | PASS |
| 9 | Incompatible frames / clocks | `map` vs `odom`, `base_footprint` vs `base_link`, `sim` vs `wall`, window clock mismatch all raise typed errors | PASS |
| 10 | Empty recordings | `valid=0`; all errors, ref len, and coverage are `None` (not `0.0`) | PASS |
| 11 | Different windows | `[2,4]` on `e(t)=t`: `n=3`, RMSE = `√(29/3)`, len = `2.0 m`, cov = `1.0`; `[0,10]`: `n=5`, cov = `0.4` | PASS (exact to `1e-12`) |
| 12 | Attempted output overwrite | Second `write_report` raises `OverwriteRefusedError`; original file preserved | PASS |

---

## 3. Historical Evidence Inventory (Part 1)

- Generated read-only at: [`reconciliation_20261220/evidence_inventory_20261219T191757Z_85bdb2f2/evidence_inventory.json`](reconciliation_20261220/evidence_inventory_20261219T191757Z_85bdb2f2/evidence_inventory.json).
- Covers **58 pre-existing files** under `docs/validation/` (57 original validation files + `REPRODUCIBILITY_AUDIT.md`) with relative path, size, SHA-256 checksum, experiment ID, status, CSV time range, known provenance, and limitations.
- **Confirmed exact duplicate (preserved, not deleted):**
  - SHA-256 `f82c22bb8a1a...`: `20261022_trn/metrics.json` and `20261022_trn/latest_run/metrics.json`.
- **Suspected overwritten artifact (unconfirmed):**
  - `20261022_trn/localization.png` (no original PNG remains; `summarize.py:27` writes to the same hardcoded path as `metrics.json`).

---

## 4. Historical Metric Reconciliation (Part 5)

- Generated read-only at: [`reconciliation_20261220/reconciliation_20261219T191757Z_12b9fd98/historical_reconciliation.json`](reconciliation_20261220/reconciliation_20261219T191757Z_12b9fd98/historical_reconciliation.json).
- All legacy metrics are explicitly flagged as **asynchronously sampled using recorder time (`receive_time_s`) without per-message header timestamps**, and `odom_x/odom_y` is relabeled accurately as **`filtered_odometry_local`** (`/odometry/filtered`, **not** raw `/terramechanic_odom`).

| Recording | Scope | `n` | GT len (m) | Map RMSE (m) | Map max (m) | Map p95 (m) | Map end (m) | Filtered-odom RMSE (m) | Filtered-odom max (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `20261021_reactive_sblp/validation` | Full CSV (`sim_s`) | 590 | 82.74 | 7.62 | 17.29 | 13.45 | 17.29 | 8.27 | 20.63 |
| `20261021_reactive_sblp/terrain_fixed` | Full CSV (`sim_s`) | 337 | 33.74 | 5.40 | 7.88 | 7.56 | 7.88 | 5.15 | 9.46 |
| `20261021_gui_5min` | Full CSV (`sim_s`) | 619 | 72.38 | 7.15 | 9.24 | 8.80 | 8.80 | 4.83 | 5.76 |
| `20261021_ackermann_arcs` | Full CSV (`sim_s`) | 492 | 78.85 | 10.28 | 21.06 | 19.44 | 18.69 | 7.96 | 16.21 |
| `20261022_trn/diagnostic_geometry` | Full CSV (`sim_s`) | 178 | 28.28 | 1.83 | 2.87 | 2.79 | 2.87 | 1.70 | 2.73 |
| `20261022_trn` (108 m patrol) | Full CSV (`sim_s`) | 663 | 108.32 | 2.29 | 4.00 | 3.84 | 2.30 | 2.52 | 3.74 |
| `20261022_trn` (108 m patrol) | **300 s wall slice** (`test_start_wall.txt`) | **600** | **108.31** | **2.38** | **4.00** | 3.84 | **1.99** | **2.62** | **3.74** |
| `20261022_trn/latest_run` (99 m patrol) | Full CSV (`sim_s`) | 623 | 100.89 | 4.11 | 6.97 | 6.62 | 6.62 | 4.86 | 6.92 |
| `20261022_trn/posterior_test/first_attempt` | Full CSV (`sim_s`, aborted) | 60 | 0.00 | 3.75 | 6.62 | 6.62 | 6.62 | 0.07 | 0.07 |

### Reconciliation Explanations

- **108 m patrol (`20261022_trn/trajectory.csv.gz`):** Exact bit-for-bit match to `20261022_trn/README.md` once sliced by `test_start_wall.txt` (`1792661521.8889287`, +300 s wall time → `n=600`, `108.31 m`, RMSE `2.38 m`, max `4.00 m`, final `1.99 m`, filtered-odom RMSE `2.62 m` / max `3.74 m`). The full 663-row CSV includes ~31 s of extra pre/post-window samples, reducing RMSE to `2.29 m` and changing final error to `2.30 m`.
- **99 m follow-up (`20261022_trn/latest_run/trajectory.csv`):** Full CSV gives `100.89 m`, RMSE `4.11 m`, max `6.97 m`, final `6.62 m`. **Cannot reconstruct exact 300 s wall slice** reported in `latest_run/metrics.json` (`99.36 m`, RMSE `4.08 m`, max `6.97 m`, final `6.66 m`) because `latest_run/` did not save its own `test_start_wall.txt`.
- **Misleading historical labels corrected in new output:** `"raw_odom_error_*"` / `"Raw odometry"` in `summarize.py` actually measured `/odometry/filtered` (evaluated under a spawn-aligned `map` assumption).
- **Unrecoverable measurements:** Revised persistent-filter full run (absent from repo and `/tmp/silent_sentry_trn/`); raw `/terramechanic_odom` during Oct 21–22 runs (never logged by `record.py`); per-message header timestamps (never logged; `/ground_truth/pose` has no header stamp).

---

## 5. `sblp_planner` `colcon test` Discovery Investigation (Part 6)

- **Root cause (verified via `log/latest_test/sblp_planner/command.log`):**
  `colcon test` invoked `/usr/bin/python3 -m unittest -v` (colcon's default for `ament_python` when `--python-testing pytest` is omitted). All 4 test files in `src/2_ugv_fleet_brain/sblp_planner/test/` use standalone `pytest` functions with zero `unittest.TestCase` subclasses, and `setup.py:26` uses deprecated `tests_require=['pytest']`. Result: `unittest` found 0 tests and exited with code `5` (`NO TESTS RAN`).
- **Verification (zero source or test changes):**
  ```bash
  source /opt/ros/jazzy/setup.bash && source install/setup.bash && \
  colcon test --packages-select sblp_planner --python-testing pytest --return-code-on-test-failure
  ```
  Result: **`build/sblp_planner/pytest.xml: 48 tests, 0 errors, 0 failures, 0 skipped`**.
- **Recommended separate config fix (not applied to application code):** pass `--python-testing pytest` in CI/test commands, or add a workspace-level `colcon` `defaults.yaml` setting `test.python-testing: pytest`.

---

## 6. Exact Reproduction Commands

```bash
# 1. Run all 12 synthetic regression tests
PYTHONPATH=tools/silent_sentry_eval python3 -m pytest tools/silent_sentry_eval/tests/ -v

# 2. Regenerate read-only historical evidence inventory (writes new unique dir)
PYTHONPATH=tools/silent_sentry_eval python3 -m silent_sentry_eval inventory \
  --validation-dir docs/validation \
  --output-dir docs/validation/reconciliation_20261220

# 3. Regenerate read-only historical metric reconciliation (writes new unique dir)
PYTHONPATH=tools/silent_sentry_eval python3 -m silent_sentry_eval reconcile \
  --validation-dir docs/validation \
  --output-dir docs/validation/reconciliation_20261220

# 4. Run sblp_planner tests via colcon with pytest runner
source /opt/ros/jazzy/setup.bash && source install/setup.bash && \
colcon test --packages-select sblp_planner --python-testing pytest --return-code-on-test-failure
```

---

## 7. Summary: Verified Facts, Suspected Issues, Unresolved Questions

- **Verified facts:**
  - All 12 synthetic regression tests pass deterministically (exact analytical match).
  - Historical `20261022_trn` 300 s wall-sliced metrics reproduce README values exactly (`n=600`, `108.31 m`, RMSE `2.38 m`, max `4.00 m`, final `1.99 m`).
  - `20261022_trn/metrics.json` and `latest_run/metrics.json` are exact SHA-256 duplicates (`f82c22bb8a1a`).
  - `sblp_planner` `NO TESTS RAN` is caused by `colcon test` invoking `python3 -m unittest -v` instead of `pytest`; `--python-testing pytest` passes all `48` tests cleanly.
  - No historical files under `docs/validation/` were altered; no estimator/navigation/test files were modified.
- **Suspected issues:**
  - `20261022_trn/localization.png` was likely overwritten alongside `metrics.json` by `summarize.py:27`.
  - All legacy trajectories carry unquantified inter-topic skew from asynchronous 2 Hz sampling and latest-TF lookup (`rclpy.time.Time()`).
- **Unresolved questions:**
  - Exact 300 s wall-window start for `20261022_trn/latest_run/metrics.json` cannot be recovered without its missing `test_start_wall.txt`.
  - Revised persistent-filter full run cannot be recovered.
  - Future live runs require an upgraded recorder capturing per-message `header.stamp`, `frame_id`, `/terramechanic_odom`, git SHA, dirty diff, `ros2 param dump`, and SBLP seed (not implemented in Task 02 to keep scope strictly offline).
