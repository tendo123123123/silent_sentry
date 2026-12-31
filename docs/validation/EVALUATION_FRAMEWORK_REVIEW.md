# Task 03 — Independent Verification of Offline Evaluation Framework

**Date:** 2026-12-20  
**Scope:** Critical mathematical review, defect fixes, 12 additional independent synthetic tests, 3× reproducibility check, isolated-venv portability check, and proposed Git staging list for [`tools/silent_sentry_eval/`](../../tools/silent_sentry_eval/). No application runtime code, estimator logic, navigation algorithms, communications, historical validation evidence, or Git staging/commit state were changed. No Gazebo or operational simulation was launched.

---

## 1. Independent Mathematical Review & Definitions

Every module in `tools/silent_sentry_eval/silent_sentry_eval/` (`schema.py`, `metrics.py`, `io.py`, `inventory.py`, `reconcile.py`, `__main__.py`) was reviewed line-by-line:

| Property | Exact mathematical / algorithmic definition |
|---|---|
| **Position error** | $e_i = \sqrt{(x^{\text{est}}_i - x^{\text{ref}}_i)^2 + (y^{\text{est}}_i - y^{\text{ref}}_i)^2}$ in the declared `frame_id` XY plane (2D Euclidean; `z` and `yaw_rad` are preserved in schema but excluded from horizontal error). |
| **Horizontal RMSE** | $\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} e_i^2}$ where $N =$ `valid_sample_count` (matched valid pairs only). Returns `None` if $N=0$. |
| **Mean absolute error (MAE)** | $\text{MAE} = \frac{1}{N}\sum_{i=1}^{N} e_i$. Returns `None` if $N=0$. |
| **Median & p95** | Order statistics sorted ascending; linear interpolation (NumPy type-7 / Hyndman–Fan R-7): `pos = (q/100)*(N-1)`, `s[lo]*(1-frac) + s[hi]*frac`. `median` = `q=50`, `p95` = `q=95`. Returns `None` if $N=0$; `s[0]` if $N=1$. |
| **Max & final error** | `max_error_m` = $\max_i e_i$; `final_error_m` = $e_N$ (at the last **matched estimate** timestamp, not necessarily the last reference timestamp). |
| **Reference trajectory length** | $\sum_{k=1}^{M-1} \sqrt{(x^{\text{ref}}_{k+1}-x^{\text{ref}}_k)^2 + (y^{\text{ref}}_{k+1}-y^{\text{ref}}_k)^2}$ over valid reference points inside the window (`0.0` if $M=1$, `None` if $M=0$). **Gap behavior:** sums straight Euclidean chords across missing intervals; emits warning if `max_reference_gap_s > 2 * max_time_diff_s`. |
| **Time coverage fraction** | `(matched_time_end_s - matched_time_start_s) / expected_span`, clamped to `[0, 1]` (`expected_span` = `window.end_s - window.start_s` if both bounds given, else reference span). For `N=1`: `1.0` if `expected_span == 0`, else `0.0`. **Gap behavior:** measures endpoint span only; emits warning if `max_matched_gap_s > 2 * max_time_diff_s`. |
| **Missing & non-finite values** | `_clean_float()` converts `None`, `NaN`, `+inf`, `-inf` to `None`. Never substituted with `0.0`. Counted in `missing_reference_xy_count`, `missing_estimate_xy_count`, `missing_timestamp_count`, `unmatched_estimate_count`, and summed into `missing_sample_count`. |
| **Empty & single-sample recordings** | Empty (`N=0`): all error metrics, `reference_length_m`, `time_coverage_fraction`, and gap fields are `None`. Single sample (`N=1`): all error metrics equal $e_1$, `reference_length_m = 0.0`, gap fields `None`. |
| **Duplicate timestamps** | Checked after sorting valid timed samples: `duplicate_policy="error"` (default) raises `SchemaError`; `"keep_first"` keeps first in arrival order; `"keep_last"` keeps last; all duplicates counted in `duplicate_timestamp_count`. (If one copy has missing XY, it is dropped as missing before duplicate counting.) |
| **Out-of-order timestamps** | Small backward arrival step `-clock_reset_threshold_s <= dt < 0` (default threshold `5.0 s`) increments `out_of_order_count`, emits a warning, and is stably sorted by timestamp. |
| **Clock reset detection** | Backward jump strictly `dt < -clock_reset_threshold_s` increments `clock_reset_count` and raises `ClockResetError` unless `allow_clock_reset=True` (in which case an epoch-interleaving warning is emitted). |
| **Frame & clock compatibility** | Exact string match required on `frame_id`, `child_frame_id`, and `clock_domain` (`"sim"` \| `"wall"`), plus `window.clock_domain`. No implicit frame transforms or trajectory alignment (no Umeyama/SE(2) fitting). |
| **Evaluation window boundaries** | **Closed interval** `[start_s, end_s]` (`t < start_s` and `t > end_s` excluded; exact boundary samples included). |
| **Source vs. receive timestamps** | Never silently substituted. `align_and_evaluate` defaults to `time_field="source_time_s"`; missing `source_time_s` with valid `receive_time_s` yields `valid_sample_count = 0` unless caller explicitly passes `time_field="receive_time_s"` (which emits a warning). |

---

## 2. Discovered Defects and Fixes

| # | Defect found | Location | Fix applied |
|---|---|---|---|
| 1 | `json.dump()` omitted `allow_nan=False`, allowing non-standard `NaN`/`Infinity` JSON literals if passed raw dicts. | `io.py` (`write_report`) | Added `allow_nan=False` to enforce strict RFC 8259 JSON compliance. |
| 2 | Large internal gaps in reference or matched trajectories were invisible because `reference_length_m` sums chords and `time_coverage_fraction` measures endpoint span only. | `schema.py`, `metrics.py` | Added `max_reference_gap_s` and `max_matched_gap_s` fields to `EvalReport` plus explicit warnings when gaps exceed `2 * max_time_diff_s`. |
| 3 | `allow_clock_reset=True` warning did not flag potential cross-epoch interleaving during sorting. | `metrics.py` | Expanded warning message to warn explicitly about epoch interleaving. |
| 4 | `fodom_wall` in `reconcile.py` omitted the `frame_alignment_assumption` provenance note that `fodom_sim` carried. | `reconcile.py` | Added identical provenance note to `fodom_wall`. |
| 5 | CLI (`__main__.py`) exposed only `inventory`/`reconcile` with no generic `eval` command or console script entrypoint for standalone portability outside the repo. | `io.py`, `__main__.py`, `pyproject.toml` | Added `load_stream_json()`, `eval` CLI subcommand, `[project.scripts]` (`silent-sentry-eval`), and `[tool.setuptools.packages.find]`. |

*(Existing assertions in tests 01–12 were preserved unchanged.)*

---

## 3. Synthetic Regression Tests (24/24 Passed)

Executed with `PYTHONPATH=tools/silent_sentry_eval python3 -m pytest tools/silent_sentry_eval/tests/ -v` (**24 passed, 0 failed, 0 skipped in 0.23 s**).

- **Tests 01–12 (Task 02):** All retained verbatim and passing.
- **Tests 13–24 (Task 03, independent analytical expectations):**

| # | Test | Analytical expected result | Observed |
|---|---|---|---|
| 13 | Nonuniform sampling (`t=[0, 0.2, 1.5, 4.0]`, `e=[0,1,2,3]`) | `RMSE=√3.5`, `MAE=1.5`, `med=1.5`, `p95=2.85`, `len=8.0 m`, `max_gap=2.5 s` | PASS |
| 14 | Single valid observation (`(1,2)` vs `(4,6)`) | All error stats `5.0 m`, `len=0.0`, gaps `None`, `cov=1.0` (zero span) / `0.0` (`[0,10]`) | PASS |
| 15 | All observations missing | `valid=0`, `missing=6` (`3` ref + `3` est), metrics strictly `None` | PASS |
| 16 | `NaN`, `+inf`, `-inf` + strict JSON | Non-finite converted to `None` (`valid=1`, `missing=4`); raw `NaN`/`inf` rejected by `write_report` (`ValueError`) | PASS |
| 17 | Large 9 s gap (`t=[0,1,10,11]`, est adds `t=5`) | `valid=4`, `unmatched=1`, chord `len=11.0 m`, `max_ref_gap=max_matched_gap=9.0 s`, gap warnings emitted | PASS |
| 18 | Exact window boundaries `[1.0, 3.0]` | Includes `1.0` and `3.0`, excludes `0.999` and `3.001`; `n=3`, `RMSE=2.0 m` | PASS |
| 19 | Conflicting duplicate timestamps (`t=2.0`) | `error` raises `SchemaError`; `keep_first=5.0 m`, `keep_last=10.0 m`, `dup_count=1` | PASS |
| 20 | Repeated evaluation (3×) | All three report dicts strictly equal | PASS |
| 21 | Different valid sample populations | `est_a`: `n=5`, `RMSE=√(4/5)`; `est_b`: `n=3`, `missing=2`, `RMSE=√(8/3)` | PASS |
| 22 | Analytical percentiles (`percentile_linear`) | `[]→None`, `[42]→42`, `[10,20] q25→12.5 q95→19.5`, `0..20 q0/50/95/100→0/10/19/20` | PASS |
| 23 | Missing reference observations | `missing_ref_xy=1`; wide gap (`max_diff=0.25`) leaves `t=1` unmatched (`n=2`); `max_diff=1.0` bridges (`n=3`, verified limitation) | PASS |
| 24 | Incompatible `child_frame_id` & no source-time fallback | `base_footprint` vs `lidar_link` raises `FrameMismatchError`; `source_time_s=None` with valid `receive_time_s` gives `valid=0`, `missing_ts=2` | PASS |

*(Test authoring note: `test_17` initially appended `t=5.0` after `t=11.0`, which correctly triggered `ClockResetError`; `test_17` input was ordered chronologically `[0, 1, 5, 10, 11]` to test a gap rather than a reset. No assertion was weakened.)*

---

## 4. Reproducibility & Portability Verification (Parts 3 & 4)

Verified inside a clean isolated virtual environment (`env -i PATH="/usr/bin:/bin" HOME="$HOME"`) from a temporary working directory **outside the repository**:

- **Installed packages in venv (local):** `pip 24.0`, `silent-sentry-eval 0.1.0` only (no ROS, Gazebo, or application packages).
- **Zero ROS/Gazebo imports:** `ros/gz modules loaded: []` (checked prefixes `rcl`, `gz.`, `gz_`, `ros`, `nav_msgs`, `geometry_msgs`, `tf2`).
- **3× identical CLI evaluations (`silent-sentry-eval eval`):**
  - Output dirs (all unique):
    - `repro_run_20261219T204822Z_278936d6/eval_report.json` (`sha256=ca024355fa720882`)
    - `repro_run_20261219T204822Z_5d3ad068/eval_report.json` (`sha256=ca024355fa720882`)
    - `repro_run_20261219T204822Z_a257ab16/eval_report.json` (`sha256=ca024355fa720882`)
  - **Byte-identical** across all 3 runs and **strict RFC 8259 compliant** (parsed with `parse_constant` rejecting `NaN`/`Infinity`).
  - Analytical check (`e(t)=t`, `t=0..4`): `RMSE=2.449489742783`, `MAE=2.0`, `MED=2.0`, `P95=3.8`, `MAX=4.0`, `END=4.0`, `VALID=5`.
  - **Metadata differences:** Only the unique output directory timestamp/UUID suffix differed; the report payload itself contains no nondeterministic wall timestamp or run UUID, keeping report hashes identical.
  - **Overwrite refusal:** Calling `write_report()` on an existing output raised `OverwriteRefusedError`.
  - **Input integrity:** `ref.json` (`e73b761b...`) and `est.json` (`21e80dad...`) SHA-256 checksums were identical before and after all 3 runs.

### Exact installation & execution commands

```bash
python3 -m venv /tmp/ss_eval_venv
/tmp/ss_eval_venv/bin/pip install --no-cache-dir ./tools/silent_sentry_eval
/tmp/ss_eval_venv/bin/silent-sentry-eval eval \
  --reference /path/to/ref.json \
  --estimate /path/to/est.json \
  --output-dir /path/to/outputs \
  --run-tag my_eval
```

*(Note: Running `pip install` against the source tree created `tools/silent_sentry_eval/silent_sentry_eval.egg-info/`; removed after verification. Consider adding `*.egg-info/` to `.gitignore`.)*

---

## 5. Remaining Limitations

1. **Missing-reference interpolation bridging:** When `max_time_diff_s` is large enough that `(t1 - t0) <= 2 * max_time_diff_s`, linear interpolation bridges over an explicit missing (`None`) reference sample between `t0` and `t1` (verified in Test 23).
2. **Threshold-sensitive reset vs. out-of-order boundary:** A backward timestamp jump of exactly `-clock_reset_threshold_s` is treated as out-of-order rather than a clock reset (`dt < -threshold`).
3. **2D XY only:** Vertical (`z`) and heading (`yaw_rad`) errors are not yet aggregated into `EvalReport`.
4. **No live ROS 2 recorder in scope:** Future simulation runs still need a synchronized recorder saving per-message `header.stamp`, `frame_id`, `/terramechanic_odom`, git SHA, dirty diff, `ros2 param dump`, and SBLP seed.

---

## 6. Proposed Git Staging List (NOT Staged / NOT Committed)

Per Part 5, **no `git add`, `git commit`, or `git push` was run**.

### Recommended to stage
```text
tools/silent_sentry_eval/pyproject.toml
tools/silent_sentry_eval/silent_sentry_eval/__init__.py
tools/silent_sentry_eval/silent_sentry_eval/__main__.py
tools/silent_sentry_eval/silent_sentry_eval/inventory.py
tools/silent_sentry_eval/silent_sentry_eval/io.py
tools/silent_sentry_eval/silent_sentry_eval/metrics.py
tools/silent_sentry_eval/silent_sentry_eval/reconcile.py
tools/silent_sentry_eval/silent_sentry_eval/schema.py
tools/silent_sentry_eval/tests/test_eval_framework.py
docs/validation/REPRODUCIBILITY_AUDIT.md
docs/validation/MEASUREMENT_VALIDATION.md
docs/validation/EVALUATION_FRAMEWORK_REVIEW.md
docs/validation/reconciliation_20261220/evidence_inventory_20261219T191757Z_85bdb2f2/evidence_inventory.json
docs/validation/reconciliation_20261220/reconciliation_20261219T191757Z_12b9fd98/historical_reconciliation.json
```

### Excluded (do NOT stage)
- `src/2_ugv_fleet_brain/bot_description/config/gz.rviz` (existing user modification)
- `build/`, `install/`, `log/`, `.venv/`, `**__pycache__/`, `.pytest_cache/`, `*.egg-info/`
- `docs/validation/20261021_*` and `docs/validation/20261022_trn/` (57 historical validation files)
- `localization_dataset_20260611_181521/`, `localization_dataset_20260701_223342/`, `localization_dataset_20260702_192953/` (large MCAP bags)
- `AGENTS.md`, `frames_2026-09-19_11.54.55.*`, `skills-lock.json` (unrelated untracked files)
- `docs/PROJECT_CONTEXT.md` and `antigravity_repository_status_and_audit_handoff.md` (already gitignored in `.gitignore:43-44`)
