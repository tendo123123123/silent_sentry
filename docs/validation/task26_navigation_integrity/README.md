# Task 26 — Closed-Loop Navigation Measurement Integrity, Physical Arrival & Simulation Safety Validation

**Starting HEAD:** `fed33feece26dd991523b7fa95f2e9b3b3a115f6`
**Environment:** ROS 2 Jazzy · Gazebo Harmonic · Bullet-Featherstone (100 Hz) · `thar_desert` (persistent headless) · `alpha` · `localization_profile:=task24` · live controller **`bot_navigation::APFController`** (parsed directly from per-run `runtime_params_controller.yaml`)
**Unique regression tests (`ROS_DOMAIN_ID=99`):** **`254 / 254` passed** (`65` unique C++ GTests + `189` unique pytest; `7` CTest wrappers excluded; `0` failed, `0` errors, `0` skipped; `+7` vs Task 25).

---

## Key Verified Breakthroughs

### 1. Independent Task 25 Audit (`17 / 17` Verified — `independent_audit.csv`)
- **All 17 audit items confirmed** (`16 CONFIRMED`, item `#9 CONFIRMED_MISLABELLED`):
  - `A+B`: `11/11` `SUCCEEDED` and `phys_err <= 2.0 m`; `7/11` have settled positions (5 Group A + 2 final Group B).
  - **Group D physical arrival reconstructed (`physical_arrival_results.csv`, triangle inequality `slack = 0.00000 m` on `5/5`!):**
    | Session | Status | `phys_err` | `est_err` | `loc_disc` | `min_phys` | `assoc_dt` | `normal_stop` |
    |---|---|---:|---:|---:|---:|---:|---|
    | `D1_comp_seed42` | `SUCCEEDED` | **`2.6106 m`** | `2.0289 m` | **`4.5224 m`** | **`0.0886 m`** | `0.24 s` | `True` |
    | `D2_comp_seed101` | `SUCCEEDED` | **`0.7307 m`** | `2.0182 m` | `1.4202 m` | `0.7307 m` | `0.18 s` | `True` |
    | `D3_comp_seed2026` | `CANCELED` | **`14.0289 m`** | `6.5261 m` | **`9.5615 m`** | **`1.6347 m`** | `0.02 s` | `False` (`3.37 s`) |
    | `D4_comp_seed7` | `SUCCEEDED` | **`0.8045 m`** | `2.0322 m` | `1.2991 m` | `0.8045 m` | `0.23 s` | `True` |
    | `D5_comp_seed777` | `SUCCEEDED` | **`0.9145 m`** | `2.0067 m` | `2.9210 m` | `0.1793 m` | `0.11 s` | `False` (`3.19 s`) |
  - **D3 overshoot mislabelling corrected:** Projecting onto `start → wp` shows **`GT = (along = +13.88 m, cross = -2.02 m)`**, **`Map = (along = +4.67 m, cross = -4.56 m)`** — **`D3` was primarily LONGITUDINAL overshoot** combined with `9.56 m` localization discrepancy (`min_phys = 1.6347 m < 2.0 m`!).
  - **D5 restored:** `loc_disc_rmse = 1.8888 m` (omitted by Task 25 `loc_plots[:6]`).
  - **All `24 / 24` command-authority violations** occurred strictly inside `fallback_emergency_stop` (`0` during normal operation).
  - **Hardcoding & metadata defects fixed:** Fig 15 executes the **live** `verify_sustained_stop()` function (`task26_report.py`); `runtime_params.json` is parsed directly from `runtime_params_controller.yaml`; `experiment_manifest.json` accurately records both `218c5c9` and `fed33fe`.

### 2. Live Gazebo Root-Cause Proof: The Four Failed Normal Stops (`3.09–3.37 s`)
- **Confirmed root cause (`live_probe/wheel_stop_probe.json`, `n=999` samples, Fig 12):**
  - `velocity_smoother.velocity_timeout = 1.0 s` stops publishing `/cmd_vel` `1.0 s` after zero command.
  - `ackermann_twist_controller.cmd_timeout = 2.0 s` then triggers steering auto-centering (`+0.2616 rad → +0.0024 rad` at `0.5 rad/s`).
  - That knuckle rotation physically **scrubs only the passive front wheels** (`FL = 0.4318 rad/s`, `FR = 0.3298 rad/s`; driven rear wheels stayed **`BL = BR = 0.0000 rad/s`**!) at **`+2.03..+2.61 s` after `stop_pub` = `+3.03..+3.61 s` after turn end** — **enclosing all four Task 25 failures (`E1=3.09 s, C3=3.15 s, D5=3.19 s, D3=3.37 s`)**.

### 3. Exact Rotated Chassis OBB Clearance (`1.40 × 0.80 m`) & Contact Evidence
- `E1_box_inline` (`ABORTED`): circle **`+0.1305 m`**, **exact rotated OBB = `+0.5010 m`** (`obb_overlap = False`), Gazebo contact **`inconclusive_no_gz_contact_topic_published`**.
- `E2_wall_blocked` (`SUCCEEDED`): circle **`-0.2006 m`** (`circ_overlap = True`), **exact rotated OBB = `+0.1712 m`** (`obb_overlap = False`), Gazebo contact **`inconclusive_no_gz_contact_topic_published`**.

### 4. Sensor-Only DEM Statistical Reconciliation (`dem_statistics.csv`)
- `36 / 36` unique replay grids matched (`176` scans, `max_stamp_sep = 0.12 s`):
  - `mean_per_grid_mae = 0.00064 m`, `mean_per_grid_rmse = 0.00075 m`, `median_per_grid_rmse = 0.00040 m`, `rms_of_per_grid_rmse = 0.00116 m`, **`pooled_valid_cell_rmse = 0.00115 m`**, `p95 = 0.00251 m`, `max_abs_diff = 0.01507 m`.
  - **Capture motion classification:** **`stationary`** (`max_odom_disp = 0.0000 m`, `origin = (-10.0, -10.0)`). Moving-robot sensor-only DEM equivalence remains future work.

---

## Answers to the 14 Final Questions

1. **How many Group D actions physically arrived within 1 m and 2 m?** **`3 / 5` ≤ `1.0 m` AND `3 / 5` ≤ `2.0 m`** (`D2: 0.7307 m`, `D4: 0.8045 m`, `D5: 0.9145 m`).
2. **Did D1 return `SUCCEEDED` outside physical tolerance?** **Yes (`CONFIRMED`)** — `phys_err = 2.6106 m` (`loc_disc = 4.5224 m`, `est_err = 2.0289 m`), though it passed `min_phys = 0.0886 m` earlier.
3. **Exact synchronized final errors of D1, D3, D5?** `D1`: `phys=2.6106 m, est=2.0289 m, loc=4.5224 m`; `D3`: `phys=14.0289 m, est=6.5261 m, loc=9.5615 m`; `D5`: `phys=0.9145 m, est=2.0067 m, loc=2.9210 m`.
4. **Is interpreting D3 as "lateral overshoot" supported?** **No (`MISLABELLED`)** — `GT (along=+13.88 m, cross=-2.02 m)` shows predominantly **longitudinal overshoot** with `9.56 m` localization discrepancy.
5. **How many Group D actions achieved `SUCCEEDED` + `phys_err <= 2.0 m` + `normal_stop_verified` simultaneously?** **`2 / 5` (`D2_comp_seed101`, `D4_comp_seed7`)**.
6. **What caused the four late stationary-wheel windows?** `velocity_smoother.velocity_timeout (1.0 s)` → `ackermann_twist_controller.cmd_timeout (2.0 s)` steering auto-center physically scrubbing passive front wheels (`FL=0.4318, FR=0.3298, BL=BR=0.0000 rad/s`) at `t_stop + 3.03..3.61 s`.
7. **Are competing velocity publishers restricted to recorded emergency fallback periods?** **Yes (`CONFIRMED`)** — **`24 / 24`** violation polls occurred strictly inside `fallback_emergency_stop` (`0` during normal operation).
8. **Does the corrected stop verifier reject invalid and future-dated telemetry?** **Yes (`CONFIRMED`)** — `test_task26_integrity.py` (`7/7`) + live Fig 15 execution reject future timestamps, pre-stop NaN, cross-boundary reversals, duplicate timestamps, timestamp mismatches, sparse, disjoint, stale, and missing-wheel streams.
9. **Did E1 or E2 experience actual physical contact?** **Inconclusive** — no Gazebo contact topic is published on `thar_desert`/`alpha`.
10. **Is measured obstacle clearance sufficient to establish collision-free traversal?** **Geometric evidence only (positive OBB separation at `0.25 s` sampling):** `E1 = +0.5010 m`, `E2 = +0.1712 m` (despite conservative circle `-0.2006 m`); direct physics contact verification remains needed.
11. **What does the DEM equivalence experiment establish?** **Stationary** equivalence across `36/36` matched grids (`pooled_cell_rmse = 1.15 mm`, `IoU mean = 0.9997`, `max_odom_disp = 0.0 m`). Moving sensor-only DEM equivalence is not yet established.
12. **Are all published numerical claims automatically derived from actual measurements?** **Yes in Task 26** — live `verify_sustained_stop()` execution (Fig 15), parsed `runtime_params_controller.yaml`, unrounded DEM stats, and CSV-driven metrics (fixing Task 25's hardcoded Fig 08 & constants).
13. **What evidence remains missing for continuous autonomous waypoint sequences?** Multi-leg sequential SBLP runs (`max_waypoints >= 3`), moving sensor-only DEM equivalence, direct Gazebo contact-sensor plugins on obstacles/chassis, and fixing the `cmd_timeout` steering auto-center interaction during idle stops.
14. **Classification of findings:**
    - *Confirmed defects:* Task 25 `cancel_ack_t_s` on `SUCCEEDED` (`D2,D4`), `E1` pre-stop `first_zero_cmd_t_s`, `D3` mislabelled as lateral overshoot, hardcoded Fig 08/constants, `loc_plots[:6]` omitting `D5`, `D1` `SUCCEEDED` at `2.61 m` physical.
    - *Confirmed simulation mechanics:* `cmd_timeout` steering auto-center scrubbing passive front wheels (`3.03–3.61 s`).
    - *Inconclusive / limitations:* direct physics contact on `E1`/`E2`, moving sensor-only DEM equivalence, and multi-leg continuous SBLP patrols.

---

## Key Supporting Files
- [independent_audit.csv](independent_audit.csv) · [physical_arrival_results.csv](physical_arrival_results.csv) · [synchronized_goal_events.csv](synchronized_goal_events.csv) · [localization_discrepancy.csv](localization_discrepancy.csv)
- [stop_forensics.csv](stop_forensics.csv) · [cancellation_timing.csv](cancellation_timing.csv) · [command_authority_results.csv](command_authority_results.csv) · [obstacle_contact_results.csv](obstacle_contact_results.csv) · [dem_statistics.csv](dem_statistics.csv)
- [metrics.json](metrics.json) · [runtime_params.json](runtime_params.json) · [experiment_manifest.json](experiment_manifest.json) · [regression_test_results.json](regression_test_results.json)
- **Reproduce report:** `python3 tools/sim_test_supervisor/task26_report.py`
