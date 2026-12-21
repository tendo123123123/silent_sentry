# Task 22 — Rolling DEM Geometry, Measurement Provenance, Matching Reliability & Stop Verification

**Frozen candidate commits:** `1a3a234` (P0/P5/launch) · `c21e062` (P1/P2/P4/P6) · `33fa14e` (O(1) bitset P2)
**Environment:** ROS 2 Jazzy · Gazebo Harmonic · Bullet-Featherstone (100 Hz) · `thar_desert` · `alpha` · headless
**Test suite:** **`218 / 218` unique tests passing** (`+21` over Task 21 baseline `197`), `0` failures/errors/skipped (`ROS_DOMAIN_ID=99`).

## Key Results Summary (11 Clean Live Gazebo Runs — `11/11` `verified_stopped` wheel+chassis, `bad: {}`)

| Run | Status | Sim (s) | Path / Disp (m) | Map RMSE (m) | Filt SE(2) (m) | vs Filt | Acc | QRes | Amb | Max `min_res` (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T22_stat_level_60s` | `completed` | 60.0 | 0.0 / 0.0 | 0.1446 | 0.0000 | — | 0 | 0 | 0 | — |
| `T22_dev_E_mixed_600s` | `completed` | 600.0 | 101.9 / 6.0 | 0.5852 | 0.3658 | +60.0% | 180 | **0** | **0** | **0.0341** |
| `T22_dev_off_E_600s` (`trn=false`) | `completed` | 600.0 | 101.9 / 6.0 | 0.4742 | 0.3549 | +33.6% | 180 | **0** | **0** | **0.0341** |
| `T22_dev_ho_ne_420s` | **`completed`** | 420.0 | 131.9 | **1.0612** | 1.6898 | **-37.2%** | 154 | **0** | 69 | **0.0769** |
| `T22_dev_ho_n2_360s` | `immobilized` | 302.9 | 97.0 | **1.3623** | 2.2614 | **-39.8%** | 86 | **0** | 76 | **0.1141** |
| `T22_dev_fresh_sw_420s` | `oscillating_no_progress` | 211.9 | 67.3 | 2.0264 | 1.9494 | +4.0% | 18 | **0** | 93 | **0.1023** |
| `T22_dev_ext_nw_480s` | **`completed`** | 480.0 | 149.2 | **1.1188** | 2.9646 | **-62.3%** | 212 | 37 | 24 | 0.1504 |
| `T22_rep_ext_nw_480s` | **`completed`** | 480.0 | 149.4 | **1.0885** | 2.6350 | **-58.7%** | 206 | 34 | 28 | 0.1589 |
| `T22_unseen_n_arc_420s` | **`completed`** | 420.0 | 129.8 / 34.4 | **1.1622** | 1.8318 | **-36.6%** | 121 | **0** | 86 | **0.0912** |
| `T22_unseen_nw_serp_480s` | `oscillating_no_progress` | 370.4 | 120.9 / 37.4 | **1.2819** | 2.2274 | **-42.4%** | 125 | **0** | 90 | **0.1056** |
| `T22_unseen_ne_long_540s` | `immobilized` | 330.5 | 107.0 / **88.0** | **1.1898** | 3.7468 | **-68.2%** | 161 | 14 | 17 | 0.1836 |

**Task 21 → Task 22 Headline Improvements (no TRN gates loosened):**
- `ho_ne`: `1.3010 → 1.0612 m` (**`-18.4%`**; `-76.9%` vs Task 20 `4.5973 m`), `qres 86→0`, `max_min_res 0.2850→0.0769 m` (`-73.0%`).
- `ho_n2`: `2.6368 → 1.3623 m` (**`-48.3%`**), `qres 162→0`, `max_min_res 0.3660→0.1141 m` (`-68.8%`).
- `ext_nw` (repeat 1): `1.5789 → 1.1188 m` (**`-29.1%`**), `qres 108→37`, `acc 163→212`.
- `rep_ext_nw` (repeat 2): `1.8175 → 1.0885 m` (**`-40.1%`**), `qres 121→34`, `acc 163→206`.
- Unseen routes (3/3 beat `filt_se2`): `-36.6%`, `-42.4%`, `-68.2%` (at `88.0 m` displacement!).
- `E_mixed_600s` (honest trade-off): `0.3827 → 0.5852 m` (`fin 0.1676 m`, `max_min_res 0.0601→0.0341 m`).

## Answers to the 18 Final Questions

1. **Was the SW chassis moving after the stop command?** **SUPPORTED** — `1.4541 m` (`-17.98°`) from `309.59–313.58 s`; `1.3982 m` strictly post-termination (`310.26–313.58 s`).
2. **What physically caused the SW stopping failure?** **SUPPORTED** — Passive downhill sliding on a `25.5°` pitch / `-9.0°` roll slope with locked rear wheels (`BL=BR=0.00 rad/s`) and unbraked passive front wheel spinning freely (`FR=+3.49 rad/s` in P0 probe vs `3.53` peak / `3.07 rad/s` residual in T21).
3. **Does the watchdog correctly detect renewed movement?** **SUPPORTED** — Fixed `watchdog_v3.py` no longer latches an earlier brief stop; requires sustained final stationary streak for both wheels and chassis (`28/28` tests pass).
4. **Does local odometry supply meaningful vertical displacement?** **NOT SUPPORTED** — `/odometry/filtered` Z is strictly planar (`0.000 m`).
5. **Are historical LiDAR scans registered in a consistent elevation frame?** **PARTIALLY SUPPORTED** (previously **NOT SUPPORTED**; fixed in `c21e062` via local pitch-integrated elevation `dz=-ds*sin(pitch)` with zero GT and zero global jumps).
6. **Does vertical registration explain the steep-terrain matching residual failures?** **SUPPORTED** — On real Gazebo `ho_n2_slope` scans (`2.79 m` relief), local-Z + post-gravity height-gating (`[-3,+3]`, `d=10 m`) cut `trim80` from `0.4810→0.1344 m` (`-72.1%`, matching GT-Z upper bound `0.1306 m` within `3.8 mm`) and cut live `qres` to `0` on `ho_ne`, `ho_n2`, `fresh_sw`, `E_mixed`, `unseen_n_arc`, and `unseen_nw_serp`.
7. **How much actual historical sensor support exists in consecutive DEMs?** **SUPPORTED (measured)** — True `weighted_hist_frac = 97.4–97.5%`, `mixed = 96.2–99.8%`, `uniq_scans/cell = 185–199` (vs Task 21's `retained_only` `0.9–10.9%` and `96k–114k` voxel-point hits).
8. **How accurately does the published pose represent the validated terrain match?** **PARTIALLY SUPPORTED** — On T21 (`n=669`), weighted mean RMSE is `1.2015 m` vs MAP `1.2520 m` vs mode centroid `1.1845 m` vs output-verified `1.1655 m` (`n=646`).
9. **How many inaccurate terrain measurements actually damage the fused estimate?** **PARTIALLY SUPPORTED** — Of `669` T21 accepted events, `165` had error `>=1.5 m`; `344` were beneficial, `202` harmful, `123` neutral. Of `23` with `mean_res>0.12 m`, **`15` were beneficial** and only `7` harmful.
10. **Are all ambiguous-mode rejections genuinely caused by terrain ambiguity?** **NOT SUPPORTED** (historical) — T21 bundled `mode_ok` + `lam_ok` + `aniso_ok` (`39/250` passed both eig/aniso limits: `16` sel-res, `23` sel-NCC). Explicit 15-bit `reason_flags` now separate every cause; in T22, `anisotropy_failure` dominates (`fig26`).
11. **Can terrain availability improve through corrected measurement geometry while retaining existing gates?** **SUPPORTED** — Without loosening any gate, `ext_nw` accepts rose `163→212` / `163→206`, `ho_ne` `123→154`, `ho_n2` `58→86` (outage recovered from `99.3→248.2 s`), `qres` fell `440→0` across `E_mixed`/`ho_ne`/`ho_n2`/`fresh_sw`.
12. **How much global improvement comes from initial alignment versus subsequent drift correction?** **SUPPORTED (measured)** — On `ext_nw` (`149 m`), `filt_se2` drifts to `2.64–2.96 m` even after spawn alignment, whereas TRN maintains `1.09–1.12 m` (`-59% to -62%`); on `unseen_ne_long` (`88 m` disp), `filt_se2` reaches `3.75 m` vs TRN `1.19 m` (`-68.2%`).
13. **Is continuous local odometry preserved?** **SUPPORTED** — `odom→base_footprint` remains strictly planar and unaffected by `local_elevation_` or global TRN updates (`fig39`).
14. **Is deterministic replay equivalent to live processing within documented tolerances?** **PARTIALLY SUPPORTED** — Chronological `std::stable_sort` fixed `3–14` out-of-order input records per stream; replay matches live within `0.0003–0.002 m` (`fig31`).
15. **Are uncertainty estimates statistically consistent?** **NOT SUPPORTED** — High lag-1 autocorrelation (`+0.89` to `+0.99`) and empirical 95% XY coverage of `57–82%` on wide routes indicate mild overconfidence from correlated rolling DEM updates (`fig38`).
16. **Does the candidate improve completed extended routes?** **SUPPORTED** — Both independent `ext_nw_480s` repeats dropped `1.58→1.12 m` (`-29.1%`) and `1.82→1.09 m` (`-40.1%`), and `ho_ne` completed all `420 s` at `1.06 m` (`-18.4%` vs T21, `-76.9%` vs T20). Trade-off: `E_mixed_600s` rose `0.38→0.59 m`.
17. **Does it generalize to genuinely unseen routes?** **PARTIALLY SUPPORTED** — **3/3 unseen routes** beat `filt_se2` by **`-36.6%`**, **`-42.4%`**, and **`-68.2%`** (`1.16, 1.28, 1.19 m` RMSE), though only **1/3** completed full planned duration before terrain snags (`370.4 s`, `330.5 s`).
18. **What remains before the localization subsystem can be considered reliable for the broader Gazebo project?** **INCONCLUSIVE** — Multi-world testing, calibrated correlation-aware covariance (decoupling `d=10 m` overlap / effective sample weighting), steep-slope passive-wheel braking physics, ridge-ambiguity mitigation (e.g., heading/visual cue or wider context), fixed-lag smoothing for `fuser_node` RSS, and obstacle-aware navigation validation remain.

## Artifacts & Reproduction
- **All 44 visually inspected PNGs:** `fig01_*.png` – `fig44_*.png`
- **All 19 deliverables:** `README.md`, `confirmed_defects.md`, `limitations.md`, `experiment_manifest.json`, `runtime_params.json`, `metrics.json`, `comparison_table.csv`, `vertical_registration_results.csv`, `measurement_provenance.csv`, `published_pose_audit.csv`, `rejection_reason_accounting.csv`, `correction_effect_analysis.csv`, `stop_verification_results.csv`, `paired_ablation_results.csv`, `covariance_calibration.csv`, `rpe_validation.csv`, `holdout_results.csv`, `resource_summary.json`, `regression_test_results.json`.
- **Reproduce report:** `python3 tools/sim_test_supervisor/task22_report.py`
- **Reproduce campaign:** `bash tools/sim_test_supervisor/run_task22_campaign.sh <name> <profile> true true true true true -3.0 3.0 10.0`
- Large raw logs (`runs/`, `raw_p1_scans/`, `p0_probe/`) remain local and excluded from Git.
