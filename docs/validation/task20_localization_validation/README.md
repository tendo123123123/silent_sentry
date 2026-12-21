# Task 20 — Localization Architecture Decoupling, Controlled Ablation & Extended Gazebo Validation

**Verdict:** **`PARTIALLY SUPPORTED`**  
*(Controlled paired replay on identical recorded streams proves large, repeatable terrain-prior gains — `-10.7%` to `-14.3%` on `E_mixed`, `-52.2%` to `-52.6%` on `fresh_N`, and **`-63.2%` to `-65.4%`** on the completed `149.2 m / 65.3 m`-displacement `T20_ext_nw_loop_480s` run — and **6/6** Task 20 Gazebo runs achieved `verified_stopped` with zero watchdog relaxation. However, `T20_holdout_ne_420s` exposed a real slope-gravity false-slip + Mahalanobis lockout defect (`57/57` TRN updates rejected, `4.60 m` RMSE), local `SE(2) RPE-10m` of the map frame remains slightly worse than filtered odometry on wide routes, and uncertainty remains overconfident on wide terrain.)*

## Key Deliverables
- **36 original PNG figures:** `01_legacy_vs_correct_se2_rpe.png` … `36_task17_task18_task19_task20_summary.png`
- **Compact CSV/JSON tables:** `comparison_table.csv`, `frame_alignment_results.csv`, `rpe_validation.csv`, `canonical_correction_events.csv`, `paired_ablation_results.csv`, `graph_update_accounting.csv`, `moving_gap_results.csv`, `localdem_overlap_results.csv`, `covariance_calibration.csv`, `wheel_stop_analysis.csv`, `holdout_results.csv`, `metrics.json`, `core_probe_measured.json`, `resource_summary.json`, `runtime_params.json`, `experiment_manifest.json`, `regression_test_results.json`
- **Narrative reports:** `confirmed_defects.md`, `limitations.md`

## Milestone Commits (all pushed to `origin/main`)
- `b8d3893` — Exact distance-sampled `SE(2)` RPE, canonical event builder, 10 deterministic tests (`eval_se2.py`, `test_eval_se2.py`)
- `c5aefdd` — Decoupled local-only keyframes (`2.0 s`), shared continuity sigmas (`y=0.50, yaw=0.25, z=0.50`), terminal wheel velocity with stale guard
- `f7bb236` — Passive front-wheel damping (`0.15/0.10`), `fuser_stream.jsonl` capture, extended routes, `paired_replay.py`

## Answers to the 12 Task 20 Questions
1. **Corrected mathematical `SE(2)` RPE:** **`SUPPORTED`** — Fixes non-invariance (`>5 m` false error under `+37°` rigid transform → `0.0 m`). Historical conclusion holds: `filt_odom` beats `map` on local `10 m` consistency (`E_mixed`: `0.26 vs 0.30 m`; `ext_nw`: `0.84 vs 1.32 m`), except `T19:fresh_W` (`0.69 vs 0.84 m`) and `T18:cal_ridge` (`1.21 vs 1.28 m`).
2. **Terrain-OFF divergence root cause:** **`SUPPORTED`** — `sigma_y=1e6` left `ImuFactor` unconstrained laterally (`T19:off_E` flew to `opt_y=+4.2 m`, `3.44 m` RMSE). Shared finite continuity sigmas dropped `T20:off_E` to **`0.4908 m`** (`-85.7%`).
3. **Operation with no terrain publisher:** **`SUPPORTED`** — `no_trn_pub` replays ran cleanly across all 3 streams (`E_mixed`: `272` local KFs, `0.477 m`; `fresh_N`: `90` local KFs, `2.684 m`; `ext_nw`: `222` local KFs, `5.160 m`).
4. **Prolonged terrain outage stability:** **`PARTIALLY SUPPORTED`** — Decoupled graph stays finite and recovers in C++ outage/IMU-dropout test (Fig 10) and `T20:off_E` (`600 s`), **but** slope-induced false-slip + Mahalanobis lockout broke recovery in `T20_holdout_ne_420s`.
5. **Moving-gap velocity accuracy:** **`SUPPORTED`** — Terminal wheel velocity matches all 8 measured C++ cases (Fig 11: stop, accel, net-zero reversal, curved `35°`, slip, stale wheel).
6. **Eight `mean_res > 0.12 m` events:** **`INCONCLUSIVE` / Mixed** — In `T19_fresh_N`, `t=125 s` improved position (`6.63 → 0.99 m`, yaw `+77° → -0.28°`), while `t=254 s` overlapped a bimodal (`0.543/0.425`) yaw dip (`-8.4°`). A blanket `mean_res` rejection rule is **not** justified yet.
7. **LocalDEM reused measurements:** **`INCONCLUSIVE` (provenance gap)** — Reconciled Dice (`99.83%/99.70%`) vs IoU (`99.67%/99.40%`) vs world-frame `20×20 m` footprint IoU (`98.99%/98.46%/98.09%`, TRN-accepted `94.84%/92.78%`). Per-cell return-vs-fill provenance is unrecorded in `LocalDEM.msg`.
8. **Uncertainty statistical consistency:** **`NOT SUPPORTED` on wide routes** — Well-calibrated on `E_mixed` (`NEES = 1.20–1.31`, `100%` 95%-χ²), overconfident on wide routes (`NEES = 3.64–5.62`, `57–84%` coverage). Heuristic gate `mahal²` is not χ²-consistent.
9. **Stop-verification timeouts resolved without weakening watchdog:** **`SUPPORTED`** — Adding `<dynamics damping="0.15" friction="0.10"/>` yielded **`6/6 verified_stopped`** (`0.00000–0.00014 rad/s`, `40/40` samples).
10. **Controlled paired replay terrain contribution:** **`SUPPORTED`** — Identical recorded streams (`ROS_DOMAIN_ID=77`): `E_mixed` **`0.458–0.477 → 0.409 m` (`-10.7% to -14.3%`)**; `fresh_N` **`2.658–2.684 → 1.272 m` (`-52.2% to -52.6%`)**; `ext_nw` (`149.2 m / 65.3 m` disp) **`4.851–5.160 → 1.787 m` (`-63.2% to -65.4%`)**.
11. **Extended routes vs. independent `filt_odom`:** **`PARTIALLY SUPPORTED`** — Global world RMSE beats `filt_se2` on `T20:ext_nw` (**`1.810 vs 3.627 m`, `-50.1%`**) and `T20:fresh_N` (**`1.266 vs 2.042 m`, `-38.0%`**), loses on `T20:ho_ne` (`4.597 vs 1.735 m`, Mahalanobis lockout) and `T20:ho_n2` (`2.637 vs 1.980 m`). Local `SE(2) RPE-10m` still favors `filt_odom` (`0.84 vs 1.32 m` on `ext_nw`).
12. **Generalization limits:** Slope false-slip + Mahalanobis lockout, terrain snags (`3/6` early halts), single world (`thar_desert`), missing cell-level DEM provenance, overconfident wide-area NEES, and unbounded iSAM2 RSS growth.

## Reproduction Commands
```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
colcon test --packages-select ugv_trn ugv_estimation ugv_local_dem
python3 -m pytest -q tools/sim_test_supervisor/
bash tools/run_tests.sh
python3 tools/sim_test_supervisor/task20_report.py
```
*(Large raw JSONLs/logs under `runs/` and `replays/` remain local and excluded from Git.)*
