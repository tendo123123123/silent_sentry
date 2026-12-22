# Task 24 — Vertical Coordinate Contract & SE(3) Coupling Resolution

## 1. Four Distinct Vertical Quantities (Never Conflate)

| Quantity | Formula / Source | Frame & Datum | Physical Meaning |
|---|---|---|---|
| **Absolute terrain elevation** | `global_dem_(r, c)` (`synthetic_dem.bin`, `flip_y=true`) | `map` world vertical datum (~5.5–9.3 m near origin) | Offline ground surface height |
| **Rover base elevation** | `gt_z` (evaluation only) | Gazebo world Z (~7.36 m at spawn) | Physical `base_footprint` altitude |
| **Spawn-relative rover elevation** | `X(k).z()` (estimator) vs `gt_z - gt_z[0]` (GT) | `map` frame initialized at `X(0).z() = 0.0` | Climb/descent relative to start |
| **Vertical DEM registration residual** | `mean_z_offset = median(G - L)` (`trn_core.cpp:337,650`) | `global_dem` minus `(local_elev + 7.2 m)` | Registration datum error, **NOT** robot elevation |

## 2. Confirmed SE(3) Coupling Defect & Fix (`1ca524c`)

- **Why Task 23 `F_xy_yaw_noz` (`use_trn_z=0, align_trn_rp=0`) blew up vertically (`ho_n2`: `Z 0.1214 → 1.5200 m`):**
  - `trn_pose` is constructed with **planar `roll = 0, pitch = 0`** (`trn_core.cpp:856`).
  - On `12–25°` dune slopes, GTSAM's `PriorFactor<Pose3>` evaluates `Logmap(trn_pose.between(X))`, whose left Jacobian inverse `J_l^{-1}(Δω) · Δt` leaks horizontal `(Δx, Δy)` TRN corrections directly into the vertical Z component (`≈ 0.5 · Δω × Δt`).
  - When `cov(5,5)` was set to `1e6` without aligning `trn_pose` roll/pitch, that cross-term drove `ho_n2` `opt_z` down to **`-3.648 m`** (`1.5200 m` RMSE).
- **Exact Fix (`align_trn_rp_to_ahrs = true` + `use_trn_z_prior = false`, `localization_profile:=task24`):**
  - Construct `eff_trn_pose = Pose3(Rot3::Ypr(trn_yaw, ahrs_pitch, ahrs_roll), trn_translation)` before evaluating `PriorFactor<Pose3>` and rotating world XY covariance by `R_eff^T`.
  - This zeroes the roll/pitch mismatch in `Logmap` (`Δroll ≈ 0, Δpitch ≈ 0`) so horizontal corrections stay strictly horizontal while `cov(5,5) = 1e6` prevents the invalid `mean_z_offset` datum error from corrupting `X(k).z()`.
- **Verified across all 9 Task 22 recorded streams (`vertical_rp_align_ablation.csv`):**
  - `T22_dev_ho_n2_360s`: Z **`1.5200 → 0.2412 m` (`-84.1%`!)**, XY **`1.6085 → 1.3851 m` (`-13.9%`!)**
  - `T22_dev_fresh_sw_420s`: Z **`0.1951 → 0.0983 m`** (`4.2×` lower than T22 `0.4126 m`!)
  - `T22_unseen_nw_serp_480s`: Z **`0.4219 → 0.2215 m`** (`3.5×` lower than T22 `0.7657 m`!)
  - `T22_rep_ext_nw_480s`: Z **`0.8597 → 0.3439 m`** (`3.5×` lower than T22 `1.2061 m`!)
  - `T22_dev_ext_nw_480s`: Z **`0.9429 → 0.6174 m`** (`1.7×` lower than T22 `1.0696 m`!)
  - `T22_unseen_ne_long_540s`: Z **`1.1259 → 0.5999 m`** (`-46.7%`!)
  - `T22_dev_ho_ne_420s`: Z **`0.6667 → 0.4771 m`** (`-28.4%`!)
