# Task 23 — Vertical Coordinate Contract

Every vertical coordinate variable in the localization pipeline, traced end-to-end from Gazebo LiDAR sensor frame to published TF (`map → odom → base_footprint`).

| Stage / Variable | File & Line | Frame | Vertical Origin / Datum | Units | Timestamp | Sign Convention | Physical Meaning |
|---|---|---|---|---|---|---|---|
| `raw_points.z` | `dem_builder_node.cpp:279` | `laser_link` | LiDAR optical center | m | `msg->header.stamp` | +Z up (REP-103) | Point height relative to sensor |
| `sensor_origin.z` | `dem_builder_node.cpp:300` | `base_footprint` | Robot footprint on terrain | m | static TF (`+0.8405 m`) | +Z up | LiDAR height above `base_footprint` |
| `points_base.z` | `dem_builder_node.cpp:312` | `base_footprint` | `base_footprint` | m | `msg->header.stamp` | +Z up | Point height in tilted body frame |
| `aligned_ground.z` | `dem_builder_core.cpp:524` | gravity-leveled body | `base_footprint` | m | `msg->header.stamp` | +Z up (`R=Ry(p)Rx(r)`) | Level point height relative to robot |
| `ground_height_min/max` | `dem_builder_core.cpp:528` | gravity-leveled (`task22`/`task23`) or tilted (`legacy_t21`) | `base_footprint` | m | scan time | `[-3.0, +3.0]` m | Ground acceptance band |
| `local_elevation_` | `dem_builder_node.cpp:259` | `odom` vertical accumulator | Start pose `z_0 = 0.0` | m | `/odometry/filtered` | `dz = -ds_signed·sin(pitch)` (+pitch = nose DOWN) | Integrated wheel-based relative climb/descent (suffers wheel slip on slopes) |
| `spawn_elevation` | `terramechanic_localization.launch.py:249` | global DEM datum offset | Hardcoded `7.2 m` | m | constant | +Z up | Shifts local grid into approximate world DEM datum |
| `ground_odom.z` | `dem_builder_core.cpp:568-572` | `odom` (world-datum shifted) | `7.2 + local_elevation_` | m | `scan_stamp_s` | +Z up | Estimated world ground elevation (drifts with wheel slip in `local_elevation_`) |
| `LocalDEM.data[r,c]` | `dem_builder_node.cpp:375` | `odom` | `7.2 + local_elevation_` | m | `acq_repr_s` (window `[old, new]`) | +Z up | Splat/smoothed local elevation patch |
| `global_dem_(r,c)` | `trn_core.cpp:74` (`flip_y=true`) | `map` | Gazebo world terrain datum | m | static offline (`synthetic_dem.bin`) | +Z up | Reference world terrain elevation (~5.5–9.3 m near origin) |
| `mean_z_offset` | `trn_core.cpp:337,650` | `map` minus `odom`-shifted | `median(G - L)` | m | match eval | `+` means `G > L` | **Residual datum registration offset**, NOT robot elevation |
| `odom_prior.z()` | `trn_node.cpp:351` | `odom` | Hardcoded **`0.0 m`** | m | match eval | — | Planar assumption (ignores `local_elevation_`) |
| `absolute_z` (TRN `Pose3.z`) | `trn_core.cpp:855` | `map` (claimed) | `0.0 + mean_z_offset` | m | `corr_pub_ns` | `+` means `G > L` | **CONFIRMED MISMATCH:** published as robot `map` Z, actually equals residual datum error `median(G - L)` |
| `trn_covariance(5,5)` | `fuser_node.cpp:497` | `map` Z variance | `max(var_z, 0.04)` (`task22`) / `1e6` (`task23`) | m² | `corr_pub_ns` | SPD diagonal | `task22` enforces datum error tightly as robot Z; `task23` relaxes to `1e6` |
| `X(k).z()` | `se3_fuser_core.cpp:333` | `map` | Initialized to `0.0` at `X(0)` | m | keyframe `k` | +Z up | Optimized robot Z relative to spawn |
| `map_to_odom.z()` | `fuser_node.cpp:801` | `map → odom` | `X(k).z() - 0.0` | m | 50 Hz | +Z up | Equals optimized `X(k).z()` (since `odom` is planar `z=0`) |

## Key Engineering Finding (Confirmed in Live Data & Replay)

1. On `T22_dev_ho_n2_360s`, actual Gazebo chassis elevation spanned **`3.388 m`** (`[5.554, 8.942 m]`), while published TRN `Pose3.z` (`mean_z_offset`) stayed in **`[+0.040, +0.268 m]`** (mean `+0.109 m`).
2. Thus `absolute_z` in `trn_core.cpp:855` is **physically NOT robot elevation** — it is the residual registration offset between `GlobalDEM` and `LocalDEM`.
3. **Critical empirical subtlety:** Simply relaxing `trn_covariance(5,5) = 1e6` (`use_trn_z_prior:=false`) without adding a true vertical reference allowed uncalibrated vertical IMU drift during steep-slope wheel slip (`ho_n2`: `z_rel_rmse` rose `0.61 → 1.52 m`, `XY RMSE` rose `1.363 → 1.609 m`). In contrast, `D_t22_xyz_yaw` inadvertently acted as a weak zero-Z anchor (`z_rel_rmse = 0.61 m`).
4. **Why `local_z` and `gt_z` biases differed by `0.4953 m` on `ho_n2_slope` while `trim80` differed by only `3.8 mm`:**
   - Scans `i=1 → i=2` had a **`+1.063 m` `set_pose` teleport** (`vx=0.000`) invisible to `local_elevation_`.
   - Post-teleport (`i=3..121`, span `2.752 m`), wheel-slip over-travel in `vx·dt·sin(pitch)` caused **`-0.5676 m`** mean drift (whereas `ds_3d·sin(imu_pitch)` achieved **`+0.0083 m` mean, `0.0544 m` RMSE**).
   - Combined (`+1.022 - 0.568 ≈ +0.454 m`) matches `Task 22`'s `0.4576 - (-0.0377) = +0.4953 m` mean bias difference; median-shifting inside `trim80` removes the per-patch constant offset.
