# Task 67 — Limitations & Honest Blockers

1. **Integrated 6×600 s J1–J3 campaign incomplete due to shared-host contention:**
   - Six unrelated `Context_Aware_Bot` `gz sim` servers and `19` logged-in users share the host (observed load average **`124.7–141.8`** during P2 `3BOT_short_motion` and P4 `J1_r1`).
   - During `3BOT_short_motion`, simultaneous 3-robot `RTF` dropped to **`~0.037`** (`6,780` duplicate odom ticks in `5.0 s` sim); all three robots passed publisher/IMU/wheel/rest hygiene gates (`imu_pubs=1/1/1`, `0` dups/revs, `VERIFIED_REST`), but travelled only `0.021–0.044 m` (classified `PARTIAL_IMMOBILIZATION`).
   - During P4 **`J1_r1`**, `alpha` and `beta` passed synchronized preflight (`ok=True, restarts=0`), while **`gamma` failed synchronized preflight on all 3 restart attempts** with `stale_or_frozen_sim_clock` and actuator no-response under load `124.7`. Our fail-closed gate properly aborted `J1_r1` (`ACTUATION_UNAVAILABLE`), preserved all evidence, and cleaned up to **`11/11 CLEAN`** (`alpha/beta/gamma` all `ABSENT_AND_SILENT`, `residual_pids=0`).
   - Remaining sessions (`J1_r2, J2_r1, J2_r2, J3_r1, J3_r2`) are honestly marked **not executed / blocked by shared-host CPU contention**, never hidden or fabricated. Zero unrelated processes were touched.
2. **Moving same-stamp filtered odometry discrepancies persist (`create_wall_timer(20ms)`):**
   - P2 quantified the *moving* same-stamp discrepancies for the first time (wall timer intentionally frozen for comparative runs):
     - Stationary (`C0`): `max_pos_diff_m = 0.000000 m`, `max_ori_diff_deg = 0.000228°`
     - Moving (`C1–C7`): `max_pos_diff_m = 0.005734–0.007946 m` (`5.7–7.9 mm`), `max_ori_diff_deg = 0.000485–0.129077°` (`C5_sustained_right`).
   - `TRNNode::odom_callback` drops `dt == 0.0` (folding deltas into the next `dt > 0` tick); `LocalDEMBuilderNode` and `sblp_node` overwrite with the latest pose. Converting `fuser_node`'s publication timer to sim-time remains an open engineering improvement before high-load comparative evaluation.
3. **NavSat stale registrations across repeated spawns:**
   - The controlled restart cleanly cleared all pre-restart stale NavSat registrations (`371/274/168 → 0/0/0`). Subsequent spawn/remove cycles in the same running Gazebo server re-accumulate stale `/navsat` registrations (`alpha=2, beta=15, gamma=2` after `J1_r1`) because Gazebo's NavSat system plugin does not unregister on model removal; **zero** production localization/navigation nodes consume `/navsat`. IMU and LiDAR stay `ABSENT_AND_SILENT`.
4. **No comparative Task 67 J1–J3 metrics computed:** Because `0/6` full `600 s` sessions completed, all P5/P6 fleet-level metrics (`<=2 m` arrival, map RMSE, coverage, revisits, geofence, recovery) are **unavailable** for Task 67 and are **not** fabricated or backfilled from Task 60.
