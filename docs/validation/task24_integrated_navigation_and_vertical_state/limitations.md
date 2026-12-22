# Task 24 — Remaining Limitations

1. **Terrain snags & passive-wheel slope physics:** Open-loop scripted commands still encounter the `x≈15.7 m` collision seam and flat/sloped snags; chassis collision clearance and passive front-wheel braking remain unchanged physics baselines.
2. **Global vertical anchor absent:** `task24` cleanly eliminates both the invalid `mean_z_offset` Z factor (`use_trn_z_prior=false`) and SE(3) pitch/roll→Z coupling (`align_trn_rp_to_ahrs=true`), slashing vertical RMSE to `0.10–0.62 m` across 8/9 streams. Residual vertical drift on very long climbs still relies on IMU+AHRS+planar-wheel continuity rather than an absolute elevation sensor.
3. **2.0 m Nav2 goal tolerance vs physical arrival:** Because `xy_goal_tolerance = 2.0 m` and localization discrepancy is typically `~0.4–1.3 m`, a `SUCCEEDED` action does not guarantee `< 1.0 m` physical arrival.
4. **Observation correlation & uncertainty calibration:** Signed TRN error lag-1 autocorrelation remains `0.94–0.997` (`97.4–97.5%` weighted historical DEM reuse); correlation-aware covariance scaling and fixed-lag iSAM2 smoothing remain open.
5. **Single simulation world:** All experiments use `thar_desert` (Gazebo Harmonic, Bullet-Featherstone 100 Hz); multi-world and physical hardware tests remain future work.
6. **SBLP budget:** Seeded SBLP sessions exercise real waypoint generation, terrain gating, Nav2 dispatch, and observation under bounded simulation-time budgets rather than multi-hour patrols.
