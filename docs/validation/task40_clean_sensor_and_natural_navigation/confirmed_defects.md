# Task 40 Confirmed Defects

1. **Pre-restart contaminated world:** `alpha` IMU had `1` zombie publisher emitting `~9.2e6 m/s^2`, and `alpha` NavSat had `44` leaked publishers. Restarting `thar_desert` cleanly cleared both to `0`.
2. **NavSat leak recurs on Gazebo Harmonic model removal:** `True` (see `sensor_leakage_cycles.csv`). IMU leak recurred: `True`.
3. **Task 39 `S2_nav_idle_alpha` duplicate `obstacle_node`:** `nav2_trn.launch.py` launched `ugv_obstacle_node` while `task39_campaign.py` also launched `obstacle_node`. Fixed in Task 40 (`obs_pub_count_measured == 1` enforced).
4. **Task 39 `terramechanic_odometry.py` reported `accepted = sel_ns >= 0`:** Fixed to report actual `core.process_imu()` verdict (`accepted`, `integrated`, `dup_rejected`, `rev_rejected`, `invalid_payload`, `clock_reset_reanchor`).
5. **Sensor-centered TF replay inflated classification changes:** Common-grid point-level comparison separates true class flips (`obs<->non-obs`) from obstacle points keeping their class while shifting across cell boundaries.
