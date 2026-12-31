# Task 40 — Clean Sensor Initialization, Natural Obstacle Perception & Closed-Loop Navigation

- **Pre-restart contaminated world:** `/alpha/imu` pubs=`1`, `/alpha/navsat` pubs=`44`
- **Leakage recurrence (3 cycles):** IMU leaked=`True`, NavSat leaked=`True`
- **Clean sensor baseline (`7` fixtures):** total IMU dups=`0`, huge `a_z`=`0`, matched groups=`427`
- **Common-grid TF comparison:** true point class flips=`4659`, same-class moved-cell points=`5616`, common-grid changed cells=`50846`, sensor-centered changed cells=`36384`
- **Closed-loop navigation (`13` routes):** physical <=2m=`11/13`, action SUCCEEDED=`12/13`, normal stop verified=`12/13`, fallback stop=`1/13`, watchdog=`0/13`, IMU dups=`0`
- **9-suite regression (`ROS_DOMAIN_ID=99`):** `417/417` passed
- **Separate-process replay:** `{'separate_process': True, 'groups_replayed_ok': 427, 'groups_replayed_fail': 0, 'nav_traces_loaded_ok': 13, 'nav_traces_loaded_fail': 0}`

## Artifacts
- CSVs: `sensor_leakage_cycles.csv`, `clean_sensor_baseline.csv`, `tf_common_grid_comparison.csv`, `closed_loop_nav_results.csv`
- JSONs: `metrics.json`, `experiment_manifest.json`, `regression_test_results.json`, `cross_file_consistency.json`, `replay_verification.json`
- Figures: `figures/fig01_sensor_publisher_lifecycle.png` … `figures/fig12_regression_and_replay.png`
