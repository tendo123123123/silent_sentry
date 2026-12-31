# Task 47 Limitations

1. **Native Gazebo NavSat publisher leaks persist:** Post-despawn `/alpha/imu=0, /beta/imu=0, /gamma/imu=0`, while **`/alpha/navsat=71, /beta/navsat=14, /gamma/navsat=5`** stale native publishers remain.
2. **M12 bridge SIGINT drain race:** `cleanup_owned_group` allowed `88` new Gazebo IMU timestamps to be forwarded before `parameter_bridge` exited, after which `final_stale_verdict=True`.
3. **Attempt 1 un-canceled timeout preserved honestly:** `T47_all_20261227T085621Z` used a 45 s sim budget without cancel-on-timeout, leaving `E1_L3`/`E2_L1`/`E2_L2` `ACTIVE`. Fixed in Attempt 2 (`T47_endurance_20261227T090924Z`).
4. **3-robot turning-back endurance leg (`E1_L3`/`E2_L3`):** Sharp 180° turns toward `(7.0, 1.5)` / `(37.0, -8.5)` / `(67.0, -18.5)` took longer than 120 s sim budget for Alpha/Beta on `E2_L3` and all 3 on `E1_L3`; all timed-out goals were cleanly canceled and stop-verified (`18/18`).
5. **Pending single-robot SBLP repeats:** Seeds `42, 101, 777` remain a separate follow-up work item.
6. **Single cumulative `bad_imu=1` event on Alpha (`E2_L2`/`E2_L3`):** Endurance Attempt 2 recorded 1 cumulative IMU anomaly on Alpha starting in `E2_L2_all_three` (carried forward in `E2_L3_all_three`); Beta and Gamma remained at `0` across all 6 stages.
