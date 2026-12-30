# Task 58 Limitations, Promotion Decision & Resume Command

- **Decision (P10): DO NOT PROMOTE `t58_a5` to production default.** On fresh held-out `J1–J3` (`1,800.0 s` exact per variant):
  - `t58_a5` improved `stoch_suc` (`30/51 -> 34/54`), `<=2 m` arrivals (`21 -> 26`, `+23.8%`), `<=1 m` precision (`4 -> 12`, `3.0x`), held-out status ROC-AUC (`0.7547 -> 0.7734`), and maintained `0` `>10 m` false arrivals, `0` geofence crossings, `0` EMCON clamps, `6/6` `Replay v17`, `6/6` `consistency_v3`, and `0` blank revisit rows.
  - However, `baseline` beat `t58_a5` on `path_m` (`880.4 -> 784.0 m`), `mov_s` (`2,582.1 -> 2,087.1 s`), `ref_cov_m2` (`13,068 -> 10,400 m^2`), `MOV_3_VERIFIED` (`400.2 -> 27.6 s`), and `zero_motion_robot_runs` (`0 -> 2`).
- **Breakthrough root-cause isolation of `zero_motion_run`:** Both `J1_t58_a5/beta` (`path=0.0021 m, max_wheel=0.0001 rad/s`) and `J2_t58_a5/alpha` (`path=0.0014 m, max_wheel=0.0 rad/s`) occurred on **different robots at different spawn poses**, with **`emcon_clamps = 0`**, **`emcon_runtime_faults = 0`**, and nonzero `ackermann_twist_controller` commands. This definitively rules out terrain difficulty, wheel spin, APF blocking, geofence blocking, AND EMCON clamping — isolating a sporadic downstream `ros2_control` -> `gz-transport` -> Gazebo `JointVelocityController` actuation drop!
- **Recovery remains unresolved:** `0/10` (`t58_a5`) and `0/6` (`baseline`) live recovery successes across `J1–J3` (unit fix for the P0.9 missing exhaustion-recovery anchor passed cleanly in `test_task58_fixes.py`).
- **Deferred items (explicit):**
  - `J4–J5` held-out pairs (~105 min wall at `RTF ≈ 0.39`) and full `W3/W5/N1–N3/H1–H3` dev reruns were not executed in this turn after the 3h56m `J1–J3` campaign.
  - Separate live `A2/A3/A4` single-feature ablations and live shadow slip-detector evaluation remain open.
  - Deterministic resume command for `J4–J5`:
    ```bash
    source /opt/ros/jazzy/setup.bash && source install/setup.bash
    python3 tools/sim_test_supervisor/task58_runner.py --specs J4:t58_a5:600,J4:baseline:600,J5:baseline:600,J5:t58_a5:600
    python3 tools/sim_test_supervisor/task58_report.py
    ```
