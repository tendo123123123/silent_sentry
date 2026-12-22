# Task 31 — Confirmed Defects & Dispositions

1. **Defect G1 — Concave polygon sampled-route escape (`sblp_core.py`, FIXED in `eff838e`).**
   - `_route_ok()` checked only fixed-spacing points (`1.0 m`), returning `True` for `(1,5)→(9,5)` across the narrow notch `[5.3, 5.7] × [4, 10]`.
   - Fixed with exact segment-polygon containment (`segment_in_polygon()`) plus consistent closed-polygon boundary policy across all edges. Verified in unit tests and `fig12`/`fig13`.

2. **Defect G2 — Partial mutation on invalid micro-burst (`sblp_core.py`, FIXED in `eff838e`).**
   - `apply_micro_burst()` mutated `beta` before rejecting an invalid `polygon`.
   - Fixed with full atomic validation (keys, types, finiteness, simplicity, CW/CCW, `l_max >= l_min`, JSON errors) prior to commit. Verified live in `D5_invalid_update` (`state unchanged`).

3. **Fuser ignored stale-wheel high-variance sentinel (`fuser_node.cpp`, FIXED in `eff838e`).**
   - `FuserNode::wheel_callback()` ignored `msg->twist.covariance[0]` (`1e6`), treating Task 30's stale blackout output `(vx=0, vel_var=1e6)` as valid ZUPT and refreshing `last_wheel_time_`.
   - Fixed by rejecting `!std::isfinite(vel_var) || vel_var >= 1e5` before updating `last_wheel_time_`, `last_wheel_vx_`, `pure_odom_to_base_`, or `accel_accum_`.

4. **Unbounded emergency-stop `/cmd_vel` spin-loop flood (`nav_supervisor.py`, FIXED in `eff838e`).**
   - Task 30 recorded `1,076.4 Hz` (`D5_seed777`) and `1,000.3 Hz` (`E1_box_inline`) during fallback stop.
   - Fixed to bounded simulation-time cadence (`emergency_pub_period_s = 0.05 s`, `20 Hz`). Verified live in `B1_patrol3_s42` (`18.1 Hz`) and `C1_endure5_s42` (`17.6 Hz`) — `~60×` reduction (`fig08`).

5. **Task 30 reporting defects (`P0.D–P0.I`, FIXED in Task 31 tooling).**
   - `waypoints[0]`/`gd[-1]` single-goal assumption replaced by `reconstruct_waypoint_lifecycles()`.
   - `fig23` hardcoded `3.0 s` line fixed to actual `min_sustained_required_s = 1.0 s`.
   - `6/6` Task 30 runtime YAMLs contained ROS `[WARN]` prefix lines; Task 31 saves `.raw.txt` locally and commits strictly `yaml.safe_load()`-valid `.yaml` files.
   - `fig27` binary presence replaced by explicit discovered/publisher/observed/persisted/loss tracking.

6. **Passive front-wheel scrubbing breaks normal stop (`B1_patrol3_s42`, `C1_endure5_s42`, OPEN PHYSICS FINDING).**
   - Chassis moved only `0.2 mm` (`chassis_sustained_s = 3.98 s`), while passive `front_left`/`front_right` wheels scrubbed `0.16–0.44 rad/s` for `< 0.6 s` during steering recentering (`fig07`), breaking `min_sustained_s = 1.0 s`. Strict individual-wheel check intentionally kept unchanged.

7. **D6 centroid-recovery re-dispatch loop (`D6_shrink_invalidates`, OPEN).**
   - Canceling an invalidated active goal worked (`invalidated_cancel_seen=True`), but shrinking the polygon to `[-2, 2]²` caused centroid-recovery to repeatedly dispatch `(0, 0)` (`0.52 m < 2.0 m` goal tolerance), returning immediate `SUCCEEDED` every `1.0 s` (`w002–w006`).

8. **Stall detector unobservability (`terramechanic_core.py`, OPEN).**
   - Aggregate time-weighted confusion matrix across all 24 Task 31 runs: **`TP = 58.0 s`, `FP = 1,914.7 s`, `FN = 754.0 s`, `TN = 1,640.3 s`** (`precision_time = 0.029`, `recall_time = 0.071`). Constant-speed travel and wheel spinning on zero-accel flat ground share identical IMU+wheel signatures. Must NOT be used as a safety gate.

9. **Dune immobilization & unbounded wheel-spin drift (`B1` `w003`, `C1` `w003–w005`, OPEN).**
   - Forward-only Ackermann turning at `v = 0.080 m/s`, `omega = 0.0238 rad/s` diverged on steep dunes at `x ≈ 133 m` while TRN suffered `45–74 s` outages (`tail_outage_s` up to `560 s` in `C1`), driving localization drift to `14.61 m` (`B1`) and `45.86 m` (`C1`).

10. **Minor `sblp_goal_generator` SIGINT context error (OPEN).**
    - Logs `RCLError: failed to initialize wait set` on Ctrl-C teardown in `D5_invalid_update/04_sblp.log`; no runtime impact.
