# Task 31 — Limitations & Pre-Multi-Robot Blockers

1. **Unbounded wheel-spin drift without immobilization recovery.** `C1_endure5_s42` (`w003–w005`) showed `45.86 m` localization divergence while chassis moved `< 0.1 m` during wheel spinning and a `560 s` TRN tail outage.
2. **Forward-only Ackermann turnaround difficulty on dunes.** Tight 180° turns at `v = 0.08 m/s` (`R = 3.36 m`) diverged away from `w003` in `B1_patrol3_s42`.
3. **TRN coverage & ambiguity at far East boundary (`x ≈ 133 m`).** `B1` and `C1` both suffered `45–74 s` inter-correction gaps and `220–560 s` tail outages near `x = 133–144 m`.
4. **Error cancellation masks localization error > 2 m.** In Task 30 Group D (`7/7` partially cancelled) and Task 31 continuous patrols (`fig04`–`fig06`), localization errors of `2.5–3.5 m` still produced `< 2.0 m` physical stopping errors when aligned with the `2.0 m` goal tolerance.
5. **Stall detector cannot separate constant-speed travel from wheel spinning.** Aggregate `precision_time = 2.9%`, `recall_time = 7.1%`; requires external motion reference (e.g., LiDAR/TRN velocity).
6. **Fallback stop verification sensitivity to unstamped `/ground_truth/pose` duplicates.** In `B1` and `C1`, fallback stop failed closed on `chassis_duplicate_timestamp` from observer-stamped `geometry_msgs/Pose`.
7. **D6 centroid-recovery short-circuit.** Centroid recovery should skip/hold when `dist(pose, centroid) <= waypoint_tolerance`.
8. **Preliminary descriptive coverage metrics only.** Grid coverage (`2 m` and `5 m`) is descriptive baseline data, not evidence of superior patrol efficiency.
9. **Single-robot simulation only.** No inter-robot comms, fleet coordination, EMCON, or hardware trials were conducted.
10. **Separate `fleet_bringup` linter note.** `flake8` reports `9` pre-existing `Q000` quote-style warnings in `scripts/generate_bridge_config.py` (untouched).
