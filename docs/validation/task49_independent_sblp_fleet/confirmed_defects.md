# Task 49 — Confirmed Baseline Findings & Scope Notes

1. **Task 48 was scripted fleet endurance (`P0.1`):** `ENDURANCE_ROUTES` translated identical relative waypoints by `(30, -10)` and `(60, -20)`. Production `sblp_goal_generator` did not run.
2. **Task 48 observer TF lag (`P0.3`):** Immediate zero-timeout `lookup_transform(odom.stamp)` inside `_cb_odom` ran before `factor_graph_fuser` published `map->odom` for that stamp, causing `0/3316` exact lookups. Fixed via bounded retrospective resolution in Task 49 observer.
3. **Task 48 M12 wrapper teardown (`P0.4`):** `bp.send_signal(SIGINT)` hit the `ros2 run` wrapper instead of the process group, and staleness was polled immediately after teardown (`final_stale_verdict=False`). Fixed in Task 49 E3 by signaling the owned process group and continuing to observe past the stale timeout after confirmed child process exit.
4. **Task 48 S1/gamma IMU spikes (`P0.5`):** All 3 spikes (`71475.54–71475.63 s`) occurred during `z = 8.33 → 8.24 m` vertical drop from the `0.75 m` spawn offset (landing impact). The single `S3/alpha` spike (`51.88 m/s²` at `71879.77 s`) remains inconclusive due to absent native contact capture.
5. **Predefined regions:** Regions A, B, and C are statically assigned at startup (disjoint, ≥ 10 m separation, within `continuous_planner_map.pgm` `[-150, 150]`). Task 49 does NOT claim autonomous region allocation.
