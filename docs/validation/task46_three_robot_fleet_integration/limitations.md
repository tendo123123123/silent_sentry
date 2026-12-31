# Task 46 Limitations

1. **Real-time factor drops sharply at 3 robots:** `1 robot = 1.0002`, `2 robots = 0.7117`, **`3 robots = 0.1402`** (`cpu = 1571.5%`, `rss = 3,331.8 MiB`) under Gazebo Harmonic + 3 full LiDAR/Nav2/TRN stacks.
2. **M12 queue-drain miss (preserved honestly):** Gamma's bridge was killed cleanly in M12, but `depth=200` buffered `130` pre-kill IMU messages drained during the 3 s delta window without pre-draining; `M12` is therefore reported as `FAIL`.
3. **Native Gazebo NavSat leaks persist:** Post-despawn `/alpha/imu = 0`, `/beta/imu = 0`, `/gamma/imu = 0`, while **`/alpha/navsat = 69`, `/beta/navsat = 12`, `/gamma/navsat = 2`** stale native publishers remain.
4. **Disjoint regions only:** Simultaneous navigation (`M7`/`M8`) used disjoint allowed boxes; shared-space collision avoidance, cooperative routing, and unrestricted 3-robot SBLP patrol were out of scope.
5. **Outstanding single-robot SBLP repeats:** Genuine production SBLP repeats for seeds `42, 101, 777` remain pending follow-up.
