# Task 45 Limitations

1. **CycloneDDS auto participant cap:** Running two complete Nav2+localization+control+SBLP stacks simultaneously under default CycloneDDS hit `rmw_create_node: failed to create domain`. Setting `CYCLONEDDS_URI` with `MaxAutoParticipantIndex=240` on `lo` resolved this completely.
2. **Single `/clock` bridge requirement:** Running duplicate `/clock` publishers on both robots triggered `Detected jump back in time. Clearing TF buffer.` Removing `/clock` from Beta's bridge YAML kept a single shared `/clock` source.
3. **Native Gazebo NavSat publisher leak:** After despawning both robots, `/alpha/imu` and `/beta/imu` dropped cleanly to `0`, whereas `/alpha/navsat` retained `63` and `/beta/navsat` retained `11` stale native Gazebo publishers.
4. **Disjoint regions only:** Simultaneous navigation (`R9`/`R10`) operated inside disjoint allowed boxes (`x ≤ 18 m` vs `x ≥ 20 m`). Cooperative fleet planning, shared-map fusion, and inter-robot collision avoidance were explicitly out of scope.
5. **Historical odometry collapse mechanism:** Task 43's `0.8619–0.8862` `terra/GT` drop was stronger than Task 44/45's controlled baseline (`0.9274–0.9422`) because heavier synchronous SBLP/param-dump load produced more out-of-phase zero-delta `joint_states` ticks.
