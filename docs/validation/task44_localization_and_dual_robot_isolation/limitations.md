# Task 44 Limitations

1. **Rigid-wheel vs Bekker sinkage offset (~−4.4%):** Gazebo simulates rigid non-sinking wheels (`r = 0.1750 m`), while the Bekker model uses `r_eff = 0.1673 m` (`0.9560×`). `zero_delta_debounce_s=0.10` removes the spurious zero-delta/accel-clip loss, recovering `terra/GT = 0.9555–0.9678`, leaving only the physical model mismatch.
2. **Native Gazebo NavSat leak on despawn:** In P5 `D5`, `/beta/imu` dropped cleanly to `0` native publishers after Beta despawn, whereas `/beta/navsat` retained `5` stale publishers.
3. **P5 is stationary isolation only:** Simultaneous multi-robot autonomous navigation (`nav2_trn.launch.py` namespaced remapping + collision avoidance) was explicitly out of scope.
4. **APF obstacle dead-ends / timeouts:** On `seed101_short` (both variants timed out at 120 s near `(-7.3, 6.4)`) and `heldout_ne` (both variants aborted around 14 m from goal), APF navigation behavior remained frozen as required.
5. **Residual `[STALL]` diagnostics under `deb=0.10`:** Debounce cut `[STALL]` lines roughly in half on 80 m routes (`57→27`, `59→35`, `16→0`), but Bekker slip-ratio estimation still flags `[STALL]` during normal cruising due to gravity/slope acceleration sensitivity.
