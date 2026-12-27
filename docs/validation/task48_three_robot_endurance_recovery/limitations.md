# Task 48 Limitations

1. **Historical Alpha `60.263 m/s²` IMU event (`P0.17`):** **INCONCLUSIVE** — Task 47 did not record native Gazebo IMU or contact traces at `sim_s = 66407.55`.
2. **Obstacle-blocked `135°` return (`A4`/`CT_heldout_135`):** Legitimately aborts under both baseline and candidate due to a real obstacle within `0.044–0.147 m` of the swept Ackermann footprint (`clear_turn` safety gate stayed OFF).
3. **Return-leg physical vs estimated goal offset (~2.2 m):** Under `2.0 m` Nav2 estimated tolerance, wide `148°` loop returns can settle ~`0.15–0.25 m` outside `2.0 m` physically due to accumulated map-frame localization error.
4. **Native Gazebo NavSat publisher leak:** Continues leaking `+1` native publisher per robot spawn/despawn.
5. **Single 60 s repetition per scaling point:** P8 resource scaling used one 60 s stationary and one 60 s moving window per robot count (`0, 1, 2, 3`) due to campaign runtime.
6. **Exact TF share:** Remains low under asynchronous lookup against lagging `map->odom` TF updates; fallback availability is never reported as exact coverage.
