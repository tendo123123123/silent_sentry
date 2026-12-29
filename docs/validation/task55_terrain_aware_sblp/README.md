# Task 55 — Terrain-Aware Stochastic Waypoint Generation (TA-SBLP)

- **Baseline Commit (Task 54 M3):** `4bda5328f2c9d34df3dd13a9a4ba732667e8337c`
- **Code Commit:** `4bee2c6567602afc7e1b289451970133425efffe`
- **Controlled Natural-Terrain Traversals (`P1`):** `24`
- **Fleet/Fixture Live Sessions:** `16` (`Replay v14: 14/16 PASS`)
- **Regressions (`ROS_DOMAIN_ID=99`, XML-backed):** `648/648` PASS
- **Whole-Map Matched + Held-Out Comparison (Task 55):**
  - **Baseline (`enable_terrain_aware_sblp=false`):** `stoch=68/111 (61.3%)`, `<=2 m=49/111 (44.1%)`, `aborts=32`, `3-bot=1076.2/3125.3 s (34.4%)`, `crossings=0`, `speed_viol=0`
  - **TA-SBLP (`enable_terrain_aware_sblp=true`):** `stoch=85/134 (63.4%)`, `<=2 m=66/134 (49.3%)`, `aborts=41`, `3-bot=1966.5/4800.0 s (41.0%)`, `crossings=0`, `speed_viol=0`
- **Historical Task 54 `W2–W5` Reference:** `54/85` (`63.53%`) succeeded, `43/85` (`50.59%`) `<=2 m`, `854.85/2999.48 s` (`28.50%`) 3-robot simultaneous patrol.
