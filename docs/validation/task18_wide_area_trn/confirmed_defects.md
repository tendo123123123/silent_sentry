# Task 18 — Confirmed Defects, Fixes & Open Limitations

## Fixed in `fd31b99`
1. **Ambiguous rejections still corrupted persistent particle weights & triggered resampling (`trn_core.cpp`):** Previously, `!unambiguous` observations still overwrote `particles_[i].weight` and called `systematic_resample()`. Now prior weights are restored and resampling is skipped whenever an observation is rejected.
2. **Circular `mode_mass` missed elongated 1D dune-ridge ambiguity (`trn_core.cpp`, `trn_slam.yaml`):** Terrain structure tensor confirmed median alignment of `7.9°–11.5°` between weak terrain-gradient axes and posterior major uncertainty axes on held-out routes. Added covariance eigen-decomposition (`lam_major`, `lam_minor`, `anisotropy`, `major_axis_deg`) with CAL-derived limits (`max_posterior_lambda_major = 2.0`, `max_posterior_anisotropy = 5.0`, `max_match_residual_m = 0.12`), slashing held-out max errors by `56.8%–63.3%` (`H1: 6.26 → 2.71 m`, `H2: 6.40 → 2.35 m`).
3. **Local gyro-referenced AHRS yaw (`use_mag: False`) fought world-frame TRN yaw (`se3_fuser_core.cpp`, `factor_graph.yaml`):** Decoupling `ahrs_yaw_sigma = 1e6` (keeping roll/pitch anchored at `0.05 rad`) cut world-frame yaw RMSE on `E_mixed_600s` by `-53.7%` (`3.54° → 1.64°`), on `F_mixed_repeat_600s` by `-49.3%` (`3.48° → 1.77°`), and on `H2_holdout_wide_360s` to `1.84°` (vs `filt_odom` `2.83°`, Task 17 `3.77°`).
4. **Missing SPD covariance check (`fuser_node.cpp`):** Added symmetrization and strict positive-definiteness validation before calling GTSAM.

## Remaining Open Limitations
- **Terrain snags during wide-area open-loop driving:** `H1` (`152.2 s`) and `H3` (`215.3 s`) hit terrain snags and were safely terminated by Watchdog v3 (`H3` exit residual wheel vel `2.219 rad/s`).
- **Overconfident minor-axis covariance on steep unseen slopes:** Task 17 `holdout_E` had `mean_nis = 15.27` (`min_1sig = 3.6%`). Spatial correlation across `~400` DEM cells is not yet modeled in the likelihood temperature.
- **Unbounded iSAM2 memory growth:** `RSS_MiB = 38.3 + 0.118 * keyframes` across `n = 1,944` samples (no fixed-lag smoother yet).
- **World-frame `map` RMSE slightly trails `filt_odom` on `H1`/`H4` during initial convergence:** Because `alpha` spawns at `+4.454°` without a compass, TRN needs `~40–90 s` of motion to absorb the initial yaw offset into `map→odom`.
