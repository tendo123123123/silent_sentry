# Task 38 Limitations

1. **Active `tf2::TimePointZero` lookup remains unchanged** in `ugv_obstacle_node` (measured during moving runs in `transform_availability.csv` and `fig04`).
2. **Mode A vs Mode B tiny boundary differences** (if nonzero) reflect float32 vs float64 arithmetic near `tau_prior_eff` and `cell_size` bin boundaries — reported honestly without hiding.
3. **IMU effective rate capped at `80.2–90.2 Hz` unique-stamp rate** vs `400 Hz` configured in URDF, with **`~50%` duplicate `/imu` timestamps** observed even with `full_loc=False` (`M5`: `343/692` dup).
4. **`/scan/obstacles` intentionally drops `intensity` and `ring`** (`point_step: 32 -> 16` bytes).
5. **`M5_inclined_stationary` uses static nominal `R=P=0` TF** (no GT fed into production).
