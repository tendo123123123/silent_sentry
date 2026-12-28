# Confirmed Defects & Status

- `P0.5` `max_allowed_speed_mps` unconsumed → **FIXED** (`apf_controller.cpp`, verified live).
- `P0.6` `inward_only` unconsumed → **FIXED** (`geofence_supervisor.hpp` + `apf_controller.cpp`).
- `P0.7` `fuser/correction_diag` schema mismatch → **FIXED** (`pred_xyzy`/`opt_xyzy`/`corr_xyzy`, verified live nonzero jumps).
- `P0.8` fake initial `trn_age_s=0.0` → **FIXED** (`activation_s_` fallback).
- `P0.9` un-wired `zero_wheel_feedback_fault` → **FIXED** (`joint_states` subscription).
- `P0.10` EMCON blind message counter → **FIXED** (`feedback_health.hpp`, 6-joint validation).
- `P0.2`/`P0.3` repeated recovery targets & single-point corridor → **FIXED** (2.5 m exclusion + full slice check).
- `P0.13` Replay v12 blind spots → **FIXED** (`task54_replay_v13.py`).
