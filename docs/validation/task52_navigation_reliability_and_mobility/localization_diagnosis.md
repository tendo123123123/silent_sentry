# Task 52 — Localization Divergence Diagnosis (P2)

Direct reconstruction of Task 51 `D1/α` (`16.6029 m` RMSE), `U1/β` (`17.5248 m` RMSE), and `D1/β` (`6.5949 m` RMSE) established:
- Post-termination static drift was `<= 0.091 m` across all 6 robots.
- During active immobilization, steered wheels spun at `0.08–0.24 m/s` (`|ω_kin| = 1.2–3.7 deg/s`) while IMU gyro Z read `0.0–0.2 deg/s` (`< 10%` of kinematic prediction) for `60 s`.
- `terramechanic_core.py` never zeroed `v_encoder` on stall, and `fuser_node.cpp` integrated `ds = vx * dt` blindly into `pure_odom_to_base_`.
- Task 52 adds a pure-physics wheel-vs-IMU yaw stall gate (`|ω_imu| < 0.12 |ω_kin|` sustained `>= 3.0 s`) with zero ground-truth input.
