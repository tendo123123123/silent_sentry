# Task 64 — Historical Mode A & Mode B Attribution (`P1.8`, `P3`)

All `18` retained Task 60 `loc.log` files exist under `T60_campaign_20261231T041829Z/*/loc.log` and contain **`44` `stall gate ACTIVE/CLEARED` log lines**. Wall-clock ROS log timestamps were mapped to exact simulation time using the `679–973` `(wall_s, sim_s)` `[EMCON_DIAG]` anchors inside each robot's co-recorded `controller.log`.

## 1. Mode B (`J3_t60_a3/gamma`) — **`CONFIRMED` Caused by `WheelImuStallGate`**

| Window | Interval (s) | GT Path (m) | Terra Path (m) | Odom Path (m) | Map TF Path (m) | `odom` Unique XY | Gate Active (s) | Gate Windows (`loc.log`) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `mov_1` | `299.09–340.79` | `13.1562` | `12.9417` | `8.3619` | `8.3870` | `45` | **`19.22`** | `321.22–321.23; 321.59–383.84` | **`CONFIRMED`** |
| `mov_2` | `343.79–485.09` | `40.1147` | `31.7317` | `22.6155` | `22.8987` | `198` | **`40.34`** | `321.59–383.84; 484.08–484.39` | **`CONFIRMED`** |
| `mov_3` | `487.09–525.59` | `15.9601` | `15.9570` | `8.2640` | `8.3280` | `37` | **`20.20`** | `505.39–549.96` | **`CONFIRMED`** |
| `mov_4_target` | `528.09–548.59` | `7.3464` | `7.4637` | **`0.0000`** | `0.0669` | **`1`** | **`20.50`** | `505.39–549.96` | **`CONFIRMED`** |
| `zoom_485_555` | `485.00–555.00` | `25.5923` | `25.6026` | `10.3972` | `10.5282` | `47` | **`44.56`** | `505.39–549.96` | **`CONFIRMED`** |
| `freeze_506_550` | `506.09–550.09` | `14.4325` | `14.7749` | **`0.0000`** | `0.1436` | **`1`** | **`43.87`** | `505.39–549.96` | **`CONFIRMED`** |

- **`loc.log` L634 (`mission_t = 505.39 s`):** `Wheel-vs-IMU yaw stall gate ACTIVE (vx=0.387 omega_kin=0.0853 omega_imu=0.0040 accum=3.02s); suppressing phantom translation.`
- **`loc.log` L697 (`mission_t = 549.96 s`):** `Wheel-vs-IMU yaw stall gate CLEARED (omega_kin=0.0000 omega_imu=-0.0000).`
- **Precision qualification (`P1.10`):** `odom_hist` and `terra_hist` are sampled at `~2 Hz` (`0.50 s`) and rounded to `4` decimals (`0.1 mm`). Unchanged archived coordinates alone only show stationarity to `0.1 mm` at `2 Hz`; pairing them with the `loc.log` `ACTIVE/CLEARED` transitions upgrades the `506.09–550.09 s` freeze from correlational observation to **`CONFIRMED` stall-gate suppression**.
- **Important nuance (do not over-attribute to dead zone alone):** During `506–549.5 s`, `cmd_hist` shows continuous `cmd_v ≈ +0.401 m/s` and `cmd_w ≈ +0.088 rad/s`. Thus `gamma`'s suppression occurred while a real steering command produced much higher `ω_kin` than `ω_imu` (understeer / tire-slip / Ackermann steering discrepancy), **not solely** because of the `0.12–0.25` hysteresis dead zone reproduced in P1.1/P1.2. The dead zone bug in `stall_gate.hpp` is independently real and confirmed, and fixing it prevents indefinite latching once active stall evidence ceases; it does not eliminate false triggers caused by genuine `ω_kin` vs `ω_imu` mismatch during commanded turns on sloped/loose terrain (a separate sensor-physics question).

## 2. Mode A (5 Stationary High-Error Intervals) — **Rear-Wheel-Only Spin (`0/5` Four-Wheel Motion)**

| Session / Robot | Interval (s) | GT Path (m) | Terra (m) | Odom (m) | `fl`/`fr` Mean (rad/s) | `bl`/`br` Mean (rad/s) | `all4_pos` / `mixed` | Gate Active (s) | Verdict |
|---|---|---:|---:|---:|---|---|---|---:|---|
| `J1_baseline/gamma` | `294.09–599.79` | `0.6928` | `26.1294` | `26.0812` | `-0.0055 / 0.0000` | `+0.4406 / +0.4488` | `48 / 743` | `0.00` | `CONSISTENT_WITH` rear-wheel spin |
| `J2_baseline/alpha` | `114.66–164.66` | `0.5390` | `11.8289` | `11.8293` | `-0.0114 / -0.0053` | `+1.5579 / +1.2993` | `2 / 1610` | `0.00` | `CONSISTENT_WITH` rear-wheel spin |
| `J2_t60_a3/alpha` | `348.11–599.61` | `0.2089` | `40.9293` | `40.9295` | `-0.0059 / 0.0000` | `+0.9648 / +0.9879` | `0 / 489` | `0.00` | `CONSISTENT_WITH` rear-wheel spin |
| `J3_baseline/alpha` | `195.59–599.59` | `0.3433` | `14.0936` | `13.9462` | `+0.0005 / -0.0008` | `+0.1909 / +0.2289` | `23 / 1287` | `0.00` | `CONSISTENT_WITH` rear-wheel spin |
| `J3_t60_a3/alpha` | `389.39–599.89` | `0.3989` | `73.9640` | `18.9109` | `-0.0032 / 0.0000` | `+2.1338 / +2.1025` | `2 / 119` | `166.84` | `CONSISTENT_WITH` rear-wheel spin |

- **None (`0/5`)** of the Mode A intervals exhibit consistent signed four-wheel motion. All **`5/5`** show stationary passive front wheels (`fl/fr ≈ 0 rad/s`) with spinning driven rear wheels (`bl/br = +0.19 to +2.13 rad/s`) under nonzero commands (`cmd_nonzero = 2,424–15,869`).
- In **`J3_t60_a3/alpha`**, the stall gate **was** active for `166.84 s` and reduced `73.9640 m` of phantom `terra` drift down to `18.9109 m` (`odom_path`), showing the gate worked beneficially during that rear-wheel stall when `|ω_kin| >= 0.015`.
- Because `terramechanic_odometry` tracks driven rear wheels without direct chassis contact/slip sensing, the remaining `4/5` Mode A intervals (`stall_gate_active_s = 0.00 s`) represent the documented limitation of a yaw-rate-only stall gate under straight-line rear-wheel spin.
