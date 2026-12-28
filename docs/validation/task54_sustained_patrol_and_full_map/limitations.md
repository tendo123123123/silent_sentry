# Limitations

- Native Gazebo NavSat publishers persist externally on `/alpha/navsat`, `/beta/navsat`, `/gamma/navsat` (never consumed by Silent Sentry).
- Whole-map `600 s` / `1200 s` runs at ~`0.63–0.66 RTF` cover only a small fraction (`1.32–2.44%`) of the `270,000 m²` map per run due to the frozen `0.5 m/s` APF max forward velocity.
- Notable whole-map localization outliers remain: `W3/gamma` (`11.4045 m` RMSE), `W4/beta` (`6.3987 m`), and `W4/gamma` (`6.0567 m`), even with `0` runtime EMCON faults and `0` geofence crossings.
- Although the 2.5 m exclusion radius completely eliminated repeated recovery destinations (`34/34` unique targets, `0` duplicates vs `9/18` duplicates in Task 53), physical recovery escapes remained `0/34` (`15` robots safely entered `SAFE_HOLD` containment when no navigable escape corridor existed).
- Within the session wall-clock budget, legacy-region `group_c`, `group_d`, `group_v` reruns and `F2` reps `2–3` were omitted after completing `F2_120s` (`r1`), `J10`/`E12`, `U1–U2`, `W0`, `W1_shared_boundary`, `W2–W4`, and `W5_endurance` (`1200 s`).
