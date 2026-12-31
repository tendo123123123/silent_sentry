# Task 51 — Remaining Engineering Limitations

- **Simulation only:** All evidence originates from headless Gazebo Harmonic `thar_desert`; no physical rover trials.
- **Subsampled LiDAR coverage:** Recorded at `1.0 sim Hz`, `1°` azimuth nearest-hit (`<= 360` pts/scan, `max_range=12.0 m`), trading full 3D density for bounded disk/CPU overhead.
- **Native Gazebo NavSat publisher leak:** Known persistent `+1`/spawn simulator leak remains external to ROS node cleanup (IMU remains `0/0/0`).
- **Single-region autonomy:** Coordinated dynamic region reallocation, load balancing, and peer-aware coverage handoff remain future work.
