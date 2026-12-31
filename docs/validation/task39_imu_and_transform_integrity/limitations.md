# Task 39 Limitations

- The persistent headless `thar_desert` world was intentionally NOT restarted per permanent operating rules; therefore `alpha` fixtures still experience the pre-existing zombie `/alpha/imu` publisher while `beta` control fixtures provide zombie-free ground-level comparison inside the same world.
- Historical Task 38 `M3_reverse` single-cell disagreement cannot be causally reconstructed at point level because Task 38 saved only `last_scan_points.npy` (where Mode A == Mode B == Costmap had 0 disagreements). The synthetic boundary fixture (`m3_boundary_synthetic.json`) demonstrates numerical threshold sensitivity only and is NOT presented as proof of the historical Task 38 event.
- Historical Task 27/28 odometry failures predate the `2026-12-23T16:58:17Z` zombie IMU instance and are NOT attributed to it.
- `use_acquisition_time_tf` remains configurable (`false` default) for baseline reproducibility until long-duration navigation regression confirms zero unintended drop-rate side effects.
- Ground truth remained strictly evaluation-only throughout.
