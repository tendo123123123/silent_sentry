# Task 43 — Localization Profile Regression, Continuous Production SBLP & Geofence Safety Closure

- **Selected profile:** `task24`
- **Production SBLP (`7` sessions):** `3/3 SUCCEEDED=4/7`, `3/3 phys<=2m=1/7`, waypoints gen=`21`, SUCCEEDED=`18`, CANCELED=`1`, `<=1m=4`, `<=2m=7`, total GT path=`810.5675 m`
- **Live dynamic geofence:** `8/8` passed
- **Strict v2 replay:** `18/18` (`stop_verifier_executions=18`, `all_ok=True`)
- **9-suite regression (`ROS_DOMAIN_ID=99`):** `451/451`

## Final Decisions

| # | Question | Verdict | Evidence |
|---|---|---|---|
| 1 | Did Task 42 accidentally use older localization settings? | **SUPPORTED** | Task 42 omitted `localization_profile`, inheriting `custom` (reverting 6 fixes relative to Task 30's `task24`). |
| 2 | Which effective parameters differed from Task 30? | **SUPPORTED** | 7 parameters: `use_local_elevation_tracking`, `height_gate_after_gravity`, `ground_height_min`, `ground_height_max`, `rolling_submap_distance`, `use_trn_z_prior`, `align_trn_rp_to_ahrs`. |
| 3 | Does controlled evidence establish the cause of the seed-42 discrepancy? | **SUPPORTED** | See `profile_comparison_results.csv` and `fig02–fig06` (3 alternating reps each). |
| 4 | Which profile is best supported across the tested routes? | **SUPPORTED** | Selected profile: `task24` (chosen from controlled P1 evidence prior to P5 campaign). |
| 5 | How many genuine waypoints were generated and completed? | **SUPPORTED** | Generated=`21`, SUCCEEDED=`18`, CANCELED=`1` (`810.5675 m` total GT path). |
| 6 | How many achieved physical arrival <=1m and <=2m? | **PARTIALLY SUPPORTED** | `phys<=1m`: `4/21`, `phys<=2m`: `7/21`. |
| 7 | How many complete 3-waypoint sessions achieved all 3 physical arrivals <=2m? | **PARTIALLY SUPPORTED** | `1/7` sessions (`3/3 SUCCEEDED`: `4/7`). |
| 8 | How many cancellations were experimental time-budget effects? | **SUPPORTED** | Canceled=`1` (`term_reason_cls` logged per session). |
| 9 | Are full-footprint candidate checks verified? | **SUPPORTED** | Both seed-7 and `(9.31,0,0)` camera bumper counterexamples rejected under `ALPHA_FULL_COLLISION_BOUNDS`. |
| 10 | Are dynamic geofence lifecycle events correctly recorded? | **SUPPORTED** | Live fixtures `8/8` passed (including fixed `G9` event emission); `G7/G8` verified in callback unit tests. |
| 11 | Were any actual movement-induced boundary crossings observed? | **SUPPORTED** | `movement_induced_crossings=0` across all production sessions (`G5` excursion classified as `update_induced_exclusion`). |
| 12 | Were all termination stops independently replayed? | **SUPPORTED** | `stop_verifier_executions=18`, `passed=18/18`. |
| 13 | Did every deliberate corruption test fail as intended? | **SUPPORTED** | All 7 Task 43 external corruption tests fail `verify_session_strict_v2()`. |
| 14 | What remains unresolved in dense natural vegetation? | **INCONCLUSIVE** | `B5_dracaena` remains blocked by close rear obstacle returns (`APF: no clear forward or permitted reverse arc`). |
| 15 | Is the single-robot baseline reliable enough to begin isolated multi-robot testing? | **PARTIALLY SUPPORTED** | Profile=`task24`, `3/3<=2m=1/7`, `stops=7/7`, `tests=451/451`. |

## Artifacts

- [p0_audit_report.md](p0_audit_report.md)
- [metrics.json](metrics.json) · [regression_test_results.json](regression_test_results.json) · [replay_verification.json](replay_verification.json)
- [profile_comparison_results.csv](profile_comparison_results.csv) · [production_sblp_sessions.csv](production_sblp_sessions.csv) · [production_sblp_waypoints.csv](production_sblp_waypoints.csv) · [geofence_lifecycle_results.csv](geofence_lifecycle_results.csv)
- Figures: `figures/fig01_profile_differences.png` … `figures/fig15_regression_matrix.png`
