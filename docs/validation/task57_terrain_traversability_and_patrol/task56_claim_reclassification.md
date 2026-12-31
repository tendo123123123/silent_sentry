# Task 56 Claim Reclassification (Independent P0 Audit)

Audited against pinned Task 56 commit `b6d6028c697932521acbcbcc01230c51c62ec265` (frozen code `eb829e620cb444323a4f67a431014a7ce2d2184f`).

| ID | Verdict | Summary |
| --- | :---: | --- |
| `P0.1` | **CONFIRMED** | base={'stoch_total': 62, 'stoch_suc': 44, 'stoch_ab': 13, 'le2m': 32, 'le1m': 7, 'path_m': 1025.37, 'mov_s': 3072.18} ta={'stoch_total': 70, 'stoch_suc': 43, 'stoch_ab': 24, 'le2m': 29, 'le1m': 12, 'path_m': 817.55, 'mov_s': 2267.54} delta_path=-20.27% delta_mov=-26.19% |
| `P0.2` | **CONFIRMED** | mov0 N1:12.9->419.14 N2:164.32->165.76 N3:11.4->14.8 total:188.62->599.7; N1_t56_a6 plan_0_s=0.0; pose_gaps={'alpha': {'n': 44677, 'max_dt_s': 0.03}, 'beta': {'n': 44083, 'max_dt_s': 4.56}, 'gamma': {'n': 39392, 'max_dt_s': 0.03}} |
| `P0.3` | **CONFIRMED** | mov3 N1:81.14->29.38(-51.76) N2:165.32->137.88(-27.44) N3:27.12->176.02(+148.90); N3 drives >100% of net unseen mov3 gain (+148.90 vs net +69.70s) |
| `P0.4` | **CONFIRMED** | W5_t56_a6 alpha=(2suc,22.825m,58.0s,sh=831.87s) beta=(10suc,240.843m,sh=576.86s) gamma=(27suc,461.696m,1171.66s,share=63.7%) |
| `P0.5` | **CONFIRMED** | N1_beta: 231.977m/11suc -> 2.992m/0suc; N2_beta: 171.379m/7suc -> 56.087m/0suc |
| `P0.6` | **CONFIRMED** | gt10m=[('N1_t56_a6', 'alpha', 'N1_t56_a6_alpha_seed2203_w007', 16.868), ('N1_t56_a6', 'alpha', 'N1_t56_a6_alpha_seed2203_w010', 32.7551), ('N1_t56_a6', 'alpha', 'N1_t56_a6_alpha_seed2203_w012', 50.9091), ('N2_baseline', 'gamma', 'N2_baseline_gamma_seed2711_w010', 13.3441)]; N1_t56_a6/alpha_rmse=30.1383m; N2_t56_a6/alpha_rmse=21.8273m |
| `P0.7` | **CONFIRMED** | aucs={'W3': 0.9085, 'W5': 0.8718, 'W3_W5': 0.9, 'N1': 0.5, 'N2': 0.8148, 'N3': 0.587, 'N1_N3': 0.6594, 'overall': 0.7663, 'N1_N3_phys_gt2m': 0.603, 'overall_phys_gt2m': 0.6593} |
| `P0.8` | **CONFIRMED** | obs_risk_sweep={0: {'eligible': True, 'risk': 0.358392, 'cls': 'MODERATE_RISK'}, 1: {'eligible': True, 'risk': 0.345863, 'cls': 'MODERATE_RISK'}, 2: {'eligible': True, 'risk': 0.512529, 'cls': 'MODERATE_RISK'}, 3: {'eligible': False, 'risk': 1.0, 'cls': 'INFEASIBLE'}} non_monotonic=True |
| `P0.9` | **CONFIRMED** | latest_tf=True yaw_only_2d=True order_stride=True empty_cloud_accepted=True empty_frame_treated_as_world=True |
| `P0.10` | **CONFIRMED** | sblp_goal_generator records all SUCCEEDED unconditionally as positive and ABORTED as NO_FEASIBLE_ARC (mem_hook=False); false wheel-spin SUCCEEDED contaminates memory |
| `P0.11` | **CONFIRMED** | N3_t56_a6/alpha no_valid_wp=208 consec_no_wp_values=[1, 2, 3] recovery_dispatches=0 (begin_goal rejects recovery while state==ACTIVE and resets counter) |
| `P0.12` | **CONFIRMED** | C05_rev_disp=7.268m (intended=(360.371,77.501) rec=(361.437,70.312)); C06_rev_disp=5.303m (intended=(21.816,-70.391) rec=(21.761,-75.694)); P4 threshold used 2.5m vs standard 2.0m |
| `P0.13` | **CONFIRMED** | blank_rows=30/30; producer_keys={'proj_top_keys': ['absence_interval_s', 'available', 'coverage_type', 'fleet_union', 'per_robot', 'resolution_m'], 'dual_alpha_keys': ['area_diff_m2', 'est_in_region_m2', 'false_placement_est_only_m2', 'intersection_m2', 'iou', 'missed_ref_only_m2', 'ref_in_region_m2', 'union_m2']} |
| `P0.14` | **CONFIRMED** | check_numerical_consistency_on_1_of_10_empty_actions={'ok': True, 'errors': []} (uses > instead of !=) |
| `P0.15` | **CONFIRMED** | exhausted_pools_not_archived=True; v15_checks_selected_prob=False; v15_checks_u_sel=False; 3717/3717 covers dispatched TA selections only, not NoValidWaypoint exhausted pools |
| `P0.16` | **CONFIRMED** | Task 56 baseline is terrain-gated SBLP (use_terrain_gating=true, enable_terrain_aware_sblp=false, enable_detrended_roughness=false); NOT matched to Task 55 historical runs; W2/W4 were omitted from Task 56 live runs |
| `P0.17` | **CONFIRMED** | recovery t56_a6=0/20 baseline=0/14 (zero successful recoveries across entire Task 56 campaign) |
| `P0.18` | **CONFIRMED** | uses_min_first_active_not_all_ready=True; retains_stale_phys_err_on_invalid_interp=True |

## Decision

- **`t56_a6` is NOT promoted to production default.** It remains an experimental candidate pending Task 57 P1–P9 fixes and fresh held-out `H1–H3` validation.
- **`N1–N3` are reclassified as historical development cases** (no longer unseen).
- **`3,717/3,717` proposal archival** applies strictly to *dispatched* TA-SBLP selections and excludes exhausted pools that raised `NoValidWaypoint`.
