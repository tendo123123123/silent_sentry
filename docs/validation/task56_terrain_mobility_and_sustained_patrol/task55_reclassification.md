# Task 55 Independent External-Review Audit

| Finding | Verdict | Evidence |
|---|---|---|
| `P0.1` | **CONFIRMED** | base=6 sessions/3125.29s vs tasblp=7 sessions/4800.00s; W5 lacks fresh baseline; W3_baseline only 125.29s |
| `P0.2` | **CONFIRMED** | H1-H3 base={'stoch_n': 59, 'stoch_suc': 37, 'stoch_ab': 16, 'stoch_s2': 24, 'dur3_s': 828.48, 'path_m': 1035.34, 'moving_s': 2779.08, 'sh_s': 1334.39, 'proj_m2': 15528.0, 'gt_ref_m2': 14860.0} ta={'stoch_n': 50, 'stoch_suc': 32, 'stoch_ab': 14, 'stoch_s2': 25, 'dur3_s': 863.22, 'path_m': 815.87, 'moving_s': 2308.12, 'sh_s': 974.09, 'proj_m2': 12600.0, 'gt_ref_m2': 11880.0} delta_path=-21.20% delta_mov=-16.95% delta_gt_m2=-20.05% |
| `P0.3` | **CONFIRMED** | W5_tasblp/alpha: gap_after_last_term=1020.06s evs={'DISPATCHED': 1, 'ACCEPTED': 1, 'ABORTED': 1, 'NO_VALID_WAYPOINT': 510} no_valid_n=510 sample='TA-SBLP candidate exhaustion after 64 draws ({'terrain_lethal': 64})' log_hints=["[sblp_goal_generator-1] [WARN] [1798536720.173335983 |
| `P0.4` | **CONFIRMED** | H2_tasblp/gamma: gap_after_last_term=520.54s evs={'DISPATCHED': 2, 'ACCEPTED': 2, 'SUCCEEDED': 2, 'NO_VALID_WAYPOINT': 261} no_valid_n=261 sample='TA-SBLP candidate exhaustion after 64 draws ({'terrain_lethal_footprint': 25, 'terrain_lethal': 39})' log_hints=["[sblp_goal_generato |
| `P0.5` | **CONFIRMED** | W5_tasblp/gamma: gap_after_last_term=980.14s evs={'DISPATCHED': 5, 'ACCEPTED': 5, 'ABORTED': 5, 'FAILURE_DETECTED': 1, 'RECOVERY_PENDING': 1, 'RECOVERY_STARTED': 2, 'RECOVERY_FAILED': 2, 'SAFE_HOLD_ENTERED': 1} no_valid_n=0 sample='' log_hints=['[sblp_goal_generator-1] [INFO] [17 |
| `P0.6` | **CONFIRMED** | W5_tasblp moving_s={'alpha': 57.81, 'beta': 758.85, 'gamma': 0.2}; min_bound=0.2s vs planner 3bot=169.50s |
| `P0.7` | **CONFIRMED** | W3_baseline credited_mw=125.29s path=3.28m BUT action_span=598.30s (23 stoch acts, 13 suc); root_cause=first_acts max() across late/early ACTIVE/sr_list |
| `P0.8` | **CONFIRMED** | sum_regions=173894m2 vs whole_map=178028m2 diff=4134m2 (hardcoded 178028.0 in task55_report.py) |
| `P0.9` | **CONFIRMED** | px=51 cost=0.800000011920929 TerrainFeatureMap.trav=True SBLPCore=False(terrain_lethal) eval_route=False(terrain_lethal_footprint) |
| `P0.10` | **CONFIRMED** | smooth_plane_raw_std_3m={'0deg': 0.0, '22deg': 0.3299, '22.5deg': 0.3382, '25deg': 0.3807} (nonzero on zero-residual planes!) |
| `P0.11` | **CONFIRMED** | n=24 suc=21 ge4m=21 both=20 or=22 |
| `P0.12` | **CONFIRMED** | task55_p1_capability.py spawned fwd and rev at SAME start point facing +yaw/-yaw (two disjoint 8 m rays, NOT A->B then B->A same corridor) |
| `P0.13` | **CONFIRMED** | P10_fwd={'phys_dist_m': '0.017', 'along_track_m': '0.009', 'wheel_speed_mps': '0.165', 'slip_proxy': '0.994', 'status': 'SUCCEEDED'} |
| `P0.14` | **CONFIRMED** | n_suc_gt10m=6: W5_tasblp/beta/w010=21.94m, W3_tasblp/gamma/w003=13.27m, W3_tasblp/gamma/w004=13.08m, W3_tasblp/gamma/w005=12.97m, W3_tasblp/gamma/w006=10.60m, W3_tasblp/gamma/w007=12.73m |
| `P0.15` | **CONFIRMED** | n_inf_selected=5; 25deg_synth: eligible=True class=INFEASIBLE reason=ok |
| `P0.16` | **CONFIRMED** | continuous barrier y=[1,2]: exit_ok_frac=1.0 (jumped straight over 1-cell barrier to 6 m endpoint!) |
| `P0.17` | **CONFIRMED** | counts={'SUCCEEDED': 85, 'ABORTED': 41, 'CANCELED': 8} mean_risk={'SUCCEEDED': 0.3857, 'ABORTED': 0.4251, 'CANCELED': 0.4894} roc_auc_ab_vs_suc=0.5719 |
| `P0.18` | **CONFIRMED** | sel_records=143 total_draws=2337 archived=2096 missing=241 truncated_selections=21 |
| `P0.19` | **CONFIRMED** | task55_replay_v14.py skipped selected_draw_i missing/absent, negative/NaN prob individual checks, sum-preserving swap, seed/coord regeneration; test_task55_integrity.py had 8 mutation branches (not 24) |
| `P0.20` | **CONFIRMED** | task55_report.py sets escaped=(status=='SUCCEEDED'); W3_baseline/gamma recovery=[{'grp': 'W3', 'variant': 'baseline', 'tag': 'W3_baseline', 'robot': 'gamma', 'wp_id': 'W3_baseline_gamma_seed709_w008', 'status': 'ABORTED', 'escaped': 'False'}, {'grp': 'W3', 'variant': 'baseline', 'tag': 'W3_baseline', 'robot': 'gamma', 'wp_id': 'W3_baseline_gamma_seed709_w009', 'status': 'SUCCEEDED', 'escaped': 'True'}] (status=SUCCEEDED with ~6.06 m phys error!) |
| `P0.21` | **CONFIRMED** | task55_report.py cross_file_consistency.json only compared DISPATCHED wp_id sets vs trace wp_id sets (no numerical totals/coverage/window cross-checks) |
