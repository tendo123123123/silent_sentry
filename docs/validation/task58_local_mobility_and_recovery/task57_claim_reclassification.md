# Task 57 Claim Reclassification (Independent Task 58 P0 Audit)

Audited against pinned Task 57 commit `cf0e6964af799aca85feef558e7139d4c4422fd3` (frozen code `916a08a65efdc45d972176aea1071bb4b81adb18`).

| ID | Verdict | Actual Evidence |
| --- | :---: | --- |
| `P0.1` | **CONFIRMED** | base={'path': 266.051, 'cov': 3844.0, 'mov_s': 771.78, 'mov0': 201.4, 'mov3': 139.62} cand={'path': 31.1196, 'cov': 980.0, 'mov_s': 127.42, 'mov0': 526.5, 'mov3': 0.0} |
| `P0.2` | **CONFIRMED** | H2=0.0021m/cov=104.0 H3=0.0021m/cov=104.0 diag={"H2_t57_a5": {"n_apf": 385, "max_v_cmd": 0.4636, "nz_v_cmd": 385, "max_w_cmd": 0.0744, "nz_w_cmd": 385, "gf_caps": [-1.0], "max_obs" |
| `P0.3` | **CONFIRMED** | n=6 exit1=6 aborted=6 obs_free=5 h2_w002={'tag': 'H2_t57_a5', 'group': 'H2', 'split': 'heldout', 'robot': 'beta', 'wp_id': 'H2_t57_a5_beta_seed3511_w002', 'selected_risk': '0.24399 |
| `P0.4` | **CONFIRMED** | {'drop_H1_baseline': (12, 1005.48, 5040.0), 'drop_H1_t57_a5': (8, 993.45, 5472.0), 'drop_H2_baseline': (7, 897.15, 5364.0), 'drop_H2_t57_a5': (19, 2006.1, 10296.0), 'drop_H3_baseli |
| `P0.5` | **CONFIRMED** | per_bot={'alpha': 49.62, 'beta': 97.11, 'gamma': 113.56} tot=260.29 fleet_any_unk=114.26 |
| `P0.6` | **CONFIRMED** | {'window_s': 600.0, 'durations_s': {'0': 600.0, '1': 0.0, '2': 0.0, '3': 0.0}, 'any_unknown_s': 600.0, 'sum_per_robot_moving_s': 0.0, 'weighted_simul_moving_s': 0.0, 'conservation_ |
| `P0.7` | **REFUTED** | sample_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10] n_ta_live=71 sample_err=[] current_v16_accepts_1_based=True |
| `P0.8` | **CONFIRMED** | miss_cxy=[] alt_risk=[] alt_probs=[] |
| `P0.9` | **CONFIRMED** | summary={'enable_failure_recovery': True, 'max_consecutive_aborts_cfg': 3, 'max_recovery_attempts_cfg': 2, 'max_consecutive_aborts_seen': 0, 'recovery_attempts': 2, 'successful_rec |
| `P0.10` | **CONFIRMED** | t57_a5=0/18 baseline=0/12 |
| `P0.11` | **CONFIRMED** | rmse=15.3042 |
| `P0.12` | **CONFIRMED** | y_start=-0.179443 y_end=-0.187600 y_mid=0.109589 exit_count=1 |
| `P0.13` | **CONFIRMED** | blank=21/21 |
| `P0.14` | **CONFIRMED** | found=True (unclipped scans/actions/apf recorded) |
| `P0.15` | **CONFIRMED** | {'ok': True, 'errors': []} |
| `P0.16` | **CONFIRMED** | req=24 stable=21 c10=ABORTED/err=2.393/ok2=False/ok2.5=True |
| `P0.17` | **CONFIRMED** | raises_without_pool=True |
| `P0.18` | **CONFIRMED** | A2/A3/A4 live ablations, W3/W5/N1/N2 t57_a5 reruns, live shadow slip-detector validation, live recovery escape validation |

## Held-Out Risk ROC-AUCs (Recomputed)

`{"H1_status": 0.5614, "H1_phys": 0.6346, "H2_status": 0.8889, "H2_phys": 0.8889, "H3_status": 0.7917, "H3_phys": 0.9444, "ALL_HO_status": 0.7547, "ALL_HO_phys": 0.798}`

## P0.2 Beta Forensic Summary (`H2_t57_a5` & `H3_t57_a5`)

```json
{
  "H2_t57_a5": {
    "n_apf": 385,
    "max_v_cmd": 0.4636,
    "nz_v_cmd": 385,
    "max_w_cmd": 0.0744,
    "nz_w_cmd": 385,
    "gf_caps": [
      -1.0
    ],
    "max_obs": 24,
    "apf_keys": [
      "actual_yaw_deg",
      "arc_avoiding",
      "arc_clearance_m",
      "arc_k",
      "arc_reverse",
      "arc_valid",
      "clear_turn_active",
      "desired_heading_deg",
      "f_att",
      "f_mag",
      "f_rep",
      "f_slope",
      "geofence_active",
      "geofence_blocked_arcs",
      "geofence_min_sd_m",
      "geofence_poly_ver",
      "gf_inward_only",
      "gf_margin_m"
    ],
    "apf_sample": {
      "v_cmd": 0.25,
      "w_cmd": -0.0744,
      "gf_speed_cap_mps": -1.0
    },
    "apf_reasons": [],
    "emcon_log_hits": 1,
    "n_dispatched": 5,
    "first_pose": {
      "x": 5.0,
      "y": -4.153847691266611e-21,
      "z": 8.167019999999999,
      "yaw": -7.933925013659224e-22
    }
  },
  "H3_t57_a5": {
    "n_apf": 389,
    "max_v_cmd": 0.4528,
    "nz_v_cmd": 389,
    "max_w_cmd": 0.0744,
    "nz_w_cmd": 389,
    "gf_caps": [
      -1.0
    ],
    "max_obs": 24,
    "apf_keys": [
      "actual_yaw_deg",
      "arc_avoiding",
      "arc_clearance_m",
      "arc_k",
      "arc_reverse",
      "arc_valid",
      "clear_turn_active",
      "desired_heading_deg",
      "f_att",
      "f_mag",
      "f_rep",
      "f_slope",
      "geofence_active",
      "geofence_blocked_arcs",
      "geofence_min_sd_m",
      "geofence_poly_ver",
      "gf_inward_only",
      "gf_margin_m"
    ],
    "apf_sample": {
      "v_cmd": 0.2624,
      "w_cmd": -0.0625,
      "gf_speed_cap_mps": -1.0
    },
    "apf_reasons": [],
    "emcon_log_hits": 1,
    "n_dispatched": 5,
    "first_pose": {
      "x": 5.0,
      "y": -4.153847691266611e-21,
      "z": 8.167019999999999,
      "yaw": -7.933925013659224e-22
    }
  }
}
```
