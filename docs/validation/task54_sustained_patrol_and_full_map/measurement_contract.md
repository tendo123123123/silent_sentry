# Measurement Contract & Replay v13

- Authoritative mission window bounded by `[max(first_ACTIVE), min(stop_req, start + target_sim_s)]`.
- `task54_replay_v13.py` runs in a separate OS process after files finalize, wrapping v12 plus all 9 `P0.13` corruptions (UUID match, missing accept/terminal, single wheel sample, missing `final_verified_stop_sim_s`, moving wheel in stop tail, missing `polygon_timeline`, missing `fleet_patrol_availability`, zero sustained dwell).
- Negative controls: `test_task54_m1.py` (3/3 PASS).
