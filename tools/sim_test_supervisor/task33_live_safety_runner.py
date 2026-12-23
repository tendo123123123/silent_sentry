#!/usr/bin/env python3
"""Task 33 P2/P5 live safety driver with REAL WatchdogV3 active on moving tests,
source-stamped GzDynamicPoseObserver, true UUID-matched cancellation, and
isolated observer-only telemetry fault injection (never corrupts production sensors!).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import rclpy
from std_msgs.msg import String
from std_srvs.srv import Trigger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_supervisor import ClosedLoopSupervisor  # noqa: E402
from task33_source_pose_observer import GzDynamicPoseObserver  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=[
        "A1_stationary", "A2_motion_wd", "A3_motion_stop_wd", "A4_mid_cancel",
        "B1_obs_interrupt", "B2_obs_frozen",
        "D1_term_before_accept", "D2_term_active", "D3_repeat_term", "D4_post_term_monitor",
    ])
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    obs = GzDynamicPoseObserver("/world/thar_desert/dynamic_pose/info", "alpha")
    obs.start()
    rclpy.init()
    node = ClosedLoopSupervisor(session_id=f"T33_{args.case}")
    try:
        if args.case == "A1_stationary":
            node.observe_sblp(10.0, 0, args.out_dir, enable_watchdog=True, wd_immob_window_s=6.0)
        elif args.case in ("A2_motion_wd", "A3_motion_stop_wd"):
            # REAL WatchdogV3 active while moving under SBLP!
            node.observe_sblp(18.0 if args.case == "A2_motion_wd" else 22.0, 1, args.out_dir, enable_watchdog=True, wd_immob_window_s=8.0)
        elif args.case == "A4_mid_cancel":
            node.run_goals([(12.0, 0.0)], 45.0, cancel_after_s=4.0, out_dir=args.out_dir)
        elif args.case in ("B1_obs_interrupt", "B2_obs_frozen"):
            # Let SBLP start moving briefly with REAL WatchdogV3, then inject OBSERVER-ONLY
            # telemetry drop/freeze (production sensors untouched!) and verify WatchdogV3
            # fires MISSING_TELEMETRY / STALE_TELEMETRY (NOT false IMMOBILIZED!) and
            # terminates SBLP cleanly with 0 post-term dispatches!
            ready = node._wait_ready(require_nav=True)
            node._t0_sim = node.sim_now()
            from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3
            wd = SimulationWatchdogV3(WatchdogConfigV3(
                max_wall_duration_s=60.0, max_sim_duration_s=60.0,
                planned_sim_duration_s=30.0, immobilization_window_s=6.0,
                telemetry_timeout_s=3.0, sim_pause_timeout_s=3.0, startup_grace_s=2.0,
            ))
            wd_start_w = time.monotonic()
            last_wd_w = 0.0
            fault_inj_sim_s = None
            fault_inj_wall_s = None
            wd_int = None
            end_reason = "budget_reached"
            while ready:
                rclpy.spin_once(node, timeout_sec=0.04)
                now_w = time.monotonic()
                rel = node.rel_t()
                if fault_inj_sim_s is None and rel >= 4.0:
                    fault_inj_sim_s = round(rel, 4)
                    fault_inj_wall_s = now_w
                    if args.case == "B1_obs_interrupt":
                        node.eval_gt_drop = True
                        node.gt_pose = None
                    else:
                        node.eval_gt_frozen = True
                if now_w - last_wd_w >= 0.20:
                    last_wd_w = now_w
                    last_c = node.cmd_events[-1] if node.cmd_events else {"vx": 0.0, "wz": 0.0}
                    gt_ok = node.gt_pose is not None
                    st = wd.update(TelemetrySampleV3(
                        wall_s=now_w, sim_s=rel,
                        gt_x=node.gt_pose[0] if gt_ok else None,
                        gt_y=node.gt_pose[1] if gt_ok else None,
                        gt_yaw=node.gt_pose[3] if gt_ok else None,
                        cmd_v=float(last_c["vx"]), cmd_w=float(last_c["wz"]),
                        telemetry_seq=node.gt_recv_seq,
                    ))
                    if st.terminated and st.reason.value not in ("completed",):
                        end_reason = f"watchdog_{st.reason.value}"
                        wd_int = {
                            "reason": st.reason.value, "detail": st.detail,
                            "fault_inj_sim_s": fault_inj_sim_s,
                            "detection_sim_s": round(rel, 4),
                            "detection_wall_latency_s": round(now_w - fault_inj_wall_s, 4) if fault_inj_wall_s else None,
                            "detection_sim_latency_s": round(rel - fault_inj_sim_s, 4) if fault_inj_sim_s else None,
                            "gt_recv_seq": node.gt_recv_seq,
                        }
                        break
                if rel >= 16.0 or (now_w - wd_start_w) > 45.0:
                    break
            # Clear fault flag so post-termination stop verifier reads fresh chassis pose!
            node.eval_gt_drop = False
            node.eval_gt_frozen = False
            term_req_t = node.rel_t()
            term_ok = False
            term_msg = ""
            if node.term_cli.wait_for_service(timeout_sec=2.0):
                fut = node.term_cli.call_async(Trigger.Request())
                tw = time.monotonic()
                while not fut.done() and (time.monotonic() - tw) < 3.0:
                    rclpy.spin_once(node, timeout_sec=0.04)
                if fut.done() and fut.result():
                    term_ok = bool(fut.result().success)
                    term_msg = str(fut.result().message)
            # Wait briefly to restore fresh GT & verify stop + 0 post-term dispatches
            tw = time.monotonic()
            while (time.monotonic() - tw) < 1.5:
                rclpy.spin_once(node, timeout_sec=0.04)
            normal_stop = node._verify_stop_phase("normal_stop", node.rel_t(), wait_s=4.0, emergency_fallback_pub=False)
            fallback_stop = None
            if not normal_stop["verified_stopped"]:
                fallback_stop = node._verify_stop_phase("fallback_emergency_stop", node.rel_t(), wait_s=4.0, emergency_fallback_pub=True)
            post_disp = [e for e in node.sblp_events if e.get("event") == "DISPATCHED" and e.get("recv_sim_rel_s", 0) > term_req_t + 0.01]
            summary = {
                "session_id": node.session_id, "ready": ready, "mode": "observer_fault",
                "watchdog_enabled": True, "end_reason": end_reason,
                "watchdog_intervention": wd_int, "terminate_srv_ok": term_ok, "terminate_srv_msg": term_msg,
                "term_req_t_s": round(term_req_t, 4),
                "post_term_dispatch_count": len(post_disp),
                "final_session_state": node.sblp_states[-1].get("state") if node.sblp_states else "UNKNOWN",
                "normal_stop": normal_stop, "fallback_stop": fallback_stop,
                "emergency_fallback_invoked": fallback_stop is not None,
                "authority_violation_count": len(node.authority_violations),
                "tf_multi_parent_conflicts": {k: sorted(v) for k, v in node.tf_parents.items() if len(v) > 1},
            }
            node._write_outputs(args.out_dir, summary)
            print(json.dumps(summary, indent=2))
        elif args.case in ("D1_term_before_accept", "D2_term_active", "D3_repeat_term", "D4_post_term_monitor"):
            ready = node._wait_ready(require_nav=True)
            node._t0_sim = node.sim_now()
            node.poll_cmd_authority("startup")
            target_ev = "DISPATCHED" if args.case == "D1_term_before_accept" else "ACCEPTED"
            t0 = time.monotonic()
            while not any(e.get("event") == target_ev for e in node.sblp_events) and (time.monotonic() - t0) < 12.0:
                rclpy.spin_once(node, timeout_sec=0.04)
            if args.case == "D2_term_active":
                tw = time.monotonic()
                while (time.monotonic() - tw) < 1.2:
                    rclpy.spin_once(node, timeout_sec=0.04)
            term_req_t = node.rel_t()
            term_ok, term_msg = False, ""
            if node.term_cli.wait_for_service(timeout_sec=2.0):
                fut = node.term_cli.call_async(Trigger.Request())
                tw = time.monotonic()
                while not fut.done() and (time.monotonic() - tw) < 3.0:
                    rclpy.spin_once(node, timeout_sec=0.04)
                if fut.done() and fut.result():
                    term_ok, term_msg = bool(fut.result().success), str(fut.result().message)
            term2_ok = None
            if args.case == "D3_repeat_term":
                tw = time.monotonic()
                while (time.monotonic() - tw) < 0.8:
                    rclpy.spin_once(node, timeout_sec=0.04)
                fut2 = node.term_cli.call_async(Trigger.Request())
                tw = time.monotonic()
                while not fut2.done() and (time.monotonic() - tw) < 3.0:
                    rclpy.spin_once(node, timeout_sec=0.04)
                term2_ok = bool(fut2.done() and fut2.result() and fut2.result().success)
            # Monitor post-term dispatches for 4.5 s + full stop verification!
            normal_stop = node._verify_stop_phase("normal_stop", term_req_t, wait_s=4.5, emergency_fallback_pub=False)
            fallback_stop = None
            if not normal_stop["verified_stopped"]:
                fallback_stop = node._verify_stop_phase("fallback_emergency_stop", node.rel_t(), wait_s=4.0, emergency_fallback_pub=True)
            post_disp = [e for e in node.sblp_events if e.get("event") == "DISPATCHED" and e.get("recv_sim_rel_s", 0) > term_req_t + 0.01]
            # True UUID matching between ACCEPTED and CANCELED!
            acc_uuids = {e.get("action_uuid") for e in node.sblp_events if e.get("event") == "ACCEPTED" and e.get("action_uuid")}
            can_uuids = {e.get("action_uuid") for e in node.sblp_events if e.get("event") == "CANCELED" and e.get("action_uuid")}
            uuid_matched = bool(acc_uuids and can_uuids and acc_uuids == can_uuids)
            summary = {
                "session_id": node.session_id, "ready": ready, "mode": "term_safety",
                "watchdog_enabled": False,
                "term_req_t_s": round(term_req_t, 4),
                "terminate_srv_ok": term_ok, "terminate_srv_msg": term_msg,
                "term2_srv_ok": term2_ok,
                "accepted_uuids": sorted(acc_uuids), "canceled_uuids": sorted(can_uuids),
                "cancel_uuid_matched": uuid_matched,
                "post_term_dispatch_count": len(post_disp),
                "final_session_state": node.sblp_states[-1].get("state") if node.sblp_states else "UNKNOWN",
                "normal_stop": normal_stop, "fallback_stop": fallback_stop,
                "emergency_fallback_invoked": fallback_stop is not None,
                "authority_violation_count": len(node.authority_violations),
                "tf_multi_parent_conflicts": {k: sorted(v) for k, v in node.tf_parents.items() if len(v) > 1},
            }
            node._write_outputs(args.out_dir, summary)
            print(json.dumps(summary, indent=2))
    finally:
        obs.stop()
        (args.out_dir / "source_pose_summary.json").write_text(json.dumps(obs.summary(), indent=2) + "\n")
        # Save compact source pose samples locally (raw)
        with (args.out_dir / "source_pose_samples.jsonl").open("w") as fh:
            for s in obs.samples:
                fh.write(json.dumps(s) + "\n")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
