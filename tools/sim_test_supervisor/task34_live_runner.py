#!/usr/bin/env python3
"""Task 34 P2/P3/P4/P6 bounded live Gazebo safety runner.

Simultaneously evaluates BOTH:
  1. Existing observer-clock stop verification (`/ground_truth/pose`, unstamped Pose)
  2. Strict source-stamped stop verification (`/world/thar_desert/dynamic_pose/info`, int64 ns!)

Records COMPLETE physical stop timeline (NO arbitrary 1.5 s wait, NO substituting
window duration for stopping latency, NO zero-filling missing values!), real action
UUIDs, 3-bucket post-termination dispatch ordering (==t, (t, t+10ms], >t+10ms),
and active command values during any authority violation poll.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import rclpy
from std_srvs.srv import Trigger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_supervisor import ClosedLoopSupervisor, verify_sustained_stop  # noqa: E402
from task34_source_pose_parser import StrictGzPoseObserver  # noqa: E402
from task35_metrics import (  # noqa: E402
    bucket_post_term_dispatches_ns,
    compute_separated_displacements,
    extract_cancel_vs_terminal_times,
    find_earliest_verified_stop,
)


def _bucket_post_term_dispatches(events: list[dict[str, Any]], term_req_t: float | None) -> dict[str, int | None]:
    return bucket_post_term_dispatches_ns(events, term_req_t=term_req_t)


def _compute_stop_timeline(
    cmd_events: list[dict[str, Any]],
    stop_res: dict[str, Any],
    fault_inj_t: float | None = None,
    wd_detect_t: float | None = None,
    term_req_t: float | None = None,
    cancel_req_t: float | None = None,
    cancel_resp_t: float | None = None,
    term_result_t: float | None = None,
    fallback_start_t: float | None = None,
    fallback_end_t: float | None = None,
) -> dict[str, Any]:
    ref_t = term_req_t if term_req_t is not None else stop_res.get("stop_request_t_s")
    last_nz = None
    first_z = None
    for e in cmd_events:
        is_zero = abs(float(e.get("vx", 0.0))) <= 1e-4 and abs(float(e.get("wz", 0.0))) <= 1e-4
        if not is_zero and (ref_t is None or e["t"] <= ref_t + 0.5):
            last_nz = e["t"]
        if is_zero and ref_t is not None and e["t"] >= ref_t and first_z is None:
            first_z = e["t"]
    def _diff(a, b):
        return round(float(b) - float(a), 4) if (a is not None and b is not None) else None
    rest_t = stop_res.get("common_window_start_t_s")
    earliest_ver_t = stop_res.get("earliest_causal_verified_t_s")
    final_obs_t = stop_res.get("final_obs_t_s")
    if final_obs_t is None:
        final_obs_t = stop_res.get("verified_stop_t_s")
    if final_obs_t is None:
        final_obs_t = stop_res.get("common_window_end_t_s")
    first_w = stop_res.get("first_stationary_wheel_t_s")
    first_c = stop_res.get("first_stationary_chassis_t_s")
    if first_w is not None and first_c is not None:
        first_obs_stat_t = min(first_w, first_c)
    else:
        first_obs_stat_t = first_w if first_w is not None else first_c
    fault_to_rest = _diff(fault_inj_t, rest_t)
    fault_to_earliest = _diff(fault_inj_t, earliest_ver_t)
    fault_to_final = _diff(fault_inj_t, final_obs_t)
    return {
        "fault_inj_t_s": fault_inj_t,
        "wd_detect_t_s": wd_detect_t,
        "term_req_t_s": term_req_t,
        "cancel_req_t_s": cancel_req_t,
        "cancel_resp_t_s": cancel_resp_t,
        "term_result_t_s": term_result_t,
        "last_nonzero_cmd_t_s": last_nz,
        "first_zero_cmd_t_s": first_z,
        "first_wheel_stat_t_s": first_w,
        "first_chassis_stat_t_s": first_c,
        "first_observed_stationary_t_s": first_obs_stat_t,
        "first_common_stat_t_s": rest_t,
        "final_stationary_interval_start_t_s": rest_t,
        "earliest_causal_verified_t_s": earliest_ver_t,
        "earliest_verified_t_s": earliest_ver_t,
        "final_obs_t_s": final_obs_t,
        "final_verified_t_s": stop_res.get("verified_stop_t_s"),
        "fallback_start_t_s": fallback_start_t,
        "fallback_end_t_s": fallback_end_t,
        "fault_to_detect_s": _diff(fault_inj_t, wd_detect_t),
        "detect_to_term_s": _diff(wd_detect_t, term_req_t),
        "term_to_zero_cmd_s": _diff(term_req_t, first_z),
        "zero_cmd_to_rest_s": _diff(first_z, rest_t),
        "fault_to_rest_s": fault_to_rest,
        "fault_to_rest_latency_s": fault_to_rest,
        "fault_to_earliest_verified_latency_s": fault_to_earliest,
        "fault_to_final_obs_duration_s": fault_to_final,
        "fault_to_verified_stop_s": fault_to_earliest,
    }


def _dual_stop_eval(node: ClosedLoopSupervisor, obs: StrictGzPoseObserver, stop_req_t: float, eval_t: float, label: str) -> dict[str, Any]:
    obs_res = verify_sustained_stop(
        node.wheel_hist, node.chassis_hist,
        stop_request_t=stop_req_t, eval_t=eval_t,
        wheel_complete_hist=node.wheel_complete_hist,
        chassis_stamp_source="observer_clock_unstamped",
    )
    # Build source-stamped chassis history aligned to node._t0_sim (EXACT integer ns!)
    t0_ns = int(round(node._t0_sim * 1_000_000_000)) if node._t0_sim is not None else 0
    with obs.lock:
        src_hist = [
            ((s["stamp_ns"] - t0_ns) * 1e-9, s["x"], s["y"], s["yaw"])
            for s in obs.samples
        ]
    src_res = verify_sustained_stop(
        node.wheel_hist, src_hist,
        stop_request_t=stop_req_t, eval_t=eval_t,
        wheel_complete_hist=node.wheel_complete_hist,
        chassis_stamp_source="gz_dynamic_pose_int_ns",
    )
    causal_src = find_earliest_verified_stop(
        node.wheel_hist, src_hist,
        stop_request_t=stop_req_t, eval_t=eval_t,
        wheel_complete_hist=node.wheel_complete_hist,
        chassis_stamp_source="gz_dynamic_pose_int_ns",
    )
    src_res["earliest_causal_verified_t_s"] = causal_src["earliest_causal_verified_t_s"]
    src_res["causal_verification_latency_s"] = causal_src["causal_verification_latency_s"]
    first_z = next(
        (e["t"] for e in node.cmd_events if e["t"] >= stop_req_t and abs(float(e.get("vx", 0.0))) <= 1e-4 and abs(float(e.get("wz", 0.0))) <= 1e-4),
        None,
    )
    sep_disp = compute_separated_displacements(
        src_hist, stop_req_t, first_z,
        src_res.get("common_window_start_t_s"),
        src_res.get("earliest_causal_verified_t_s"),
    )
    return {
        "label": label,
        "observer_clock": obs_res,
        "source_stamped": src_res,
        "causal_source_stop": causal_src,
        "separated_displacements": sep_disp,
        "src_chassis_samples": len(src_hist),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=[
        "A1_stationary", "A2_straight_stop", "A3_turn_stop", "A4_mid_cancel", "A5_stationary_repeat",
        "B1_chassis_interrupt", "B2_chassis_frozen", "B4_observer_kill",
        "C1_cancel_before_accept", "C2_cancel_active", "C3_repeat_term", "C4_post_term_obs",
    ])
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    obs = StrictGzPoseObserver(
        "/world/thar_desert/dynamic_pose/info",
        "alpha",
        raw_jsonl_path=args.out_dir / "source_pose_samples.jsonl",
    )
    obs.start()
    rclpy.init()
    node = ClosedLoopSupervisor(session_id=f"T34_{args.case}")
    try:
        ready = node._wait_ready(require_nav=True)
        node._t0_sim = node.sim_now()
        node.poll_cmd_authority("startup")
        fault_inj_t = None
        wd_detect_t = None
        wd_reason = None
        term_req_t = None
        term_ok = None
        term2_ok = None
        end_reason = "completed"
        wd_enabled = False
        fallback_start_t = None
        fallback_end_t = None
        cancel_req_t = cancel_resp_t = term_res_t = None
        acc_uuids: list[str] = []
        can_uuids: list[str] = []
        uuid_matched: bool | None = None

        if args.case in ("A1_stationary", "A5_stationary_repeat"):
            wd_enabled = True
            t_end = 8.0
            while ready and node.rel_t() < t_end:
                rclpy.spin_once(node, timeout_sec=0.04)
            stop_req_t = node.rel_t()
            # Pure read-only 4.0 s window for dual observer/source comparison!
            normal_obs = node._verify_stop_phase("normal_stop", stop_req_t, wait_s=4.0, emergency_fallback_pub=False)
            dual = _dual_stop_eval(node, obs, stop_req_t, node.rel_t(), "normal_stop")
            fb_res = None
            if not dual["source_stamped"]["verified_stopped"]:
                fallback_start_t = round(node.rel_t(), 4)
                fb_res = node._verify_stop_phase("fallback_emergency_stop", node.rel_t(), wait_s=3.5, emergency_fallback_pub=True)
                fallback_end_t = round(node.rel_t(), 4)

        elif args.case in ("A2_straight_stop", "A3_turn_stop", "A4_mid_cancel"):
            goals = {"A2_straight_stop": [(4.5, 0.0)], "A3_turn_stop": [(4.0, 2.5)], "A4_mid_cancel": [(10.0, 0.0)]}[args.case]
            cancel_s = 3.5 if args.case == "A4_mid_cancel" else None
            node.run_goals(goals, 40.0, cancel_s, args.out_dir)
            ss_tmp = json.loads((args.out_dir / "session_summary.json").read_text())
            g0 = (ss_tmp.get("goals") or [{}])[0]
            stop_req_t = float(ss_tmp["normal_stop"]["stop_request_t_s"])
            dual = _dual_stop_eval(node, obs, stop_req_t, float(ss_tmp["normal_stop"].get("common_window_end_t_s") or node.rel_t()), "normal_stop")
            fb_res = ss_tmp.get("fallback_stop")
            cancel_req_t = g0.get("cancel_req_t_s")
            cancel_resp_t = g0.get("cancel_resp_t_s")
            term_res_t = g0.get("t_result_s")
            if g0.get("action_uuid"):
                acc_uuids = [g0["action_uuid"]]
            can_uuids = list(g0.get("cancel_resp_canceling_uuids") or [])
            uuid_matched = g0.get("cancel_uuid_matched")

        elif args.case in ("B1_chassis_interrupt", "B2_chassis_frozen", "B4_observer_kill"):
            wd_enabled = True
            from watchdog_v3 import SimulationWatchdogV3, TelemetrySampleV3, WatchdogConfigV3
            wd = SimulationWatchdogV3(WatchdogConfigV3(
                max_wall_duration_s=40.0, max_sim_duration_s=40.0,
                planned_sim_duration_s=25.0, immobilization_window_s=6.0,
                telemetry_timeout_s=3.0, sim_pause_timeout_s=3.0, startup_grace_s=2.0,
            ))
            last_w = 0.0
            while ready:
                rclpy.spin_once(node, timeout_sec=0.04)
                now_w = time.monotonic()
                rel = node.rel_t()
                if fault_inj_t is None and rel >= 3.0:
                    fault_inj_t = round(rel, 4)
                    if args.case == "B1_chassis_interrupt":
                        node.eval_gt_drop = True
                        node.gt_pose = None
                        obs.eval_drop = True
                    elif args.case == "B2_chassis_frozen":
                        node.eval_gt_frozen = True
                        obs.eval_freeze = True
                    else:
                        obs.kill_observer_process()
                if now_w - last_w >= 0.20:
                    last_w = now_w
                    last_c = node.cmd_events[-1] if node.cmd_events else {"vx": 0.0, "wz": 0.0}
                    if args.case == "B4_observer_kill":
                        ok_p = obs.is_alive() and obs.latest_sample is not None
                        seq_p = obs.recv_seq
                        gt_x = obs.latest_sample["x"] if ok_p else None
                        gt_y = obs.latest_sample["y"] if ok_p else None
                        gt_yw = obs.latest_sample["yaw"] if ok_p else None
                    else:
                        ok_p = node.gt_pose is not None
                        seq_p = node.gt_recv_seq
                        gt_x = node.gt_pose[0] if ok_p else None
                        gt_y = node.gt_pose[1] if ok_p else None
                        gt_yw = node.gt_pose[3] if ok_p else None
                    st = wd.update(TelemetrySampleV3(
                        wall_s=now_w, sim_s=rel, gt_x=gt_x, gt_y=gt_y, gt_yaw=gt_yw,
                        cmd_v=float(last_c["vx"]), cmd_w=float(last_c["wz"]), telemetry_seq=seq_p,
                    ))
                    if st.terminated and st.reason.value not in ("completed",):
                        wd_detect_t = round(rel, 4)
                        wd_reason = st.reason.value
                        end_reason = f"watchdog_{wd_reason}"
                        break
                if rel >= 14.0:
                    break
            # Immediate termination WITHOUT arbitrary 1.5 s wait!
            term_req_t = round(node.rel_t(), 4)
            if node.term_cli.wait_for_service(timeout_sec=2.0):
                fut = node.term_cli.call_async(Trigger.Request())
                tw = time.monotonic()
                while not fut.done() and (time.monotonic() - tw) < 3.0:
                    rclpy.spin_once(node, timeout_sec=0.04)
                term_ok = bool(fut.done() and fut.result() and fut.result().success)
            # Re-enable observation ONLY to verify physical stop (record exact gap!)
            node.eval_gt_drop = False
            node.eval_gt_frozen = False
            obs.eval_drop = False
            obs.eval_freeze = False
            stop_req_t = term_req_t
            node._verify_stop_phase("normal_stop", stop_req_t, wait_s=4.5, emergency_fallback_pub=False)
            dual = _dual_stop_eval(node, obs, stop_req_t, node.rel_t(), "normal_stop")
            fb_res = None

        else:  # C1–C4 termination safety
            target_ev = "DISPATCHED" if args.case == "C1_cancel_before_accept" else "ACCEPTED"
            t0 = time.monotonic()
            while not any(e.get("event") == target_ev for e in node.sblp_events) and (time.monotonic() - t0) < 12.0:
                rclpy.spin_once(node, timeout_sec=0.04)
            if args.case == "C2_cancel_active":
                tw = time.monotonic()
                while (time.monotonic() - tw) < 1.0:
                    rclpy.spin_once(node, timeout_sec=0.04)
            term_req_t = round(node.rel_t(), 4)
            if node.term_cli.wait_for_service(timeout_sec=2.0):
                fut = node.term_cli.call_async(Trigger.Request())
                tw = time.monotonic()
                while not fut.done() and (time.monotonic() - tw) < 3.0:
                    rclpy.spin_once(node, timeout_sec=0.04)
                term_ok = bool(fut.done() and fut.result() and fut.result().success)
            if args.case == "C3_repeat_term":
                tw = time.monotonic()
                while (time.monotonic() - tw) < 0.7:
                    rclpy.spin_once(node, timeout_sec=0.04)
                fut2 = node.term_cli.call_async(Trigger.Request())
                tw = time.monotonic()
                while not fut2.done() and (time.monotonic() - tw) < 3.0:
                    rclpy.spin_once(node, timeout_sec=0.04)
                term2_ok = bool(fut2.done() and fut2.result() and fut2.result().success)
            stop_req_t = term_req_t
            node._verify_stop_phase("normal_stop", stop_req_t, wait_s=4.5, emergency_fallback_pub=False)
            dual = _dual_stop_eval(node, obs, stop_req_t, node.rel_t(), "normal_stop")
            fb_res = None
            acc_uuids = sorted({e["action_uuid"] for e in node.sblp_events if e.get("event") == "ACCEPTED" and e.get("action_uuid")})
            can_uuids = sorted({e["action_uuid"] for e in node.sblp_events if e.get("event") == "CANCELED" and e.get("action_uuid")})
            uuid_matched = bool(acc_uuids and can_uuids and set(acc_uuids) == set(can_uuids))
            ev_times = extract_cancel_vs_terminal_times(node.sblp_events)
            cancel_req_t = ev_times["cancel_req_t_s"]
            cancel_resp_t = ev_times["cancel_resp_t_s"]
            term_res_t = ev_times["term_result_t_s"]

        # Inspect active cmd values during any authority violation polls!
        nz_conflict_polls = 0
        for v in node.authority_violations:
            vt = float(v["t"])
            near_nz = any(abs(e["t"] - vt) <= 0.25 and (abs(e["vx"]) > 1e-4 or abs(e["wz"]) > 1e-4) for e in node.cmd_events)
            if near_nz:
                nz_conflict_polls += 1

        timeline = _compute_stop_timeline(
            node.cmd_events, dual["source_stamped"],
            fault_inj_t=fault_inj_t, wd_detect_t=wd_detect_t, term_req_t=term_req_t,
            cancel_req_t=cancel_req_t, cancel_resp_t=cancel_resp_t, term_result_t=term_res_t,
            fallback_start_t=fallback_start_t, fallback_end_t=fallback_end_t,
        )
        buckets = _bucket_post_term_dispatches(node.sblp_events, term_req_t)
        summary = {
            "session_id": node.session_id,
            "case": args.case,
            "ready": ready,
            "watchdog_enabled": wd_enabled,
            "end_reason": end_reason,
            "wd_trigger": wd_reason,
            "term_req_t_s": term_req_t,
            "term_srv_ok": term_ok,
            "term2_srv_ok": term2_ok,
            "final_session_state": node.sblp_states[-1].get("state") if node.sblp_states else None,
            "accepted_uuids": acc_uuids,
            "canceled_uuids": can_uuids,
            "cancel_uuid_matched": uuid_matched,
            "post_term_buckets": buckets,
            "dual_stop": dual,
            "fallback_stop": fb_res,
            "fallback_invoked": fb_res is not None,
            "timeline": timeline,
            "authority_violation_count": len(node.authority_violations),
            "authority_nonzero_conflict_polls": nz_conflict_polls,
            "tf_multi_parent_conflicts": {k: sorted(v) for k, v in node.tf_parents.items() if len(v) > 1},
        }
        (args.out_dir / "t34_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (args.out_dir / "sblp_events.jsonl").write_text("\n".join(json.dumps(e) for e in node.sblp_events) + "\n")
        (args.out_dir / "cmd_vel.jsonl").write_text("\n".join(json.dumps(e) for e in node.cmd_events) + "\n")
        (args.out_dir / "authority_timeline.jsonl").write_text("\n".join(json.dumps(e) for e in node.authority_timeline) + "\n")
        print(json.dumps(summary, indent=2))
    finally:
        obs.stop()
        (args.out_dir / "source_pose_summary.json").write_text(json.dumps(obs.summary(), indent=2) + "\n")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
