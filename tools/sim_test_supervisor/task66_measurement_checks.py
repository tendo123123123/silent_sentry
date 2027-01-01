"""Task 66 — Reusable measurement-integrity & physical-validity checks.

Pure Python helpers (zero hardcoded experimental data) used by Task 66 live
acquisition/analysis scripts and `test_task66_integrity.py`.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from typing import Iterable

REQUIRED_WHEELS = (
    "base_front_left_wheel_joint",
    "base_front_right_wheel_joint",
    "base_back_left_wheel_joint",
    "base_back_right_wheel_joint",
)


def imu_payload_fingerprint(
    stamp_ns: int,
    la: tuple[float, float, float],
    av: tuple[float, float, float],
    ori: tuple[float, float, float, float],
) -> str:
    return hashlib.sha256(
        f"{stamp_ns}|{la[0]:.6f},{la[1]:.6f},{la[2]:.6f}|"
        f"{av[0]:.6f},{av[1]:.6f},{av[2]:.6f}|"
        f"{ori[0]:.6f},{ori[1]:.6f},{ori[2]:.6f},{ori[3]:.6f}".encode()
    ).hexdigest()[:16]


def audit_imu_streams_separate(records: Iterable[dict]) -> dict[str, dict]:
    """Audit IMU messages strictly partitioned by (topic, stream_kind).

    Never merges raw and filtered IMU messages into one statistical stream.
    """
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        topic = str(r.get("topic", ""))
        kind = str(r.get("stream_kind", "filtered" if "filtered" in topic else "raw"))
        key = f"{kind}:{topic}"
        buckets[key].append(r)

    out: dict[str, dict] = {}
    for key, rows in buckets.items():
        n = len(rows)
        counts = Counter(int(r["stamp_ns"]) for r in rows)
        by_ts: dict[int, list[dict]] = defaultdict(list)
        for r in rows:
            by_ts[int(r["stamp_ns"])].append(r)
        dup_ident = dup_conf = dup_groups = 0
        for _, grp in by_ts.items():
            if len(grp) > 1:
                dup_groups += 1
                fps = {r["fp"] for r in grp}
                if len(fps) == 1:
                    dup_ident += 1
                else:
                    dup_conf += 1

        revs_total = revs_intra = revs_cross = clock_resets = 0
        if n > 1:
            last_ts = int(rows[0]["stamp_ns"])
            last_gid = str(rows[0].get("gid", "unknown"))
            prev_by_gid: dict[str, int] = {last_gid: last_ts}
            for r in rows[1:]:
                ts = int(r["stamp_ns"])
                gid = str(r.get("gid", "unknown"))
                if ts < last_ts:
                    if (last_ts - ts) > 5_000_000_000:
                        clock_resets += 1
                    else:
                        revs_total += 1
                        if gid == last_gid:
                            revs_intra += 1
                        else:
                            revs_cross += 1
                if gid in prev_by_gid and ts < prev_by_gid[gid] and (prev_by_gid[gid] - ts) <= 5_000_000_000:
                    pass
                prev_by_gid[gid] = ts
                last_ts = ts
                last_gid = gid

        out[key] = {
            "n": n,
            "distinct_ts": len(counts),
            "dup_msgs": n - len(counts),
            "dup_groups": dup_groups,
            "dup_identical": dup_ident,
            "dup_conflicting": dup_conf,
            "revs_total": revs_total,
            "revs_intra_gid": revs_intra,
            "revs_cross_gid": revs_cross,
            "clock_resets": clock_resets,
            "n_gids": len({str(r.get("gid", "unknown")) for r in rows}),
        }
    return out


def audit_wheel_channels(
    joint_samples: list[dict],
    required_joints: tuple[str, ...] = REQUIRED_WHEELS,
    freeze_eps: float = 1e-6,
    min_expected_motion_rad: float = 0.25,
) -> dict:
    """Validate 4-wheel joint_states strictly by joint name (immune to joint order swaps)."""
    if not joint_samples:
        return {"valid": False, "reason": "no_samples", "wheels": {}}
    missing_counts: dict[str, int] = {j: 0 for j in required_joints}
    per_wheel: dict[str, dict] = {}
    for j in required_joints:
        ts_list: list[float] = []
        pos_list: list[float] = []
        vel_list: list[float] = []
        for s in joint_samples:
            names = s.get("names", [])
            positions = s.get("positions", [])
            velocities = s.get("velocities", [])
            idx_map = {nm: idx for idx, nm in enumerate(names)}
            if j not in idx_map:
                missing_counts[j] += 1
                continue
            idx = idx_map[j]
            p = float(positions[idx]) if idx < len(positions) else math.nan
            v = float(velocities[idx]) if idx < len(velocities) else math.nan
            if not (math.isfinite(p) and math.isfinite(v)):
                missing_counts[j] += 1
                continue
            ts_list.append(float(s["sim_s"]))
            pos_list.append(p)
            vel_list.append(v)

        if len(ts_list) < 2:
            per_wheel[j] = {"valid": False, "reason": "insufficient_samples", "missing": missing_counts[j]}
            continue

        # Unwrapped position delta (continuous joints can wrap modulo 2*pi in some logs)
        pos_delta = pos_list[-1] - pos_list[0]
        signed_int = abs_int = max_zero_dur = cur_zero = 0.0
        for i in range(1, len(ts_list)):
            dt = ts_list[i] - ts_list[i - 1]
            if not (0.0 < dt <= 0.5):
                continue
            signed_int += vel_list[i - 1] * dt
            abs_int += abs(vel_list[i - 1]) * dt
            if abs(vel_list[i - 1]) < 1e-3:
                cur_zero += dt
                max_zero_dur = max(max_zero_dur, cur_zero)
            else:
                cur_zero = 0.0

        pos_span = max(pos_list) - min(pos_list)
        frozen = (pos_span <= freeze_eps) and (max(abs(v) for v in vel_list) <= freeze_eps)
        per_wheel[j] = {
            "valid": missing_counts[j] == 0 and not frozen,
            "missing": missing_counts[j],
            "n_valid": len(ts_list),
            "pos_delta_rad": pos_delta,
            "signed_int_rad": signed_int,
            "abs_int_rad": abs_int,
            "vel_vs_pos_diff_rad": signed_int - pos_delta,
            "frozen": frozen,
            "max_zero_dur_s": max_zero_dur,
            "moved": abs_int >= min_expected_motion_rad,
        }
    any_missing = any(c > 0 for c in missing_counts.values())
    any_frozen = any(w.get("frozen", False) for w in per_wheel.values())
    return {
        "valid": (not any_missing) and (not any_frozen),
        "reason": "missing_channel" if any_missing else ("frozen_wheel" if any_frozen else "ok"),
        "wheels": per_wheel,
    }


def validate_motion_fixture(
    fixture_kind: str,
    gt_path_m: float,
    gt_net_disp_m: float,
    gt_yaw_signed_rad: float,
    min_path_m: float = 0.30,
    min_yaw_rad: float = 0.12,
    expected_turn_sign: int = 0,
) -> dict:
    """Predeclared physical validity criteria for H0–H10 fixtures."""
    if fixture_kind == "stationary":
        ok = gt_path_m <= 0.05
        return {"valid": ok, "classification": "VALID_STATIONARY" if ok else "UNEXPECTED_MOTION"}
    if gt_path_m < min_path_m:
        return {"valid": False, "classification": "INSUFFICIENT_PHYSICAL_MOVEMENT"}
    if fixture_kind in ("gentle_left", "gentle_right", "sustained_left", "sustained_right"):
        if abs(gt_yaw_signed_rad) < min_yaw_rad:
            return {"valid": False, "classification": "INSUFFICIENT_PHYSICAL_YAW_CHANGE"}
        if expected_turn_sign != 0 and (gt_yaw_signed_rad * expected_turn_sign) <= 0.0:
            return {"valid": False, "classification": "WRONG_YAW_DIRECTION"}
    return {"valid": True, "classification": "VALID_HEALTHY_MOTION"}


def compute_gate_active_physical_distance(
    gt_samples: list[tuple[float, float, float]],
    gate_intervals: list[tuple[float, float]],
) -> dict:
    """Compute physical path length strictly over matched source-time gate-active intervals.

    Never substitutes whole-fixture physical travel.
    """
    if len(gt_samples) < 2 or not gate_intervals:
        return {"active_physical_m": 0.0, "active_duration_s": 0.0, "n_matched_steps": 0}
    total_m = 0.0
    total_dt = 0.0
    matched = 0
    for i in range(1, len(gt_samples)):
        t0, x0, y0 = gt_samples[i - 1]
        t1, x1, y1 = gt_samples[i]
        dt = t1 - t0
        if not (0.0 < dt <= 0.5):
            continue
        mid = 0.5 * (t0 + t1)
        if any(gs <= mid <= ge for gs, ge in gate_intervals):
            total_m += math.hypot(x1 - x0, y1 - y0)
            total_dt += dt
            matched += 1
    return {
        "active_physical_m": total_m,
        "active_duration_s": total_dt,
        "n_matched_steps": matched,
    }


def detect_pause_and_reset(sim_times_s: list[float], reset_drop_s: float = 1.0, pause_min_steps: int = 3) -> dict:
    """Detect simulator pause (repeated identical sim times) and clock resets."""
    resets = 0
    pause_events = 0
    cur_rep = 0
    for i in range(1, len(sim_times_s)):
        dt = sim_times_s[i] - sim_times_s[i - 1]
        if dt < -reset_drop_s:
            resets += 1
            cur_rep = 0
        elif dt == 0.0:
            cur_rep += 1
            if cur_rep == pause_min_steps:
                pause_events += 1
        else:
            cur_rep = 0
    return {"clock_resets": resets, "pause_events": pause_events, "clean": resets == 0 and pause_events == 0}


def verify_terminal_rest_strict(
    pose_samples: list[tuple[float, float, float]],
    wheel_samples: list[tuple[float, float, float, float, float]],
    min_rest_s: float = 1.0,
    max_pose_step_m: float = 0.01,
    max_wheel_rad_s: float = 0.02,
    max_gap_s: float = 0.25,
) -> dict:
    """Verify terminal rest ONLY when both pose and all 4 wheels continuously cover min_rest_s."""
    if len(pose_samples) < 2 or len(wheel_samples) < 2:
        return {"verified": False, "status": "INSUFFICIENT_EVIDENCE", "joint_dur_s": 0.0}
    p_start = max(pose_samples[0][0], wheel_samples[0][0])
    p_end = min(pose_samples[-1][0], wheel_samples[-1][0])
    if p_end <= p_start:
        return {"verified": False, "status": "INSUFFICIENT_OVERLAP", "joint_dur_s": 0.0}
    # Check continuity & stationarity backward from p_end
    p_sub = [s for s in pose_samples if p_start <= s[0] <= p_end]
    w_sub = [s for s in wheel_samples if p_start <= s[0] <= p_end]
    if len(p_sub) < 2 or len(w_sub) < 2:
        return {"verified": False, "status": "INSUFFICIENT_EVIDENCE", "joint_dur_s": 0.0}
    # Check gaps and rest on pose
    p_rest_start = p_sub[-1][0]
    for i in range(len(p_sub) - 1, 0, -1):
        dt = p_sub[i][0] - p_sub[i - 1][0]
        dist = math.hypot(p_sub[i][1] - p_sub[i - 1][1], p_sub[i][2] - p_sub[i - 1][2])
        if dt <= 0.0 or dt > max_gap_s or dist > max_pose_step_m:
            break
        p_rest_start = p_sub[i - 1][0]
    # Check gaps and rest on all 4 wheels
    w_rest_start = w_sub[-1][0]
    for i in range(len(w_sub) - 1, 0, -1):
        dt = w_sub[i][0] - w_sub[i - 1][0]
        max_w = max(abs(x) for x in w_sub[i][1:5])
        if dt <= 0.0 or dt > max_gap_s or max_w > max_wheel_rad_s:
            break
        w_rest_start = w_sub[i - 1][0]
    joint_start = max(p_rest_start, w_rest_start)
    joint_dur = max(0.0, p_end - joint_start)
    verified = joint_dur >= min_rest_s
    return {
        "verified": verified,
        "status": "VERIFIED_REST" if verified else "INSUFFICIENT_REST_DURATION",
        "joint_dur_s": round(joint_dur, 4),
    }
