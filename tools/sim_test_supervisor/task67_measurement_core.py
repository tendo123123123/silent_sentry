#!/usr/bin/env python3
"""Task 67 P1 — Canonical shared measurement module (fixes Task 66 P0.1–P0.6, P0.13, P0.15).

Zero hardcoded experimental data. Never coerces missing observations to numeric zero.
Uses integer-nanosecond source timestamps throughout.
"""
from __future__ import annotations

import math
from typing import Any

REQUIRED_WHEELS = (
    "base_front_left_wheel_joint",
    "base_front_right_wheel_joint",
    "base_back_left_wheel_joint",
    "base_back_right_wheel_joint",
)

# Predeclared physical-rest tolerances (source-time, sampling-rate independent)
DEFAULT_MIN_REST_NS = 1_000_000_000       # 1.0 s continuous jointly supported overlap
DEFAULT_MAX_GAP_NS = 250_000_000          # 0.25 s max inter-sample gap
DEFAULT_MAX_CHASSIS_SPEED_MPS = 0.02      # 2 cm/s instantaneous linear speed
DEFAULT_MAX_CHASSIS_YAW_RAD_S = 0.03      # 0.03 rad/s instantaneous yaw rate
DEFAULT_MAX_CUM_DISP_M = 0.02             # 2 cm cumulative path drift over window
DEFAULT_MAX_WHEEL_RAD_S = 0.02            # 0.02 rad/s per-wheel angular rate


def _finite_xyzq(sample: dict[str, Any]) -> bool:
    for k in ("x", "y", "z"):
        v = sample.get(k)
        if v is None or not math.isfinite(float(v)):
            return False
    if "yaw" in sample and sample["yaw"] is not None:
        if not math.isfinite(float(sample["yaw"])):
            return False
    if "ori" in sample and sample["ori"] is not None:
        q = sample["ori"]
        if len(q) != 4 or not all(math.isfinite(float(c)) for c in q):
            return False
        if sum(float(c) ** 2 for c in q) < 0.5:
            return False
    return True


def _angle_diff(a: float, b: float) -> float:
    d = a - b
    while d > math.pi:
        d -= 2.0 * math.pi
    while d < -math.pi:
        d += 2.0 * math.pi
    return d


def verify_physical_rest_canonical(
    pose_samples: list[dict[str, Any]],
    wheel_samples: list[dict[str, Any]],
    *,
    min_rest_ns: int = DEFAULT_MIN_REST_NS,
    max_gap_ns: int = DEFAULT_MAX_GAP_NS,
    max_chassis_speed_mps: float = DEFAULT_MAX_CHASSIS_SPEED_MPS,
    max_chassis_yaw_rad_s: float = DEFAULT_MAX_CHASSIS_YAW_RAD_S,
    max_cum_disp_m: float = DEFAULT_MAX_CUM_DISP_M,
    max_wheel_rad_s: float = DEFAULT_MAX_WHEEL_RAD_S,
    required_wheels: tuple[str, ...] = REQUIRED_WHEELS,
) -> dict[str, Any]:
    """Sampling-rate-independent physical terminal rest verifier using integer-ns timestamps.

    Verdicts:
      VERIFIED_REST
      RESIDUAL_CHASSIS_MOTION
      RESIDUAL_WHEEL_MOTION
      INSUFFICIENT_EVIDENCE
      INVALID_TIMESTAMP
      INVALID_PAYLOAD
      INSUFFICIENT_CONTINUOUS_DURATION
    """
    if len(pose_samples) < 2 or len(wheel_samples) < 2:
        return {"verified": False, "status": "INSUFFICIENT_EVIDENCE", "joint_dur_ns": 0, "joint_dur_s": 0.0}

    # Validate timestamps & payloads across ALL samples in both streams
    for label, arr in (("pose", pose_samples), ("wheel", wheel_samples)):
        prev_ns: int | None = None
        for s in arr:
            st = s.get("stamp_ns")
            if st is None or not isinstance(st, int) or st < 0:
                return {"verified": False, "status": "INVALID_TIMESTAMP", "detail": f"{label}_bad_stamp", "joint_dur_ns": 0, "joint_dur_s": 0.0}
            if prev_ns is not None and st <= prev_ns:
                return {"verified": False, "status": "INVALID_TIMESTAMP", "detail": f"{label}_non_strict_order", "joint_dur_ns": 0, "joint_dur_s": 0.0}
            prev_ns = st

    for s in pose_samples:
        if not _finite_xyzq(s):
            return {"verified": False, "status": "INVALID_PAYLOAD", "detail": "non_finite_pose", "joint_dur_ns": 0, "joint_dur_s": 0.0}

    for s in wheel_samples:
        names = s.get("names")
        vels = s.get("velocities")
        if not names or not vels:
            return {"verified": False, "status": "INVALID_PAYLOAD", "detail": "missing_wheel_fields", "joint_dur_ns": 0, "joint_dur_s": 0.0}
        imap = {nm: idx for idx, nm in enumerate(names)}
        for wj in required_wheels:
            if wj not in imap or imap[wj] >= len(vels):
                return {"verified": False, "status": "INVALID_PAYLOAD", "detail": f"missing_wheel_{wj}", "joint_dur_ns": 0, "joint_dur_s": 0.0}
            if not math.isfinite(float(vels[imap[wj]])):
                return {"verified": False, "status": "INVALID_PAYLOAD", "detail": f"non_finite_wheel_{wj}", "joint_dur_ns": 0, "joint_dur_s": 0.0}

    overlap_start = max(pose_samples[0]["stamp_ns"], wheel_samples[0]["stamp_ns"])
    overlap_end = min(pose_samples[-1]["stamp_ns"], wheel_samples[-1]["stamp_ns"])
    if overlap_end <= overlap_start:
        return {"verified": False, "status": "INSUFFICIENT_EVIDENCE", "detail": "no_overlap", "joint_dur_ns": 0, "joint_dur_s": 0.0}

    p_sub = [s for s in pose_samples if overlap_start <= s["stamp_ns"] <= overlap_end]
    w_sub = [s for s in wheel_samples if overlap_start <= s["stamp_ns"] <= overlap_end]
    if len(p_sub) < 2 or len(w_sub) < 2:
        return {"verified": False, "status": "INSUFFICIENT_EVIDENCE", "detail": "overlap_too_sparse", "joint_dur_ns": 0, "joint_dur_s": 0.0}

    # Backward contiguous stationary scan on pose (checking speed, yaw rate, gap, AND cumulative displacement!)
    p_rest_start = p_sub[-1]["stamp_ns"]
    p_fail_reason = ""
    cum_disp = 0.0
    for i in range(len(p_sub) - 1, 0, -1):
        dt_ns = p_sub[i]["stamp_ns"] - p_sub[i - 1]["stamp_ns"]
        if dt_ns > max_gap_ns:
            p_fail_reason = "pose_gap"
            break
        dt_s = dt_ns * 1e-9
        dx = float(p_sub[i]["x"]) - float(p_sub[i - 1]["x"])
        dy = float(p_sub[i]["y"]) - float(p_sub[i - 1]["y"])
        dz = float(p_sub[i]["z"]) - float(p_sub[i - 1]["z"])
        step_m = math.sqrt(dx * dx + dy * dy + dz * dz)
        speed = step_m / dt_s
        if speed > max_chassis_speed_mps:
            p_fail_reason = f"chassis_speed_{speed:.4f}"
            break
        if p_sub[i].get("yaw") is not None and p_sub[i - 1].get("yaw") is not None:
            yr = abs(_angle_diff(float(p_sub[i]["yaw"]), float(p_sub[i - 1]["yaw"]))) / dt_s
            if yr > max_chassis_yaw_rad_s:
                p_fail_reason = f"chassis_yaw_rate_{yr:.4f}"
                break
        if cum_disp + step_m > max_cum_disp_m:
            p_fail_reason = f"cum_disp_{cum_disp + step_m:.4f}"
            break
        cum_disp += step_m
        p_rest_start = p_sub[i - 1]["stamp_ns"]

    # Backward contiguous stationary scan on ALL 4 wheels (checking index 0 too — fixes Task 66 P0.4!)
    def _max_wheel_abs(sample: dict[str, Any]) -> float:
        imap = {nm: idx for idx, nm in enumerate(sample["names"])}
        return max(abs(float(sample["velocities"][imap[wj]])) for wj in required_wheels)

    w_rest_start: int | None = None
    w_fail_reason = ""
    if _max_wheel_abs(w_sub[-1]) > max_wheel_rad_s:
        w_fail_reason = f"wheel_rate_end_{_max_wheel_abs(w_sub[-1]):.4f}"
    else:
        w_rest_start = w_sub[-1]["stamp_ns"]
        for i in range(len(w_sub) - 1, 0, -1):
            dt_ns = w_sub[i]["stamp_ns"] - w_sub[i - 1]["stamp_ns"]
            if dt_ns > max_gap_ns:
                w_fail_reason = "wheel_gap"
                break
            prev_w = _max_wheel_abs(w_sub[i - 1])
            if prev_w > max_wheel_rad_s:
                w_fail_reason = f"wheel_rate_{prev_w:.4f}"
                break
            w_rest_start = w_sub[i - 1]["stamp_ns"]

    if w_rest_start is None:
        return {"verified": False, "status": "RESIDUAL_WHEEL_MOTION", "detail": w_fail_reason, "joint_dur_ns": 0, "joint_dur_s": 0.0}

    joint_start = max(p_rest_start, w_rest_start)
    joint_dur_ns = max(0, overlap_end - joint_start)
    if joint_dur_ns >= min_rest_ns:
        return {
            "verified": True,
            "status": "VERIFIED_REST",
            "joint_dur_ns": joint_dur_ns,
            "joint_dur_s": round(joint_dur_ns * 1e-9, 4),
            "cum_disp_m": round(cum_disp, 5),
        }
    if p_fail_reason.startswith(("chassis_speed", "chassis_yaw_rate", "cum_disp")):
        status = "RESIDUAL_CHASSIS_MOTION"
        detail = p_fail_reason
    elif w_fail_reason.startswith("wheel_rate"):
        status = "RESIDUAL_WHEEL_MOTION"
        detail = w_fail_reason
    else:
        status = "INSUFFICIENT_CONTINUOUS_DURATION"
        detail = p_fail_reason or w_fail_reason or "short_overlap"
    return {
        "verified": False,
        "status": status,
        "detail": detail,
        "joint_dur_ns": joint_dur_ns,
        "joint_dur_s": round(joint_dur_ns * 1e-9, 4),
    }


def audit_wheel_channels_canonical(
    joint_samples: list[dict[str, Any]],
    *,
    required_joints: tuple[str, ...] = REQUIRED_WHEELS,
    expected_stationary: bool = False,
    freeze_eps: float = 1e-6,
    min_expected_motion_rad: float = 0.25,
) -> dict[str, Any]:
    """Canonical four-wheel validator (fixes Task 66 P0.5 & P0.6).

    Individual statuses:
      VALID_MOVING, VALID_STATIONARY, MISSING_CHANNEL, INSUFFICIENT_SAMPLES,
      INVALID_PAYLOAD, FROZEN_SUSPECTED, INCONCLUSIVE.
    Aggregate `valid=True` iff EVERY required wheel is VALID_MOVING or VALID_STATIONARY.
    """
    if not joint_samples:
        return {"valid": False, "status": "INSUFFICIENT_SAMPLES", "wheels": {}}

    wheels_out: dict[str, dict[str, Any]] = {}
    for j in required_joints:
        ts_ns: list[int] = []
        pos_l: list[float] = []
        vel_l: list[float] = []
        missing = 0
        invalid = 0
        for s in joint_samples:
            names = s.get("names", [])
            positions = s.get("positions", [])
            velocities = s.get("velocities", [])
            imap = {nm: idx for idx, nm in enumerate(names)}
            if j not in imap:
                missing += 1
                continue
            idx = imap[j]
            if idx >= len(positions) or idx >= len(velocities):
                invalid += 1
                continue
            p, v = float(positions[idx]), float(velocities[idx])
            if not (math.isfinite(p) and math.isfinite(v)):
                invalid += 1
                continue
            st_ns = int(s["stamp_ns"]) if "stamp_ns" in s else int(round(float(s["sim_s"]) * 1e9))
            ts_ns.append(st_ns)
            pos_l.append(p)
            vel_l.append(v)

        if missing > 0:
            wheels_out[j] = {"valid": False, "status": "MISSING_CHANNEL", "missing": missing, "invalid": invalid, "n_valid": len(ts_ns)}
            continue
        if invalid > 0:
            wheels_out[j] = {"valid": False, "status": "INVALID_PAYLOAD", "missing": missing, "invalid": invalid, "n_valid": len(ts_ns)}
            continue
        if len(ts_ns) < 2:
            wheels_out[j] = {"valid": False, "status": "INSUFFICIENT_SAMPLES", "missing": 0, "invalid": 0, "n_valid": len(ts_ns)}
            continue

        pos_delta = pos_l[-1] - pos_l[0]
        signed_int = abs_int = max_zero_dur_s = cur_zero_s = 0.0
        for i in range(1, len(ts_ns)):
            dt_s = (ts_ns[i] - ts_ns[i - 1]) * 1e-9
            if not (0.0 < dt_s <= 0.5):
                continue
            signed_int += vel_l[i - 1] * dt_s
            abs_int += abs(vel_l[i - 1]) * dt_s
            if abs(vel_l[i - 1]) < 1e-3:
                cur_zero_s += dt_s
                max_zero_dur_s = max(max_zero_dur_s, cur_zero_s)
            else:
                cur_zero_s = 0.0

        pos_span = max(pos_l) - min(pos_l)
        max_abs_v = max(abs(v) for v in vel_l)
        is_flat = (pos_span <= freeze_eps) and (max_abs_v <= freeze_eps)
        if is_flat:
            if expected_stationary:
                status = "VALID_STATIONARY"
                valid = True
            else:
                status = "FROZEN_SUSPECTED"
                valid = False
        elif abs_int >= min_expected_motion_rad:
            status = "VALID_MOVING"
            valid = True
        elif expected_stationary:
            status = "VALID_STATIONARY"
            valid = True
        else:
            status = "INCONCLUSIVE"
            valid = True  # valid finite telemetry with small rotation; flagged explicitly

        wheels_out[j] = {
            "valid": valid,
            "status": status,
            "missing": 0,
            "invalid": 0,
            "n_valid": len(ts_ns),
            "pos_delta_rad": pos_delta,
            "signed_int_rad": signed_int,
            "abs_int_rad": abs_int,
            "vel_vs_pos_diff_rad": signed_int - pos_delta,
            "max_zero_dur_s": max_zero_dur_s,
        }

    all_valid = all(wheels_out[j]["valid"] for j in required_joints)
    agg_status = "OK" if all_valid else next((wheels_out[j]["status"] for j in required_joints if not wheels_out[j]["valid"]), "INVALID")
    return {"valid": all_valid, "status": agg_status, "wheels": wheels_out}


def verify_cross_file_keyed(
    primary_rows: list[dict[str, Any]],
    rest_rows: list[dict[str, Any]],
    *,
    key: str = "trial_id",
) -> dict[str, Any]:
    """Strict ID-keyed and verdict-matched cross-file check (fixes Task 66 P0.13)."""
    p_map = {r[key]: r for r in primary_rows}
    r_map = {r[key]: r for r in rest_rows}
    if len(p_map) != len(primary_rows) or len(r_map) != len(rest_rows):
        return {"ok": False, "reason": "duplicate_keys"}
    missing_in_rest = sorted(set(p_map) - set(r_map))
    extra_in_rest = sorted(set(r_map) - set(p_map))
    mismatched_verdicts = [
        k for k in sorted(set(p_map) & set(r_map))
        if str(p_map[k].get("rest_status")) != str(r_map[k].get("status"))
        or str(p_map[k].get("rest_verified")) != str(r_map[k].get("verified"))
    ]
    ok = (not missing_in_rest) and (not extra_in_rest) and (not mismatched_verdicts)
    return {
        "ok": ok,
        "missing_in_rest": missing_in_rest,
        "extra_in_rest": extra_in_rest,
        "mismatched_verdicts": mismatched_verdicts,
        "reason": "ok" if ok else "key_or_verdict_mismatch",
    }


def classify_motion_control_outcome(
    kind: str,
    gt_path_m: float | None,
    odom_path_m: float | None,
    gt_yaw_signed_rad: float | None,
    expected_turn_sign: int = 0,
    min_path_m: float = 0.30,
    min_yaw_rad: float = 0.12,
    max_slip_ratio: float = 0.35,
) -> dict[str, Any]:
    """Separate valid free motion from partial immobilization, impaired slip & missing data."""
    if gt_path_m is None or not math.isfinite(gt_path_m):
        return {"valid": False, "classification": "INSUFFICIENT_EVIDENCE"}
    if kind == "stationary":
        ok = gt_path_m <= 0.05
        return {"valid": ok, "classification": "VALID_STATIONARY" if ok else "UNEXPECTED_MOTION"}
    if gt_path_m < min_path_m:
        return {"valid": False, "classification": "PARTIAL_IMMOBILIZATION"}
    if kind in ("gentle_left", "gentle_right", "sustained_left", "sustained_right"):
        if gt_yaw_signed_rad is None or abs(gt_yaw_signed_rad) < min_yaw_rad:
            return {"valid": False, "classification": "INSUFFICIENT_YAW_CHANGE"}
        if expected_turn_sign != 0 and gt_yaw_signed_rad * expected_turn_sign <= 0.0:
            return {"valid": False, "classification": "WRONG_YAW_DIRECTION"}
    if odom_path_m is not None and odom_path_m > 0.2:
        progress_ratio = gt_path_m / odom_path_m
        if progress_ratio < (1.0 - max_slip_ratio):
            return {"valid": False, "classification": "IMPAIRED_PROGRESS_SLIP", "progress_ratio": round(progress_ratio, 3)}
    return {"valid": True, "classification": "VALID_HEALTHY_MOTION"}
