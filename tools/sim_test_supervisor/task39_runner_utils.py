#!/usr/bin/env python3
"""Task 39 P1: Hardened settling verification, strict malformed-model-list rejection,
descendant-aware cleanup helpers, and 4-pair occupancy validation accounting.

Preserves historical `task38_lifecycle.py` untouched so P0 reproductions against
Task 38 remain directly runnable.
"""

from __future__ import annotations

import math
import re
import subprocess
import time
from typing import Any

from task37_independent_raster import validate_occupancy_with_metadata
from task38_lifecycle import kill_pg_and_confirm_empty, list_pgid_pids

_MODEL_LINE_RE = re.compile(r"^\s*-\s+([A-Za-z0-9_./:-]+)\s*$")


def parse_gz_model_list_strict(
    returncode: int,
    stdout: str,
    stderr: str = "",
    expected_world: str = "thar_desert",
) -> tuple[bool, list[str] | None, str]:
    """Strictly parse `gz model --list`, rejecting malformed model-section lines."""
    if returncode != 0:
        return False, None, f"command_failed_rc_{returncode}"
    world_marker = f"Requesting state for world [{expected_world}]"
    if world_marker not in stdout:
        return False, None, "unexpected_or_missing_world"
    if "Available models:" not in stdout:
        return False, None, "missing_available_models_header"

    models: list[str] = []
    in_list = False
    seen_header = False
    for raw_ln in stdout.splitlines():
        if not in_list:
            if "Available models:" in raw_ln:
                if raw_ln.strip() != "Available models:":
                    return False, None, "malformed_available_models_header"
                in_list = True
                seen_header = True
            continue
        if not raw_ln.strip():
            continue
        m = _MODEL_LINE_RE.match(raw_ln)
        if not m:
            return False, None, f"malformed_model_line:{raw_ln.strip()[:60]}"
        models.append(m.group(1))
    if not seen_header:
        return False, None, "missing_available_models_header"
    if len(models) != len(set(models)):
        return False, None, "duplicate_model_entries"
    return True, models, "ok"


def query_gz_models_strict_v2(
    expected_world: str = "thar_desert",
    timeout_s: float = 8.0,
) -> tuple[bool, list[str] | None, str]:
    try:
        r = subprocess.run(
            ["gz", "model", "--list"], capture_output=True, text=True, timeout=timeout_s
        )
    except subprocess.TimeoutExpired:
        return False, None, "command_timeout"
    except Exception as exc:
        return False, None, f"command_error_{type(exc).__name__}"
    return parse_gz_model_list_strict(
        r.returncode, r.stdout, r.stderr, expected_world=expected_world
    )


def despawn_and_confirm_strict_v2(
    name: str = "alpha",
    expected_world: str = "thar_desert",
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Remove entity and verify absence via strict malformed-line-rejecting model query."""
    t0 = time.monotonic()
    service_true = False
    last_out = ""
    while time.monotonic() - t0 < timeout_s:
        try:
            r = subprocess.run(
                [
                    "gz", "service", "-s", f"/world/{expected_world}/remove",
                    "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
                    "--timeout", "4000", "--req", f'name: "{name}" type: MODEL',
                ],
                capture_output=True, text=True, timeout=8,
            )
            last_out = (r.stdout + r.stderr).strip()
        except Exception as exc:
            last_out = f"remove_error_{type(exc).__name__}"
        if "data: true" in last_out:
            service_true = True
            break
        ok_q, models, reason_q = query_gz_models_strict_v2(expected_world)
        if ok_q and models is not None and name not in models:
            return {
                "service_true": False,
                "already_absent_verified": True,
                "absent_confirmed": True,
                "query_status": reason_q,
                "raw": last_out,
            }
        time.sleep(0.4)

    time.sleep(0.3)
    ok_q, models, reason_q = query_gz_models_strict_v2(expected_world)
    absent = bool(ok_q and models is not None and name not in models)
    return {
        "service_true": service_true,
        "already_absent_verified": False,
        "absent_confirmed": absent,
        "query_status": reason_q,
        "raw": last_out,
    }


def _finite_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _valid_quat(s: dict[str, Any], require_quat: bool) -> bool:
    keys = ("qx", "qy", "qz", "qw")
    present = [k in s and s[k] is not None for k in keys]
    if not any(present):
        return not require_quat
    if not all(present):
        return False
    vals = [_finite_float(s[k]) for k in keys]
    if any(v is None for v in vals):
        return False
    nsq = sum(v * v for v in vals if v is not None)
    return 0.5 <= nsq <= 2.0


def check_pose_settled_strict(
    samples: list[dict[str, Any]],
    *,
    window_n: int = 10,
    min_duration_s: float = 0.0,
    max_dz_m: float = 0.005,
    max_dxy_m: float = 0.005,
    max_age_s: float = 0.5,
    now_wall_s: float | None = None,
    requested_xy: tuple[float, float] | None = None,
    max_spawn_xy_err_m: float = 0.5,
    expected_entity_id: int | str | None = None,
    require_entity_id: bool = True,
    require_quat: bool = False,
    future_tol_s: float = 1e-6,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Strictly verify physical settling over a fresh, chronological, single-entity window."""
    if window_n < 2:
        return False, None, "invalid_window_n"
    if len(samples) < window_n:
        return False, None, "insufficient_samples"

    # Check global entity-ID continuity across full history to detect despawn/respawn contamination
    if require_entity_id or expected_entity_id is not None:
        hist_ids = set()
        for s in samples:
            eid = s.get("entity_id")
            if eid is None or isinstance(eid, bool):
                if require_entity_id:
                    return False, None, "missing_entity_id"
                continue
            hist_ids.add(eid)
        if expected_entity_id is not None and hist_ids != {expected_entity_id}:
            return False, None, "unexpected_entity_id"
        if len(hist_ids) > 1:
            return False, None, "entity_id_changed_respawn_contamination"

    win = samples[-window_n:]
    prev_src: int | None = None
    prev_recv: float | None = None
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    src_stamps: list[int] = []

    for s in win:
        # Finite XYZ
        x = _finite_float(s.get("x"))
        y = _finite_float(s.get("y"))
        z = _finite_float(s.get("z"))
        if x is None or y is None or z is None:
            return False, None, "non_finite_or_missing_xyz"
        xs.append(x)
        ys.append(y)
        zs.append(z)

        # Valid orientation
        if not _valid_quat(s, require_quat=require_quat):
            return False, None, "invalid_orientation_quaternion"

        # Strictly increasing integer source timestamp (accepts source_stamp_ns or stamp_ns)
        raw_src = s.get("source_stamp_ns")
        if raw_src is None and "source_stamp_ns" not in s:
            raw_src = s.get("stamp_ns")
        if raw_src is None or isinstance(raw_src, bool) or not isinstance(raw_src, int):
            return False, None, "missing_or_invalid_source_stamp_ns"
        if raw_src <= 0:
            return False, None, "non_positive_source_stamp_ns"
        if prev_src is not None:
            if raw_src == prev_src:
                return False, None, "duplicate_source_timestamp"
            if raw_src < prev_src:
                return False, None, "reversed_source_timestamp"
        prev_src = raw_src
        src_stamps.append(raw_src)

        # Valid, finite, non-decreasing monotonic reception timestamp
        rw = _finite_float(s.get("recv_wall_s"))
        if rw is None:
            return False, None, "missing_or_non_finite_recv_wall_s"
        if now_wall_s is not None and rw > now_wall_s + future_tol_s:
            return False, None, f"future_recv_wall_s_{rw - now_wall_s:.3f}s"
        if prev_recv is not None and rw < prev_recv:
            return False, None, "reversed_recv_wall_s"
        prev_recv = rw

    # Freshness of latest sample
    if now_wall_s is not None and prev_recv is not None:
        age = now_wall_s - prev_recv
        if age > max_age_s:
            return False, None, f"stale_telemetry_{age:.3f}s"

    # Duration coverage
    dur_s = (src_stamps[-1] - src_stamps[0]) * 1e-9
    if dur_s < min_duration_s:
        return False, None, f"insufficient_duration_{dur_s:.3f}s"

    # Requested vs observed spawn location (Task 37 check)
    if requested_xy is not None:
        rx, ry = requested_xy
        spawn_err = math.hypot(xs[-1] - rx, ys[-1] - ry)
        if not math.isfinite(spawn_err) or spawn_err > max_spawn_xy_err_m:
            return False, None, f"spawn_xy_mismatch_{spawn_err:.4f}m"

    # Physical stability
    dz = max(zs) - min(zs)
    dxy = max(math.hypot(xs[i] - xs[0], ys[i] - ys[0]) for i in range(len(win)))
    if dz > max_dz_m:
        return False, None, f"vertical_motion_{dz:.4f}m"
    if dxy > max_dxy_m:
        return False, None, f"horizontal_motion_{dxy:.4f}m"

    return True, dict(win[-1]), "settled"


def classify_validation_failures(
    reasons: list[str],
    confusion: dict[str, int] | None,
) -> list[str]:
    """Map validator failure reasons into explicit Task 39 P1.B categories."""
    cats: list[str] = []
    for r in reasons:
        if r.startswith(("origin_mismatch", "resolution_mismatch")):
            cats.append("invalid_metadata")
        elif r.startswith("shape_mismatch"):
            cats.append("invalid_shape")
        elif r in ("missing_frame_id",) or r.startswith("frame_mismatch"):
            cats.append("invalid_frame")
        elif r.startswith("cell_disagreements"):
            cats.append("genuine_disagreement")
        elif "population_mismatch" in r.lower() or "Confusion population mismatch" in r:
            cats.append("invalid_cell_population")
        else:
            cats.append("invalid_representation")
    if confusion is None:
        cats.append("missing_comparison")
    elif confusion.get("population_sum") != confusion.get("total_cells"):
        cats.append("invalid_cell_population")
    return sorted(set(cats))


def evaluate_occupancy_pair_strict(
    pair_name: str,
    expected_occ: Any,
    actual_occ: Any,
    expected_origin: tuple[float, float],
    actual_origin: tuple[float, float],
    expected_res: float,
    actual_res: float,
    *,
    expected_frame: str | None = None,
    actual_frame: str | None = None,
    allow_expected_nan: bool = False,
    allow_actual_nan: bool = False,
) -> dict[str, Any]:
    """Validate one occupancy pair WITHOUT ever turning missing confusion into zero disagreements."""
    if expected_occ is None or actual_occ is None:
        return {
            "pair": pair_name,
            "evaluated": False,
            "valid": False,
            "disagreements": None,
            "categories": ["missing_comparison"],
            "failure_reasons": ["missing_input_array"],
            "origin_err_m": None,
            "res_err_m": None,
            "confusion": None,
        }
    res = validate_occupancy_with_metadata(
        expected_occ, actual_occ,
        expected_origin, actual_origin,
        expected_res, actual_res,
        expected_frame=expected_frame,
        actual_frame=actual_frame,
        allow_expected_nan=allow_expected_nan,
        allow_actual_nan=allow_actual_nan,
    )
    cm = res.get("confusion")
    cats = classify_validation_failures(res.get("failure_reasons", []), cm)
    valid = bool(res["valid"]) and (cm is not None) and len(cats) == 0
    disagreements = None if cm is None else int(cm["total_disagreements"])
    return {
        "pair": pair_name,
        "evaluated": True,
        "valid": valid,
        "disagreements": disagreements,
        "categories": cats,
        "failure_reasons": list(res.get("failure_reasons", [])),
        "origin_err_m": res.get("origin_err_m"),
        "res_err_m": res.get("res_err_m"),
        "confusion": cm,
    }


def evaluate_four_pairs_strict(
    *,
    mode_a_vs_cm: dict[str, Any],
    mode_b_vs_cm: dict[str, Any],
    gm_vs_cm: dict[str, Any],
    mode_a_vs_b: dict[str, Any],
) -> dict[str, Any]:
    """Enforce independent validity verdicts across ALL FOUR required occupancy pairs."""
    pairs = {
        "mode_a_vs_costmap": mode_a_vs_cm,
        "mode_b_vs_costmap": mode_b_vs_cm,
        "gridmap_vs_costmap": gm_vs_cm,
        "mode_a_vs_mode_b": mode_a_vs_b,
    }
    invalid_pairs = [k for k, v in pairs.items() if not v.get("valid", False)]
    missing_pairs = [k for k, v in pairs.items() if v.get("disagreements") is None]
    dis_by_pair = {k: v.get("disagreements") for k, v in pairs.items()}
    return {
        "all_valid": len(invalid_pairs) == 0 and len(missing_pairs) == 0,
        "invalid_pairs": invalid_pairs,
        "missing_pairs": missing_pairs,
        "disagreements_by_pair": dis_by_pair,
        "pairs": pairs,
    }


def check_motion_permission(
    settled_ok: bool,
    settled_reason: str,
    *,
    preflight_verdict: str = "PASS",
    imu_pub_ok: bool = True,
    obs_pipe_ok: bool = True,
) -> dict[str, Any]:
    """Task 41 P1.D: Pure permission check — NEVER publishes any velocity command."""
    reasons: list[str] = []
    if preflight_verdict not in ("PASS", "PASS_WITH_WARNING"):
        reasons.append(f"preflight_{preflight_verdict}")
    if not settled_ok:
        reasons.append(f"settling_failed:{settled_reason}")
    if not imu_pub_ok:
        reasons.append("invalid_imu_publisher_state")
    if not obs_pipe_ok:
        reasons.append("invalid_obstacle_pipeline")
    return {
        "permitted": len(reasons) == 0,
        "aborted_reason": ";".join(reasons) if reasons else None,
        "nonzero_cmds_published": 0,
    }


def run_guarded_motion_gate(
    settled_ok: bool,
    settled_reason: str,
    send_cmd_fn,
    motion_phases: list[tuple[float, float, float]],
) -> dict[str, Any]:
    """Enforce mandatory settling BEFORE any nonzero velocity command can be published."""
    if not settled_ok:
        return {
            "motion_executed": False,
            "nonzero_cmds_published": 0,
            "aborted_reason": f"settling_failed:{settled_reason}",
        }
    nonzero_sent = 0
    for _dur, vx, wz in motion_phases:
        send_cmd_fn(vx, wz)
        if abs(vx) > 0.0 or abs(wz) > 0.0:
            nonzero_sent += 1
    return {
        "motion_executed": True,
        "nonzero_cmds_published": nonzero_sent,
        "aborted_reason": None,
    }


def cleanup_owned_group(pgid: int, proc: subprocess.Popen | None = None) -> dict[str, Any]:
    clean, surviving = kill_pg_and_confirm_empty(pgid, proc=proc)
    return {"clean": clean, "surviving_pids": surviving, "remaining_now": list_pgid_pids(pgid)}
