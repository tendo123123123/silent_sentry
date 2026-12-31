"""Shared provenance, sequential-goal, missing-data, cancellation, and contact-health
evaluation helpers introduced in Task 28 P5.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path
from typing import Any


def safe_float(val: Any) -> float | None:
    """Convert to finite float or return None. NEVER substitutes 0.0 for missing/invalid."""
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def extract_all_goal_rows(session_id: str, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one explicit row for EVERY sequential goal (never drops intermediate goals)."""
    rows: list[dict[str, Any]] = []
    for g in summary.get("goals") or []:
        rows.append({
            "session_id": session_id,
            "wp_id": g.get("wp_id"),
            "goal_idx": g.get("goal_idx"),
            "goal_x": safe_float(g["goal"][0]) if g.get("goal") else None,
            "goal_y": safe_float(g["goal"][1]) if g.get("goal") else None,
            "status": g.get("status"),
            "t_dispatch_s": safe_float(g.get("t_dispatch_s")),
            "t_accept_s": safe_float(g.get("t_accept_s")),
            "cancel_req_t_s": safe_float(g.get("cancel_req_t_s")),
            "cancel_resp_t_s": safe_float(g.get("cancel_resp_t_s")),
            "cancel_resp_return_code": g.get("cancel_resp_return_code"),
            "cancel_resp_goals_canceling_count": g.get("cancel_resp_goals_canceling_count"),
            "cancel_ack_t_s": safe_float(g.get("cancel_ack_t_s")),
            "t_result_s": safe_float(g.get("t_result_s")),
            "path_dist_m": safe_float(g.get("path_dist_m")),
            "phys_err_m": safe_float(g.get("phys_err_m")),
            "est_err_m": safe_float(g.get("est_err_m")),
            "loc_disc_m": safe_float(g.get("loc_disc_m")),
            "settled_phys_err_m": safe_float(g.get("settled_phys_err_m")),
            "settlement_status": g.get("settlement_status"),
        })
    return rows


def summarize_cancel_lifecycle(
    cancel_req_t_s: float | None,
    cancel_resp_t_s: float | None,
    cancel_return_code: int | None,
    goals_canceling_count: int | None,
    terminal_status: str,
    terminal_t_s: float | None,
) -> dict[str, Any]:
    """Keep cancel request, cancel service response, and terminal action result distinct."""
    if cancel_req_t_s is None:
        return {
            "cancel_requested": False,
            "cancel_req_t_s": None,
            "cancel_resp_t_s": None,
            "cancel_resp_return_code": None,
            "cancel_resp_goals_canceling_count": None,
            "cancel_ack_t_s": None,
            "terminal_status": terminal_status,
            "terminal_t_s": safe_float(terminal_t_s),
        }
    accepted_ack = cancel_resp_t_s if (cancel_return_code == 0 and cancel_resp_t_s is not None) else None
    return {
        "cancel_requested": True,
        "cancel_req_t_s": safe_float(cancel_req_t_s),
        "cancel_resp_t_s": safe_float(cancel_resp_t_s),
        "cancel_resp_return_code": cancel_return_code,
        "cancel_resp_goals_canceling_count": goals_canceling_count,
        "cancel_ack_t_s": safe_float(accepted_ack),
        "terminal_status": terminal_status,
        "terminal_t_s": safe_float(terminal_t_s),
    }


def evaluate_contact_recorder_health(
    recorder_started: bool,
    recorder_exit_code: int | None,
    recorder_duration_s: float,
    topic_advertised: bool,
    raw_bytes: int,
    total_contact_blocks: int,
    alpha_contact_hits: int,
) -> dict[str, Any]:
    """Distinguish healthy zero-contact observation from failed/unobserved recorder runs."""
    healthy = bool(recorder_started and topic_advertised and recorder_duration_s >= 1.0 and recorder_exit_code in (0, -2, -15, None))
    if not healthy:
        obs_status = "unobserved_or_recorder_fault"
    elif alpha_contact_hits > 0:
        obs_status = "contact_detected"
    else:
        obs_status = "observed_zero_contact"
    return {
        "recorder_started": recorder_started,
        "recorder_exit_code": recorder_exit_code,
        "recorder_duration_s": round(float(recorder_duration_s), 3),
        "topic_advertised": topic_advertised,
        "raw_bytes": int(raw_bytes),
        "total_contact_blocks": int(total_contact_blocks),
        "alpha_contact_hits": int(alpha_contact_hits),
        "recorder_healthy": healthy,
        "observation_status": obs_status,
    }


def _sha256_file(p: Path) -> str | None:
    if not p.exists() or not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate_param_dump_yaml(text: str) -> tuple[bool, str]:
    """Fail preflight if ros2 param dump returned error text instead of YAML params."""
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("[WARN]")]
    if not lines:
        return False, "empty_param_dump"
    joined = "\n".join(lines)
    for bad in ("Node not found", "Exception", "ERROR", "Timed out", "Traceback"):
        if bad in joined:
            return False, f"error_text:{bad}"
    if "ros__parameters:" not in joined:
        return False, "missing_ros__parameters"
    return True, "valid_yaml"


def normalize_directional_discrepancy(
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    end_gt_xy: tuple[float, float],
    end_map_xy: tuple[float, float],
) -> dict[str, float | None]:
    """Compute directional discrepancy projections using consistent origin and start frames."""
    dx = end_gt_xy[0] - end_map_xy[0]
    dy = end_gt_xy[1] - end_map_xy[1]
    od = math.hypot(goal_xy[0], goal_xy[1])
    sd = math.hypot(goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1])
    po = ((dx * goal_xy[0] + dy * goal_xy[1]) / od) if od > 1e-9 else None
    ps = ((dx * (goal_xy[0] - start_xy[0]) + dy * (goal_xy[1] - start_xy[1])) / sd) if sd > 1e-9 else None
    return {
        "origin_dist_m": round(od, 4),
        "start_dist_m": round(sd, 4),
        "proj_origin_to_goal_m": round(po, 4) if po is not None else None,
        "proj_start_to_goal_m": round(ps, 4) if ps is not None else None,
        "origin_proj_over_origin_dist_pct": round(po / od * 100.0, 2) if (po is not None and od > 1e-9) else None,
        "origin_proj_over_start_dist_pct": round(po / sd * 100.0, 2) if (po is not None and sd > 1e-9) else None,
        "start_proj_over_start_dist_pct": round(ps / sd * 100.0, 2) if (ps is not None and sd > 1e-9) else None,
    }


def verify_cancel_uuid_match(requested_uuid_hex: str | None, canceling_uuids_hex: list[str]) -> dict[str, Any]:
    """Verify requested goal UUID matches the goals_canceling list returned by CancelGoal."""
    req = (requested_uuid_hex or "").lower()
    cands = [u.lower() for u in canceling_uuids_hex]
    matched = bool(req and req in cands)
    return {
        "requested_uuid": req or None,
        "canceling_uuids": cands,
        "matched": matched,
        "canceling_count": len(cands),
    }


def read_proc_start_ticks(pid: int) -> int | None:
    """Read /proc/<pid>/stat field 22 (starttime in clock ticks) to verify ownership."""
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        fields = raw[rparen + 2:].split()
        return int(fields[19])  # field 22 overall (0-indexed after comm = 19)
    except Exception:
        return None


def verify_owned_proc(record: dict[str, Any], current_start_ticks: int | None = None) -> bool:
    """Verify PID still matches recorded starttime before sending any signal."""
    pid = record.get("pid")
    expected = record.get("start_ticks")
    if pid is None or expected is None:
        return False
    actual = read_proc_start_ticks(int(pid)) if current_start_ticks is None else current_start_ticks
    return actual is not None and int(actual) == int(expected)


def allocate_unique_run_dir(base_dir: Path, label: str) -> Path:
    """Never delete or overwrite an existing run directory."""
    cand = base_dir / label
    if not cand.exists():
        cand.mkdir(parents=True, exist_ok=False)
        return cand
    for idx in range(2, 1000):
        c2 = base_dir / f"{label}__r{idx:03d}"
        if not c2.exists():
            c2.mkdir(parents=True, exist_ok=False)
            return c2
    raise RuntimeError(f"Could not allocate unique run dir for {label}")


def build_dynamic_manifest(
    repo_root: Path,
    task_name: str,
    tracked_rel_paths: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build experiment manifest strictly from actual live Git and filesystem state."""
    def _git(*args: str) -> str | None:
        try:
            r = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True, text=True, check=False,
            )
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None

    head = _git("rev-parse", "HEAD")
    branch = _git("branch", "--show-current")
    porcelain = _git("status", "--porcelain")
    dirty_lines = [l for l in (porcelain or "").splitlines() if l.strip()]

    hashes: dict[str, str | None] = {}
    for rel in tracked_rel_paths or []:
        hashes[rel] = _sha256_file(repo_root / rel)

    manifest: dict[str, Any] = {
        "task": task_name,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_head": head,
        "git_branch": branch,
        "git_dirty_count": len(dirty_lines),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "file_sha256": hashes,
    }
    if extra:
        manifest.update(extra)
    return manifest
