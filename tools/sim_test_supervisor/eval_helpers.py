"""Shared provenance, sequential-goal, missing-data, cancellation, and contact-health
evaluation helpers introduced in Task 28 P5.
"""

from __future__ import annotations

import datetime
import hashlib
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
