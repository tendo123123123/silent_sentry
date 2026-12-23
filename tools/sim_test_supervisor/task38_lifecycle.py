#!/usr/bin/env python3
"""Task 38 P1: Process-group descendant cleanup, strict Gazebo model queries,
explicit removal confirmation, and causal settling-detection helpers.

Never touches processes outside explicitly tracked task-owned process groups.
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any


def list_pgid_pids(pgid: int) -> list[int]:
    """Return all currently alive non-zombie PIDs belonging to process group `pgid`."""
    alive: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat = (entry / "stat").read_text()
            # Fields after last ')' -> state, ppid, pgrp, ...
            rp = stat.rfind(")")
            if rp == -1:
                continue
            fields = stat[rp + 2 :].split()
            state = fields[0]
            pgrp = int(fields[2])
            if pgrp == pgid and state != "Z":
                alive.append(pid)
        except Exception:
            continue
    return sorted(alive)


def kill_pg_and_confirm_empty(
    pgid: int,
    proc: subprocess.Popen | None = None,
    timeout_per_stage_s: float = 2.0,
) -> tuple[bool, list[int]]:
    """Terminate an ENTIRE owned process group (including surviving descendants
    after the group leader exits!) and confirm zero non-zombie PIDs remain.
    """
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        pids = list_pgid_pids(pgid)
        if not pids:
            break
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + (timeout_per_stage_s if sig != signal.SIGKILL else 1.5)
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is None:
                try:
                    proc.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    pass
            if not list_pgid_pids(pgid):
                break
            time.sleep(0.05)
    if proc is not None and proc.poll() is None:
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass
    remaining = list_pgid_pids(pgid)
    return (len(remaining) == 0), remaining


def parse_gz_model_list_output(
    returncode: int,
    stdout: str,
    stderr: str = "",
    expected_world: str = "thar_desert",
) -> tuple[bool, list[str] | None, str]:
    """Strictly distinguish a failed/malformed `gz model --list` response from an empty world."""
    if returncode != 0:
        return False, None, f"command_failed_rc_{returncode}"
    world_marker = f"Requesting state for world [{expected_world}]"
    if world_marker not in stdout:
        return False, None, "unexpected_or_missing_world"
    if "Available models:" not in stdout:
        return False, None, "missing_available_models_header"
    models: list[str] = []
    in_list = False
    for ln in stdout.splitlines():
        if "Available models:" in ln:
            in_list = True
            continue
        if in_list:
            s = ln.strip()
            if s.startswith("-"):
                nm = s.lstrip("-").strip()
                if nm:
                    models.append(nm)
    return True, models, "ok"


def query_gz_models_strict(expected_world: str = "thar_desert", timeout_s: float = 8.0) -> tuple[bool, list[str] | None, str]:
    try:
        r = subprocess.run(["gz", "model", "--list"], capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return False, None, "command_timeout"
    except Exception as exc:
        return False, None, f"command_error_{type(exc).__name__}"
    return parse_gz_model_list_output(r.returncode, r.stdout, r.stderr, expected_world=expected_world)


def despawn_and_confirm_strict(
    name: str = "alpha",
    expected_world: str = "thar_desert",
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Remove entity AND explicitly verify absence via strict world-checked model list."""
    t0 = time.monotonic()
    service_true = False
    last_out = ""
    while time.monotonic() - t0 < timeout_s:
        r = subprocess.run(
            ["gz", "service", "-s", f"/world/{expected_world}/remove",
             "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
             "--timeout", "4000", "--req", f'name: "{name}" type: MODEL'],
            capture_output=True, text=True, timeout=8,
        )
        last_out = (r.stdout + r.stderr).strip()
        if "data: true" in last_out:
            service_true = True
            break
        ok_q, models, reason_q = query_gz_models_strict(expected_world)
        if ok_q and models is not None and name not in models:
            return {
                "service_true": False, "already_absent_verified": True,
                "absent_confirmed": True, "query_status": reason_q, "raw": last_out,
            }
        time.sleep(0.4)

    time.sleep(0.3)
    ok_q, models, reason_q = query_gz_models_strict(expected_world)
    absent = bool(ok_q and models is not None and name not in models)
    return {
        "service_true": service_true,
        "already_absent_verified": False,
        "absent_confirmed": absent,
        "query_status": reason_q,
        "raw": last_out,
    }


def check_pose_settled(
    samples: list[dict[str, Any]],
    *,
    window_n: int = 10,
    max_dz_m: float = 0.005,
    max_dxy_m: float = 0.005,
    max_age_s: float = 0.5,
    now_wall_s: float | None = None,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Check whether the most recent physical pose window is settled AND fresh.

    Returns (is_settled, detection_sample_or_None, reason).
    """
    if len(samples) < window_n:
        return False, None, "insufficient_samples"
    last = samples[-1]
    if now_wall_s is not None and last.get("recv_wall_s") is not None:
        age = now_wall_s - float(last["recv_wall_s"])
        if age > max_age_s:
            return False, None, f"stale_telemetry_{age:.3f}s"
    win = samples[-window_n:]
    dz = max(s["z"] for s in win) - min(s["z"] for s in win)
    dxy = max(math.hypot(s["x"] - win[0]["x"], s["y"] - win[0]["y"]) for s in win)
    if dz > max_dz_m:
        return False, None, f"vertical_motion_{dz:.4f}m"
    if dxy > max_dxy_m:
        return False, None, f"horizontal_motion_{dxy:.4f}m"
    return True, dict(last), "settled"
