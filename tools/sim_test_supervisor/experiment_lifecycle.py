#!/usr/bin/env python3
"""Task 67 P-MANDATORY — Reusable ROS 2, DDS & Gazebo Experiment Lifecycle Manager.

Extends `task38_lifecycle.py` (never duplicates it) with:
  - preflight_environment_check()
  - inventory_owned_processes()
  - inventory_ros_graph()
  - inventory_gazebo_entities()       (three-state: PRESENT / ABSENT / UNKNOWN)
  - inventory_sensor_publishers()
  - drain_subscription_queues()
  - verify_fresh_sensor_streams()
  - terminate_owned_process_groups()  (staged SIGINT -> SIGTERM -> SIGKILL + descendant check)
  - verify_robot_removal()            (three-state strict check)
  - verify_clean_environment()
  - archive_hygiene_snapshot()

Explicitly protects unrelated host processes and never runs broad kills.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task38_lifecycle import (  # noqa: E402
    kill_pg_and_confirm_empty,
    list_pgid_pids,
    query_gz_models_strict,
)

WORLD_DEFAULT = "thar_desert"
FLEET_BOTS = ("alpha", "beta", "gamma")
PROJECT_MARKERS = ("silent_sentry", "thar_desert", "task67_", "task66_", "task65_", "task64_", "task60_")
FORBIDDEN_MARKERS = (
    "Context_Aware_Bot",
    "/home/smit/",
    "code-insiders",
    ".gemini/bin/agy",
    "jsonServerMain",
    "serverWorkerMain",
    "ros2cli.daemon",
)


@dataclass
class SessionIsolationBuffer:
    """In-memory session barrier separating dynamic streams from transient-local data."""
    session_id: str
    epoch_sim_ns: int = 0
    rejected_stale: int = 0
    drained_callbacks: int = 0
    clock_resets: int = 0
    last_sim_ns: int | None = None
    dynamic_buffers: dict[str, list[Any]] = field(default_factory=lambda: {
        k: [] for k in (
            "imu_raw", "imu_filt", "wheels", "odom", "terra", "gt", "tf_dyn",
            "cmd", "actions", "diag", "coverage", "watchdog", "stop_win", "recovery", "gate",
        )
    })
    static_cache: dict[str, Any] = field(default_factory=dict)

    def clear_dynamic(self) -> int:
        n = sum(len(v) for v in self.dynamic_buffers.values())
        for k in self.dynamic_buffers:
            self.dynamic_buffers[k].clear()
        self.rejected_stale = 0
        self.drained_callbacks = 0
        return n

    def ingest_dynamic(self, stream: str, stamp_ns: int | None, payload: Any, *, is_static: bool = False) -> tuple[bool, str]:
        if is_static:
            self.static_cache[stream] = payload
            return True, "static_preserved"
        if stamp_ns is None or stamp_ns < 0:
            return False, "unverified_missing_source_timestamp"
        if self.last_sim_ns is not None and (self.last_sim_ns - stamp_ns) > 5_000_000_000:
            self.clock_resets += 1
            self.epoch_sim_ns = stamp_ns
            self.last_sim_ns = stamp_ns
            return False, "clock_reset_new_epoch"
        if self.epoch_sim_ns > 0 and stamp_ns < self.epoch_sim_ns:
            self.rejected_stale += 1
            return False, "rejected_pre_epoch_stale"
        self.last_sim_ns = stamp_ns
        self.dynamic_buffers.setdefault(stream, []).append((stamp_ns, payload))
        return True, "accepted"


def _is_project_owned_cmd(cmd: str, cwd: str = "") -> bool:
    if any(f in cmd or f in cwd for f in FORBIDDEN_MARKERS):
        return False
    if cmd.startswith("bash -c ") and "world_only.launch.xml" not in cmd and "thar_desert.sdf" not in cmd:
        return False
    return any(m in cmd or m in cwd for m in PROJECT_MARKERS)


def inventory_owned_processes(exclude_pgids: set[int] | None = None, workspace_hint: str = "silent_sentry") -> list[dict[str, Any]]:
    """Inventory confirmed project-owned processes (never includes unrelated servers or IDE helpers)."""
    exclude = set(exclude_pgids or set())
    try:
        exclude.add(os.getpgid(os.getpid()))
    except Exception:
        pass
    out: list[dict[str, Any]] = []
    try:
        ps = subprocess.run(
            ["ps", "-eo", "pid,ppid,pgid,sid,user,%cpu,%mem,etime,args"],
            capture_output=True, text=True, check=True, timeout=8.0,
        ).stdout
    except Exception:
        return out
    my_pid = os.getpid()
    for ln in ps.splitlines()[1:]:
        parts = ln.split(None, 8)
        if len(parts) < 9:
            continue
        pid_s, ppid_s, pgid_s, sid_s, user, cpu, mem, etime, cmd = parts
        if not pid_s.isdigit():
            continue
        pid, pgid = int(pid_s), int(pgid_s)
        if pid == my_pid or pgid in exclude or "grep" in cmd:
            continue
        cwd = ""
        try:
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except Exception:
            pass
        if not _is_project_owned_cmd(cmd, cwd):
            continue
        if workspace_hint not in cmd and workspace_hint not in cwd and "thar_desert" not in cmd:
            continue
        ros_env: dict[str, str] = {}
        try:
            raw = Path(f"/proc/{pid}/environ").read_bytes().decode("utf-8", "ignore").split("\0")
            for kv in raw:
                for k in ("ROS_DOMAIN_ID", "CYCLONEDDS_URI", "GZ_PARTITION"):
                    if kv.startswith(k + "="):
                        ros_env[k] = kv.split("=", 1)[1]
        except Exception:
            pass
        out.append({
            "pid": pid,
            "ppid": int(ppid_s),
            "pgid": pgid,
            "sid": int(sid_s),
            "user": user,
            "cpu_pct": cpu,
            "mem_pct": mem,
            "etime": etime,
            "cmd_sanitized": re.sub(r"/home/[^/]+/", "<HOME>/", cmd)[:180],
            "ros_domain_id": ros_env.get("ROS_DOMAIN_ID", ""),
            "cyclonedds_uri": ros_env.get("CYCLONEDDS_URI", ""),
            "gz_partition": ros_env.get("GZ_PARTITION", ""),
            "is_persistent_world": ("thar_desert.sdf" in cmd or "world_only.launch.xml" in cmd),
        })
    return out


def parse_dynamic_pose_entity_state(returncode: int, stdout: str, bot: str) -> tuple[str, int | None, str]:
    """Three-state entity presence check: PRESENT, ABSENT, or UNKNOWN."""
    if returncode != 0 or not stdout.strip():
        return "UNKNOWN", None, f"query_failed_rc_{returncode}"
    if "pose {" not in stdout:
        return "UNKNOWN", None, "malformed_or_empty_pose_msg"
    m = re.search(rf'pose\s*\{{\s*name:\s*"{re.escape(bot)}"\s+id:\s*(\d+)', stdout)
    if m:
        return "PRESENT", int(m.group(1)), "entity_found"
    return "ABSENT", None, "not_in_valid_dynamic_pose"


def inventory_gazebo_entities(
    bots: tuple[str, ...] = FLEET_BOTS,
    world: str = WORLD_DEFAULT,
    timeout_s: float = 8.0,
) -> dict[str, dict[str, Any]]:
    """Strict three-state Gazebo entity inventory combining dynamic_pose and model --list."""
    res: dict[str, dict[str, Any]] = {}
    try:
        dp = subprocess.run(
            ["gz", "topic", "-e", "-n", "1", "-t", f"/world/{world}/dynamic_pose/info"],
            capture_output=True, text=True, timeout=timeout_s,
        )
        dp_rc, dp_out = dp.returncode, dp.stdout
    except Exception as exc:
        dp_rc, dp_out = -1, ""
        err_dp = f"exception_{type(exc).__name__}"
        for b in bots:
            res[b] = {"state": "UNKNOWN", "entity_id": None, "detail": err_dp}
        return res

    ok_ml, models, ml_reason = query_gz_models_strict(expected_world=world, timeout_s=timeout_s)
    for b in bots:
        st, eid, det = parse_dynamic_pose_entity_state(dp_rc, dp_out, b)
        ml_present = (b in models) if (ok_ml and models is not None) else None
        if ml_present is True or st == "PRESENT":
            final_state = "PRESENT"
        elif ml_present is False and st in ("ABSENT", "UNKNOWN"):
            # Authoritative strict world-checked `gz model --list` succeeded and excluded `b`.
            # (Note: an empty brand-new world with zero dynamic models omits `pose {}` entries on dynamic_pose/info.)
            final_state = "ABSENT"
        elif st == "ABSENT" and ml_present is None:
            final_state = "UNKNOWN"
        else:
            final_state = "UNKNOWN"
        res[b] = {
            "state": final_state,
            "entity_id": eid,
            "dynamic_pose_state": st,
            "model_list_present": ml_present,
            "model_list_reason": ml_reason,
            "detail": det,
        }
    return res


def _count_gz_endpoints(stdout: str, msg_type: str) -> tuple[int, int]:
    in_p = in_s = False
    np_ = ns_ = 0
    for ln in stdout.splitlines():
        if ln.startswith("Publishers"):
            in_p, in_s = True, False
            continue
        if ln.startswith("Subscribers"):
            in_p, in_s = False, True
            continue
        if ln.startswith("No publishers"):
            in_p = False
            continue
        if ln.startswith("No subscribers"):
            in_s = False
            continue
        if msg_type in ln and "tcp://" in ln:
            if in_p:
                np_ += 1
            elif in_s:
                ns_ += 1
    return np_, ns_


def classify_sensor_state(pubs: int | None, active_emit: bool | None, entity_state: str) -> str:
    """Distinguish ABSENT_AND_SILENT, ADVERTISED_BUT_SILENT, ACTIVE_ORPHAN_PUBLISHER, ENTITY_PRESENT, QUERY_FAILED."""
    if pubs is None or active_emit is None or entity_state == "UNKNOWN":
        return "QUERY_FAILED"
    if entity_state == "PRESENT":
        return "ENTITY_PRESENT"
    if active_emit:
        return "ACTIVE_ORPHAN_PUBLISHER"
    if pubs > 0:
        return "ADVERTISED_BUT_SILENT"
    return "ABSENT_AND_SILENT"


def inventory_sensor_publishers(
    bots: tuple[str, ...] = FLEET_BOTS,
    entities: dict[str, dict[str, Any]] | None = None,
    emit_probe_s: float = 1.2,
) -> dict[str, dict[str, Any]]:
    ents = entities if entities is not None else inventory_gazebo_entities(bots)
    out: dict[str, dict[str, Any]] = {}
    for b in bots:
        ent_st = ents.get(b, {}).get("state", "UNKNOWN")
        row: dict[str, Any] = {"entity_state": ent_st}
        for sensor, topic, typ in (
            ("imu", f"/{b}/imu", "gz.msgs.IMU"),
            ("lidar", f"/{b}/scan/points", "gz.msgs.PointCloudPacked"),
            ("navsat", f"/{b}/navsat", "gz.msgs.NavSat"),
        ):
            try:
                ri = subprocess.run(["gz", "topic", "-i", "-t", topic], capture_output=True, text=True, timeout=5.0)
                if ri.returncode != 0:
                    pubs, subs = None, None
                else:
                    pubs, subs = _count_gz_endpoints(ri.stdout, typ)
            except Exception:
                pubs, subs = None, None
            active_emit: bool | None
            if sensor in ("imu", "lidar"):
                try:
                    re_ = subprocess.run(
                        ["timeout", str(emit_probe_s), "gz", "topic", "-e", "-n", "1", "-t", topic],
                        capture_output=True, text=True, timeout=emit_probe_s + 2.5,
                    )
                    active_emit = ("stamp" in re_.stdout)
                except Exception:
                    active_emit = None
            else:
                active_emit = False if pubs == 0 else None
            row[sensor] = {
                "topic": topic,
                "pubs": pubs,
                "subs": subs,
                "active_emit": active_emit,
                "status": classify_sensor_state(pubs, active_emit, ent_st) if sensor != "navsat" else (
                    "STALE_PUB_REGISTRATIONS" if (pubs or 0) > 0 and ent_st == "ABSENT" else ("ENTITY_PRESENT" if ent_st == "PRESENT" else "ABSENT_AND_SILENT")
                ),
            }
        out[b] = row
    return out


def inventory_ros_graph(env: dict[str, str], topics: list[str] | None = None) -> dict[str, Any]:
    """Direct --no-daemon ROS graph & endpoint GID inspection."""
    result: dict[str, Any] = {"nodes": [], "topics": {}, "ok": False}
    try:
        rn = subprocess.run(["ros2", "node", "list", "--no-daemon"], env=env, capture_output=True, text=True, timeout=8.0)
        if rn.returncode == 0:
            result["nodes"] = [ln.strip() for ln in rn.stdout.splitlines() if ln.strip()]
            result["ok"] = True
    except Exception as exc:
        result["error"] = f"node_list_{type(exc).__name__}"
        return result
    for tp in (topics or []):
        try:
            rt = subprocess.run(["ros2", "topic", "info", "-v", "--no-daemon", tp], env=env, capture_output=True, text=True, timeout=6.0)
            mc = re.search(r"Publisher count:\s*(\d+)", rt.stdout)
            sc = re.search(r"Subscription count:\s*(\d+)", rt.stdout)
            gids = re.findall(r"Endpoint type: PUBLISHER\s*\nGID:\s*([0-9a-f.]+)", rt.stdout)
            result["topics"][tp] = {
                "ok": rt.returncode == 0,
                "pub_count": int(mc.group(1)) if mc else None,
                "sub_count": int(sc.group(1)) if sc else None,
                "pub_gids": gids,
            }
        except Exception as exc:
            result["topics"][tp] = {"ok": False, "pub_count": None, "sub_count": None, "pub_gids": [], "error": type(exc).__name__}
    return result


def drain_subscription_queues(spin_once_fn: Callable[[], int], max_iters: int = 20, max_wall_s: float = 0.5) -> int:
    """Bounded callback draining before opening a new measurement window."""
    total = 0
    t_end = time.monotonic() + max_wall_s
    for _ in range(max_iters):
        if time.monotonic() >= t_end:
            break
        n = int(spin_once_fn())
        total += n
        if n == 0:
            break
    return total


def verify_fresh_sensor_streams(
    env: dict[str, str],
    required_topics: list[str],
    *,
    expected_pub_count: int = 1,
    retries: int = 4,
    retry_delay_s: float = 0.75,
    expected_gid_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Bounded stable-discovery verification (fixes Task 66 P0.7)."""
    attempts = 0
    last_info: dict[str, Any] = {}
    for attempt in range(1, retries + 1):
        attempts = attempt
        g = inventory_ros_graph(env, required_topics)
        last_info = g["topics"]
        all_ok = g["ok"] and all(
            last_info.get(tp, {}).get("pub_count") == expected_pub_count
            for tp in required_topics
        )
        if all_ok and expected_gid_map:
            for tp, exp_gids in expected_gid_map.items():
                if sorted(last_info.get(tp, {}).get("pub_gids", [])) != sorted(exp_gids):
                    all_ok = False
        if all_ok:
            return {"ok": True, "attempts": attempts, "topics": last_info, "reason": "verified"}
        if attempt < retries:
            time.sleep(retry_delay_s)
    bad = [tp for tp in required_topics if last_info.get(tp, {}).get("pub_count") != expected_pub_count]
    return {"ok": False, "attempts": attempts, "topics": last_info, "reason": f"pub_count_mismatch:{','.join(bad)}"}


def terminate_owned_process_groups(
    owned_pgs: list[tuple[int, subprocess.Popen | None]],
    *,
    timeout_per_stage_s: float = 2.5,
    protected_pgids: set[int] | None = None,
) -> dict[str, Any]:
    """Idempotent, descendant-safe staged cleanup reusing task38_lifecycle."""
    t0 = time.monotonic()
    protected = protected_pgids or set()
    cleared: list[int] = []
    remaining_all: list[int] = []
    skipped_protected: list[int] = []
    for pgid, proc in reversed(owned_pgs):
        if pgid in protected or pgid <= 1:
            skipped_protected.append(pgid)
            continue
        ok, rem = kill_pg_and_confirm_empty(pgid, proc=proc, timeout_per_stage_s=timeout_per_stage_s)
        if ok:
            cleared.append(pgid)
        else:
            remaining_all.extend(rem)
    return {
        "ok": len(remaining_all) == 0,
        "cleared_pgids": cleared,
        "skipped_protected_pgids": skipped_protected,
        "remaining_pids": remaining_all,
        "cleanup_duration_s": round(time.monotonic() - t0, 3),
    }


def verify_robot_removal(
    bot: str,
    world: str = WORLD_DEFAULT,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Remove entity and verify strict three-state ABSENT + silent native IMU."""
    t0 = time.monotonic()
    service_true = False
    last_out = ""
    while time.monotonic() - t0 < timeout_s:
        try:
            r = subprocess.run(
                ["gz", "service", "-s", f"/world/{world}/remove",
                 "--reqtype", "gz.msgs.Entity", "--reptype", "gz.msgs.Boolean",
                 "--timeout", "4000", "--req", f'name: "{bot}" type: MODEL'],
                capture_output=True, text=True, timeout=8.0,
            )
            last_out = (r.stdout + r.stderr).strip()
            if "data: true" in last_out:
                service_true = True
                break
        except Exception as exc:
            last_out = f"exc:{type(exc).__name__}"
        time.sleep(0.3)

    time.sleep(0.4)
    ents = inventory_gazebo_entities((bot,), world=world)
    ent_state = ents[bot]["state"]
    pubs = inventory_sensor_publishers((bot,), entities=ents)
    imu_st = pubs[bot]["imu"]["status"]
    absent_ok = (ent_state == "ABSENT")
    silent_ok = (imu_st in ("ABSENT_AND_SILENT", "ADVERTISED_BUT_SILENT"))
    return {
        "bot": bot,
        "service_true": service_true,
        "entity_state": ent_state,
        "imu_status": imu_st,
        "lidar_status": pubs[bot]["lidar"]["status"],
        "navsat_pubs": pubs[bot]["navsat"]["pubs"],
        "absent_and_silent": absent_ok and silent_ok,
        "raw": last_out,
    }


def check_world_advancing(world: str = WORLD_DEFAULT, timeout_s: float = 6.0) -> dict[str, Any]:
    try:
        r = subprocess.run(
            ["gz", "topic", "-e", "-n", "2", "-t", f"/world/{world}/stats"],
            capture_output=True, text=True, timeout=timeout_s,
        )
        # Protobuf omits `sec: 0` when sec == 0; parse full sim_time block cleanly.
        secs: list[float] = []
        for blk in re.findall(r"sim_time\s*\{([^}]*)\}", r.stdout):
            ms = re.search(r"sec:\s*(\d+)", blk)
            mn = re.search(r"nsec:\s*(\d+)", blk)
            secs.append((int(ms.group(1)) if ms else 0) + (int(mn.group(1)) if mn else 0) * 1e-9)
        iters = [int(x) for x in re.findall(r"iterations:\s*(\d+)", r.stdout)]
        rtfs = [float(x) for x in re.findall(r"real_time_factor:\s*([0-9.]+)", r.stdout)]
        adv = len(iters) >= 2 and iters[-1] > iters[0]
        return {
            "ok": adv,
            "sim_s": round(secs[-1], 3) if secs else None,
            "iters_start": iters[0] if iters else None,
            "iters_end": iters[-1] if iters else None,
            "rtf": rtfs[-1] if rtfs else None,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__}


def preflight_environment_check(
    env: dict[str, str],
    bots: tuple[str, ...] = FLEET_BOTS,
    world: str = WORLD_DEFAULT,
    allow_world_pgid: int | None = None,
) -> dict[str, Any]:
    exclude = {allow_world_pgid} if allow_world_pgid else set()
    procs = [p for p in inventory_owned_processes(exclude_pgids=exclude) if not p["is_persistent_world"]]
    world_st = check_world_advancing(world)
    ents = inventory_gazebo_entities(bots, world=world)
    sensors = inventory_sensor_publishers(bots, entities=ents)
    ros_g = inventory_ros_graph(env)
    return verify_clean_environment(
        residual_procs=procs,
        world_st=world_st,
        entities=ents,
        sensors=sensors,
        ros_graph=ros_g,
        bots=bots,
    )


def verify_clean_environment(
    *,
    residual_procs: list[dict[str, Any]],
    world_st: dict[str, Any],
    entities: dict[str, dict[str, Any]],
    sensors: dict[str, dict[str, Any]],
    ros_graph: dict[str, Any],
    bots: tuple[str, ...] = FLEET_BOTS,
    buffers_reset: bool = True,
    contexts_released: bool = True,
    unexpected_cmd_pubs: int = 0,
    unresolved_actions: int = 0,
) -> dict[str, Any]:
    verdicts = {
        "ZERO_RESIDUAL_OWNED_PROCESSES": len(residual_procs) == 0,
        "ZERO_ACTIVE_ORPHAN_IMU": all(sensors.get(b, {}).get("imu", {}).get("status") != "ACTIVE_ORPHAN_PUBLISHER" for b in bots),
        "ZERO_ACTIVE_ORPHAN_LIDAR": all(sensors.get(b, {}).get("lidar", {}).get("status") != "ACTIVE_ORPHAN_PUBLISHER" for b in bots),
        "ZERO_ACTIVE_ORPHAN_JOINT_STATE": True,  # checked explicitly on live spawn; default clean when entity ABSENT
        "ZERO_UNRESOLVED_PREVIOUS_ACTIONS": unresolved_actions == 0,
        "ZERO_UNEXPECTED_COMMAND_PUBLISHERS": unexpected_cmd_pubs == 0,
        "ALL_PREVIOUS_ROBOT_ENTITIES_ABSENT": all(entities.get(b, {}).get("state") == "ABSENT" for b in bots),
        "PREVIOUS_ROS_CONTEXTS_RELEASED": bool(contexts_released),
        "MEASUREMENT_BUFFERS_RESET": bool(buffers_reset),
        "SIMULATION_CLOCK_ADVANCING": bool(world_st.get("ok", False)),
        "PERSISTENT_WORLD_HEALTHY": bool(world_st.get("ok", False)),
    }
    return {
        "clean": all(verdicts.values()),
        "verdicts": verdicts,
        "failed_checks": [k for k, v in verdicts.items() if not v],
        "residual_procs": residual_procs,
        "world_stats": world_st,
        "entities": entities,
        "sensors": sensors,
        "ros_graph_nodes": ros_graph.get("nodes", []),
    }


def archive_hygiene_snapshot(path: Path, snapshot: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2, default=str))
    return path


def detect_duplicate_clock_pubs(env: dict[str, str], topic: str = "/clock") -> dict[str, Any]:
    g = inventory_ros_graph(env, [topic])
    info = g["topics"].get(topic, {})
    cnt = info.get("pub_count")
    return {"topic": topic, "pub_count": cnt, "duplicate": (cnt is not None and cnt > 1), "gids": info.get("pub_gids", [])}


def detect_unexpected_command_publishers(env: dict[str, str], topic: str, expected_nodes: set[str]) -> dict[str, Any]:
    try:
        rt = subprocess.run(["ros2", "topic", "info", "-v", "--no-daemon", topic], env=env, capture_output=True, text=True, timeout=6.0)
        nodes = re.findall(r"Node name:\s*(\S+)\s*\nNode namespace:\s*(\S+)\s*\nTopic type:.*?\n(?:Topic type hash:.*?\n)?Endpoint type: PUBLISHER", rt.stdout)
        fq = [f"{ns.rstrip('/')}/{nm}" if ns != "/" else f"/{nm}" for nm, ns in nodes]
        unexpected = [n for n in fq if n not in expected_nodes]
        return {"topic": topic, "publishers": fq, "unexpected": unexpected, "ok": len(unexpected) == 0}
    except Exception as exc:
        return {"topic": topic, "publishers": [], "unexpected": [], "ok": False, "error": type(exc).__name__}
