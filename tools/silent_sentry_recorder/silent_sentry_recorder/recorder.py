"""Generic asynchronous ROS 2 scientific data recorder.

Records every received message individually in arrival order to strict RFC 8259
JSONL (`allow_nan=False`), never fabricating synchronized rows and never
substituting 0.0 for missing or non-finite measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import pathlib
import platform
import signal
import subprocess
import time
from typing import Any, Optional
import uuid


class RecordingExistsError(FileExistsError):
    """Raised when attempting to write into an existing recording directory."""


SUPPORTED_MSG_TYPES: dict[str, tuple[str, str]] = {
    "geometry_msgs/PoseStamped": ("geometry_msgs.msg", "PoseStamped"),
    "geometry_msgs/msg/PoseStamped": ("geometry_msgs.msg", "PoseStamped"),
    "geometry_msgs/Pose": ("geometry_msgs.msg", "Pose"),
    "geometry_msgs/msg/Pose": ("geometry_msgs.msg", "Pose"),
    "nav_msgs/Odometry": ("nav_msgs.msg", "Odometry"),
    "nav_msgs/msg/Odometry": ("nav_msgs.msg", "Odometry"),
    "std_msgs/Float64": ("std_msgs.msg", "Float64"),
    "std_msgs/msg/Float64": ("std_msgs.msg", "Float64"),
    "rosgraph_msgs/Clock": ("rosgraph_msgs.msg", "Clock"),
    "rosgraph_msgs/msg/Clock": ("rosgraph_msgs.msg", "Clock"),
}


def canonical_msg_type(msg_type: str) -> str:
    if msg_type not in SUPPORTED_MSG_TYPES:
        raise ValueError(
            f"Unsupported message type {msg_type!r}; supported: "
            f"{sorted(k for k in SUPPORTED_MSG_TYPES if '/msg/' not in k)}"
        )
    mod, cls = SUPPORTED_MSG_TYPES[msg_type]
    pkg = mod.split(".")[0]
    return f"{pkg}/{cls}"


@dataclass(frozen=True)
class TopicSpec:
    topic: str
    msg_type: str
    qos_depth: int = 100

    def __post_init__(self) -> None:
        if not self.topic:
            raise ValueError("TopicSpec.topic must be non-empty")
        object.__setattr__(self, "msg_type", canonical_msg_type(self.msg_type))
        if self.qos_depth < 1:
            raise ValueError("TopicSpec.qos_depth must be >= 1")


def create_recording_dir(
    base_dir: pathlib.Path | str,
    run_tag: str = "recording",
    *,
    exact_dir: Optional[pathlib.Path | str] = None,
) -> pathlib.Path:
    """Create a guaranteed-new recording directory; refuse collisions."""
    if exact_dir is not None:
        out = pathlib.Path(exact_dir)
        if out.exists():
            raise RecordingExistsError(f"Refusing to overwrite existing directory: {out}")
        out.mkdir(parents=True, exist_ok=False)
        return out
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_id = uuid.uuid4().hex[:8]
    out = pathlib.Path(base_dir) / f"{run_tag}_{stamp}_{short_id}"
    if out.exists():
        raise RecordingExistsError(f"Refusing to overwrite existing directory: {out}")
    out.mkdir(parents=True, exist_ok=False)
    return out


def _clean_num(val: Any, missing: list[str], field_name: str) -> Optional[float]:
    if val is None:
        missing.append(field_name)
        return None
    f = float(val)
    if not math.isfinite(f):
        missing.append(field_name)
        return None
    return f


def _stamp_to_float(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _extract_pose(pose: Any, prefix: str, missing: list[str]) -> dict[str, Any]:
    return {
        "position": {
            "x": _clean_num(pose.position.x, missing, f"{prefix}.position.x"),
            "y": _clean_num(pose.position.y, missing, f"{prefix}.position.y"),
            "z": _clean_num(pose.position.z, missing, f"{prefix}.position.z"),
        },
        "orientation": {
            "x": _clean_num(pose.orientation.x, missing, f"{prefix}.orientation.x"),
            "y": _clean_num(pose.orientation.y, missing, f"{prefix}.orientation.y"),
            "z": _clean_num(pose.orientation.z, missing, f"{prefix}.orientation.z"),
            "w": _clean_num(pose.orientation.w, missing, f"{prefix}.orientation.w"),
        },
    }


def serialize_message(
    *,
    msg: Any,
    topic: str,
    msg_type: str,
    recorder_seq: int,
    ros_receive_time_s: float,
    ros_clock_domain: str,
    monotonic_receive_time_s: float,
) -> dict[str, Any]:
    """Convert a supported ROS 2 message into a strict JSON-safe record."""
    missing: list[str] = []
    source_time_s: Optional[float] = None
    timestamp_provenance = "unstamped_message"
    frame_id: Optional[str] = None
    child_frame_id: Optional[str] = None
    values: dict[str, Any] = {}

    if msg_type == "geometry_msgs/PoseStamped":
        raw_t = _stamp_to_float(msg.header.stamp)
        source_time_s = raw_t
        timestamp_provenance = (
            "header_stamp_zero"
            if (msg.header.stamp.sec == 0 and msg.header.stamp.nanosec == 0)
            else "header_stamp"
        )
        frame_id = msg.header.frame_id or None
        if frame_id is None:
            missing.append("frame_id")
        values = {"pose": _extract_pose(msg.pose, "values.pose", missing)}

    elif msg_type == "geometry_msgs/Pose":
        source_time_s = None
        timestamp_provenance = "unstamped_message"
        missing.append("source_time_s")
        values = {"pose": _extract_pose(msg, "values.pose", missing)}

    elif msg_type == "nav_msgs/Odometry":
        raw_t = _stamp_to_float(msg.header.stamp)
        source_time_s = raw_t
        timestamp_provenance = (
            "header_stamp_zero"
            if (msg.header.stamp.sec == 0 and msg.header.stamp.nanosec == 0)
            else "header_stamp"
        )
        frame_id = msg.header.frame_id or None
        child_frame_id = msg.child_frame_id or None
        if frame_id is None:
            missing.append("frame_id")
        if child_frame_id is None:
            missing.append("child_frame_id")
        values = {
            "pose": _extract_pose(msg.pose.pose, "values.pose", missing),
            "twist": {
                "linear": {
                    "x": _clean_num(msg.twist.twist.linear.x, missing, "values.twist.linear.x"),
                    "y": _clean_num(msg.twist.twist.linear.y, missing, "values.twist.linear.y"),
                    "z": _clean_num(msg.twist.twist.linear.z, missing, "values.twist.linear.z"),
                },
                "angular": {
                    "x": _clean_num(msg.twist.twist.angular.x, missing, "values.twist.angular.x"),
                    "y": _clean_num(msg.twist.twist.angular.y, missing, "values.twist.angular.y"),
                    "z": _clean_num(msg.twist.twist.angular.z, missing, "values.twist.angular.z"),
                },
            },
        }

    elif msg_type == "std_msgs/Float64":
        source_time_s = None
        timestamp_provenance = "unstamped_message"
        missing.append("source_time_s")
        values = {"data": _clean_num(msg.data, missing, "values.data")}

    elif msg_type == "rosgraph_msgs/Clock":
        raw_t = _stamp_to_float(msg.clock)
        source_time_s = raw_t
        timestamp_provenance = "clock_msg"
        values = {"clock_s": raw_t}

    else:
        raise ValueError(f"Unsupported msg_type: {msg_type!r}")

    has_numeric_missing = any(f.startswith("values.") for f in missing)
    return {
        "recorder_seq": recorder_seq,
        "topic": topic,
        "msg_type": msg_type,
        "source_time_s": source_time_s,
        "ros_receive_time_s": _clean_num(ros_receive_time_s, missing, "ros_receive_time_s"),
        "ros_clock_domain": ros_clock_domain,
        "monotonic_receive_time_s": monotonic_receive_time_s,
        "frame_id": frame_id,
        "child_frame_id": child_frame_id,
        "timestamp_provenance": timestamp_provenance,
        "is_missing_data": has_numeric_missing,
        "missing_fields": missing,
        "values": values,
    }


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info(cwd: Optional[pathlib.Path] = None) -> dict[str, Any]:
    def _run(args: list[str]) -> Optional[str]:
        try:
            res = subprocess.run(
                args, cwd=cwd, capture_output=True, text=True, timeout=3, check=False
            )
            return res.stdout.strip() if res.returncode == 0 else None
        except Exception:
            return None

    rev = _run(["git", "rev-parse", "HEAD"])
    status = _run(["git", "status", "--short"])
    return {
        "revision": rev,
        "dirty": bool(status) if status is not None else None,
        "status_short": status.splitlines() if status else [],
    }


def _resolve_msg_class(msg_type: str) -> Any:
    import importlib

    mod_name, cls_name = SUPPORTED_MSG_TYPES[msg_type]
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)


def record_topics(
    *,
    topics: list[TopicSpec],
    output_dir: pathlib.Path | str,
    run_tag: str = "recording",
    exact_dir: Optional[pathlib.Path | str] = None,
    use_sim_time: bool = False,
    duration_s: Optional[float] = None,
    idle_timeout_s: Optional[float] = None,
    node_name: str = "silent_sentry_recorder",
    git_repo_dir: Optional[pathlib.Path] = None,
    qos_reliability: str = "reliable",
) -> pathlib.Path:
    """Run the generic async ROS 2 recorder until duration/idle/SIGINT/SIGTERM."""
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    if not topics:
        raise ValueError("At least one TopicSpec is required")

    # Refuse collision before initializing ROS resources
    rec_dir = create_recording_dir(output_dir, run_tag=run_tag, exact_dir=exact_dir)
    obs_path = rec_dir / "observations.jsonl"
    manifest_path = rec_dir / "manifest.json"
    recording_id = rec_dir.name
    utc_start = datetime.now(timezone.utc).isoformat()
    clock_domain = "sim" if use_sim_time else "wall"

    stop_state = {"interrupted": False, "signal": None}

    owns_init = not rclpy.ok()
    if owns_init:
        rclpy.init()

    # Register signal handlers AFTER rclpy.init() so rclpy does not override them.
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_sig(signum: int, _frame: Any) -> None:
        stop_state["interrupted"] = True
        stop_state["signal"] = signal.Signals(signum).name

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    per_topic: dict[str, dict[str, Any]] = {
        spec.topic: {
            "msg_type": spec.msg_type,
            "count": 0,
            "first_source_time_s": None,
            "last_source_time_s": None,
            "first_ros_receive_time_s": None,
            "last_ros_receive_time_s": None,
            "first_monotonic_receive_time_s": None,
            "last_monotonic_receive_time_s": None,
            "missing_data_count": 0,
            "unstamped_count": 0,
        }
        for spec in topics
    }

    shutdown_status = "clean"
    error_message: Optional[str] = None
    seq_counter = 0
    last_msg_mono: Optional[float] = None
    start_mono = time.monotonic()

    node: Optional[Node] = None
    obs_file = obs_path.open("x", encoding="utf-8")
    try:
        node = Node(
            node_name,
            parameter_overrides=[Parameter("use_sim_time", value=bool(use_sim_time))],
        )
        reliability = (
            ReliabilityPolicy.BEST_EFFORT
            if qos_reliability == "best_effort"
            else ReliabilityPolicy.RELIABLE
        )

        for spec in topics:
            cls = _resolve_msg_class(spec.msg_type)
            qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=spec.qos_depth,
                reliability=reliability,
                durability=DurabilityPolicy.VOLATILE,
            )

            def _make_cb(s: TopicSpec):
                def _cb(msg: Any) -> None:
                    nonlocal seq_counter, last_msg_mono
                    mono_now = time.monotonic()
                    ros_now = node.get_clock().now().nanoseconds * 1e-9  # type: ignore[union-attr]
                    rec = serialize_message(
                        msg=msg,
                        topic=s.topic,
                        msg_type=s.msg_type,
                        recorder_seq=seq_counter,
                        ros_receive_time_s=ros_now,
                        ros_clock_domain=clock_domain,
                        monotonic_receive_time_s=mono_now,
                    )
                    obs_file.write(json.dumps(rec, allow_nan=False) + "\n")
                    st = per_topic[s.topic]
                    st["count"] += 1
                    st_t = rec["source_time_s"]
                    if st_t is not None:
                        if st["first_source_time_s"] is None:
                            st["first_source_time_s"] = st_t
                        st["last_source_time_s"] = st_t
                    else:
                        st["unstamped_count"] += 1
                    if st["first_ros_receive_time_s"] is None:
                        st["first_ros_receive_time_s"] = ros_now
                    st["last_ros_receive_time_s"] = ros_now
                    if st["first_monotonic_receive_time_s"] is None:
                        st["first_monotonic_receive_time_s"] = mono_now
                    st["last_monotonic_receive_time_s"] = mono_now
                    if rec["is_missing_data"]:
                        st["missing_data_count"] += 1
                    seq_counter += 1
                    last_msg_mono = mono_now

                return _cb

            node.create_subscription(cls, spec.topic, _make_cb(spec), qos)

        while not stop_state["interrupted"]:
            now_mono = time.monotonic()
            if duration_s is not None and (now_mono - start_mono) >= duration_s:
                break
            if (
                idle_timeout_s is not None
                and last_msg_mono is not None
                and (now_mono - last_msg_mono) >= idle_timeout_s
            ):
                break
            rclpy.spin_once(node, timeout_sec=0.02)

        if stop_state["interrupted"]:
            shutdown_status = "interrupted"

    except (KeyboardInterrupt, ExternalShutdownException):
        shutdown_status = "interrupted"
        if stop_state["signal"] is None:
            stop_state["signal"] = "SIGINT"
    except Exception as exc:
        shutdown_status = "error"
        error_message = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        obs_file.flush()
        obs_file.close()
        if node is not None:
            node.destroy_node()
        if owns_init and rclpy.ok():
            rclpy.shutdown()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

        utc_end = datetime.now(timezone.utc).isoformat()
        manifest = {
            "recording_id": recording_id,
            "utc_start": utc_start,
            "utc_end": utc_end,
            "git": _git_info(git_repo_dir),
            "recorder_config": {
                "node_name": node_name,
                "use_sim_time": bool(use_sim_time),
                "duration_s": duration_s,
                "idle_timeout_s": idle_timeout_s,
                "qos_reliability": qos_reliability,
                "topics": [
                    {"topic": s.topic, "msg_type": s.msg_type, "qos_depth": s.qos_depth}
                    for s in topics
                ],
            },
            "ros_distro": os.environ.get("ROS_DISTRO"),
            "python_version": platform.python_version(),
            "os_info": {
                "platform": platform.platform(),
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
            },
            "clock_config": {
                "use_sim_time": bool(use_sim_time),
                "clock_domain": clock_domain,
            },
            "per_topic_stats": per_topic,
            "total_messages_received": seq_counter,
            "shutdown_status": shutdown_status,
            "interrupt_signal": stop_state["signal"],
            "error": error_message,
            "files": {
                obs_path.name: {
                    "size_bytes": obs_path.stat().st_size,
                    "sha256": _sha256_file(obs_path),
                }
            },
        }
        with manifest_path.open("x", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2, allow_nan=False)
            mf.write("\n")

    return rec_dir
