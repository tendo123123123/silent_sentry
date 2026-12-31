#!/usr/bin/env python3
"""Task 59 P4: Python actuation-health state machine for fleet supervisors.

Mirrors emcon_hardware_interface/actuation_health.hpp:
  INITIALIZING -> READY -> COMMAND_PENDING -> RESPONDING
               -> ACTUATION_SUSPECT -> ACTUATION_FAULT -> SAFE_HOLD

Never labels a robot with ACTUATION_FAULT as adverse terrain, and stops
redispatch when actuation is unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path


@dataclass
class ActuationMonitorConfig:
    nonzero_cmd_linear_m_s: float = 0.05
    responding_wheel_rad_s: float = 0.02
    no_response_suspect_s: float = 2.0
    no_response_fault_s: float = 6.0
    disconnect_fault_s: float = 8.0


class ActuationMonitor:
    def __init__(self, cfg: ActuationMonitorConfig | None = None) -> None:
        self.cfg = cfg or ActuationMonitorConfig()
        self.state = "INITIALIZING"
        self.reason = "awaiting_init"
        self._ever_ready = False
        self._disconn_since: float | None = None
        self._pending_since: float | None = None
        self._latched_safe_hold = False

    def latch_safe_hold(self, reason: str) -> None:
        self._latched_safe_hold = True
        self.state = "SAFE_HOLD"
        self.reason = reason

    def update(
        self,
        *,
        sim_t_s: float,
        feedback_healthy: bool,
        pubs_connected: bool,
        cmd_linear_m_s: float,
        bl_vel_rad_s: float | None,
        br_vel_rad_s: float | None,
        sim_paused: bool = False,
    ) -> dict[str, object]:
        if self._latched_safe_hold:
            return {"state": "SAFE_HOLD", "reason": self.reason, "allow_dispatch": False, "record_adverse_terrain": False}
        if sim_paused:
            return {"state": self.state, "reason": "sim_paused", "allow_dispatch": False, "record_adverse_terrain": False}

        if not feedback_healthy or not pubs_connected:
            if self._disconn_since is None:
                self._disconn_since = sim_t_s
            el = sim_t_s - self._disconn_since
            self._pending_since = None
            if el >= self.cfg.disconnect_fault_s:
                self.state = "ACTUATION_FAULT"
                self.reason = "pub_disconnected" if not pubs_connected else "feedback_unhealthy"
            elif self._ever_ready:
                self.state = "ACTUATION_SUSPECT"
                self.reason = "pub_interrupted" if not pubs_connected else "feedback_interrupted"
            else:
                self.state = "INITIALIZING"
                self.reason = "awaiting_pub_connections" if not pubs_connected else "awaiting_feedback"
            return {
                "state": self.state,
                "reason": self.reason,
                "allow_dispatch": False,
                "record_adverse_terrain": False,
            }

        self._disconn_since = None
        self._ever_ready = True

        nz = math.isfinite(cmd_linear_m_s) and abs(cmd_linear_m_s) >= self.cfg.nonzero_cmd_linear_m_s
        if not nz:
            self._pending_since = None
            self.state = "READY"
            self.reason = "ok"
            return {"state": self.state, "reason": self.reason, "allow_dispatch": True, "record_adverse_terrain": True}

        if bl_vel_rad_s is None or br_vel_rad_s is None or not (math.isfinite(bl_vel_rad_s) and math.isfinite(br_vel_rad_s)):
            self.state = "ACTUATION_SUSPECT"
            self.reason = "missing_wheel_telemetry"
            return {"state": self.state, "reason": self.reason, "allow_dispatch": False, "record_adverse_terrain": False}

        if (
            abs(bl_vel_rad_s) >= self.cfg.responding_wheel_rad_s
            and abs(br_vel_rad_s) >= self.cfg.responding_wheel_rad_s
        ):
            self._pending_since = None
            self.state = "RESPONDING"
            self.reason = "ok"
            return {"state": self.state, "reason": self.reason, "allow_dispatch": True, "record_adverse_terrain": True}

        if self._pending_since is None:
            self._pending_since = sim_t_s
        pend = sim_t_s - self._pending_since
        bl_ok = abs(bl_vel_rad_s) >= self.cfg.responding_wheel_rad_s
        br_ok = abs(br_vel_rad_s) >= self.cfg.responding_wheel_rad_s
        which = "both_wheels" if (not bl_ok and not br_ok) else ("bl_wheel" if not bl_ok else "br_wheel")
        if pend >= self.cfg.no_response_fault_s:
            self.state = "ACTUATION_FAULT"
            self.reason = f"{which}_zero_response"
            return {"state": self.state, "reason": self.reason, "allow_dispatch": False, "record_adverse_terrain": False}
        if pend >= self.cfg.no_response_suspect_s:
            self.state = "ACTUATION_SUSPECT"
            self.reason = f"{which}_no_response_yet"
            return {"state": self.state, "reason": self.reason, "allow_dispatch": False, "record_adverse_terrain": False}
        self.state = "COMMAND_PENDING"
        self.reason = "awaiting_wheel_response"
        return {"state": self.state, "reason": self.reason, "allow_dispatch": True, "record_adverse_terrain": False}


def evaluate_preflight_response(
    *,
    bl_max_rad_s: float,
    br_max_rad_s: float,
    fl_steer_delta_rad: float,
    fr_steer_delta_rad: float,
    wheel_thresh_rad_s: float = 0.30,
    steer_thresh_rad: float = 0.04,
) -> dict[str, object]:
    """Pure decision helper for active 4-joint startup actuation verification."""
    checks = {
        "bl_wheel": bool(math.isfinite(bl_max_rad_s) and abs(bl_max_rad_s) >= wheel_thresh_rad_s),
        "br_wheel": bool(math.isfinite(br_max_rad_s) and abs(br_max_rad_s) >= wheel_thresh_rad_s),
        "fl_steer": bool(math.isfinite(fl_steer_delta_rad) and abs(fl_steer_delta_rad) >= steer_thresh_rad),
        "fr_steer": bool(math.isfinite(fr_steer_delta_rad) and abs(fr_steer_delta_rad) >= steer_thresh_rad),
    }
    failed = [k for k, ok in checks.items() if not ok]
    return {"ok": len(failed) == 0, "checks": checks, "failed_joints": failed}


def preflight_verify_and_recover_controller(
    *,
    bot: str,
    bdir: Path,
    launch_controller_fn,
    stop_controller_fn,
    max_attempts: int = 4,
    pulse_wall_s: float = 1.6,
    wheel_thresh_rad_s: float = 0.30,
    steer_thresh_rad: float = 0.04,
) -> dict[str, object]:
    """Actively verify bl/br wheels + fl/fr steering respond over gz-transport.

    Because gz-transport13 shares a process-wide NodeShared singleton inside
    ros2_control_node, a blackholed outbound ZMQ_PUB socket (~12% startup rate
    on multi-NIC hosts) CANNOT be fixed in-process. If any joint fails to
    respond, stop and restart ONLY this robot's bot_controller.launch.py
    (spawning a fresh OS process and NodeShared singleton) and re-verify.
    """
    import threading
    import time
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    attempts: list[dict[str, object]] = []
    for attempt in range(1, max(1, int(max_attempts)) + 1):
        ctrl_log = bdir / "controller.log"
        t_wait = time.time()
        while time.time() - t_wait < 45.0:
            if ctrl_log.exists() and "Ackermann Twist Controller started" in ctrl_log.read_text(errors="replace"):
                break
            time.sleep(0.25)
        time.sleep(1.5)

        st: dict[str, object] = {
            "js_n": 0, "bl_max": 0.0, "br_max": 0.0,
            "fl_min": math.inf, "fl_max": -math.inf,
            "fr_min": math.inf, "fr_max": -math.inf,
            "bl_last": 0.0, "br_last": 0.0,
        }
        own_ctx = not rclpy.ok()
        if own_ctx:
            rclpy.init()
        node = Node(f"t59_preflight_{bot}_{attempt}")
        pub = node.create_publisher(Twist, f"/{bot}/cmd_vel", 10)

        def _cb(msg: JointState) -> None:
            st["js_n"] = int(st["js_n"]) + 1  # type: ignore[arg-type]
            idx = {n: i for i, n in enumerate(msg.name)}
            if "base_back_left_wheel_joint" in idx and idx["base_back_left_wheel_joint"] < len(msg.velocity):
                v = float(msg.velocity[idx["base_back_left_wheel_joint"]])
                st["bl_last"] = v
                st["bl_max"] = max(float(st["bl_max"]), abs(v))  # type: ignore[arg-type]
            if "base_back_right_wheel_joint" in idx and idx["base_back_right_wheel_joint"] < len(msg.velocity):
                v = float(msg.velocity[idx["base_back_right_wheel_joint"]])
                st["br_last"] = v
                st["br_max"] = max(float(st["br_max"]), abs(v))  # type: ignore[arg-type]
            if "base_front_left_steering_joint" in idx and idx["base_front_left_steering_joint"] < len(msg.position):
                p = float(msg.position[idx["base_front_left_steering_joint"]])
                st["fl_min"] = min(float(st["fl_min"]), p)  # type: ignore[arg-type]
                st["fl_max"] = max(float(st["fl_max"]), p)  # type: ignore[arg-type]
            if "base_front_right_steering_joint" in idx and idx["base_front_right_steering_joint"] < len(msg.position):
                p = float(msg.position[idx["base_front_right_steering_joint"]])
                st["fr_min"] = min(float(st["fr_min"]), p)  # type: ignore[arg-type]
                st["fr_max"] = max(float(st["fr_max"]), p)  # type: ignore[arg-type]

        sub = node.create_subscription(JointState, f"/{bot}/joint_states", _cb, 20)
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        stop_ev = threading.Event()
        th = threading.Thread(
            target=lambda: [ex.spin_once(timeout_sec=0.05) for _ in iter(lambda: not stop_ev.is_set(), False)],
            daemon=True,
        )
        th.start()
        try:
            # Wait briefly for joint_states flow
            t_js = time.time()
            while time.time() - t_js < 8.0 and int(st["js_n"]) < 3:  # type: ignore[arg-type]
                time.sleep(0.1)
            # Gentle bidirectional actuation pulse (<= 0.15 m/s * 1.6s -> ~0.09-0.18 m max!)
            t_p = time.time()
            while time.time() - t_p < pulse_wall_s:
                tw = Twist()
                tw.linear.x = 0.20
                tw.angular.z = 0.04
                pub.publish(tw)
                time.sleep(0.08)
            # Return to zero and confirm stop
            t_s = time.time()
            while time.time() - t_s < 1.5:
                pub.publish(Twist())
                time.sleep(0.08)
        finally:
            stop_ev.set()
            th.join(timeout=2.0)
            del sub
            ex.remove_node(node)
            node.destroy_node()
            if own_ctx and rclpy.ok():
                rclpy.shutdown()

        fl_d = (float(st["fl_max"]) - float(st["fl_min"])) if math.isfinite(float(st["fl_min"])) else 0.0  # type: ignore[arg-type]
        fr_d = (float(st["fr_max"]) - float(st["fr_min"])) if math.isfinite(float(st["fr_min"])) else 0.0  # type: ignore[arg-type]
        verdict = evaluate_preflight_response(
            bl_max_rad_s=float(st["bl_max"]),  # type: ignore[arg-type]
            br_max_rad_s=float(st["br_max"]),  # type: ignore[arg-type]
            fl_steer_delta_rad=fl_d,
            fr_steer_delta_rad=fr_d,
            wheel_thresh_rad_s=wheel_thresh_rad_s,
            steer_thresh_rad=steer_thresh_rad,
        )
        rec = {
            "attempt": attempt,
            "js_n": int(st["js_n"]),  # type: ignore[arg-type]
            "bl_max_rad_s": round(float(st["bl_max"]), 4),  # type: ignore[arg-type]
            "br_max_rad_s": round(float(st["br_max"]), 4),  # type: ignore[arg-type]
            "fl_steer_delta_rad": round(fl_d, 4),
            "fr_steer_delta_rad": round(fr_d, 4),
            **verdict,
        }
        attempts.append(rec)
        if verdict["ok"]:
            return {"ok": True, "bot": bot, "restarts": attempt - 1, "attempts": attempts}
        if attempt < max_attempts:
            print(
                f"  [PREFLIGHT] {bot} attempt {attempt} FAILED {verdict['failed_joints']} "
                f"(bl={rec['bl_max_rad_s']}, br={rec['br_max_rad_s']}, fl_d={rec['fl_steer_delta_rad']}, fr_d={rec['fr_steer_delta_rad']}); "
                f"restarting controller process...",
                flush=True,
            )
            stop_controller_fn()
            time.sleep(1.0)
            launch_controller_fn()
    return {"ok": False, "bot": bot, "restarts": len(attempts) - 1, "attempts": attempts}
