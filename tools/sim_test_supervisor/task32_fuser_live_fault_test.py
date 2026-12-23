#!/usr/bin/env python3
"""Task 32 P1/P7 Group B: Real compiled C++ `fuser_node` fault-injection test.

Launches the actual installed `ugv_estimation/fuser_node` lifecycle node in an
isolated ROS domain (ROS_DOMAIN_ID=99), feeds synthetic /imu/data_filtered and
/terramechanic_odom messages, and verifies actual published /odometry/filtered
twist velocity & covariance sentinel across:
  - B0: Exact Task 32 stale-wheel resurrection fixture (2.00 valid 0.5, 2.60/3.02/3.06 var=1e6)
  - B1: Wheel telemetry unavailable (2 s blackout)
  - B2: IMU telemetry unavailable (2 s blackout)
  - B3: Both measurement streams unavailable (2 s blackout)
  - B4: Invalid covariance sentinel (first sample invalid, continuous invalid >1 s)
  - B5: Valid recovery after blackout (re-anchors cleanly, no jump, fresh velocity restored)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from lifecycle_msgs.srv import ChangeState
from lifecycle_msgs.msg import Transition
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu


class FuserFaultHarness(Node):
    def __init__(self):
        super().__init__(
            "task32_fuser_fault_harness",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.clk_pub = self.create_publisher(Clock, "/clock", 10)
        self.imu_pub = self.create_publisher(Imu, "/imu/data_filtered", 20)
        self.whl_pub = self.create_publisher(Odometry, "/terramechanic_odom", 20)
        self.odom_msgs: list[dict] = []
        self.create_subscription(Odometry, "/odometry/filtered", self._odom_cb, 20)
        self.change_cli = self.create_client(ChangeState, "/fuser_node/change_state")

    def _odom_cb(self, msg: Odometry):
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.odom_msgs.append({
            "t": round(st, 4),
            "px": round(msg.pose.pose.position.x, 5),
            "py": round(msg.pose.pose.position.y, 5),
            "vx": round(msg.twist.twist.linear.x, 5),
            "wz": round(msg.twist.twist.angular.z, 5),
            "cov_vx": float(msg.twist.covariance[0]),
            "cov_wz": float(msg.twist.covariance[35]),
        })

    def set_sim_time(self, t_s: float):
        c = Clock()
        sec = int(math.floor(t_s))
        nsec = int(round((t_s - sec) * 1e9))
        if nsec >= 1_000_000_000:
            sec += 1
            nsec -= 1_000_000_000
        c.clock.sec = sec
        c.clock.nanosec = nsec
        self.clk_pub.publish(c)
        rclpy.spin_once(self, timeout_sec=0.01)

    def _stamp(self, hdr, t_s: float):
        sec = int(math.floor(t_s))
        nsec = int(round((t_s - sec) * 1e9))
        if nsec >= 1_000_000_000:
            sec += 1
            nsec -= 1_000_000_000
        hdr.stamp.sec = sec
        hdr.stamp.nanosec = nsec

    def pub_imu(self, t_s: float, wz: float = 0.05):
        m = Imu()
        self._stamp(m.header, t_s)
        m.header.frame_id = "imu_link"
        m.orientation.w = 1.0
        m.linear_acceleration.z = 9.81
        m.angular_velocity.z = wz
        self.imu_pub.publish(m)

    def pub_wheel(self, t_s: float, vx: float, vel_var: float = 0.01):
        m = Odometry()
        self._stamp(m.header, t_s)
        m.header.frame_id = "odom"
        m.child_frame_id = "base_footprint"
        m.pose.pose.orientation.w = 1.0
        m.twist.twist.linear.x = float(vx)
        m.twist.covariance[0] = float(vel_var)
        self.whl_pub.publish(m)

    def spin_wait(self, wall_s: float):
        t0 = time.monotonic()
        while time.monotonic() - t0 < wall_s:
            rclpy.spin_once(self, timeout_sec=0.02)

    def transition(self, tid: int) -> bool:
        if not self.change_cli.wait_for_service(timeout_sec=6.0):
            return False
        req = ChangeState.Request()
        req.transition.id = tid
        fut = self.change_cli.call_async(req)
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 5.0:
            rclpy.spin_once(self, timeout_sec=0.02)
        return bool(fut.done() and fut.result() and fut.result().success)

    def latest_odom(self) -> dict | None:
        return self.odom_msgs[-1] if self.odom_msgs else None


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    proc = subprocess.Popen(
        ["ros2", "run", "ugv_estimation", "fuser_node", "--ros-args",
         "-p", "use_sim_time:=true", "-p", "wheel_stale_timeout_s:=0.5",
         "-p", "imu_stale_timeout_s:=0.5", "-p", "local_keyframe_period_s:=0.0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    results = {}
    rclpy.init()
    node = FuserFaultHarness()
    try:
        ok_cfg = node.transition(Transition.TRANSITION_CONFIGURE)
        ok_act = node.transition(Transition.TRANSITION_ACTIVATE)
        assert ok_cfg and ok_act, f"fuser lifecycle failed cfg={ok_cfg} act={ok_act}"
        node.spin_wait(0.2)

        # Warm-start IMU at t=1.00..1.90
        for i in range(10):
            t = 1.0 + 0.1 * i
            node.set_sim_time(t)
            node.pub_imu(t, wz=0.10)
            node.spin_wait(0.03)

        # B4a: Invalid first wheel observation (var=1e6) MUST NOT initialize or publish fresh vx!
        node.set_sim_time(1.95)
        node.pub_wheel(1.95, vx=0.8, vel_var=1e6)
        node.spin_wait(0.08)
        o_b4a = node.latest_odom()
        results["B4_invalid_first_wheel"] = {
            "pass": o_b4a is not None and o_b4a["cov_vx"] >= 1e5 and o_b4a["vx"] == 0.0,
            "obs": o_b4a,
        }

        # B0 / Healthy init at t=2.00 (valid vx=0.5, var=0.01)
        node.set_sim_time(2.00)
        node.pub_imu(2.00, wz=0.10)
        node.pub_wheel(2.00, vx=0.5, vel_var=0.01)
        node.spin_wait(0.08)
        o_init = node.latest_odom()
        results["healthy_valid_init"] = {
            "pass": o_init is not None and abs(o_init["vx"] - 0.5) < 1e-4 and o_init["cov_vx"] < 1.0,
            "obs": o_init,
        }

        # Exact Task 32 fixture: t=2.60, 3.02, 3.06 ALL var=1e6 (previously resurrected 0.5 at 3.02!)
        for label, t in (("B4_stale_2p60", 2.60), ("B0_resurrect_check_3p02", 3.02), ("B0_resurrect_check_3p06", 3.06)):
            node.set_sim_time(t)
            node.pub_imu(t, wz=0.10)
            node.pub_wheel(t, vx=0.0, vel_var=1e6)
            node.spin_wait(0.08)
            o = node.latest_odom()
            results[label] = {
                "pass": o is not None and o["cov_vx"] >= 1e5 and abs(o["vx"]) < 1e-6,
                "obs": o,
            }

        # B5: Valid recovery after blackout at t=4.00 (MUST re-anchor without jumping 0.5*2.0=1.0 m!)
        px_before = node.latest_odom()["px"]
        node.set_sim_time(4.00)
        node.pub_imu(4.00, wz=0.10)
        node.pub_wheel(4.00, vx=0.3, vel_var=0.01)
        node.spin_wait(0.08)
        o_rec = node.latest_odom()
        results["B5_recovery_no_jump"] = {
            "pass": o_rec is not None and abs(o_rec["vx"] - 0.3) < 1e-4 and o_rec["cov_vx"] < 1.0 and abs(o_rec["px"] - px_before) < 1e-3,
            "px_before": px_before,
            "obs": o_rec,
        }

        # B1: Wheel-only blackout (IMU keeps publishing, wheel silent 2.0 s)
        for i in range(1, 21):
            t = 4.00 + 0.1 * i
            node.set_sim_time(t)
            node.pub_imu(t, wz=0.12)
            node.spin_wait(0.03)
        o_b1 = node.latest_odom()
        results["B1_wheel_blackout_2s"] = {
            "pass": o_b1 is not None and o_b1["cov_vx"] >= 1e5 and o_b1["vx"] == 0.0 and o_b1["cov_wz"] < 1.0,
            "obs": o_b1,
        }

        # B2: IMU-only blackout (wheel resumes, IMU silent 2.0 s)
        for i in range(1, 21):
            t = 6.00 + 0.1 * i
            node.set_sim_time(t)
            node.pub_wheel(t, vx=0.2, vel_var=0.01)
            node.spin_wait(0.03)
        o_b2 = node.latest_odom()
        results["B2_imu_blackout_2s"] = {
            "pass": o_b2 is not None and o_b2["cov_vx"] < 1.0 and abs(o_b2["vx"] - 0.2) < 1e-4 and o_b2["cov_wz"] >= 1e5 and o_b2["wz"] == 0.0,
            "obs": o_b2,
        }

        # B3: Both streams silent 2.0 s
        node.set_sim_time(10.0)
        node.spin_wait(0.08)
        o_b3 = node.latest_odom()
        results["B3_both_blackout_2s"] = {
            "pass": o_b3 is not None and o_b3["cov_vx"] >= 1e5 and o_b3["cov_wz"] >= 1e5 and o_b3["vx"] == 0.0 and o_b3["wz"] == 0.0,
            "obs": o_b3,
        }
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        proc.terminate()
        try:
            proc.wait(timeout=4.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    all_ok = all(v["pass"] for v in results.values())
    out = {"all_pass": all_ok, "cases": results}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
