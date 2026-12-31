"""Independent synthetic ROS 2 publishers for recorder verification (no app deps)."""

from __future__ import annotations

import argparse
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64


def _set_stamp(stamp, t_s: float) -> None:
    sec = int(math.floor(t_s))
    nsec = int(round((t_s - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    stamp.sec = sec
    stamp.nanosec = nsec


def _make_pose_stamped(t_s: float, x: float, y: float, frame_id: str = "map") -> PoseStamped:
    msg = PoseStamped()
    _set_stamp(msg.header.stamp, t_s)
    msg.header.frame_id = frame_id
    msg.pose.position.x = float(x)
    msg.pose.position.y = float(y)
    msg.pose.position.z = 0.0
    msg.pose.orientation.w = 1.0
    return msg


def _make_odom(t_s: float, x: float, y: float, frame_id: str = "odom", child: str = "base_footprint") -> Odometry:
    msg = Odometry()
    _set_stamp(msg.header.stamp, t_s)
    msg.header.frame_id = frame_id
    msg.child_frame_id = child
    msg.pose.pose.position.x = float(x)
    msg.pose.pose.position.y = float(y)
    msg.pose.pose.orientation.w = 1.0
    return msg


def _make_clock(t_s: float) -> Clock:
    msg = Clock()
    _set_stamp(msg.clock, t_s)
    return msg


def _wait_for_subs(node: Node, pubs: list, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(p.get_subscription_count() >= 1 for p in pubs):
            time.sleep(0.15)  # allow DDS discovery settle
            return
        rclpy.spin_once(node, timeout_sec=0.02)
    raise RuntimeError("Timed out waiting for recorder subscription discovery")


def run_scenario(scenario: str, count: int = 20, rate_hz: float = 20.0) -> None:
    rclpy.init()
    node = Node(f"synth_pub_{scenario}")
    try:
        if scenario == "uniform":
            p = node.create_publisher(PoseStamped, "/synth/ref", 100)
            _wait_for_subs(node, [p])
            dt = 1.0 / rate_hz
            for i in range(count):
                p.publish(_make_pose_stamped(10.0 + i * dt, float(i), 0.0))
                time.sleep(dt)

        elif scenario == "multirate":
            p_fast = node.create_publisher(PoseStamped, "/synth/fast", 100)
            p_mid = node.create_publisher(Odometry, "/synth/mid", 100)
            p_slow = node.create_publisher(Float64, "/synth/slow", 100)
            _wait_for_subs(node, [p_fast, p_mid, p_slow])
            for k in range(20):
                t = 1.0 + k * 0.05  # 20 Hz base tick
                p_fast.publish(_make_pose_stamped(t, float(k), 0.0))
                if k % 2 == 0:  # 10 Hz
                    p_mid.publish(_make_odom(t, float(k), 1.0))
                if k % 4 == 0:  # 5 Hz
                    f = Float64()
                    f.data = float(k)
                    p_slow.publish(f)
                time.sleep(0.05)

        elif scenario == "delayed":
            p = node.create_publisher(PoseStamped, "/synth/delayed", 100)
            _wait_for_subs(node, [p])
            delays = [0.02, 0.20, 0.02, 0.25, 0.02]
            for i, d in enumerate(delays):
                time.sleep(d)
                p.publish(_make_pose_stamped(100.0 + i * 0.1, float(i), 0.0))

        elif scenario == "paused_clock":
            pc = node.create_publisher(Clock, "/clock", 100)
            pp = node.create_publisher(PoseStamped, "/synth/paused", 100)
            _wait_for_subs(node, [pc, pp])
            for i in range(6):
                pc.publish(_make_clock(12.5))  # frozen sim clock
                rclpy.spin_once(node, timeout_sec=0.01)
                pp.publish(_make_pose_stamped(12.5, float(i), 0.0))
                time.sleep(0.06)

        elif scenario == "clock_reset":
            pc = node.create_publisher(Clock, "/clock", 100)
            pp = node.create_publisher(PoseStamped, "/synth/reset", 100)
            _wait_for_subs(node, [pc, pp])
            for t in (100.0, 100.5, 101.0, 0.0, 0.5, 1.0):
                pc.publish(_make_clock(t))
                rclpy.spin_once(node, timeout_sec=0.01)
                pp.publish(_make_pose_stamped(t, t, 0.0))
                time.sleep(0.05)

        elif scenario == "unstamped":
            pp = node.create_publisher(Pose, "/synth/pose_unstamped", 100)
            pf = node.create_publisher(Float64, "/synth/float_unstamped", 100)
            _wait_for_subs(node, [pp, pf])
            for i in range(5):
                pose = Pose()
                pose.position.x = float(i)
                pose.orientation.w = 1.0
                pp.publish(pose)
                fl = Float64()
                fl.data = 10.0 + i
                pf.publish(fl)
                time.sleep(0.03)

        elif scenario == "duplicate_stamps":
            p = node.create_publisher(PoseStamped, "/synth/dup", 100)
            _wait_for_subs(node, [p])
            for x in (1.0, 2.0, 3.0):
                p.publish(_make_pose_stamped(5.0, x, 0.0))
                time.sleep(0.03)

        elif scenario == "out_of_order":
            p = node.create_publisher(PoseStamped, "/synth/ooo", 100)
            _wait_for_subs(node, [p])
            for t in (1.0, 2.0, 4.0, 3.0, 5.0):
                p.publish(_make_pose_stamped(t, t, 0.0))
                time.sleep(0.03)

        elif scenario == "missing_values":
            p = node.create_publisher(PoseStamped, "/synth/missing", 100)
            pf = node.create_publisher(Float64, "/synth/missing_f", 100)
            _wait_for_subs(node, [p, pf])
            vals = [(0.0, 0.0), (math.nan, 0.0), (math.inf, 0.0), (-math.inf, 1.0)]
            for i, (x, y) in enumerate(vals):
                p.publish(_make_pose_stamped(1.0 + i, x, y))
                fl = Float64()
                fl.data = math.nan if i == 1 else float(i)
                pf.publish(fl)
                time.sleep(0.03)

        elif scenario == "infinite":
            p = node.create_publisher(PoseStamped, "/synth/live", 100)
            _wait_for_subs(node, [p])
            i = 0
            while rclpy.ok():
                p.publish(_make_pose_stamped(1.0 + i * 0.05, float(i), 0.0))
                i += 1
                time.sleep(0.05)

        elif scenario == "eval_pair":
            pr = node.create_publisher(PoseStamped, "/synth/gt", 100)
            pe = node.create_publisher(PoseStamped, "/synth/est", 100)
            _wait_for_subs(node, [pr, pe])
            # Exact analytical linear drift: e(t) = t for t in {0,1,2,3,4}
            for t in range(5):
                pr.publish(_make_pose_stamped(10.0 + float(t), float(t), 0.0))
                pe.publish(_make_pose_stamped(10.0 + float(t), float(t), float(t)))
                time.sleep(0.04)

        elif scenario == "load":
            p = node.create_publisher(PoseStamped, "/synth/load", 500)
            _wait_for_subs(node, [p])
            dt = 1.0 / rate_hz
            next_t = time.monotonic()
            for i in range(count):
                p.publish(_make_pose_stamped(1000.0 + i * dt, i * 0.01, math.sin(i * 0.05)))
                next_t += dt
                rem = next_t - time.monotonic()
                if rem > 0:
                    time.sleep(rem)
        else:
            raise ValueError(f"Unknown scenario: {scenario!r}")

        time.sleep(0.2)  # let DDS flush final packets
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--rate-hz", type=float, default=20.0)
    args = parser.parse_args()
    run_scenario(args.scenario, count=args.count, rate_hz=args.rate_hz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
