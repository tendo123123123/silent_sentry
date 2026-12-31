"""Independent geometric regression tests for AckermannTwistController (Task 15).

Physical URDF mapping verified from bot.urdf.xacro:
  - Wheelbase L = 0.900 m (front axle x=+0.39, rear axle x=-0.51)
  - Front wheel-center track T_front = 0.680 m (y = +/-0.340 m)
  - Rear wheel-center track T_rear = 0.670 m (y = +/-0.335 m)
  - Wheel radius r = 0.175 m
  - Steering joint limits: [-0.2616, +0.2616] rad (+/-14.989 deg)
  - Rear wheel velocity limits: [-10.0, +10.0] rad/s
  - joint[0] (*_left_*) is physically at y < 0 (RIGHT side in ROS +X fwd, +Y left)
  - joint[1] (*_right_*) is physically at y > 0 (LEFT side in ROS +X fwd, +Y left)
  - Steering axis points along world -Z, so negative joint angle = LEFT (+yaw) turn.
"""

import math
import pytest
import rclpy
from geometry_msgs.msg import Twist

from ugv_ackermann_controller.ackermann_twist_controller import AckermannTwistController

URDF_L = 0.90
URDF_T_FRONT = 0.68
URDF_T_REAR = 0.67
URDF_R = 0.175
URDF_STEER_LIM = 0.2616
URDF_WHEEL_LIM = 10.0


@pytest.fixture(scope="module")
def ros_ctx():
    rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


@pytest.fixture()
def ctrl(ros_ctx):
    node = AckermannTwistController()
    # Keep unit tests quiet/deterministic: do not rely on wall timer ticks.
    node.destroy_timer(node.timer)
    yield node
    node.destroy_node()


def _expected_ackermann(center_delta: float, L: float = URDF_L, T: float = URDF_T_FRONT):
    """Independent analytical Ackermann angles for joint[0] (y<0, RIGHT) and joint[1] (y>0, LEFT)."""
    if abs(center_delta) < 1e-6:
        return 0.0, 0.0
    R = L / math.tan(abs(center_delta))
    if center_delta > 0:  # positive joint angle = RIGHT turn -> joint[0] (RIGHT) is INNER
        j0 = math.atan(L / (R - T / 2.0))
        j1 = math.atan(L / (R + T / 2.0))
    else:  # negative joint angle = LEFT turn -> joint[1] (LEFT) is INNER
        j0 = -math.atan(L / (R + T / 2.0))
        j1 = -math.atan(L / (R - T / 2.0))
    return j0, j1


def test_straight_motion_symmetric(ctrl):
    delta = ctrl.twist_to_ackermann_kinematics(0.25, 0.0)
    j0, j1 = ctrl.calculate_ackermann_angles(delta)
    w0, w1 = ctrl.calculate_wheel_velocities(0.25, delta)
    assert delta == 0.0
    assert j0 == 0.0 and j1 == 0.0
    assert math.isclose(w0, 0.25 / URDF_R, rel_tol=1e-9)
    assert math.isclose(w1, w0, rel_tol=1e-9)


def test_zero_and_near_zero_velocity(ctrl):
    ctrl.current_steering_angle = -0.10
    assert ctrl.twist_to_ackermann_kinematics(0.0, -0.10) == -0.10
    assert ctrl.twist_to_ackermann_kinematics(0.0005, -0.10) == -0.10
    assert ctrl.calculate_wheel_velocities(0.0, -0.10) == (0.0, 0.0)
    assert ctrl.calculate_wheel_velocities(0.0005, -0.10) == (0.0, 0.0)


def test_left_and_right_steering_geometry_matches_urdf_front_track(ctrl):
    # Gentle LEFT turn (cmd_w = +0.04 -> internal angular_vel = -0.04)
    delta_l = ctrl.twist_to_ackermann_kinematics(0.25, -0.04)
    assert delta_l < 0.0
    j0_l, j1_l = ctrl.calculate_ackermann_angles(delta_l)
    exp0_l, exp1_l = _expected_ackermann(delta_l, URDF_L, URDF_T_FRONT)
    assert math.isclose(j0_l, exp0_l, abs_tol=1e-4)
    assert math.isclose(j1_l, exp1_l, abs_tol=1e-4)
    # Physical LEFT wheel (j1, y>0) is INNER and must have larger magnitude
    assert abs(j1_l) > abs(j0_l)

    # Symmetric RIGHT turn (cmd_w = -0.04 -> internal angular_vel = +0.04)
    delta_r = ctrl.twist_to_ackermann_kinematics(0.25, 0.04)
    j0_r, j1_r = ctrl.calculate_ackermann_angles(delta_r)
    assert math.isclose(delta_r, -delta_l, abs_tol=1e-9)
    assert math.isclose(j0_r, -j1_l, abs_tol=1e-9)
    assert math.isclose(j1_r, -j0_l, abs_tol=1e-9)


def test_individual_steering_limits_respected_under_saturation(ctrl):
    # Task 14 command (v=0.25, cmd_w=+0.10) and extreme command (cmd_w=+0.50)
    for v, wz in [(0.25, 0.10), (0.25, -0.10), (0.25, 0.50), (0.25, -0.50), (-0.25, 0.30)]:
        delta = ctrl.twist_to_ackermann_kinematics(v, -wz)
        j0, j1 = ctrl.calculate_ackermann_angles(delta)
        assert abs(delta) <= URDF_STEER_LIM + 1e-12
        assert abs(j0) <= URDF_STEER_LIM + 1e-12, f"j0={math.degrees(j0):.2f}deg exceeded limit for v={v}, wz={wz}"
        assert abs(j1) <= URDF_STEER_LIM + 1e-12, f"j1={math.degrees(j1):.2f}deg exceeded limit for v={v}, wz={wz}"
        # Both front wheel rays must still meet at the same ICR (exact Ackermann geometry)
        if abs(j0) > 1e-4 and abs(j1) > 1e-4:
            r0 = URDF_L / math.tan(abs(j0))
            r1 = URDF_L / math.tan(abs(j1))
            assert math.isclose(abs(r0 - r1), URDF_T_FRONT, abs_tol=1e-3)


def test_rear_wheel_differential_ordering_forward_and_reverse(ctrl):
    # Forward LEFT (cmd_w=+0.05 -> delta < 0): j0 (RIGHT/OUTER) must be faster than j1 (LEFT/INNER)
    dl = ctrl.twist_to_ackermann_kinematics(0.25, -0.05)
    w0, w1 = ctrl.calculate_wheel_velocities(0.25, dl)
    assert w0 > w1 > 0.0
    R = URDF_L / math.tan(abs(dl))
    assert math.isclose(w0 / w1, (R + URDF_T_REAR / 2.0) / (R - URDF_T_REAR / 2.0), rel_tol=1e-6)

    # Reverse with +wz (cmd_v=-0.25, cmd_w=+0.05 -> delta > 0): j1 (LEFT/OUTER) faster in reverse
    dr = ctrl.twist_to_ackermann_kinematics(-0.25, -0.05)
    assert dr > 0.0
    wr0, wr1 = ctrl.calculate_wheel_velocities(-0.25, dr)
    assert wr1 < wr0 < 0.0
    assert abs(wr1) > abs(wr0)


def test_nonfinite_cmd_vel_rejected_and_zeroed(ctrl):
    for bad_v, bad_w in [(math.nan, 0.0), (0.0, math.nan), (math.inf, 0.0), (0.25, -math.inf)]:
        ctrl.current_linear_vel = 0.3
        ctrl.target_steering_angle = -0.1
        msg = Twist()
        msg.linear.x = bad_v
        msg.angular.z = bad_w
        ctrl.cmd_vel_callback(msg)
        assert math.isfinite(ctrl.current_linear_vel) and ctrl.current_linear_vel == 0.0
        assert math.isfinite(ctrl.current_angular_vel) and ctrl.current_angular_vel == 0.0
        assert math.isfinite(ctrl.target_steering_angle) and ctrl.target_steering_angle == 0.0


def test_wheel_velocity_limits_clamped(ctrl):
    w0, w1 = ctrl.calculate_wheel_velocities(5.0, 0.0)
    assert abs(w0) <= URDF_WHEEL_LIM
    assert abs(w1) <= URDF_WHEEL_LIM


def test_command_timeout_resets_velocity_and_centers_steering(ctrl):
    ctrl.current_linear_vel = 0.3
    ctrl.target_steering_angle = -0.1
    ctrl.current_steering_angle = -0.1
    # Force last_cmd_time into the past beyond cmd_timeout
    ctrl.last_cmd_time = ctrl.get_clock().now() - rclpy.duration.Duration(seconds=ctrl.cmd_timeout + 1.0)
    ctrl.update_steering()
    assert ctrl.current_linear_vel == 0.0
    assert ctrl.target_steering_angle == 0.0
    assert abs(ctrl.current_steering_angle) < 0.1
