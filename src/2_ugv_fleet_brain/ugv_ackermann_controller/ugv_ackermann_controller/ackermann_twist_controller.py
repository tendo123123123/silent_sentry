#!/usr/bin/env python3

import rclpy
from rclpy._rclpy_pybind11 import RCLError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64MultiArray
import math


class AckermannTwistController(Node):
    def __init__(self):
        super().__init__('ackermann_twist_controller')
        
        # Robot parameters matching expanded bot.urdf.xacro:
        #   - Wheelbase L: front axle x=+0.39 m, rear axle x=-0.51 m -> 0.900 m
        #   - Front wheel-center track T_front: y=+/-0.340 m (pivots y=+/-0.265 m,
        #     wheel offset +/-0.075 m) -> 0.680 m
        #   - Rear wheel-center track T_rear: y=+/-0.335 m -> 0.670 m
        #   - Wheel radius r: 0.175 m
        #   - Steering joint limits (URDF & ros2_control): +/-0.2616 rad (+/-14.989 deg)
        #   - Rear wheel velocity limits (ros2_control): +/-10.0 rad/s
        #
        # NOTE on physical side mapping in ROS (+X forward, +Y left, +Z up):
        #   joint[0] (*_left_*) is physically at y < 0 (RIGHT side of chassis).
        #   joint[1] (*_right_*) is physically at y > 0 (LEFT side of chassis).
        #   Steering joint axes point along world -Z (rpy=-pi/2,0,0; axis=0,1,0),
        #   so positive joint angle steers RIGHT (-yaw). Interface names/order are
        #   preserved for compatibility with bot_controller.yaml.
        self.wheelbase = 0.9  # Distance between front and rear axles (m)
        self.front_track_width = 0.68  # Distance between front wheel centers (m)
        self.rear_track_width = 0.67   # Distance between rear wheel centers (m)
        self.track_width = self.rear_track_width
        self.wheel_radius = 0.175  # Wheel radius in meters
        self.max_steering_angle = 0.2616  # Individual joint limit (14.989 deg, URDF)
        self.max_wheel_omega = 10.0  # Rear wheel velocity command limit (rad/s)
        # Max center steering angle such that the INNER wheel stays at +/-max_steering_angle
        # while preserving exact ICR Ackermann geometry across front_track_width.
        self.max_center_steering_angle = math.atan(
            1.0 / (1.0 / math.tan(self.max_steering_angle) + (self.front_track_width / 2.0) / self.wheelbase)
        )
        
        # Internal state variables for bicycle kinematic model
        self.current_steering_angle = 0.0  # Current actual steering angle
        self.target_steering_angle = 0.0   # Target steering angle from kinematics
        self.steering_rate = 2.0  # Rate of steering change (rad/s) - increased for responsiveness
        
        # Timer for continuous steering updates
        self.timer_period = 0.02  # 50 Hz update rate for smoother kinematic control
        self.timer = self.create_timer(self.timer_period, self.update_steering)
        
        # Current command velocities
        self.current_linear_vel = 0.0
        self.current_angular_vel = 0.0
        self.last_cmd_time = self.get_clock().now()
        
        # Timeout settings
        self.cmd_timeout = 2.0  # 2 seconds timeout to reset steering to center
        self.steering_reset_rate = 0.5  # Rate to return steering to center (rad/s)
        self.is_resetting_steering = False  # Flag to track if we're auto-resetting
        
        # Publishers for wheel velocities and steering angles
        self.wheel_vel_pub = self.create_publisher(
            Float64MultiArray, 
            '/forward_velocity_controller/commands', 
            10
        )
        
        self.steering_pub = self.create_publisher(
            Float64MultiArray,
            '/forward_position_controller/commands',
            10
        )
        
        # Subscriber to cmd_vel
        self.cmd_vel_sub = self.create_subscription(
            Twist,
            '/cmd_vel',
            self.cmd_vel_callback,
            10
        )
        
        self.get_logger().info('Ackermann Twist Controller started with enhanced steering control')
        
    def cmd_vel_callback(self, msg):
        if not (math.isfinite(msg.linear.x) and math.isfinite(msg.angular.z)):
            self.get_logger().warning(
                f'Rejecting non-finite /cmd_vel: linear.x={msg.linear.x}, angular.z={msg.angular.z}'
            )
            self.current_linear_vel = 0.0
            self.current_angular_vel = 0.0
            self.target_steering_angle = 0.0
            self.last_cmd_time = self.get_clock().now()
            return

        # URDF steering joint axes point along world -Z, so positive joint angle
        # produces a RIGHT (-yaw) turn. Negate msg.angular.z to preserve ROS +yaw=LEFT.
        linear_vel = msg.linear.x  # Forward velocity from standard cmd_vel
        angular_vel = -msg.angular.z  # Internal steering-rate convention (positive = RIGHT)
        
        # Appling Bicycle Kinematic Model for Twist to Ackermann Conversion
        steering_angle = self.twist_to_ackermann_kinematics(linear_vel, angular_vel)
        
        # Storing commands
        self.current_linear_vel = linear_vel
        self.current_angular_vel = angular_vel
        self.target_steering_angle = steering_angle  # Target from kinematic model
        self.last_cmd_time = self.get_clock().now()

        # Resetting auto-reset flag when new commands are received
        if abs(linear_vel) > 0.001 or abs(angular_vel) > 0.001:
            self.is_resetting_steering = False
        
        # Calculating Turning Radius for Debug Logging
        if abs(angular_vel) > 0.001:
            turning_radius = linear_vel / angular_vel
        else:   
            turning_radius = math.inf #Infinite for straight line motion
        self.get_logger().info(
            f'CMD: linear={msg.linear.x:.2f} -> corrected={linear_vel:.2f}, angular={angular_vel:.2f} -> steering={math.degrees(steering_angle):.1f}°'
        )
    
    def twist_to_ackermann_kinematics(self, linear_vel, angular_vel):
        """
        This code transforms Twist command to steering angle using bicycle kinematic model.
        
        Inverse Kinematics:
        We have: v (linear velocity), ω (angular velocity)
        We need: δ (steering angle)
        
        Theory:
        1. ω = v/R  (fundamental kinematic relationship)
        2. R = v/ω  (turning radius)
        3. R = L/tan(δ)  (bicycle model geometry)
        4. Therefore: v/ω = L/tan(δ)
        5. tan(δ) = L*ω/v
        6. δ = atan(L*ω/v)
        """

        # Handling special cases
        if abs(linear_vel) < 0.001: 
            # If linear velocity is near zero, then ignore it and maintain current steering angle
            return self.current_steering_angle
        
        if abs(angular_vel) < 0.001:
            # If angular velocity is near zero, then ignore it and keep steering straight
            return 0.0
        
        # Applying bicycle kinematic model: δ = atan(L*ω/v)
        steering_angle = math.atan(self.wheelbase * angular_vel / linear_vel)

        # Clamp center angle so the INNER front wheel stays within its physical joint limit.
        steering_angle = max(-self.max_center_steering_angle,
                             min(self.max_center_steering_angle, steering_angle))

        return steering_angle
    
    def update_steering(self):
        # Continuously publishing steering and wheel commands based on current steering and velocity
        current_time = self.get_clock().now()
        time_diff = (current_time - self.last_cmd_time).nanoseconds / 1e9
        
        # Checking for command timeout
        if time_diff > self.cmd_timeout:
            # Timeout exceeded so stopping all the motiona and bringing the robot to default state
            self.current_linear_vel = 0.0
            self.current_angular_vel = 0.0
            self.target_steering_angle = 0.0
            self.is_resetting_steering = True
            
            # Returning steering to center position
            if abs(self.current_steering_angle) > 0.001:
                # Calculate direction to move toward center
                if self.current_steering_angle > 0:
                    reset_direction = -1.0
                else:
                    reset_direction = 1.0
                reset_change = reset_direction * self.steering_reset_rate * self.timer_period
                
                # Overshoot Prevention
                if abs(self.current_steering_angle) < abs(reset_change):
                    self.current_steering_angle = 0.0  # Directly change to center position
                else:
                    self.current_steering_angle += reset_change
                    
                self.get_logger().debug(f'Command Timeout Exceeded, resetting steering angle: {math.degrees(self.current_steering_angle):.1f} to 0.0')
            else:
                self.is_resetting_steering = False
        else:
            # No timeout - update steering to match kinematic target
            self.is_resetting_steering = False
            
            # Smoothly move current steering toward kinematic target
            steering_error = self.target_steering_angle - self.current_steering_angle
            
            if abs(steering_error) > 0.001:
                # Calculating how much wheels can change once a callback
                max_change = self.steering_rate * self.timer_period
                steering_change = max(-max_change, min(max_change, steering_error)) # Overshoot Prevention and Sign Consideration
                self.current_steering_angle += steering_change
                
                # Keeping in the steering limits
                self.current_steering_angle = max(-self.max_steering_angle, 
                                                min(self.max_steering_angle, self.current_steering_angle))
        
        # Calculating wheel velocities based on current linear velocity and steering
        left_wheel_vel, right_wheel_vel = self.calculate_wheel_velocities(
            self.current_linear_vel, self.current_steering_angle
        )
        
        # Calculating individual steering angles
        left_steering, right_steering = self.calculate_ackermann_angles(self.current_steering_angle)

        # Publishing motion commands
        self.publish_steering_commands(left_steering, right_steering)
        self.publish_wheel_velocities(left_wheel_vel, right_wheel_vel)
        
        # Debug logging
        self.get_logger().debug(
            f'{"TIMEOUT" if self.is_resetting_steering else "KINEMATICS"}: '
            f'Target: {math.degrees(self.target_steering_angle):.1f}, '
            f'Current: {math.degrees(self.current_steering_angle):.1f}, '
            f'Wheels: L={left_wheel_vel:.2f}, R={right_wheel_vel:.2f}'
        )
    
    def calculate_wheel_velocities(self, linear_vel, steering_angle):
        """
        Calculating wheel velocities using bicycle kinematic model.
        
        Forward Kinematics for wheel speeds:
        We have: v (desired linear velocity), δ (steering angle)
        We need: v_left, v_right (rear wheel velocities)
        
        Theory:
        1. R = L/tan(δ)  (turning radius from steering angle)
        2. ω = v/R = v*tan(δ)/L  (angular velocity)
        3. v_left = ω * (R - track_width/2)  (inside wheel slower)
        4. v_right = ω * (R + track_width/2)  (outside wheel faster)
        """
        
        if abs(linear_vel) < 0.001:
            return 0.0, 0.0
        
        if abs(steering_angle) < 0.001:
            # Moving in straight line with same speed for both wheels
            wheel_vel = max(-self.max_wheel_omega,
                            min(self.max_wheel_omega, linear_vel / self.wheel_radius))
            return wheel_vel, wheel_vel
        
        # Calculating turning radius from steering angle
        turning_radius = self.wheelbase / math.tan(abs(steering_angle))
        
        # Calculating angular velocity from linear velocity and turning radius
        angular_vel = linear_vel / turning_radius
        
        # Calculating individual wheel speeds for rear wheels using rear_track_width.
        # joint[0] (base_back_left_wheel_joint) is at y<0 (physical RIGHT).
        # joint[1] (base_back_right_wheel_joint) is at y>0 (physical LEFT).
        if steering_angle > 0:  # Positive joint angle = RIGHT turn (y<0 side is INNER)
            left_radius = turning_radius - self.rear_track_width / 2.0
            right_radius = turning_radius + self.rear_track_width / 2.0
        else:  # Negative joint angle = LEFT turn (y>0 side is INNER)
            left_radius = turning_radius + self.rear_track_width / 2.0
            right_radius = turning_radius - self.rear_track_width / 2.0
        
        # Converting to individual wheel angular velocities and enforcing ros2_control limits
        left_wheel_vel = max(-self.max_wheel_omega,
                             min(self.max_wheel_omega, (angular_vel * left_radius) / self.wheel_radius))
        right_wheel_vel = max(-self.max_wheel_omega,
                              min(self.max_wheel_omega, (angular_vel * right_radius) / self.wheel_radius))
        
        return left_wheel_vel, right_wheel_vel
    
    def calculate_ackermann_angles(self, center_steering_angle):
        if abs(center_steering_angle) < 0.001:
            return 0.0, 0.0

        # Calculating turning radius using front wheel-center track width (0.680 m).
        # joint[0] (base_front_left_steering_joint) is at y<0 (physical RIGHT).
        # joint[1] (base_front_right_steering_joint) is at y>0 (physical LEFT).
        turning_radius = self.wheelbase / math.tan(abs(center_steering_angle))
        half_track = self.front_track_width / 2.0
        inner_denom = max(1e-6, turning_radius - half_track)
        outer_denom = turning_radius + half_track
        
        if center_steering_angle > 0:  # Positive joint angle = RIGHT turn (j0, y<0 is INNER)
            left_steering = math.atan(self.wheelbase / inner_denom)
            right_steering = math.atan(self.wheelbase / outer_denom)
        else:  # Negative joint angle = LEFT turn (j1, y>0 is INNER)
            left_steering = -math.atan(self.wheelbase / outer_denom)
            right_steering = -math.atan(self.wheelbase / inner_denom)

        # Hard safety clamp on individual steering joint limits (URDF: +/-0.2616 rad)
        left_steering = max(-self.max_steering_angle, min(self.max_steering_angle, left_steering))
        right_steering = max(-self.max_steering_angle, min(self.max_steering_angle, right_steering))
        
        return left_steering, right_steering
    
    def ackermann_to_twist_kinematics(self, linear_vel, steering_angle):
        """
        Forward Kinematics: To Convert Ackermann command back to Twist (for future).
        We Have: v (linear velocity), δ (steering angle)
        We need: ω (angular velocity)
        
        Theory:
        1. R = L/tan(δ)  (turning radius)
        2. ω = v/R = v*tan(δ)/L  (angular velocity)
        """
        
        if abs(linear_vel) < 0.001 or abs(steering_angle) < 0.001:
            return 0.0  # No motion
        
        # Forward kinematics: ω = v*tan(δ)/L
        angular_vel = linear_vel * math.tan(steering_angle) / self.wheelbase
        
        return angular_vel
    
    def publish_steering_commands(self, left_angle, right_angle):
        steering_msg = Float64MultiArray()
        steering_msg.data = [left_angle, right_angle]
        self.steering_pub.publish(steering_msg)
    
    def publish_wheel_velocities(self, left_vel, right_vel):
        velocity_msg = Float64MultiArray()
        # Note: If robot still moves backward, uncomment the next line to reverse wheel directions
        # left_vel, right_vel = -left_vel, -right_vel  # UNCOMMENT if needed
        velocity_msg.data = [left_vel, right_vel]
        self.wheel_vel_pub.publish(velocity_msg)
        
        # Debug log to help with troubleshooting
        self.get_logger().debug(f'Publishing wheel velocities: left={left_vel:.2f}, right={right_vel:.2f}')


def _spin_until_shutdown(node, spin_fn=rclpy.spin, ok_fn=rclpy.ok):
    """Spin node; suppress only shutdown-induced exceptions."""
    try:
        spin_fn(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        return
    except RCLError:
        if ok_fn():
            raise


def shutdown_node(node, ok_fn=rclpy.ok, shutdown_fn=rclpy.shutdown):
    """Destroy node first and shut down ROS context at most once."""
    try:
        if node is not None:
            node.destroy_node()
    except RCLError:
        if ok_fn():
            raise
    finally:
        if ok_fn():
            shutdown_fn()


def main(args=None):
    rclpy.init(args=args)
    node = AckermannTwistController()

    try:
        _spin_until_shutdown(node)
    finally:
        shutdown_node(node)


if __name__ == '__main__':
    main()
