#!/usr/bin/env python3
"""
The controller_manager runs NATIVELY on the robot's ROS_DOMAIN_ID,
not inside Gazebo. The EmconSystemInterface hardware plugin handles
gz-transport communication to the physics engine.

Supports optional `namespace` (default '' preserves exact single-robot root
behavior; non-empty e.g. 'alpha' isolates nodes, topics, services, and YAML
parameter roots under '/<namespace>').
"""
import tempfile
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _wrap_yaml_for_ns(src_path: str, ns: str) -> str:
    """Wrap bare node-name root keys under `ns` only when `ns` is non-empty."""
    clean_ns = ns.strip('/')
    if not clean_ns:
        return src_path
    data = yaml.safe_load(Path(src_path).read_text()) or {}
    wrapped = {clean_ns: data}
    out = Path(tempfile.gettempdir()) / f'ss_ns_{clean_ns}_{Path(src_path).name}'
    out.write_text(yaml.safe_dump(wrapped))
    return str(out)


def _setup_controllers(context, *args, **kwargs):
    use_sim_time = LaunchConfiguration('use_sim_time')
    ns = LaunchConfiguration('namespace').perform(context).strip('/')
    bot_name = LaunchConfiguration('bot_name')

    robot_description_content = Command([
        FindExecutable(name='xacro'), ' ',
        PathJoinSubstitution([
            FindPackageShare('bot_description'), 'urdf', 'bot.urdf.xacro'
        ]),
        ' bot_name:=', bot_name
    ])

    controller_params_raw = PathJoinSubstitution([
        FindPackageShare('bot_controller'), 'config', 'bot_controller.yaml'
    ]).perform(context)
    controller_params_file = _wrap_yaml_for_ns(controller_params_raw, ns)
    cm_name = f'/{ns}/controller_manager' if ns else '/controller_manager'
    tf_remaps = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
    ack_remaps = [
        ('/tf', 'tf'),
        ('/tf_static', 'tf_static'),
        ('/cmd_vel', 'cmd_vel'),
        ('/forward_velocity_controller/commands', 'forward_velocity_controller/commands'),
        ('/forward_position_controller/commands', 'forward_position_controller/commands'),
    ]

    ros2_control_node = Node(
        package='controller_manager',
        executable='ros2_control_node',
        namespace=ns,
        parameters=[
            {'robot_description': robot_description_content},
            controller_params_file,
            {'use_sim_time': use_sim_time},
        ],
        remappings=tf_remaps,
        output='screen',
    )

    joint_state_broadcaster = Node(
        package='controller_manager',
        executable='spawner',
        namespace=ns,
        arguments=[
            'joint_state_broadcaster',
            '--controller-manager', cm_name,
            '--controller-manager-timeout', '180',
            '--switch-timeout', '60',
            '--service-call-timeout', '60',
        ],
        parameters=[{'use_sim_time': use_sim_time}],
    )

    forward_position_controller = Node(
        package='controller_manager',
        executable='spawner',
        namespace=ns,
        arguments=[
            'forward_position_controller',
            '--controller-manager', cm_name,
            '--controller-manager-timeout', '180',
            '--switch-timeout', '60',
            '--service-call-timeout', '60',
        ],
    )

    forward_velocity_controller = Node(
        package='controller_manager',
        executable='spawner',
        namespace=ns,
        arguments=[
            'forward_velocity_controller',
            '--controller-manager', cm_name,
            '--controller-manager-timeout', '180',
            '--switch-timeout', '60',
            '--service-call-timeout', '60',
        ],
    )

    forward_position_after_jsb = RegisterEventHandler(
        OnProcessExit(
            target_action=joint_state_broadcaster,
            on_exit=[forward_position_controller],
        )
    )

    forward_velocity_after_position = RegisterEventHandler(
        OnProcessExit(
            target_action=forward_position_controller,
            on_exit=[forward_velocity_controller],
        )
    )

    ackermann_twist_controller_node = Node(
        package='ugv_ackermann_controller',
        executable='ackermann_twist_controller',
        name='ackermann_twist_controller',
        namespace=ns,
        output='screen',
        parameters=[{'use_sim_time': True}],
        remappings=ack_remaps,
    )

    ackermann_after_velocity = RegisterEventHandler(
        OnProcessExit(
            target_action=forward_velocity_controller,
            on_exit=[ackermann_twist_controller_node],
        )
    )

    return [
        ros2_control_node,
        joint_state_broadcaster,
        forward_position_after_jsb,
        forward_velocity_after_position,
        ackermann_after_velocity,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='True', description='Use simulation time'),
        DeclareLaunchArgument('namespace', default_value='', description='Robot namespace (empty for single-robot, e.g. "alpha" for fleet)'),
        DeclareLaunchArgument('bot_name', default_value='alpha', description='Robot name for URDF xacro parameterization'),
        OpaqueFunction(function=_setup_controllers),
    ])
