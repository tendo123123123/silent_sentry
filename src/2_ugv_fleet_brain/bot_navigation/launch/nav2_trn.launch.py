"""
Nav2 bring-up for the TRN-localized Silent Sentry stack.
========================================================
Runs the Nav2 controller/behaviors WITHOUT AMCL and WITHOUT a static
map->odom publisher, because the Terrain-Referenced Navigation stack already
owns the map->odom transform. A direct GoalToPath behavior sends each goal to
the reactive APF controller. No global path planner is launched.

Supports optional `namespace` (default '' preserves exact single-robot root
behavior; non-empty e.g. 'alpha' or 'beta' isolates obstacle perception,
Nav2 lifecycle nodes, TF, cmd_vel, actions, and YAML parameter roots).
"""
import os
import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml


def _wrap_yaml_for_ns(src_path: str, ns: str) -> str:
    clean_ns = ns.strip('/')
    if not clean_ns:
        return src_path
    data = yaml.safe_load(Path(src_path).read_text()) or {}
    out = Path(tempfile.gettempdir()) / f'ss_ns_{clean_ns}_{Path(src_path).name}'
    out.write_text(yaml.safe_dump({clean_ns: data}))
    return str(out)


def _setup_nav2(context):
    pkg = get_package_share_directory('bot_navigation')
    ns = str(context.launch_configurations.get('namespace', '')).strip('/')
    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')
    params_file = LaunchConfiguration('params_file').perform(context)
    use_acquisition_time_tf = LaunchConfiguration('use_acquisition_time_tf')
    tf_wait_timeout_s = LaunchConfiguration('tf_wait_timeout_s')

    lifecycle_nodes = [
        'controller_server',
        'smoother_server',
        'behavior_server',
        'bt_navigator',
        'waypoint_follower',
        'velocity_smoother',
    ]

    remappings = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
    odom_topic = f'/{ns}/odometry/filtered' if ns else '/odometry/filtered'
    scan_obs_topic = f'/{ns}/scan/obstacles' if ns else '/scan/obstacles'
    scan_pts_topic = f'/{ns}/scan/points' if ns else '/scan/points'

    obs_cfg_raw = os.path.join(get_package_share_directory('ugv_obstacle'), 'config', 'obstacle.yaml')
    obs_cfg = _wrap_yaml_for_ns(obs_cfg_raw, ns)

    configured_params = ParameterFile(
        RewrittenYaml(
            source_file=params_file,
            root_key=ns,
            param_rewrites={
                'use_sim_time': use_sim_time,
                'autostart': autostart,
                'odom_topic': odom_topic,
                'scan_topic': scan_obs_topic,
                'topic': scan_obs_topic,
            },
            convert_types=True),
        allow_substs=True)

    return [
        Node(
            package='ugv_obstacle', executable='obstacle_node',
            name='ugv_obstacle_node', namespace=ns, output='screen',
            parameters=[
                obs_cfg,
                {
                    'use_sim_time': use_sim_time,
                    'use_acquisition_time_tf': use_acquisition_time_tf,
                    'tf_wait_timeout_s': tf_wait_timeout_s,
                    'input_topic': scan_pts_topic,
                    'output_topic': scan_obs_topic,
                    'dem_path': os.path.join(pkg, 'maps', 'synthetic_dem.bin'),
                },
            ],
            remappings=remappings + [
                ('/scan/points', 'scan/points'),
                ('/scan/obstacles', 'scan/obstacles'),
                ('/trn/match_quality', 'trn/match_quality'),
                ('/obstacle/grid', 'obstacle/grid'),
                ('/obstacle/costmap', 'obstacle/costmap'),
                ('/obstacle/diagnostics', 'obstacle/diagnostics'),
            ],
        ),
        Node(
            package='nav2_controller', executable='controller_server',
            namespace=ns, output='screen', parameters=[configured_params],
            remappings=remappings + [
                ('cmd_vel', 'cmd_vel_nav'),
                ('/odom', 'odometry/filtered'),
                ('/odometry/filtered', 'odometry/filtered'),
                ('/scan/obstacles', 'scan/obstacles'),
                ('/imu', 'imu'),
                ('/imu/data_filtered', 'imu/data_filtered'),
            ],
        ),
        Node(
            package='nav2_smoother', executable='smoother_server', name='smoother_server',
            namespace=ns, output='screen', parameters=[configured_params], remappings=remappings,
        ),
        Node(
            package='nav2_behaviors', executable='behavior_server', name='behavior_server',
            namespace=ns, output='screen', parameters=[configured_params],
            remappings=remappings + [('cmd_vel', 'cmd_vel_nav')],
        ),
        Node(
            package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator',
            namespace=ns, output='screen', parameters=[configured_params],
            remappings=remappings + [('/odometry/filtered', 'odometry/filtered')],
        ),
        Node(
            package='nav2_waypoint_follower', executable='waypoint_follower',
            name='waypoint_follower', namespace=ns, output='screen',
            parameters=[configured_params], remappings=remappings,
        ),
        Node(
            package='nav2_velocity_smoother', executable='velocity_smoother',
            name='velocity_smoother', namespace=ns, output='screen',
            parameters=[configured_params],
            remappings=remappings + [
                ('cmd_vel', 'cmd_vel_nav'),
                ('cmd_vel_smoothed', 'cmd_vel'),
                ('/odometry/filtered', 'odometry/filtered'),
            ],
        ),
        Node(
            package='nav2_lifecycle_manager', executable='lifecycle_manager',
            name='lifecycle_manager_navigation', namespace=ns, output='screen',
            parameters=[
                {'use_sim_time': use_sim_time},
                {'autostart': autostart},
                {'node_names': lifecycle_nodes},
            ],
        ),
    ]


def generate_launch_description():
    pkg = get_package_share_directory('bot_navigation')
    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value=''),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('use_acquisition_time_tf', default_value='false'),
        DeclareLaunchArgument('tf_wait_timeout_s', default_value='0.05'),
        DeclareLaunchArgument('params_file', default_value=os.path.join(pkg, 'config', 'nav2_params.yaml')),
        OpaqueFunction(function=_setup_nav2),
    ])
