"""
SBLP-over-Nav2 patrol launch.
=============================
Starts the Lévy-patrol goal generator that dispatches waypoints to Nav2.

Prerequisites (launch these first):
  1. World       : ros2 launch base_station_bringup world_only.launch.xml
  2. Robot       : ros2 launch fleet_bringup robot_only.launch.xml
  3. Localization: ros2 launch ugv_localization terramechanic_localization.launch.py
  4. Navigation  : ros2 launch bot_navigation nav2_trn.launch.py

Then:
  ros2 launch sblp_planner sblp_nav2.launch.py
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import tempfile
from pathlib import Path
import yaml


def _wrap_yaml_for_ns(src_path: str, ns: str) -> str:
    clean_ns = ns.strip('/')
    if not clean_ns:
        return src_path
    data = yaml.safe_load(Path(src_path).read_text()) or {}
    if '/**' in data:
        return src_path
    out = Path(tempfile.gettempdir()) / f'ss_ns_{clean_ns}_{Path(src_path).name}'
    out.write_text(yaml.safe_dump({clean_ns: data}))
    return str(out)


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory('sblp_planner'),
        'config', 'sblp_params.yaml')
    # A-priori traversability raster for checking goals and direct segments.
    # The current Nav2 launch has no global planner or static terrain layer.
    terrain_map = os.path.join(
        get_package_share_directory('bot_navigation'),
        'maps', 'continuous_planner_map.pgm')
    terrain_dem = os.path.join(
        get_package_share_directory('bot_navigation'),
        'maps', 'synthetic_dem.bin')
    params_file = LaunchConfiguration('params_file')
    use_sim_time = LaunchConfiguration('use_sim_time')
    use_terrain_gating = LaunchConfiguration('use_terrain_gating')
    seed = LaunchConfiguration('seed')
    session_id = LaunchConfiguration('session_id')
    l_min = LaunchConfiguration('l_min')
    l_max = LaunchConfiguration('l_max')
    levy_beta = LaunchConfiguration('levy_beta')
    goal_timeout_s = LaunchConfiguration('goal_timeout_s')
    goal_progress_timeout_s = LaunchConfiguration('goal_progress_timeout_s')
    goal_progress_distance_m = LaunchConfiguration('goal_progress_distance_m')
    pose_max_age_s = LaunchConfiguration('pose_max_age_s')
    terrain_cost_threshold = LaunchConfiguration('terrain_cost_threshold')
    enable_failure_recovery = LaunchConfiguration('enable_failure_recovery')
    max_consecutive_aborts = LaunchConfiguration('max_consecutive_aborts')
    max_recovery_attempts = LaunchConfiguration('max_recovery_attempts')
    geofence_runtime_margin_m = LaunchConfiguration('geofence_runtime_margin_m')
    enable_terrain_aware_sblp = LaunchConfiguration('enable_terrain_aware_sblp')
    terrain_candidate_pool_size = LaunchConfiguration('terrain_candidate_pool_size')
    terrain_risk_lambda = LaunchConfiguration('terrain_risk_lambda')
    terrain_uniform_mix = LaunchConfiguration('terrain_uniform_mix')
    enable_detrended_roughness = LaunchConfiguration('enable_detrended_roughness')
    enable_local_obstacle_evidence = LaunchConfiguration('enable_local_obstacle_evidence')
    enable_traversal_memory = LaunchConfiguration('enable_traversal_memory')
    enable_length_conditioned_selection = LaunchConfiguration('enable_length_conditioned_selection')
    reject_infeasible_initial_arc = LaunchConfiguration('reject_infeasible_initial_arc')
    enable_manoeuvre_aware_departure = LaunchConfiguration('enable_manoeuvre_aware_departure')
    allow_reverse_departure = LaunchConfiguration('allow_reverse_departure')
    candidate_log_path = LaunchConfiguration('candidate_log_path')

    def _setup_sblp(context):
        ns = str(context.launch_configurations.get('namespace', '')).strip('/')
        p_file = _wrap_yaml_for_ns(LaunchConfiguration('params_file').perform(context), ns)
        return [
            Node(
                package='sblp_planner',
                executable='sblp_goal_generator',
                name='sblp_goal_generator',
                namespace=ns,
                output='screen',
                remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')],
                parameters=[p_file, {
                    'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
                    'use_terrain_gating': ParameterValue(use_terrain_gating, value_type=bool),
                    'seed': ParameterValue(seed, value_type=int),
                    'session_id': ParameterValue(session_id, value_type=str),
                    'l_min': ParameterValue(l_min, value_type=float),
                    'l_max': ParameterValue(l_max, value_type=float),
                    'levy_beta': ParameterValue(levy_beta, value_type=float),
                    'goal_timeout_s': ParameterValue(goal_timeout_s, value_type=float),
                    'goal_progress_timeout_s': ParameterValue(goal_progress_timeout_s, value_type=float),
                    'goal_progress_distance_m': ParameterValue(goal_progress_distance_m, value_type=float),
                    'pose_max_age_s': ParameterValue(pose_max_age_s, value_type=float),
                    'terrain_costmap_path': terrain_map,
                    'terrain_cost_threshold': ParameterValue(terrain_cost_threshold, value_type=float),
                    'terrain_origin_x': -450.0,
                    'terrain_origin_y': -150.0,
                    'terrain_resolution': 1.0,
                    'enable_failure_recovery': ParameterValue(enable_failure_recovery, value_type=bool),
                    'max_consecutive_aborts': ParameterValue(max_consecutive_aborts, value_type=int),
                    'max_recovery_attempts': ParameterValue(max_recovery_attempts, value_type=int),
                    'geofence_runtime_margin_m': ParameterValue(geofence_runtime_margin_m, value_type=float),
                    'enable_terrain_aware_sblp': ParameterValue(enable_terrain_aware_sblp, value_type=bool),
                    'terrain_dem_path': terrain_dem,
                    'terrain_candidate_pool_size': ParameterValue(terrain_candidate_pool_size, value_type=int),
                    'terrain_risk_lambda': ParameterValue(terrain_risk_lambda, value_type=float),
                    'terrain_uniform_mix': ParameterValue(terrain_uniform_mix, value_type=float),
                    'enable_detrended_roughness': ParameterValue(enable_detrended_roughness, value_type=bool),
                    'enable_local_obstacle_evidence': ParameterValue(enable_local_obstacle_evidence, value_type=bool),
                    'enable_traversal_memory': ParameterValue(enable_traversal_memory, value_type=bool),
                    'enable_length_conditioned_selection': ParameterValue(enable_length_conditioned_selection, value_type=bool),
                    'reject_infeasible_initial_arc': ParameterValue(reject_infeasible_initial_arc, value_type=bool),
                    'enable_manoeuvre_aware_departure': ParameterValue(enable_manoeuvre_aware_departure, value_type=bool),
                    'allow_reverse_departure': ParameterValue(allow_reverse_departure, value_type=bool),
                    'candidate_log_path': ParameterValue(candidate_log_path, value_type=str),
                }],
            )
        ]

    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value=''),
        DeclareLaunchArgument('params_file', default_value=default_config,
                              description='Path to sblp_params.yaml'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('use_terrain_gating', default_value='true',
                              description='Reject Lévy waypoints on lethal terrain '
                                          '(requires an aligned terrain costmap)'),
        DeclareLaunchArgument('seed', default_value='-1',
                              description='RNG seed (>=0 for reproducible production patrols)'),
        DeclareLaunchArgument('session_id', default_value='',
                              description='Stable session identifier for event/trace joining'),
        DeclareLaunchArgument('l_min', default_value='8.0'),
        DeclareLaunchArgument('l_max', default_value='80.0'),
        DeclareLaunchArgument('levy_beta', default_value='1.8'),
        DeclareLaunchArgument('goal_timeout_s', default_value='360.0'),
        DeclareLaunchArgument('goal_progress_timeout_s', default_value='180.0'),
        DeclareLaunchArgument('goal_progress_distance_m', default_value='0.5'),
        DeclareLaunchArgument('pose_max_age_s', default_value='2.0'),
        DeclareLaunchArgument('terrain_cost_threshold', default_value='0.8'),
        DeclareLaunchArgument('enable_failure_recovery', default_value='true'),
        DeclareLaunchArgument('max_consecutive_aborts', default_value='3'),
        DeclareLaunchArgument('max_recovery_attempts', default_value='2'),
        DeclareLaunchArgument('geofence_runtime_margin_m', default_value='0.25'),
        DeclareLaunchArgument('enable_terrain_aware_sblp', default_value='false'),
        DeclareLaunchArgument('terrain_candidate_pool_size', default_value='8'),
        DeclareLaunchArgument('terrain_risk_lambda', default_value='4.0'),
        DeclareLaunchArgument('terrain_uniform_mix', default_value='0.10'),
        DeclareLaunchArgument('enable_detrended_roughness', default_value='true'),
        DeclareLaunchArgument('enable_local_obstacle_evidence', default_value='false'),
        DeclareLaunchArgument('enable_traversal_memory', default_value='false'),
        DeclareLaunchArgument('enable_length_conditioned_selection', default_value='false'),
        DeclareLaunchArgument('reject_infeasible_initial_arc', default_value='false'),
        DeclareLaunchArgument('enable_manoeuvre_aware_departure', default_value='false'),
        DeclareLaunchArgument('allow_reverse_departure', default_value='false'),
        DeclareLaunchArgument('candidate_log_path', default_value=''),
        OpaqueFunction(function=_setup_sblp),
    ])
