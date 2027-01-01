"""
Terramechanic Localization Launch File
======================================
Launches the complete desert-hardened localization stack:

  1. imu_filter_madgwick    — AHRS fusion (external imu_tools)
  2. terramechanic_odometry — Bekker-Wong wheel odometry
  3. local_dem_builder      — LiDAR rolling DEM
  4. factor_graph_fuser     — GTSAM iSAM2 dead-reckoning (50 Hz)
  5. trn_slam_node          — MCL DEM matching (3 Hz)
  6. odom_visualizer        — Matplotlib viz + benchmarking

TF Tree (REP-105):
    map ──(TRN SLAM)──> odom ──(FactorGraph 50Hz)──> base_footprint

Architecture notes:
    - factor_graph_fuser is the local dead-reckoning backend (odom→base).
    - trn_slam_node holds global correction authority (map→odom TF).
    - TRN match_quality feeds back into factor-graph covariance scaling.
    - This split prevents frame-tearing while allowing soft correction.
"""

import os
import tempfile
from pathlib import Path
import yaml

from launch import LaunchDescription
from launch.events import matches_action
from launch_ros.actions import Node, LifecycleNode
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction, RegisterEventHandler, EmitEvent, SetLaunchConfiguration
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessStart
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
import lifecycle_msgs.msg
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    launch_dir = os.path.dirname(os.path.abspath(__file__))
    package_root = os.path.dirname(launch_dir)
    source_config_dir = os.path.join(package_root, 'config')
    source_package_init = os.path.join(
        package_root,
        'ugv_localization',
        '__init__.py',
    )
    use_source_tree = (
        os.path.isdir(source_config_dir)
        and os.path.isfile(source_package_init)
    )

    if use_source_tree:
        terramech_config = os.path.join(source_config_dir, 'terramechanic_odometry.yaml')
        fg_config = os.path.join(source_config_dir, 'factor_graph.yaml')
        trn_config = os.path.join(source_config_dir, 'trn_slam.yaml')
        existing_pythonpath = os.environ.get('PYTHONPATH', '')
        source_pythonpath = package_root
        if existing_pythonpath:
            source_pythonpath = package_root + os.pathsep + existing_pythonpath
        custom_pkg_env = {'PYTHONPATH': source_pythonpath}
        launch_mode_info = LogInfo(
            msg=(
                'terramechanic_localization: using source-tree code and configs from '
                f'{package_root}'
            )
        )
    else:
        pkg_share = FindPackageShare('ugv_localization')
        terramech_config = PathJoinSubstitution([
            pkg_share, 'config', 'terramechanic_odometry.yaml'
        ])
        fg_config = PathJoinSubstitution([
            pkg_share, 'config', 'factor_graph.yaml'
        ])
        trn_config = PathJoinSubstitution([
            pkg_share, 'config', 'trn_slam.yaml'
        ])
        custom_pkg_env = None
        launch_mode_info = LogInfo(
            msg='terramechanic_localization: using installed package share/configs'
        )

    # ---- Launch Arguments ----
    namespace_arg = DeclareLaunchArgument(
        'namespace', default_value='',
        description='Robot namespace (empty for single-robot root, e.g. "alpha" for fleet isolation)'
    )
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time', default_value='true',
        description='Use simulation time (Gazebo)'
    )

    imu_raw_topic_arg = DeclareLaunchArgument(
        'imu_raw_topic', default_value='/imu',
        description='Raw IMU topic (sensor_msgs/Imu) — Gazebo bridge publishes on /imu'
    )

    imu_mag_topic_arg = DeclareLaunchArgument(
        'imu_mag_topic', default_value='/imu/mag',
        description='Magnetometer topic (sensor_msgs/MagneticField)'
    )

    lidar_topic_arg = DeclareLaunchArgument(
        'lidar_topic', default_value='/scan/points',
        description='3D LiDAR PointCloud2 topic'
    )

    global_dem_path_arg = DeclareLaunchArgument(
        'global_dem_path',
        default_value=PathJoinSubstitution([
            FindPackageShare('bot_navigation'),
            'maps',
            'synthetic_dem.bin',
        ]),
        description='Path to global DEM binary file'
    )

    model_name_arg = DeclareLaunchArgument(
        'model_name', default_value='alpha',
        description='Gazebo model name — used by odom visualizer to match ground truth TFMessage child_frame_id'
    )

    publish_diagnostics_arg = DeclareLaunchArgument(
        'publish_diagnostics', default_value='false',
        description='Publish optional read-only JSON diagnostics on /trn/eval_diag and /fuser/correction_diag'
    )

    enable_trn_factors_arg = DeclareLaunchArgument(
        'enable_trn_factors', default_value='true',
        description='Enable TRN prior factors in factor_graph_fuser (false for terrain-disabled ablation)'
    )

    gravity_comp_arg = DeclareLaunchArgument(
        'gravity_compensate_slip', default_value='true',
        description='Enable gravity-compensated slip gating inside factor_graph_fuser'
    )

    accum_mahal_arg = DeclareLaunchArgument(
        'accumulate_mahal_dist_across_local_kfs', default_value='true',
        description='Accumulate TRN Mahalanobis innovation distance across local keyframes'
    )

    enable_provenance_arg = DeclareLaunchArgument(
        'enable_provenance_diagnostics', default_value='false',
        description='Publish optional read-only LocalDEM cell provenance JSON on /elevation_map/local_dem_provenance'
    )

    launch_visualizer_arg = DeclareLaunchArgument(
        'launch_visualizer', default_value='true',
        description='Launch matplotlib odom_visualizer node (set false to save ~1 CPU core in headless runs)'
    )

    use_local_elev_arg = DeclareLaunchArgument(
        'use_local_elevation_tracking', default_value='false',
        description='Task 22 P1: integrate local pitch-based elevation for rolling LocalDEM vertical registration'
    )

    hgate_after_grav_arg = DeclareLaunchArgument(
        'height_gate_after_gravity', default_value='false',
        description='Task 22 P1: apply LocalDEM ground height gate after gravity alignment'
    )

    ground_hmin_arg = DeclareLaunchArgument(
        'ground_height_min', default_value='-0.5',
        description='LocalDEM ground height gate minimum (m)'
    )

    ground_hmax_arg = DeclareLaunchArgument(
        'ground_height_max', default_value='1.5',
        description='LocalDEM ground height gate maximum (m)'
    )

    rolling_dist_arg = DeclareLaunchArgument(
        'rolling_submap_distance', default_value='50.0',
        description='LocalDEM rolling submap retention distance (m)'
    )

    use_trn_z_arg = DeclareLaunchArgument(
        'use_trn_z_prior', default_value='true',
        description='Task 23 P0: trust TRN Z field (mean_z_offset) as robot Z prior (false relaxes Z var to 1e6)'
    )

    use_trn_yaw_arg = DeclareLaunchArgument(
        'use_trn_yaw_prior', default_value='true',
        description='Task 23 P1: trust TRN yaw field in factor graph (false relaxes yaw var to 1e6)'
    )

    profile_arg = DeclareLaunchArgument(
        'localization_profile', default_value='custom',
        description='Versioned localization profile: custom | legacy_t21 | task22 | task23 | task24'
    )

    align_trn_rp_arg = DeclareLaunchArgument(
        'align_trn_rp_to_ahrs', default_value='false',
        description='Task 24: align TRN PriorFactor roll/pitch to AHRS to eliminate SE(3) Logmap Z coupling'
    )

    timestamp_source_arg = DeclareLaunchArgument(
        'timestamp_source', default_value='header_stamp',
        description='Task 29 P2: terramechanic_odometry timestamp source (header_stamp | reception_clock)'
    )

    enable_timing_diag_arg = DeclareLaunchArgument(
        'enable_timing_diagnostics', default_value='false',
        description='Task 29 P3: publish optional read-only JSON timing diagnostics on /terramechanic/timing_diag'
    )

    enable_replay_capture_arg = DeclareLaunchArgument(
        'enable_replay_capture', default_value='false',
        description='Task 30 P2: include exact input vectors in /terramechanic/timing_diag for production-event replay'
    )

    zero_delta_debounce_arg = DeclareLaunchArgument(
        'zero_delta_debounce_s', default_value='0.0',
        description='Task 44 P4: debounce transient zero-delta joint_states ticks to prevent spurious ZUPT/accel-clip loss'
    )

    initial_map_x_arg = DeclareLaunchArgument(
        'initial_map_x', default_value='0.0',
        description='Task 41 P0: configured one-time initial map prior X (m) aligning odom (0,0) with global DEM'
    )
    initial_map_y_arg = DeclareLaunchArgument(
        'initial_map_y', default_value='0.0',
        description='Task 41 P0: configured one-time initial map prior Y (m)'
    )
    initial_map_z_arg = DeclareLaunchArgument(
        'initial_map_z', default_value='0.0',
        description='Task 41 P0: configured one-time initial map prior Z (m)'
    )
    initial_map_yaw_arg = DeclareLaunchArgument(
        'initial_map_yaw', default_value='0.0',
        description='Task 41 P0: configured one-time initial map prior yaw (rad)'
    )

    def _resolve_profile(context, *args, **kwargs):
        prof = context.launch_configurations.get('localization_profile', 'custom')
        presets = {
            'legacy_t21': {
                'use_local_elevation_tracking': 'false',
                'height_gate_after_gravity': 'false',
                'ground_height_min': '-0.5',
                'ground_height_max': '1.5',
                'rolling_submap_distance': '50.0',
                'use_trn_z_prior': 'true',
                'use_trn_yaw_prior': 'true',
            },
            'task22': {
                'use_local_elevation_tracking': 'true',
                'height_gate_after_gravity': 'true',
                'ground_height_min': '-3.0',
                'ground_height_max': '3.0',
                'rolling_submap_distance': '10.0',
                'use_trn_z_prior': 'true',
                'use_trn_yaw_prior': 'true',
            },
            'task23': {
                'use_local_elevation_tracking': 'true',
                'height_gate_after_gravity': 'true',
                'ground_height_min': '-3.0',
                'ground_height_max': '3.0',
                'rolling_submap_distance': '10.0',
                'use_trn_z_prior': 'false',
                'use_trn_yaw_prior': 'true',
                'align_trn_rp_to_ahrs': 'false',
            },
            'task24': {
                'use_local_elevation_tracking': 'true',
                'height_gate_after_gravity': 'true',
                'ground_height_min': '-3.0',
                'ground_height_max': '3.0',
                'rolling_submap_distance': '10.0',
                'use_trn_z_prior': 'false',
                'use_trn_yaw_prior': 'true',
                'align_trn_rp_to_ahrs': 'true',
            },
        }
        if prof == 'custom':
            return []
        if prof not in presets:
            raise RuntimeError(f"Unknown localization_profile: {prof}")
        actions = [LogInfo(msg=f'terramechanic_localization: applying profile={prof}')]
        for k, v in presets[prof].items():
            actions.append(SetLaunchConfiguration(k, v))
        return actions

    resolve_profile_action = OpaqueFunction(function=_resolve_profile)

    def _wrap_yaml_for_ns(cfg_obj, ns: str):
        clean_ns = ns.strip('/')
        if not clean_ns:
            return cfg_obj
        src_path = cfg_obj if isinstance(cfg_obj, str) else cfg_obj.perform(context_ref[0])
        data = yaml.safe_load(Path(src_path).read_text()) or {}
        out = Path(tempfile.gettempdir()) / f'ss_ns_{clean_ns}_{Path(src_path).name}'
        out.write_text(yaml.safe_dump({clean_ns: data}))
        return str(out)

    context_ref = [None]

    def _build_ns_nodes(context):
        context_ref[0] = context
        ns = str(context.launch_configurations.get('namespace', '')).strip('/')
        t_cfg = _wrap_yaml_for_ns(terramech_config, ns)
        f_cfg = _wrap_yaml_for_ns(fg_config, ns)
        trn_cfg = _wrap_yaml_for_ns(trn_config, ns)

        tf_remaps = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
        imu_filter_node = Node(
            package='imu_filter_madgwick',
            executable='imu_filter_madgwick_node',
            name='imu_filter_madgwick_node',
            namespace=ns,
            parameters=[
                {'use_sim_time': LaunchConfiguration('use_sim_time')},
                {'use_mag': False},
                {'publish_tf': False},
            ],
            remappings=[
                ('imu/data_raw', LaunchConfiguration('imu_raw_topic')),
                ('imu/mag', LaunchConfiguration('imu_mag_topic')),
                ('imu/data', 'imu/data_filtered'),
            ],
            output='screen',
        )

        terramech_odom_node = Node(
            package='ugv_terramechanics',
            executable='terramechanic_odometry',
            name='terramechanic_odometry_node',
            namespace=ns,
            parameters=[
                t_cfg,
                {
                    'use_sim_time': LaunchConfiguration('use_sim_time'),
                    'timestamp_source': LaunchConfiguration('timestamp_source'),
                    'enable_timing_diagnostics': LaunchConfiguration('enable_timing_diagnostics'),
                    'enable_replay_capture': LaunchConfiguration('enable_replay_capture'),
                    'zero_delta_debounce_s': LaunchConfiguration('zero_delta_debounce_s'),
                },
            ],
            remappings=[
                ('/terramechanic_odom', 'terramechanic_odom'),
                ('/terramechanic/r_eff', 'terramechanic/r_eff'),
                ('/terramechanic/zupt_active', 'terramechanic/zupt_active'),
                ('/terramechanic/stall_active', 'terramechanic/stall_active'),
                ('/terramechanic/timing_diag', 'terramechanic/timing_diag'),
                ('/joint_states', 'joint_states'),
                ('/imu/data_filtered', 'imu/data_filtered'),
            ],
            additional_env=custom_pkg_env,
            output='screen',
        )

        local_dem_node = LifecycleNode(
            package='ugv_local_dem',
            executable='dem_builder_node',
            name='local_dem_builder',
            namespace=ns,
            parameters=[{
                'use_sim_time': LaunchConfiguration('use_sim_time'),
                'lidar_topic': LaunchConfiguration('lidar_topic'),
                'base_frame': 'base_footprint',
                'odom_frame': 'odom',
                'grid_resolution': 1.0,
                'grid_size_x': 20.0,
                'grid_size_y': 20.0,
                'publish_rate': 2.0,
                'cloud_queue_size': 20,
                'deskew_scan_period': 0.0,
                'deskew_clockwise': False,
                'rolling_submap_distance': LaunchConfiguration('rolling_submap_distance'),
                'submap_spatial_bin_size': 5.0,
                'uamc_drift_variance': 0.01,
                'ground_height_min': LaunchConfiguration('ground_height_min'),
                'ground_height_max': LaunchConfiguration('ground_height_max'),
                'obstacle_height_threshold': 0.5,
                'ransac_distance_threshold': 0.15,
                'ransac_iterations': 50,
                'min_points_per_cell': 2,
                'min_range': 0.5,
                'max_range': 30.0,
                'spawn_elevation': 7.2,
                'enable_provenance_diagnostics': LaunchConfiguration('enable_provenance_diagnostics'),
                'use_local_elevation_tracking': LaunchConfiguration('use_local_elevation_tracking'),
                'height_gate_after_gravity': LaunchConfiguration('height_gate_after_gravity'),
            }],
            remappings=tf_remaps + [
                ('/elevation_map/local_dem', 'elevation_map/local_dem'),
                ('/elevation_map/local', 'elevation_map/local'),
                ('/elevation_map/local_dem_provenance', 'elevation_map/local_dem_provenance'),
                ('/imu/data_filtered', 'imu/data_filtered'),
                ('/odometry/filtered', 'odometry/filtered'),
            ],
            output='screen',
        )

        dem_activate_event = RegisterEventHandler(
            OnStateTransition(
                target_lifecycle_node=local_dem_node,
                goal_state='inactive',
                entities=[
                    LogInfo(msg="local_dem_builder configured to inactive. Activating..."),
                    EmitEvent(event=ChangeState(
                        lifecycle_node_matcher=matches_action(local_dem_node),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_ACTIVATE,
                    )),
                ],
            )
        )
        dem_configure_trigger = RegisterEventHandler(
            OnProcessStart(
                target_action=local_dem_node,
                on_start=[
                    EmitEvent(event=ChangeState(
                        lifecycle_node_matcher=matches_action(local_dem_node),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_CONFIGURE,
                    ))
                ]
            )
        )

        fg_node = LifecycleNode(
            package='ugv_estimation',
            executable='fuser_node',
            name='factor_graph_fuser',
            namespace=ns,
            parameters=[
                f_cfg,
                {
                    'use_sim_time': LaunchConfiguration('use_sim_time'),
                    'publish_diagnostics': LaunchConfiguration('publish_diagnostics'),
                    'enable_trn_factors': LaunchConfiguration('enable_trn_factors'),
                    'use_trn_z_prior': LaunchConfiguration('use_trn_z_prior'),
                    'use_trn_yaw_prior': LaunchConfiguration('use_trn_yaw_prior'),
                    'align_trn_rp_to_ahrs': LaunchConfiguration('align_trn_rp_to_ahrs'),
                    'gravity_compensate_slip': LaunchConfiguration('gravity_compensate_slip'),
                    'accumulate_mahal_dist_across_local_kfs': LaunchConfiguration('accumulate_mahal_dist_across_local_kfs'),
                    'initial_map_x': LaunchConfiguration('initial_map_x'),
                    'initial_map_y': LaunchConfiguration('initial_map_y'),
                    'initial_map_z': LaunchConfiguration('initial_map_z'),
                    'initial_map_yaw': LaunchConfiguration('initial_map_yaw'),
                },
            ],
            remappings=tf_remaps + [
                ('/odometry/filtered', 'odometry/filtered'),
                ('/fuser/correction_diag', 'fuser/correction_diag'),
                ('/fuser/imu_stats', 'fuser/imu_stats'),
                ('/fuser/stall_gate_diag', 'fuser/stall_gate_diag'),
                ('/imu/data_filtered', 'imu/data_filtered'),
                ('/terramechanic_odom', 'terramechanic_odom'),
                ('/trn/global_correction', 'trn/global_correction'),
            ],
            output='screen',
        )

        fg_activate_event = RegisterEventHandler(
            OnStateTransition(
                target_lifecycle_node=fg_node,
                goal_state='inactive',
                entities=[
                    LogInfo(msg="factor_graph_fuser configured to inactive. Activating..."),
                    EmitEvent(event=ChangeState(
                        lifecycle_node_matcher=matches_action(fg_node),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_ACTIVATE,
                    )),
                ],
            )
        )
        fg_configure_trigger = RegisterEventHandler(
            OnProcessStart(
                target_action=fg_node,
                on_start=[
                    EmitEvent(event=ChangeState(
                        lifecycle_node_matcher=matches_action(fg_node),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_CONFIGURE,
                    ))
                ]
            )
        )

        trn_slam_node = LifecycleNode(
            package='ugv_trn',
            executable='trn_node',
            name='trn_slam_node',
            namespace=ns,
            parameters=[
                trn_cfg,
                {
                    'use_sim_time': LaunchConfiguration('use_sim_time'),
                    'global_dem_path': LaunchConfiguration('global_dem_path'),
                    'publish_diagnostics': LaunchConfiguration('publish_diagnostics'),
                },
            ],
            remappings=tf_remaps + [
                ('/trn/global_correction', 'trn/global_correction'),
                ('/trn/match_quality', 'trn/match_quality'),
                ('/trn/eval_diag', 'trn/eval_diag'),
                ('/odometry/filtered', 'odometry/filtered'),
                ('/elevation_map/local_dem', 'elevation_map/local_dem'),
            ],
            output='screen',
        )

        trn_activate_event = RegisterEventHandler(
            OnStateTransition(
                target_lifecycle_node=trn_slam_node,
                goal_state='inactive',
                entities=[
                    LogInfo(msg="trn_slam_node configured to inactive. Activating..."),
                    EmitEvent(event=ChangeState(
                        lifecycle_node_matcher=matches_action(trn_slam_node),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_ACTIVATE,
                    )),
                ],
            )
        )
        trn_configure_trigger = RegisterEventHandler(
            OnProcessStart(
                target_action=trn_slam_node,
                on_start=[
                    EmitEvent(event=ChangeState(
                        lifecycle_node_matcher=matches_action(trn_slam_node),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_CONFIGURE,
                    ))
                ]
            )
        )

        return [
            imu_filter_node,
            terramech_odom_node,
            local_dem_node,
            dem_activate_event,
            dem_configure_trigger,
            fg_node,
            fg_activate_event,
            fg_configure_trigger,
            trn_slam_node,
            trn_activate_event,
            trn_configure_trigger,
        ]

    build_ns_nodes_action = OpaqueFunction(function=_build_ns_nodes)

    # ====================================================================
    # NODE 6: Odometry Visualizer (graphical + benchmarking)
    # ====================================================================
    # Real-time matplotlib visualization of odometry vs ground truth
    # Displays: XY trajectory, position error, heading error, drift %
    odom_visualizer_node = Node(
        package='ugv_localization',
        executable='odom_visualizer',
        name='odom_visualizer_node',
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            # Large enough to retain a full long-run trajectory for ALL traces
            # without ring-buffer eviction (which desyncs GT/raw/loc coverage
            # and produces truncated ground-truth in the exported CSV).
            'max_history': 200000,
            'update_rate_hz': 5.0,
            'ground_truth_topic': '/ground_truth/pose',
            'model_name': LaunchConfiguration('model_name'),
            'save_csv_on_exit': True,
            'csv_path': '/tmp/odom_comparison.csv',
        }],
        additional_env=custom_pkg_env,
        condition=IfCondition(LaunchConfiguration('launch_visualizer')),
        output='screen',
    )

    return LaunchDescription([
        # Launch arguments
        launch_mode_info,
        namespace_arg,
        use_sim_time_arg,
        imu_raw_topic_arg,
        imu_mag_topic_arg,
        lidar_topic_arg,
        global_dem_path_arg,
        model_name_arg,
        publish_diagnostics_arg,
        enable_trn_factors_arg,
        gravity_comp_arg,
        accum_mahal_arg,
        enable_provenance_arg,
        launch_visualizer_arg,
        use_local_elev_arg,
        hgate_after_grav_arg,
        ground_hmin_arg,
        ground_hmax_arg,
        rolling_dist_arg,
        use_trn_z_arg,
        use_trn_yaw_arg,
        align_trn_rp_arg,
        timestamp_source_arg,
        enable_timing_diag_arg,
        enable_replay_capture_arg,
        zero_delta_debounce_arg,
        initial_map_x_arg,
        initial_map_y_arg,
        initial_map_z_arg,
        initial_map_yaw_arg,
        profile_arg,
        resolve_profile_action,

        build_ns_nodes_action,
        odom_visualizer_node,
    ])

