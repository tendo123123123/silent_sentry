#!/usr/bin/env python3
"""
SBLP Nav2 Goal Generator
========================
Runs the Spatially-Bounded Lévy Patrol as a *behavior layer on top of Nav2*.
Generates heavy-tailed, geo-fenced, terrain-gated Lévy waypoints and dispatches
each one as a nav2_msgs/NavigateToPose goal. The active Nav2 stack uses a
direct GoalToPath behavior and reactive APFController (no global planner).

Session termination vs single-goal cancellation:
  - /sblp/cancel_goal (std_srvs/srv/Trigger) cancels ONLY the active action.
  - /sblp/terminate_session (std_srvs/srv/Trigger) transitions the session to
    TERMINATING -> TERMINATED, cancels any active/pending goal, and guarantees
    zero subsequent waypoint generation or dispatch even under late callbacks.
  - /sblp/session_state (std_msgs/String, JSON) publishes state transitions.
  - /sblp/event (std_msgs/String, JSON) publishes per-waypoint lifecycle events
    keyed by stable `wp_id` and `action_uuid`.
"""
import json
import math
import random

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2
import struct

import tf2_ros
from nav2_msgs.action import NavigateToPose

from sblp_planner.sblp_core import (
    NoValidWaypoint,
    SBLPConfig,
    SBLPCore,
    Waypoint,
    footprint_in_polygon,
    footprint_signed_distance,
    reshape_flat_polygon,
)
from sblp_planner.sblp_session import SBLPSessionManager, SessionState
from sblp_planner.sblp_terrain import load_terrain_costmap


def _uuid_hex(goal_handle) -> str | None:
    try:
        gid = getattr(goal_handle, 'goal_id', None)
        if gid is not None and hasattr(gid, 'uuid'):
            return bytes(gid.uuid).hex()
    except Exception:  # noqa: BLE001
        pass
    return None


class SBLPGoalGenerator(Node):
    def __init__(self):
        super().__init__('sblp_goal_generator')

        # ── Parameters ────────────────────────────────────────────────────
        self.declare_parameter('max_linear_vel', 1.5)
        self.declare_parameter('max_angular_vel', 0.6)
        self.declare_parameter('levy_beta', 1.8)
        self.declare_parameter('l_min', 6.0)
        self.declare_parameter('l_max', 35.0)
        self.declare_parameter('turn_sigma_rad', 1.4)
        self.declare_parameter('reorient_probability', 0.05)
        self.declare_parameter('max_rejection_attempts', 50)
        self.declare_parameter('seed', -1)
        self.declare_parameter('session_id', '')
        self.declare_parameter('goal_frame', 'map')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('goal_timeout_s', 45.0)
        self.declare_parameter('pose_max_age_s', 2.0)
        self.declare_parameter('goal_progress_timeout_s', 180.0)
        self.declare_parameter('goal_progress_distance_m', 0.5)
        self.declare_parameter('terrain_path_resolution_m', 1.0)
        self.declare_parameter('geofence_polygon',
                               [-100.0, -75.0, 100.0, -75.0, 100.0, 75.0, -100.0, 75.0])
        self.declare_parameter('use_terrain_gating', False)
        self.declare_parameter('terrain_costmap_path', '')
        self.declare_parameter('terrain_origin_x', -450.0)
        self.declare_parameter('terrain_origin_y', -150.0)
        self.declare_parameter('terrain_resolution', 1.0)
        self.declare_parameter('terrain_cost_threshold', 0.7)
        self.declare_parameter('terrain_flip_y', True)
        # Task 50: bounded failure recovery & runtime geofence margin
        self.declare_parameter('enable_failure_recovery', True)
        self.declare_parameter('max_consecutive_aborts', 3)
        self.declare_parameter('max_recovery_attempts', 2)
        self.declare_parameter('local_cluster_radius_m', 2.0)
        self.declare_parameter('recovery_progress_m', 2.0)
        self.declare_parameter('geofence_runtime_margin_m', 0.25)
        # Task 55 TA-SBLP (opt-in; False preserves exact Task 54 baseline behavior!)
        self.declare_parameter('enable_terrain_aware_sblp', False)
        self.declare_parameter('terrain_dem_path', '')
        self.declare_parameter('terrain_candidate_pool_size', 8)
        self.declare_parameter('terrain_risk_lambda', 4.0)
        self.declare_parameter('terrain_uniform_mix', 0.10)
        self.declare_parameter('terrain_max_candidate_draws', 64)
        self.declare_parameter('terrain_risk_weight', 0.25)
        self.declare_parameter('terrain_heading_weight', 0.20)
        self.declare_parameter('terrain_roughness_weight', 0.12)
        self.declare_parameter('terrain_clearance_weight', 0.10)
        self.declare_parameter('terrain_exit_weight', 0.08)
        # Task 56 P6–P8 flags (opt-in; False preserves Task 54/55 behavior identically!)
        self.declare_parameter('enable_detrended_roughness', True)
        self.declare_parameter('enable_local_obstacle_evidence', False)
        self.declare_parameter('enable_traversal_memory', False)
        self.declare_parameter('enable_length_conditioned_selection', False)
        self.declare_parameter('reject_infeasible_initial_arc', False)
        self.declare_parameter('enable_manoeuvre_aware_departure', False)
        self.declare_parameter('allow_reverse_departure', False)
        self.declare_parameter('obstacle_cloud_topic', 'scan/obstacles')
        self.declare_parameter('candidate_log_path', '')

        gp = self.get_parameter
        seed = gp('seed').value
        rng = random.Random(seed) if seed is not None and seed >= 0 else random.Random()
        self.seed = int(seed) if seed is not None else -1
        sid_param = str(gp('session_id').value or '').strip()
        self.session_id = sid_param if sid_param else f'sblp_seed{self.seed}'
        self.goal_frame = gp('goal_frame').value
        self.base_frame = gp('base_frame').value
        self.goal_timeout_s = gp('goal_timeout_s').value
        self.pose_max_age_s = gp('pose_max_age_s').value
        self.progress_timeout_s = gp('goal_progress_timeout_s').value
        self.progress_distance_m = gp('goal_progress_distance_m').value
        self.geofence_runtime_margin_m = float(gp('geofence_runtime_margin_m').value)

        config = SBLPConfig(
            max_linear_vel=gp('max_linear_vel').value,
            max_angular_vel=gp('max_angular_vel').value,
            levy_beta=gp('levy_beta').value,
            l_min=gp('l_min').value,
            l_max=gp('l_max').value,
            turn_sigma_rad=gp('turn_sigma_rad').value,
            reorient_probability=gp('reorient_probability').value,
            max_rejection_attempts=gp('max_rejection_attempts').value,
            terrain_cost_threshold=gp('terrain_cost_threshold').value,
            terrain_path_resolution_m=gp('terrain_path_resolution_m').value,
            geofence_polygon=reshape_flat_polygon(list(gp('geofence_polygon').value)),
            enable_terrain_aware_sblp=bool(gp('enable_terrain_aware_sblp').value),
            terrain_candidate_pool_size=max(1, int(gp('terrain_candidate_pool_size').value)),
            terrain_risk_lambda=max(0.0, float(gp('terrain_risk_lambda').value)),
            terrain_uniform_mix=max(0.0, min(1.0, float(gp('terrain_uniform_mix').value))),
            terrain_max_candidate_draws=max(1, int(gp('terrain_max_candidate_draws').value)),
            terrain_risk_weight=max(0.0, float(gp('terrain_risk_weight').value)),
            terrain_heading_weight=max(0.0, float(gp('terrain_heading_weight').value)),
            terrain_roughness_weight=max(0.0, float(gp('terrain_roughness_weight').value)),
            terrain_clearance_weight=max(0.0, float(gp('terrain_clearance_weight').value)),
            terrain_exit_weight=max(0.0, float(gp('terrain_exit_weight').value)),
            terrain_enable_local_obs_overlay=bool(gp('enable_local_obstacle_evidence').value),
            terrain_enable_traversal_memory=bool(gp('enable_traversal_memory').value),
            terrain_enable_length_conditioned_selection=bool(gp('enable_length_conditioned_selection').value),
            terrain_reject_infeasible_initial_arc=bool(gp('reject_infeasible_initial_arc').value),
            terrain_enable_manoeuvre_aware_departure=bool(gp('enable_manoeuvre_aware_departure').value),
            terrain_allow_reverse_departure=bool(gp('allow_reverse_departure').value),
        )

        terrain_fn = None
        terrain_fmap = None
        if gp('use_terrain_gating').value:
            path = gp('terrain_costmap_path').value
            costmap = load_terrain_costmap(
                path,
                origin_x=gp('terrain_origin_x').value,
                origin_y=gp('terrain_origin_y').value,
                resolution=gp('terrain_resolution').value,
                flip_y=gp('terrain_flip_y').value)
            terrain_fn = costmap.cost_at
            if config.enable_terrain_aware_sblp:
                from sblp_planner.terrain_features import build_terrain_feature_map, load_dem_bin
                dem_path = str(gp('terrain_dem_path').value or '').strip()
                if not dem_path:
                    raise ValueError('enable_terrain_aware_sblp=True requires terrain_dem_path')
                raw_dem = load_dem_bin(dem_path)
                terrain_fmap = build_terrain_feature_map(
                    costmap, raw_dem,
                    lethal_threshold=float(config.terrain_cost_threshold),
                    footprint_radius_m=0.81,
                    detrended_roughness=bool(gp('enable_detrended_roughness').value),
                )
                self.get_logger().info(
                    f'SBLP: TA-SBLP ON (pool={config.terrain_candidate_pool_size}, '
                    f'lambda={config.terrain_risk_lambda}, umix={config.terrain_uniform_mix}, dem={dem_path})')
            else:
                self.get_logger().info(
                    f'SBLP: terrain gating ON (costmap: {path}, '
                    f'flip_y={gp("terrain_flip_y").value}, '
                    f'threshold={gp("terrain_cost_threshold").value})')

        from sblp_planner.traversal_memory import TraversalMemory
        self.traversal_memory = TraversalMemory()
        self._obs_points_world: list[tuple[float, float]] | None = None
        self._obs_stamp_s: float | None = None
        self._consec_no_wp = 0
        self._candidate_log_path = str(gp('candidate_log_path').value or '').strip()
        sel_rng = random.Random(int(seed) ^ 0x55AA55AA) if (seed is not None and seed >= 0) else random.Random()
        self.core = SBLPCore(
            config, rng=rng, terrain_cost_fn=terrain_fn,
            terrain_feature_map=terrain_fmap, select_rng=sel_rng,
            traversal_memory=self.traversal_memory,
        )
        self.session = SBLPSessionManager(
            session_id=self.session_id,
            seed=self.seed,
            enable_failure_recovery=bool(gp('enable_failure_recovery').value),
            max_consecutive_aborts=int(gp('max_consecutive_aborts').value),
            max_recovery_attempts=int(gp('max_recovery_attempts').value),
            local_cluster_radius_m=float(gp('local_cluster_radius_m').value),
            recovery_progress_m=float(gp('recovery_progress_m').value),
        )
        self._last_emitted_recovery_idx = 0

        # ── Runtime state ─────────────────────────────────────────────────
        self.busy = False
        self._goal_start = None
        self._goal_handle = None
        self._last_distance_remaining = None
        self._best_distance_remaining = None
        self._last_recoveries = 0
        self._feedback_last_log = None
        self._active_goal_xy = None
        self._active_goal_yaw = None
        self._progress_distance = None
        self._progress_time = None
        self._geofence_hold_reason = None
        self._polygon_version = 0
        self._last_no_wp_log_s = -1e9
        # Task 53 P3.3 / Task 54 P2.2 & P2.3: Bounded recent traversed free-corridor buffer
        # + failed recovery target exclusion memory (zero duplicate recovery retries!)
        self._recent_corridor = []
        self._corridor_max_len = 80
        self._corridor_min_spacing_m = 0.5
        self._failed_recovery_targets = []  # [(tx, ty, anchor_x, anchor_y, sim_t_s)]
        self._recovery_excl_radius_m = 2.5

        # ── TF for current map-frame pose ─────────────────────────────────
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ── I/O (relative names resolve identically at root and isolate under namespace) ──
        self.create_subscription(String, 'sblp/micro_burst', self._micro_burst_cb, 10)
        if bool(gp('enable_local_obstacle_evidence').value) or bool(gp('enable_manoeuvre_aware_departure').value):
            self.create_subscription(PointCloud2, str(gp('obstacle_cloud_topic').value), self._obs_cb, 5)
        self._wp_pub = self.create_publisher(PoseStamped, 'sblp/current_waypoint', 10)
        self._status_pub = self.create_publisher(String, 'sblp/status', 10)
        self._state_pub = self.create_publisher(String, 'sblp/session_state', 10)
        self._event_pub = self.create_publisher(String, 'sblp/event', 20)

        self.create_service(Trigger, 'sblp/terminate_session', self._srv_terminate_session)
        self.create_service(Trigger, 'sblp/cancel_goal', self._srv_cancel_goal)

        self._nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.create_timer(1.0, self._tick)
        self._publish_session_state('initialized')
        self.get_logger().info(
            f'SBLP Nav2 goal generator ready (session={self.session_id}, seed={self.seed})')

    def _obs_cb(self, msg: PointCloud2):
        """Parse namespaced PointCloud2 obstacle cloud into map-frame (x, y) list.

        Task 57 P3 fixes (closing Task 56 P0.9):
          - Reject empty source frame_id (never silently assume world map frame).
          - Reject future stamps (> +0.05 s) and stale stamps (> 2.0 s).
          - Lookup TF strictly at acquisition timestamp (NO latest-TF fallback).
          - Apply FULL 3D quaternion rotation + translation before projecting to (x, y).
          - Treat empty cloud as unavailable/unverified (None), NOT OBSERVED_FREE.
          - Order-independent 0.1 m spatial voxel deduplication (no stride sampling).
        """
        try:
            frame_id = str(msg.header.frame_id or '').strip().strip('/')
            if not frame_id:
                return
            stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            now_s = self._sim_now_s()
            if (now_s - stamp_s) > 2.0 or (stamp_s - now_s) > 0.05:
                return
            n_pts = int(msg.width) * int(msg.height)
            if n_pts <= 0:
                self._obs_points_world = None
                self._obs_stamp_s = None
                return
            tx = ty = tz = 0.0
            r00 = r11 = r22 = 1.0
            r01 = r02 = r10 = r12 = r20 = r21 = 0.0
            if frame_id != self.goal_frame:
                stamp_t = rclpy.time.Time.from_msg(msg.header.stamp)
                tf = self.tf_buffer.lookup_transform(self.goal_frame, frame_id, stamp_t)
                tx = float(tf.transform.translation.x)
                ty = float(tf.transform.translation.y)
                tz = float(tf.transform.translation.z)
                q = tf.transform.rotation
                qn = math.sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z)
                if not math.isfinite(qn) or qn < 1e-6:
                    return
                qw, qx, qy, qz = q.w / qn, q.x / qn, q.y / qn, q.z / qn
                r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
                r01 = 2.0 * (qx * qy - qw * qz)
                r02 = 2.0 * (qx * qz + qw * qy)
                r10 = 2.0 * (qx * qy + qw * qz)
                r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
                r12 = 2.0 * (qy * qz - qw * qx)
                r20 = 2.0 * (qx * qz - qw * qy)
                r21 = 2.0 * (qy * qz + qw * qx)
                r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
            f_off = {f.name: int(f.offset) for f in msg.fields}
            if not all(k in f_off for k in ('x', 'y')):
                return
            ox_b, oy_b = f_off['x'], f_off['y']
            oz_b = f_off.get('z')
            step = int(msg.point_step)
            data = bytes(msg.data)
            voxels: dict[tuple[int, int], tuple[float, float]] = {}
            for i in range(n_pts):
                off = i * step
                max_b = max(ox_b, oy_b, oz_b if oz_b is not None else oy_b)
                if off + max_b + 4 > len(data):
                    break
                px = struct.unpack_from('<f', data, off + ox_b)[0]
                py = struct.unpack_from('<f', data, off + oy_b)[0]
                pz = struct.unpack_from('<f', data, off + oz_b)[0] if oz_b is not None else 0.0
                if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
                    continue
                if px * px + py * py + pz * pz > 100.0:
                    continue
                wx = tx + r00 * px + r01 * py + r02 * pz
                wy = ty + r10 * px + r11 * py + r12 * pz
                _wz = tz + r20 * px + r21 * py + r22 * pz
                key = (int(math.floor(wx * 10.0)), int(math.floor(wy * 10.0)))
                if key not in voxels:
                    voxels[key] = (wx, wy)
            self._obs_points_world = list(voxels.values())
            self._obs_stamp_s = stamp_s
        except Exception:  # noqa: BLE001
            # On TF or parse failure, mark obstacle evidence unavailable rather than stale/wrong-frame.
            self._obs_points_world = None
            self._obs_stamp_s = None

    def _sim_now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _publish_session_state(self, last_event: str):
        snap = self.session.snapshot()
        snap['last_event'] = last_event
        snap['sim_t_s'] = round(self._sim_now_s(), 4)
        snap['polygon_version'] = getattr(self, '_polygon_version', 0)
        snap['active_polygon'] = [[round(float(x), 4), round(float(y), 4)] for x, y in self.core.polygon]
        snap['geofence_hold_reason'] = getattr(self, '_geofence_hold_reason', None)
        self._state_pub.publish(String(data=json.dumps(snap)))

    def _publish_event(self, rec, event_name: str, extra: dict | None = None):
        if rec is None and not event_name:
            return
        if rec is not None:
            payload = rec.to_event(self.session_id, self.seed, event_name, self._sim_now_s())
        else:
            payload = {
                'session_id': self.session_id,
                'seed': self.seed,
                'event': event_name,
                'sim_t_s': round(self._sim_now_s(), 4),
            }
        payload['polygon_version'] = getattr(self, '_polygon_version', 0)
        if extra:
            payload.update(extra)
        self._event_pub.publish(String(data=json.dumps(payload)))

    def _cancel_response_cb(self, future, rec, reason: str):
        try:
            resp = future.result()
            rc = int(getattr(resp, 'return_code', -1))
            canceling_n = len(getattr(resp, 'goals_canceling', []) or [])
            extra = {'cancel_return_code': rc, 'goals_canceling_count': canceling_n, 'cancel_reason': reason}
        except Exception as exc:  # noqa: BLE001
            extra = {'cancel_return_code': -999, 'cancel_error': str(exc), 'cancel_reason': reason}
        self._publish_event(rec, 'CANCEL_RESPONSE', extra=extra)

    def _srv_terminate_session(self, _req, res):
        should_cancel, state = self.session.request_terminate('service_request', self._sim_now_s())
        if should_cancel and self._goal_handle is not None:
            self.get_logger().info(
                f'SBLP: terminating session {self.session_id}; canceling active goal.')
            rec_ref = self.session.active_goal
            self._goal_handle.cancel_goal_async().add_done_callback(
                lambda f, r=rec_ref: self._cancel_response_cb(f, r, 'service_request'))
            self._publish_event(rec_ref, 'CANCEL_REQUESTED')
        else:
            self.get_logger().info(
                f'SBLP: terminate_session idempotent (session={self.session_id}, state={state}).')
        self._publish_session_state('terminate_requested')
        res.success = True
        res.message = f'session={self.session_id} state={state}'
        return res

    def _srv_cancel_goal(self, _req, res):
        should_cancel = self.session.request_cancel_goal('service_cancel_goal', self._sim_now_s())
        if should_cancel and self._goal_handle is not None:
            rec_ref = self.session.active_goal
            self._goal_handle.cancel_goal_async().add_done_callback(
                lambda f, r=rec_ref: self._cancel_response_cb(f, r, 'service_cancel_goal'))
            self._publish_event(rec_ref, 'CANCEL_REQUESTED')
            res.success = True
            res.message = f'canceled active goal (session={self.session_id} remains {self.session.state.value})'
        else:
            res.success = False
            res.message = f'no cancelable accepted goal (state={self.session.state.value})'
        self._publish_session_state('cancel_goal_requested')
        return res

    # ── Current pose via TF ─────────────────────────────────────────────
    def _current_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.goal_frame, self.base_frame, rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return None
        age = (self.get_clock().now() - rclpy.time.Time.from_msg(tf.header.stamp)).nanoseconds / 1e9
        if age < -self.pose_max_age_s or age > self.pose_max_age_s:
            return None
        t = tf.transform.translation
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return t.x, t.y, yaw

    def _map_distance_to_goal(self):
        pose = self._current_pose()
        if pose is None or self._active_goal_xy is None:
            return None
        return round(math.hypot(
            self._active_goal_xy[0] - pose[0],
            self._active_goal_xy[1] - pose[1]), 2)

    def _flush_recovery_events(self):
        trans = getattr(self.session, 'recovery_transitions', [])
        idx = getattr(self, '_last_emitted_recovery_idx', 0)
        while idx < len(trans):
            t = trans[idx]
            idx += 1
            self._publish_event(None, t['event'], extra={
                'state': t['state'],
                'consecutive_aborts': t['consecutive_aborts'],
                'local_cluster_aborts': t['local_cluster_aborts'],
                'recovery_attempts': t['recovery_attempts'],
                'detail': t['detail'],
            })
        self._last_emitted_recovery_idx = idx

    def _record_corridor_pose(self, x: float, y: float, yaw: float):
        if not hasattr(self, '_recent_corridor'):
            self._recent_corridor = []
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
            return
        if self._recent_corridor:
            px, py, _ = self._recent_corridor[-1]
            if math.hypot(x - px, y - py) < getattr(self, '_corridor_min_spacing_m', 0.5):
                return
        self._recent_corridor.append((float(x), float(y), float(yaw)))
        cap = getattr(self, '_corridor_max_len', 80)
        if len(self._recent_corridor) > cap:
            self._recent_corridor = self._recent_corridor[-cap:]

    def _is_failed_recovery_target(self, cx: float, cy: float, ax: float, ay: float) -> bool:
        rad = getattr(self, '_recovery_excl_radius_m', 2.5)
        for tx, ty, fax, fay, _ts in getattr(self, '_failed_recovery_targets', []):
            # Exclude if candidate is near a failed target AND robot has not meaningfully left that trap anchor.
            if math.hypot(cx - tx, cy - ty) < rad and math.hypot(ax - fax, ay - fay) < rad:
                return True
        return False

    def _record_failed_recovery_target(self, tx: float, ty: float, ax: float, ay: float, sim_t_s: float):
        if not hasattr(self, '_failed_recovery_targets'):
            self._failed_recovery_targets = []
        self._failed_recovery_targets.append((float(tx), float(ty), float(ax), float(ay), float(sim_t_s)))
        if len(self._failed_recovery_targets) > 20:
            self._failed_recovery_targets = self._failed_recovery_targets[-20:]

    def _select_recovery_waypoint(self, x: float, y: float, yaw: float) -> Waypoint | None:
        """Select a diverse, collision-checked, geofence-contained recovery waypoint.

        Task 54 P2.2/P2.3 (fixes Task 53 P0.2/P0.3):
          1. Excludes recently failed recovery targets within 2.5 m of the current trap anchor
             so attempt #2 NEVER repeats attempt #1 identically.
          2. Validates every intermediate pose along the proposed corridor retrace segment
             against terrain costmap AND geofence before accepting.
          3. Falls back to diverse radial escape directions across [3, 5, 8, 12] m.
        """
        corridor = getattr(self, '_recent_corridor', [])
        use_ma = bool(getattr(self.core.cfg, 'terrain_enable_manoeuvre_aware_departure', False))
        fmap = getattr(self.core, 'terrain_feature_map', None)
        obs_pts = getattr(self, '_obs_points_world', None)
        obs_age = (self._sim_now_s() - self._obs_stamp_s) if getattr(self, '_obs_stamp_s', None) is not None else None
        if use_ma and fmap is not None:
            # Task 60 P7: Sensor-supported escape recovery! Evaluate bounded curved departure primitives
            # against live obstacle points first so recovery NEVER blindly dispatches into a no_clear_arc wall.
            from sblp_planner.terrain_route_evaluator import RouteEvalConfig, evaluate_departure_primitives
            from sblp_planner.terrain_traversability import TraversabilityConfig
            rcfg = RouteEvalConfig(
                trav=TraversabilityConfig(lethal_cost_threshold=float(self.core.cfg.terrain_cost_threshold)),
                footprint_bounds=self.core.cfg.footprint_bounds,
                enable_local_obs_overlay=True,
                enable_manoeuvre_aware_departure=True,
                allow_reverse_departure=bool(getattr(self.core.cfg, 'terrain_allow_reverse_departure', False)),
            )
            # 1. Prefer clear recently traversed corridor points whose curved departure is NOT OBSERVED_BLOCKED.
            if corridor:
                for idx in range(len(corridor) - 1, -1, -1):
                    cx, cy, _cyaw = corridor[idx]
                    dist = math.hypot(cx - x, cy - y)
                    if 3.0 <= dist <= 10.0 and not self._is_failed_recovery_target(cx, cy, x, y):
                        h = math.atan2(cy - y, cx - x)
                        seg_ok = True
                        for k in range(idx, len(corridor)):
                            px, py, pyaw = corridor[k]
                            ok_k, _ = self.core._route_check_detail(x, y, px, py, target_yaw=pyaw)
                            if not ok_k:
                                seg_ok = False
                                break
                        if not seg_ok:
                            continue
                        prims = evaluate_departure_primitives(
                            fmap, self.core.polygon, x, y, yaw, cx, cy,
                            cfg=rcfg, local_obs_points_world=obs_pts, local_obs_age_s=obs_age,
                        )
                        if any(p['ok'] for p in prims):
                            return Waypoint(cx, cy, h, 'recovery_corridor_retrace_verified', 1, dist, 0.0, {}, 'PASS')
            # 2. Sensor-verified curved escape primitive endpoints extended along their exit heading.
            prims = evaluate_departure_primitives(
                fmap, self.core.polygon, x, y, yaw, None, None,
                cfg=rcfg, local_obs_points_world=obs_pts, local_obs_age_s=obs_age,
            )
            rank = {'VERIFIED_FEASIBLE': 3, 'FEASIBLE_WITH_UNCERTAINTY': 2, 'INSUFFICIENT_EVIDENCE': 1}
            good = [p for p in prims if p['ok']]
            good.sort(
                key=lambda p: (
                    rank.get(p['status'], 0),
                    float(p['min_obs_clearance_m']) if p.get('min_obs_clearance_m') is not None else -1.0,
                    float(p['clearance_m']),
                ),
                reverse=True,
            )
            for p in good:
                ex, ey = p['end_xy']
                eh = float(p['end_yaw_rad'])
                dsgn = -1.0 if p['direction'] == 'reverse' else 1.0
                for ext in (1.5, 3.0, 0.0):
                    cx = ex + dsgn * ext * math.cos(eh)
                    cy = ey + dsgn * ext * math.sin(eh)
                    step = math.hypot(cx - x, cy - y)
                    if step < 1.5 or self._is_failed_recovery_target(cx, cy, x, y):
                        continue
                    ok, _ = self.core._route_check_detail(ex, ey, cx, cy, target_yaw=eh)
                    if ok:
                        src = 'recovery_sensor_escape_rev' if dsgn < 0 else 'recovery_sensor_escape'
                        return Waypoint(cx, cy, eh, src, 1, step, 0.0, {}, 'PASS')
            return None
        if corridor:
            for idx in range(len(corridor) - 1, -1, -1):
                cx, cy, _cyaw = corridor[idx]
                dist = math.hypot(cx - x, cy - y)
                if 3.0 <= dist <= 10.0 and not self._is_failed_recovery_target(cx, cy, x, y):
                    h = math.atan2(cy - y, cx - x)
                    # Validate EVERY intermediate traversed pose along the corridor slice!
                    seg_ok = True
                    for k in range(idx, len(corridor)):
                        px, py, pyaw = corridor[k]
                        ok_k, _ = self.core._route_check_detail(x, y, px, py, target_yaw=pyaw)
                        if not ok_k:
                            seg_ok = False
                            break
                    if seg_ok:
                        return Waypoint(cx, cy, h, 'recovery_corridor_retrace', 1, dist, 0.0, {}, 'PASS')
        # Fallback: escape opposite the last failed goal heading, then sweep 8 diverse radial angles.
        if self.session.last_failed_goal_xy is not None:
            fx, fy = self.session.last_failed_goal_xy
            base_h = math.atan2(y - fy, x - fx)
        else:
            base_h = yaw + math.pi
        offsets = [0.0, math.pi / 2.0, -math.pi / 2.0, math.pi / 4.0, -math.pi / 4.0,
                   3.0 * math.pi / 4.0, -3.0 * math.pi / 4.0, math.pi]
        steps = [4.0, 6.0, max(self.core.cfg.l_min, 8.0), 12.0]
        for step in steps:
            for off in offsets:
                h = math.atan2(math.sin(base_h + off), math.cos(base_h + off))
                cx = x + step * math.cos(h)
                cy = y + step * math.sin(h)
                if self._is_failed_recovery_target(cx, cy, x, y):
                    continue
                ok, _ = self.core._route_check_detail(x, y, cx, cy, target_yaw=h)
                if ok:
                    return Waypoint(cx, cy, h, 'recovery_diverse_radial', 1, step, off, {}, 'PASS')
        return None

    # ── Main loop ────────────────────────────────────────────────────────
    def _tick(self):
        # Enforce strict session termination: never generate or dispatch again.
        sess = getattr(self, 'session', None)
        if sess is not None and sess.is_terminating_or_terminated:
            self._publish_session_state('terminated_idle')
            return
        if sess is not None and sess.in_safe_hold:
            self._publish_session_state('safe_hold_idle')
            return

        if self.busy and self._goal_start is not None:
            age = (self.get_clock().now() - self._goal_start).nanoseconds / 1e9
            pose_now = self._current_pose() if hasattr(self, '_current_pose') else None
            if pose_now is not None:
                self._record_corridor_pose(pose_now[0], pose_now[1], pose_now[2])
            distance = (
                round(math.hypot(self._active_goal_xy[0] - pose_now[0], self._active_goal_xy[1] - pose_now[1]), 2)
                if (pose_now is not None and self._active_goal_xy is not None)
                else self._map_distance_to_goal()
            )
            now = self.get_clock().now()
            if distance is not None and (self._progress_distance is None or
                    distance <= self._progress_distance - self.progress_distance_m):
                self._progress_distance = distance
                self._progress_time = now
            stalled = (self._progress_time is not None and
                       (now - self._progress_time).nanoseconds / 1e9 > self.progress_timeout_s)
            gf_breach = None
            margin = getattr(self, 'geofence_runtime_margin_m', 0.25)
            if pose_now is not None and margin >= 0.0:
                sd = footprint_signed_distance(
                    pose_now[0], pose_now[1], pose_now[2],
                    self.core.polygon, bounds=self.core.cfg.footprint_bounds)
                # Task 51 P0.8: NEVER bypass operational geofence containment during recovery!
                if sd < 0.0:
                    # Only permit an active recovery goal whose endpoint is STRICTLY inside the polygon.
                    rec_inward = (
                        sess is not None and sess.state == SessionState.RECOVERING
                        and self._active_goal_xy is not None
                        and footprint_signed_distance(
                            self._active_goal_xy[0], self._active_goal_xy[1],
                            self._active_goal_yaw or 0.0,
                            self.core.polygon, bounds=self.core.cfg.footprint_bounds) > 0.5
                    )
                    if not rec_inward:
                        gf_breach = 'footprint_outside_geofence'
                elif sd < margin:
                    rec_inward = (
                        sess is not None and sess.state == SessionState.RECOVERING
                        and self._active_goal_xy is not None
                        and footprint_signed_distance(
                            self._active_goal_xy[0], self._active_goal_xy[1],
                            self._active_goal_yaw or 0.0,
                            self.core.polygon, bounds=self.core.cfg.footprint_bounds) > sd + 0.5
                    )
                    if not rec_inward:
                        gf_breach = 'geofence_runtime_margin_breach'
            reason = (gf_breach if gf_breach is not None else
                      'pose unavailable or stale' if distance is None else
                      'no map-frame goal progress' if stalled else
                      'goal timeout' if age > self.goal_timeout_s else None)
            if reason and not getattr(self, '_cancel_requested', False) and self._goal_handle is not None:
                if sess is not None:
                    if sess.request_cancel_goal(reason, self._sim_now_s()):
                        self.get_logger().warn(
                            f'SBLP: canceling [{sess.active_goal.wp_id if sess.active_goal else "?"}]: '
                            f'{reason} after {age:.0f}s '
                            f'(last remaining={self._last_distance_remaining}, '
                            f'best remaining={self._best_distance_remaining}, '
                            f'map distance={distance}, '
                            f'recoveries={self._last_recoveries}); canceling and reselecting.')
                        rec_ref = sess.active_goal
                        self._goal_handle.cancel_goal_async().add_done_callback(
                            lambda f, r=rec_ref, rsn=reason: self._cancel_response_cb(f, r, rsn))
                        self._publish_event(rec_ref, 'CANCEL_REQUESTED')
                else:
                    self.get_logger().warn(
                        f'SBLP: canceling: {reason} after {age:.0f}s '
                        f'(last remaining={self._last_distance_remaining}, '
                        f'best remaining={self._best_distance_remaining}, '
                        f'map distance={distance}, '
                        f'recoveries={self._last_recoveries}); canceling and reselecting.')
                    self._goal_handle.cancel_goal_async()
                    self._cancel_requested = True
            return
        if getattr(self, '_geofence_hold_reason', None):
            self.get_logger().warn(
                f'SBLP: holding (geofence safety hold: {self._geofence_hold_reason}); awaiting explicit valid update.',
                throttle_duration_sec=5.0)
            return

        # Task 50 bounded recovery state handling
        if sess is not None and sess.state == SessionState.RECOVERY_PENDING:
            if self.busy:
                return
            pose = self._current_pose()
            if pose is None:
                self.get_logger().warn('SBLP: holding recovery pending fresh pose TF.', throttle_duration_sec=5.0)
                return
            if not self._nav.server_is_ready():
                return
            rec_wp = self._select_recovery_waypoint(pose[0], pose[1], pose[2])
            if rec_wp is None:
                sess.enter_safe_hold('no_valid_recovery_waypoint', self._sim_now_s())
                self._flush_recovery_events()
                self._publish_session_state('safe_hold_entered')
                self.get_logger().error('SBLP: no checked recovery waypoint available; entering SAFE_HOLD.')
                return
            self._send_goal(rec_wp, origin_pose=pose, goal_kind='recovery')
            self._flush_recovery_events()
            return

        if sess is not None and not sess.can_dispatch():
            return
        if self.busy:
            return

        pose = self._current_pose()
        if pose is None:
            self.get_logger().info('SBLP: waiting for map->base_footprint TF...',
                                   throttle_duration_sec=5.0)
            return
        if not footprint_in_polygon(pose[0], pose[1], pose[2], self.core.polygon, bounds=self.core.cfg.footprint_bounds):
            self._geofence_hold_reason = 'footprint_outside_geofence'
            self.get_logger().warn(
                'SBLP: holding dispatch because current rotated footprint is not contained in geofence.',
                throttle_duration_sec=5.0)
            self._publish_session_state('geofence_footprint_hold')
            return
        if not self._nav.server_is_ready():
            self._nav.wait_for_server(timeout_sec=0.0)
            self.get_logger().info('SBLP: waiting for Nav2 navigate_to_pose server...',
                                   throttle_duration_sec=5.0)
            return

        x, y, yaw = pose
        now_s = self._sim_now_s()
        obs_pts = getattr(self, '_obs_points_world', None)
        obs_age = (now_s - self._obs_stamp_s) if getattr(self, '_obs_stamp_s', None) is not None else None
        try:
            wp = self.core.generate_waypoint(
                x, y, yaw,
                local_obs_points_world=obs_pts,
                local_obs_age_s=obs_age,
                sim_t_s=now_s,
            )
            self._consec_no_wp = 0
            self._no_wp_first_s = None
        except NoValidWaypoint as exc:
            self._consec_no_wp = getattr(self, '_consec_no_wp', 0) + 1
            if getattr(self, '_no_wp_first_s', None) is None:
                self._no_wp_first_s = now_s
            exhaust_elapsed = now_s - float(self._no_wp_first_s)
            self.get_logger().warn(f'SBLP: holding (n={self._consec_no_wp}, dt={exhaust_elapsed:.1f}s): {exc}', throttle_duration_sec=10.0)
            if now_s - getattr(self, '_last_no_wp_log_s', -1e9) >= 2.0:
                self._last_no_wp_log_s = now_s
                self._publish_event(None, 'NO_VALID_WAYPOINT', extra={'detail': str(exc), 'consec_no_wp': self._consec_no_wp, 'exhaust_elapsed_s': round(exhaust_elapsed, 2)})
                self._publish_session_state('no_valid_waypoint')
                cand_log = getattr(self, '_candidate_log_path', '')
                if cand_log:
                    try:
                        with open(cand_log, 'a') as cf:
                            cf.write(json.dumps({
                                'event': 'EXHAUSTED_POOL', 'sim_t_s': round(now_s, 4),
                                'origin_xy': [round(x, 4), round(y, 4)], 'origin_yaw_rad': round(yaw, 5),
                                'consec_no_wp': self._consec_no_wp, 'detail': str(exc),
                                'proposals': getattr(exc, 'proposals', None),
                                'reasons': getattr(exc, 'reasons', None),
                            }) + '\n')
                    except Exception:  # noqa: BLE001
                        pass
            # Task 57 P2 (fixes Task 56 P0.11): explicit ACTIVE -> FAILURE_DETECTED -> RECOVERY_PENDING
            # transition before recovery dispatch; NEVER reset _consec_no_wp unless dispatch actually succeeds!
            if self._consec_no_wp >= 3:
                if sess is not None and exhaust_elapsed >= 60.0:
                    sess.enter_safe_hold('candidate_exhaustion_timeout', now_s)
                    self._flush_recovery_events()
                    self._publish_session_state('safe_hold_entered')
                    self.get_logger().error(f'SBLP: candidate exhaustion exceeded {exhaust_elapsed:.1f}s; entering SAFE_HOLD.')
                    return
                rec_wp = self._select_recovery_waypoint(x, y, yaw)
                if rec_wp is None:
                    self._publish_event(None, 'RECOVERY_UNAVAILABLE', extra={'consec_no_wp': self._consec_no_wp})
                    if self._consec_no_wp >= 15 and sess is not None:
                        sess.enter_safe_hold('candidate_exhaustion_no_escape', now_s)
                        self._flush_recovery_events()
                        self._publish_session_state('safe_hold_entered')
                        self.get_logger().error('SBLP: prolonged candidate exhaustion with no escape; entering SAFE_HOLD.')
                    return
                self._publish_event(None, 'RECOVERY_PROPOSED', extra={'candidate_xy': [round(rec_wp.x, 4), round(rec_wp.y, 4)], 'source': rec_wp.source})
                entered = sess.request_exhaustion_recovery('candidate_exhaustion', now_s, anchor_xy=(x, y)) if sess is not None else False
                if not entered:
                    self._publish_event(None, 'RECOVERY_DISPATCH_REJECTED', extra={'state': sess.state.value if sess else 'NO_SESSION', 'recovery_attempts': sess.recovery_attempts if sess else -1})
                    if self._consec_no_wp >= 6 and sess is not None:
                        sess.enter_safe_hold('candidate_exhaustion_recovery_unavailable', now_s)
                        self._flush_recovery_events()
                        self._publish_session_state('safe_hold_entered')
                        self.get_logger().error('SBLP: exhaustion recovery rejected/exhausted; entering SAFE_HOLD.')
                    return
                self._flush_recovery_events()
                sent_rec = self._send_goal(rec_wp, origin_pose=(x, y, yaw), goal_kind='recovery')
                if sent_rec is not None:
                    self._consec_no_wp = 0
                    self._no_wp_first_s = None
                else:
                    self._publish_event(None, 'RECOVERY_DISPATCH_REJECTED', extra={'reason': 'begin_goal_returned_none'})
                    if sess is not None:
                        sess.enter_safe_hold('candidate_exhaustion_dispatch_failed', now_s)
                        self._flush_recovery_events()
                        self._publish_session_state('safe_hold_entered')
            return
        self._send_goal(wp, origin_pose=(x, y, yaw))

    def _send_goal(self, wp, origin_pose=None, goal_kind: str = 'stochastic'):
        orig_xy = (origin_pose[0], origin_pose[1]) if origin_pose is not None else None
        rec = self.session.begin_goal(
            wp.x, wp.y, wp.step_len, wp.source, self._sim_now_s(),
            goal_kind=goal_kind, origin_xy=orig_xy)
        if rec is None:
            return None

        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = self.goal_frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = wp.x
        goal.pose.pose.position.y = wp.y
        goal.pose.pose.orientation.z = math.sin(wp.yaw * 0.5)
        goal.pose.pose.orientation.w = math.cos(wp.yaw * 0.5)

        self._wp_pub.publish(goal.pose)
        self._status_pub.publish(String(data=json.dumps({
            'session_id': self.session_id,
            'seed': self.seed,
            'wp_id': rec.wp_id,
            'scenario': 'levy_patrol_nav2',
            'source': wp.source,
            'levy_beta': self.core.beta,
            'target': [round(wp.x, 2), round(wp.y, 2)],
            'yaw': round(wp.yaw, 4),
            'step_len': round(wp.step_len, 2),
            'attempts': wp.attempts,
            'polygon_version': self._polygon_version,
            'terrain_gate': wp.terrain_gate_result,
        })))

        self.busy = True
        self._goal_start = self.get_clock().now()
        self._last_distance_remaining = None
        self._best_distance_remaining = None
        self._last_recoveries = 0
        self._feedback_last_log = None
        self._active_goal_xy = (wp.x, wp.y)
        self._active_goal_yaw = wp.yaw
        self._progress_distance = self._map_distance_to_goal()
        self._progress_time = self._goal_start
        fp_ok = footprint_in_polygon(wp.x, wp.y, wp.yaw, self.core.polygon, bounds=self.core.cfg.footprint_bounds)
        extra_ev = {
            'yaw': round(wp.yaw, 5),
            'attempts': int(wp.attempts),
            'turn_angle_rad': round(wp.turn_angle, 5),
            'rejection_reasons': dict(getattr(wp, 'rejection_reasons', {})),
            'terrain_gate': getattr(wp, 'terrain_gate_result', 'NOT_CONFIGURED'),
            'footprint_contained_at_goal': bool(fp_ok),
            'generation_source': wp.source,
            'candidate_xy': [round(wp.x, 4), round(wp.y, 4)],
        }
        if origin_pose is not None:
            extra_ev['origin_xy'] = [round(origin_pose[0], 4), round(origin_pose[1], 4)]
            extra_ev['origin_yaw_rad'] = round(origin_pose[2], 5)
        ta_aud = getattr(wp, 'ta_audit', None)
        if ta_aud:
            extra_ev['ta_audit'] = ta_aud
            cand_log = getattr(self, '_candidate_log_path', '')
            if cand_log:
                try:
                    with open(cand_log, 'a') as cf:
                        cf.write(json.dumps({
                            'wp_id': rec.wp_id, 'sim_t_s': round(self._sim_now_s(), 4),
                            'origin_xy': extra_ev.get('origin_xy'), 'origin_yaw_rad': extra_ev.get('origin_yaw_rad'),
                            'goal_xy': extra_ev.get('candidate_xy'), 'ta_audit': ta_aud,
                        }) + '\n')
                except Exception:  # noqa: BLE001
                    pass
        self._publish_event(rec, 'DISPATCHED', extra=extra_ev)
        self._publish_session_state('dispatched')
        self.get_logger().info(
            f'SBLP: dispatching Lévy goal [{rec.wp_id}] ({wp.x:.1f}, {wp.y:.1f}) '
            f'[{wp.source}, l={wp.step_len:.1f}m] to Nav2')
        self._nav.send_goal_async(
            goal, feedback_callback=self._feedback_cb).add_done_callback(
                self._goal_response_cb)
        return rec

    def _feedback_cb(self, msg):
        feedback = msg.feedback
        self._last_distance_remaining = round(feedback.distance_remaining, 2)
        if self._best_distance_remaining is None:
            self._best_distance_remaining = self._last_distance_remaining
        else:
            self._best_distance_remaining = min(
                self._best_distance_remaining, self._last_distance_remaining)
        self._last_recoveries = feedback.number_of_recoveries
        if self.session.active_goal is not None:
            self.session.active_goal.remaining_m = self._last_distance_remaining
            self.session.active_goal.map_dist_m = self._map_distance_to_goal()
            self.session.active_goal.recoveries = self._last_recoveries
        now = self.get_clock().now()
        if (self._feedback_last_log is None or
                (now - self._feedback_last_log).nanoseconds >= 10_000_000_000):
            self.get_logger().info(
                f'SBLP: Nav2 progress: remaining={self._last_distance_remaining}m, '
                f'best={self._best_distance_remaining}m, '
                f'map distance={self._map_distance_to_goal()}m, '
                f'recoveries={self._last_recoveries}')
            self._feedback_last_log = now

    def _goal_response_cb(self, future):
        handle = future.result()
        uuid_hex = _uuid_hex(handle)
        rec = self.session.active_goal
        outcome = self.session.on_goal_response(
            bool(handle.accepted), self._sim_now_s(), action_uuid=uuid_hex)
        if outcome['rejected']:
            self.get_logger().warn('SBLP: Nav2 rejected goal.')
            self._publish_event(rec, 'REJECTED')
            self._publish_session_state('rejected')
            self.busy = False
            self._active_goal_xy = None
            return
        self._goal_handle = handle
        self._publish_event(rec, 'ACCEPTED')
        self.get_logger().info(
            f'SBLP: Nav2 accepted goal [{rec.wp_id if rec else "?"}] uuid={uuid_hex}.')
        if outcome['cancel_immediately']:
            self.get_logger().info('SBLP: session terminating; immediately canceling late-accepted goal.')
            handle.cancel_goal_async().add_done_callback(
                lambda f, r=rec: self._cancel_response_cb(f, r, 'late_accept_cancel'))
            self._publish_event(rec, 'CANCEL_REQUESTED')
        self._publish_session_state('accepted')
        handle.get_result_async().add_done_callback(self._result_cb)

    def _result_cb(self, future):
        status = future.result().status
        label = {4: 'SUCCEEDED', 5: 'CANCELED', 6: 'ABORTED'}.get(status, str(status))
        pose_now = self._current_pose()
        est_xy = (pose_now[0], pose_now[1]) if pose_now is not None else None
        md = (
            round(math.hypot(self._active_goal_xy[0] - pose_now[0], self._active_goal_xy[1] - pose_now[1]), 2)
            if (pose_now is not None and self._active_goal_xy is not None) else None
        )
        rec = self.session.on_goal_result(
            label, self._sim_now_s(),
            remaining_m=self._last_distance_remaining,
            map_dist_m=md,
            recoveries=self._last_recoveries,
            est_xy=est_xy,
        )
        # Task 54 P2.3 (fixes Task 53 P0.2): record failed recovery destination so retry #2
        # NEVER repeats an identical failed target under unchanged conditions.
        if rec is not None and rec.goal_kind == 'recovery' and label != 'SUCCEEDED':
            ax, ay = (rec.origin_xy if rec.origin_xy is not None else (est_xy if est_xy is not None else (rec.x, rec.y)))
            self._record_failed_recovery_target(rec.x, rec.y, ax, ay, self._sim_now_s())
        # Task 57 P4 (fixes Task 56 P0.10): Evidence-qualified directional TraversalMemory.
        # Record failures at estimated FAILURE location (not blind dispatch origin),
        # and NEVER record Nav2 SUCCEEDED as positive experience when onboard displacement contradicts progress!
        tmem = getattr(self, 'traversal_memory', None)
        if tmem is not None and rec is not None and rec.origin_xy is not None:
            ox, oy = rec.origin_xy
            fx, fy = (est_xy if est_xy is not None else (ox, oy))
            h_est = math.atan2(rec.y - oy, rec.x - ox)
            disp_m = math.hypot(fx - ox, fy - oy)
            if label == 'SUCCEEDED':
                if rec.step_len >= 3.0 and disp_m < 1.0:
                    tmem.record_failure(fx, fy, h_est, self._sim_now_s(), 'SUSPECTED_WHEEL_SPIN', confidence=0.7, action_uuid=str(rec.action_uuid or ''), progress_m=disp_m)
                else:
                    tmem.record_success(ox, oy, h_est, self._sim_now_s(), action_uuid=str(rec.action_uuid or ''), progress_m=disp_m)
            elif label == 'ABORTED':
                fc = 'INSUFFICIENT_PROGRESS' if disp_m < 1.0 else 'NO_FEASIBLE_ARC'
                tmem.record_failure(fx, fy, h_est, self._sim_now_s(), fc, action_uuid=str(rec.action_uuid or ''), progress_m=disp_m)
            elif label == 'CANCELED':
                tmem.record_failure(fx, fy, h_est, self._sim_now_s(), 'CANCELED', action_uuid=str(rec.action_uuid or ''), progress_m=disp_m)
        self._publish_event(rec, label)
        self._flush_recovery_events()
        suffix = ('session TERMINATED; no further waypoints.'
                  if self.session.is_terminating_or_terminated
                  else f'state={self.session.state.value}.')
        self.get_logger().info(
            f'SBLP: goal [{rec.wp_id if rec else "?"}] finished [{label}] '
            f'(last remaining={self._last_distance_remaining}, '
            f'best remaining={self._best_distance_remaining}, '
            f'map distance={md}, recoveries={self._last_recoveries}); {suffix}')
        self.busy = False
        self._goal_handle = None
        self._active_goal_xy = None
        self._active_goal_yaw = None
        self._publish_session_state(label.lower())

    def _micro_burst_cb(self, msg: String):
        if self.session.is_terminating_or_terminated:
            self._publish_event(
                None,
                'GEOFENCE_UPDATE_IGNORED_TERMINATED',
                extra={'session_state': self.session.state.value},
            )
            return
        try:
            applied = self.core.apply_micro_burst(msg.data)
            self.get_logger().warn(f'SBLP: elastic geo-fence micro-burst applied: {applied}')
            if 'polygon_vertices' in applied:
                self._polygon_version = getattr(self, '_polygon_version', 0) + 1
                pose = self._current_pose()
                hold_reason = None
                if pose is None:
                    hold_reason = 'geofence_update_missing_or_stale_pose'
                elif not footprint_in_polygon(pose[0], pose[1], pose[2], self.core.polygon, bounds=self.core.cfg.footprint_bounds):
                    hold_reason = 'footprint_outside_geofence'
                self._geofence_hold_reason = hold_reason

                if hold_reason is not None:
                    self.get_logger().warn(
                        f'SBLP: geofence update triggered safety hold ({hold_reason}).')
                    if self.busy:
                        if self.session.request_cancel_goal(hold_reason, self._sim_now_s()):
                            rec_ref = self.session.active_goal
                            if self._goal_handle is not None:
                                self._goal_handle.cancel_goal_async().add_done_callback(
                                    lambda f, r=rec_ref, rsn=hold_reason: self._cancel_response_cb(f, r, rsn))
                            self._publish_event(rec_ref, 'CANCEL_REQUESTED')
                        elif self.session.goal_pending_response:
                            self._publish_event(self.session.active_goal, 'CANCEL_PENDING_RESPONSE',
                                                extra={'cancel_reason': hold_reason})
                    self._publish_session_state(hold_reason)
                elif self.busy and self._active_goal_xy is not None:
                    tx, ty = self._active_goal_xy
                    tyaw = getattr(self, '_active_goal_yaw', None)
                    route_valid, inv_reason = self.core._route_check_detail(
                        pose[0], pose[1], tx, ty, target_yaw=tyaw)
                    if not route_valid:
                        if self.session.request_cancel_goal('geofence_invalidated_goal', self._sim_now_s()):
                            self.get_logger().warn(
                                f'SBLP: active goal ({tx:.2f}, {ty:.2f}) invalidated ({inv_reason}); canceling.')
                            rec_ref = self.session.active_goal
                            if self._goal_handle is not None:
                                self._goal_handle.cancel_goal_async().add_done_callback(
                                    lambda f, r=rec_ref: self._cancel_response_cb(f, r, 'geofence_invalidated_goal'))
                            self._publish_event(rec_ref, 'CANCEL_REQUESTED',
                                                extra={'invalidation_reason': inv_reason})
                        elif self.session.goal_pending_response:
                            self._publish_event(self.session.active_goal, 'CANCEL_PENDING_RESPONSE',
                                                extra={'invalidation_reason': inv_reason})
                        self._publish_session_state('geofence_invalidated_goal')
                    else:
                        self._publish_session_state('geofence_updated_valid')
                else:
                    self._publish_session_state('geofence_updated_valid')
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'SBLP: failed to parse micro-burst (state unchanged): {e}')
            self._publish_event(None, 'GEOFENCE_UPDATE_REJECTED', extra={'error': str(e)})
            self._publish_session_state('geofence_update_rejected')


def main(args=None):
    rclpy.init(args=args)
    node = SBLPGoalGenerator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
