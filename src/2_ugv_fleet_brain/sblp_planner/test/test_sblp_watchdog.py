"""Exercise goal cancellation decisions without running a ROS graph."""
from types import SimpleNamespace
from unittest.mock import Mock

from rclpy.time import Time
from sblp_planner.sblp_goal_generator import SBLPGoalGenerator


def active_goal(now=200, distance=10):
    clock = SimpleNamespace(now=lambda: Time(seconds=now))
    logger = Mock()
    return SimpleNamespace(
        busy=True, _goal_start=Time(seconds=0),
        _map_distance_to_goal=lambda: distance,
        get_clock=lambda: clock, get_logger=lambda: logger,
        _progress_distance=10, _progress_time=Time(seconds=0),
        progress_distance_m=0.5, progress_timeout_s=180, goal_timeout_s=360,
        _cancel_requested=False, _goal_handle=Mock(),
        _last_distance_remaining=0, _best_distance_remaining=0,
        _last_recoveries=0,
    )


def test_path_feedback_zero_does_not_hide_no_map_progress():
    node = active_goal()
    SBLPGoalGenerator._tick(node)
    node._goal_handle.cancel_goal_async.assert_called_once()
    assert node.busy  # wait for the result before dispatching another goal
    assert node._cancel_requested
    assert 'no map-frame goal progress' in node.get_logger().warn.call_args[0][0]
    SBLPGoalGenerator._tick(node)
    node._goal_handle.cancel_goal_async.assert_called_once()


def test_map_progress_resets_watchdog_but_not_total_timeout():
    node = active_goal(distance=9)
    SBLPGoalGenerator._tick(node)
    node._goal_handle.cancel_goal_async.assert_not_called()
    assert node._progress_time == node.get_clock().now()
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(seconds=361))
    SBLPGoalGenerator._tick(node)
    node._goal_handle.cancel_goal_async.assert_called_once()
    assert 'goal timeout' in node.get_logger().warn.call_args[0][0]


def test_missing_or_stale_pose_cancels_active_goal():
    node = active_goal(now=2, distance=None)
    SBLPGoalGenerator._tick(node)
    node._goal_handle.cancel_goal_async.assert_called_once()
    assert 'pose unavailable or stale' in node.get_logger().warn.call_args[0][0]
