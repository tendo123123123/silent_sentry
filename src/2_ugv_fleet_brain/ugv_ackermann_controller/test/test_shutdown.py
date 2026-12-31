"""Regression tests for AckermannTwistController shutdown lifecycle."""

import pytest
from rclpy._rclpy_pybind11 import RCLError
from rclpy.executors import ExternalShutdownException

from ugv_ackermann_controller.ackermann_twist_controller import (
    _spin_until_shutdown,
    shutdown_node,
)


class _DummyNode:
    def __init__(self, events, fail_exc=None):
        self._events = events
        self._fail_exc = fail_exc

    def destroy_node(self):
        self._events.append("destroy")
        if self._fail_exc is not None:
            raise self._fail_exc


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), ExternalShutdownException()])
def test_spin_suppresses_expected_shutdown_exceptions(exc):
    def _boom(_node):
        raise exc

    _spin_until_shutdown(None, spin_fn=_boom, ok_fn=lambda: False)


def test_spin_suppresses_rcl_error_only_when_context_shut_down():
    def _boom(_node):
        raise RCLError("context invalid")

    _spin_until_shutdown(None, spin_fn=_boom, ok_fn=lambda: False)

    with pytest.raises(RCLError):
        _spin_until_shutdown(None, spin_fn=_boom, ok_fn=lambda: True)


def test_spin_preserves_genuine_runtime_exceptions():
    def _boom(_node):
        raise RuntimeError("controller bug")

    with pytest.raises(RuntimeError, match="controller bug"):
        _spin_until_shutdown(None, spin_fn=_boom, ok_fn=lambda: True)


def test_shutdown_destroys_before_shutdown_and_never_duplicates():
    events = []
    ok_state = [True]

    def _ok():
        return ok_state[0]

    def _shutdown():
        events.append("shutdown")
        ok_state[0] = False

    node = _DummyNode(events)
    shutdown_node(node, ok_fn=_ok, shutdown_fn=_shutdown)
    assert events == ["destroy", "shutdown"]

    # Calling shutdown_node again when context is already shut down must NOT call shutdown twice.
    events.clear()
    shutdown_node(node, ok_fn=_ok, shutdown_fn=_shutdown)
    assert events == ["destroy"]


def test_shutdown_suppresses_rcl_error_only_after_shutdown_and_reraises_runtime():
    events = []
    node_rcl = _DummyNode(events, fail_exc=RCLError("already invalid"))
    shutdown_node(node_rcl, ok_fn=lambda: False, shutdown_fn=lambda: events.append("shutdown"))
    assert events == ["destroy"]

    with pytest.raises(RCLError):
        shutdown_node(_DummyNode([]), ok_fn=lambda: True, shutdown_fn=lambda: None) if False else shutdown_node(
            _DummyNode([], fail_exc=RCLError("active ctx error")),
            ok_fn=lambda: True,
            shutdown_fn=lambda: None,
        )

    with pytest.raises(RuntimeError, match="teardown bug"):
        shutdown_node(
            _DummyNode([], fail_exc=RuntimeError("teardown bug")),
            ok_fn=lambda: False,
            shutdown_fn=lambda: None,
        )
