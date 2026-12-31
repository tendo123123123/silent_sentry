#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

set +u
source /opt/ros/jazzy/setup.bash
set -u
export PYTHONDONTWRITEBYTECODE=1
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

START_NS="$(date +%s%N)"

echo "=== [1/2] silent_sentry_eval (offline, 24 tests) ==="
PYTHONPATH="$REPO_ROOT/tools/silent_sentry_eval" \
  python3 -m pytest -o cache_dir=/tmp/pytest_cache_eval \
  tools/silent_sentry_eval/tests/ -v

echo "=== [2/2] silent_sentry_recorder (synthetic ROS 2, 13 tests) ==="
PYTHONPATH="$REPO_ROOT/tools/silent_sentry_recorder:$REPO_ROOT/tools/silent_sentry_eval:${PYTHONPATH:-}" \
  python3 -m pytest -o cache_dir=/tmp/pytest_cache_rec \
  tools/silent_sentry_recorder/tests/ -v

END_NS="$(date +%s%N)"
ELAPSED_MS="$(( (END_NS - START_NS) / 1000000 ))"
echo "=== Total wall duration: ${ELAPSED_MS} ms ==="
