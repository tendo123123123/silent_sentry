#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <profile> [out_root]"
  exit 2
fi

PROFILE="$1"
OUT_ROOT="${2:-docs/validation/task16_extended_reliability/runs}"
OUT_DIR="${OUT_ROOT}/${PROFILE}"
mkdir -p "$OUT_DIR"

set +u
source /opt/ros/jazzy/setup.bash
source install/setup.bash
set -u

echo "=== [$(date -u +%H:%M:%S)] START ${PROFILE} -> ${OUT_DIR} ==="

# Ensure clean start (remove leftover alpha only if present)
gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/pre_remove.txt" 2>&1 || true

# Verify world is advancing
timeout 4 gz topic -e -t /world/thar_desert/stats -n 1 | grep -E "sec:|iterations:|paused:|real_time_factor:" > "${OUT_DIR}/pre_world_stats.txt"

setsid ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha launch_rviz:=false > "${OUT_DIR}/01_robot.log" 2>&1 < /dev/null &
RPID=$!
echo "$RPID" > "${OUT_DIR}/01_robot.pid"
sleep 12

setsid ros2 launch ugv_localization terramechanic_localization.launch.py bot_name:=alpha use_sim_time:=true > "${OUT_DIR}/02_loc.log" 2>&1 < /dev/null &
LPID=$!
echo "$LPID" > "${OUT_DIR}/02_loc.pid"
sleep 10

# Extract exact node PIDs from launch log
python3 - <<PY > "${OUT_DIR}/pid_map.txt"
import re
txt = open("${OUT_DIR}/02_loc.log").read()
out = []
for key, pat in [
    ("dem_builder_node", r"\[dem_builder_node-\d+\]: process started with pid \[(\d+)\]"),
    ("fuser_node", r"\[fuser_node-\d+\]: process started with pid \[(\d+)\]"),
    ("trn_node", r"\[trn_node-\d+\]: process started with pid \[(\d+)\]"),
    ("terramechanic_odometry", r"\[terramechanic_odometry-\d+\]: process started with pid \[(\d+)\]"),
]:
    m = re.search(pat, txt)
    if m:
        out.append(f"{key}={m.group(1)}")
print(",".join(out))
PY
PID_MAP="$(cat "${OUT_DIR}/pid_map.txt")"
echo "PID_MAP=${PID_MAP}"

cleanup() {
  echo "=== [$(date -u +%H:%M:%S)] CLEANUP ${PROFILE} ==="
  kill -INT -- "-$LPID" 2>/dev/null || kill -INT "$LPID" 2>/dev/null || true
  sleep 4
  kill -INT -- "-$RPID" 2>/dev/null || kill -INT "$RPID" 2>/dev/null || true
  sleep 4
  gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/post_remove.txt" 2>&1 || true
  timeout 4 gz topic -e -t /world/thar_desert/stats -n 1 | grep -E "sec:|iterations:|paused:|real_time_factor:" > "${OUT_DIR}/post_world_stats.txt" 2>&1 || true
  echo "CLEANUP_DONE remove=$(tr -d '\n' < "${OUT_DIR}/post_remove.txt")"
}
trap cleanup EXIT

python3 tools/sim_test_supervisor/task16_runner.py \
  --profile "$PROFILE" \
  --out-dir "$OUT_DIR" \
  --pid-map "$PID_MAP" \
  --sample-period 0.5 \
  --res-period 2.0 > "${OUT_DIR}/runner_stdout.txt" 2>&1

echo "=== [$(date -u +%H:%M:%S)] FINISHED ${PROFILE} ==="
cat "${OUT_DIR}/run_summary.json"
