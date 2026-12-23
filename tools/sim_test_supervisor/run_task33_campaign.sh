#!/usr/bin/env bash
# Task 33 P5 fail-closed, ownership-safe bounded safety campaign runner.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

set +u
source /opt/ros/jazzy/setup.bash
source install/setup.bash
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

CASE="$1"
NEED_SBLP="${2:-yes}"  # yes | no

BASE_RUNS="docs/validation/task33_natural_obstacles_and_watchdog_integrity/runs"
mkdir -p "${BASE_RUNS}"
OUT_DIR=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from pathlib import Path; from eval_helpers import allocate_unique_run_dir; print(allocate_unique_run_dir(Path('${BASE_RUNS}'), '${CASE}'))")
echo "=== [T33 ${CASE}] out=${OUT_DIR} sblp=${NEED_SBLP} ==="

STALE=$(ps -eo pid,cmd | grep -E "rviz2|robot_state_publisher|parameter_bridge|ros2_control_node|ackermann_twist|fuser_node|trn_node|dem_builder_node|terramechanic_odometry|imu_filter_madgwick|controller_server|behavior_server|velocity_smoother|sblp_goal_generator|task31_recorder" | grep -v grep || true)
[ -z "${STALE}" ] || { echo "FATAL: stale procs:" >&2; echo "${STALE}" >&2; exit 1; }

timeout 6 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/pre_world_stats.txt"
sleep 0.5
timeout 6 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/pre_world_stats_2.txt"
python3 -c "
import re
t1 = re.search(r'iterations:\s*(\d+)', open('${OUT_DIR}/pre_world_stats.txt').read())
t2 = re.search(r'iterations:\s*(\d+)', open('${OUT_DIR}/pre_world_stats_2.txt').read())
assert t1 and t2 and int(t2.group(1)) > int(t1.group(1)), 'world not advancing!'
"

OWNED_FILE="${OUT_DIR}/owned_procs.jsonl"
: > "${OWNED_FILE}"
record_owned() {
  local NAME="$1"; local PID="$2"
  local ST; ST=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from eval_helpers import read_proc_start_ticks; print(read_proc_start_ticks(${PID}) or '')")
  printf '{"name":"%s","pid":%s,"start_ticks":"%s"}\n' "${NAME}" "${PID}" "${ST}" >> "${OWNED_FILE}"
}
stop_owned() {
  local NAME="$1"; local PID="$2"
  [ -z "${PID}" ] && return 0
  local EXP_ST; EXP_ST=$(grep "\"name\":\"${NAME}\"" "${OWNED_FILE}" | tail -n 1 | python3 -c "import json,sys; l=sys.stdin.read().strip(); print(json.loads(l)['start_ticks'] if l else '')" || true)
  local CUR_ST; CUR_ST=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from eval_helpers import read_proc_start_ticks; print(read_proc_start_ticks(${PID}) or '')")
  [ -z "${EXP_ST}" ] || [ "${EXP_ST}" != "${CUR_ST}" ] && return 0
  kill -INT -- -"${PID}" 2>/dev/null || true
  for _ in $(seq 1 28); do
    ps -g "${PID}" -o pid= 2>/dev/null | grep -q . || break
    sleep 0.25
  done
  if ps -g "${PID}" -o pid= 2>/dev/null | grep -q .; then
    CUR_ST=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from eval_helpers import read_proc_start_ticks; print(read_proc_start_ticks(${PID}) or '')")
    [ "${EXP_ST}" = "${CUR_ST}" ] && kill -TERM -- -"${PID}" 2>/dev/null || true
  fi
}

ROBOT_PID=""; LOC_PID=""; NAV_PID=""; SBLP_PID=""; REC_PID=""
cleanup() {
  set +e
  stop_owned rec "${REC_PID}"
  stop_owned sblp "${SBLP_PID}"
  stop_owned nav "${NAV_PID}"
  stop_owned loc "${LOC_PID}"
  stop_owned robot "${ROBOT_PID}"
  if [ -n "${ROBOT_PID}" ]; then
    gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/post_remove.txt" 2>&1 || true
  fi
  sleep 0.8
  timeout 6 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/post_world_stats.txt" 2>&1 || true
}
trap cleanup EXIT

setsid ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha launch_rviz:=false > "${OUT_DIR}/01_robot.log" 2>&1 &
ROBOT_PID=$!; record_owned robot "${ROBOT_PID}"
READY=0
for _ in $(seq 1 40); do
  if timeout 3 ros2 topic echo /joint_states --once >/dev/null 2>&1 && timeout 3 ros2 topic echo /imu --once >/dev/null 2>&1 && timeout 3 ros2 topic echo /scan/points --once >/dev/null 2>&1; then
    READY=1; break
  fi
  sleep 1.0
done
[ "${READY}" -eq 1 ] || { echo "FATAL: robot not ready" >&2; exit 1; }

setsid ros2 launch ugv_localization terramechanic_localization.launch.py \
  bot_name:=alpha use_sim_time:=true localization_profile:=task24 \
  timestamp_source:=header_stamp enable_timing_diagnostics:=true \
  publish_diagnostics:=true enable_provenance_diagnostics:=true \
  launch_visualizer:=false > "${OUT_DIR}/02_loc.log" 2>&1 &
LOC_PID=$!; record_owned loc "${LOC_PID}"
READY=0
for _ in $(seq 1 40); do
  if timeout 3 ros2 topic echo /odometry/filtered --once >/dev/null 2>&1 && timeout 3 ros2 topic echo /terramechanic_odom --once >/dev/null 2>&1; then
    READY=1; break
  fi
  sleep 1.0
done
[ "${READY}" -eq 1 ] || { echo "FATAL: loc not ready" >&2; exit 1; }
sleep 2.0

setsid ros2 launch bot_navigation nav2_trn.launch.py use_sim_time:=true > "${OUT_DIR}/03_nav2.log" 2>&1 &
NAV_PID=$!; record_owned nav "${NAV_PID}"
READY=0
for _ in $(seq 1 35); do
  if timeout 3 ros2 action list 2>/dev/null | grep -q "/navigate_to_pose"; then
    READY=1; break
  fi
  sleep 1.0
done
[ "${READY}" -eq 1 ] || { echo "FATAL: nav2 not ready" >&2; exit 1; }
sleep 2.0

setsid python3 tools/sim_test_supervisor/task31_recorder.py --out-dir "${OUT_DIR}" > "${OUT_DIR}/05_rec.log" 2>&1 &
REC_PID=$!; record_owned rec "${REC_PID}"
sleep 1.0

if [ "${NEED_SBLP}" = "yes" ]; then
  setsid ros2 run sblp_planner sblp_goal_generator --ros-args \
    --params-file install/sblp_planner/share/sblp_planner/config/sblp_params.yaml \
    -p use_sim_time:=true -p seed:=42 -p session_id:="T33_${CASE}" \
    -p use_terrain_gating:=true \
    -p terrain_costmap_path:=install/bot_navigation/share/bot_navigation/maps/continuous_planner_map.pgm \
    -p terrain_cost_threshold:=0.8 -p terrain_origin_x:=-450.0 -p terrain_origin_y:=-150.0 -p terrain_resolution:=1.0 \
    > "${OUT_DIR}/04_sblp.log" 2>&1 &
  SBLP_PID=$!; record_owned sblp "${SBLP_PID}"
fi

python3 tools/sim_test_supervisor/task33_live_safety_runner.py --case "${CASE}" --out-dir "${OUT_DIR}"
echo "=== [T33 ${CASE}] DONE ==="
