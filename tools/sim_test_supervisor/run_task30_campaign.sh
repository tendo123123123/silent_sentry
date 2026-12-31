#!/usr/bin/env bash
# Task 30 P0 ownership-safe full-stack Gazebo campaign runner.
# - ZERO global ps/grep/kill! Tracks ONLY owned PIDs + PGIDs + /proc/<pid>/stat start_ticks.
# - NEVER overwrites or deletes existing run directories.
# - Explicitly passes launch_rviz:=false and launch_visualizer:=false.
# - Fails preflight on stale processes, duplicate ROS nodes, or invalid YAML param dumps.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

set +u
source /opt/ros/jazzy/setup.bash
source install/setup.bash
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

LABEL="$1"
MODE="$2"           # goals | sblp_observe | obstacle
TS_SRC="${3:-header_stamp}"
ARG4="${4:-6,6}"
ARG5="${5:-70}"
ARG6="${6:-}"
SAVE_REPLAY="${7:-no}"

BASE_RUNS="docs/validation/task30_full_stack_navigation_validation/runs"
mkdir -p "${BASE_RUNS}"
# Allocate unique non-overwriting run directory
OUT_DIR=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from pathlib import Path; from eval_helpers import allocate_unique_run_dir; print(allocate_unique_run_dir(Path('${BASE_RUNS}'), '${LABEL}'))")
echo "=== [T30 ${LABEL}] out=${OUT_DIR} mode=${MODE} ts_src=${TS_SRC} arg4=${ARG4} arg5=${ARG5} arg6=${ARG6} replay=${SAVE_REPLAY} ==="

# Strict preflight: READ-ONLY check (NEVER kills unrelated user sessions!)
STALE=$(ps -eo pid,cmd | grep -E "rviz2|robot_state_publisher|parameter_bridge|ros2_control_node|ackermann_twist|fuser_node|trn_node|dem_builder_node|terramechanic_odometry|imu_filter_madgwick|controller_server|behavior_server|velocity_smoother|sblp_goal_generator|task30_fullstack_recorder" | grep -v grep || true)
if [ -n "${STALE}" ]; then
  echo "FATAL: pre-existing processes detected (refusing global kill):" >&2
  echo "${STALE}" >&2
  exit 1
fi
DUPS=$(timeout 6 ros2 node list --no-daemon 2>/dev/null | grep '^/' | sort | uniq -cd || true)
if [ -n "${DUPS}" ]; then
  echo "FATAL: duplicate ROS node names detected:" >&2
  echo "${DUPS}" >&2
  exit 1
fi

timeout 6 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/pre_world_stats.txt"
gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/pre_remove.txt" 2>&1 || true
sleep 0.8

OWNED_FILE="${OUT_DIR}/owned_procs.jsonl"
: > "${OWNED_FILE}"
record_owned() {
  local NAME="$1"
  local PID="$2"
  local ST
  ST=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from eval_helpers import read_proc_start_ticks; print(read_proc_start_ticks(${PID}) or '')")
  local PGID
  PGID=$(ps -o pgid= -p "${PID}" 2>/dev/null | tr -d ' ' || echo "")
  local SID
  SID=$(ps -o sid= -p "${PID}" 2>/dev/null | tr -d ' ' || echo "")
  printf '{"name":"%s","pid":%s,"pgid":"%s","sid":"%s","start_ticks":"%s"}\n' "${NAME}" "${PID}" "${PGID}" "${SID}" "${ST}" >> "${OWNED_FILE}"
}

stop_owned() {
  local NAME="$1"
  local PID="$2"
  if [ -z "${PID}" ]; then return 0; fi
  local EXP_ST
  EXP_ST=$(grep "\"name\":\"${NAME}\"" "${OWNED_FILE}" | tail -n 1 | python3 -c "import json,sys; l=sys.stdin.read().strip(); print(json.loads(l)['start_ticks'] if l else '')" || true)
  local CUR_ST
  CUR_ST=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from eval_helpers import read_proc_start_ticks; print(read_proc_start_ticks(${PID}) or '')")
  if [ -z "${EXP_ST}" ] || [ "${EXP_ST}" != "${CUR_ST}" ]; then
    return 0
  fi
  kill -INT -- -"${PID}" 2>/dev/null || true
  for _ in $(seq 1 24); do
    ps -g "${PID}" -o pid= 2>/dev/null | grep -q . || break
    sleep 0.25
  done
  if ps -g "${PID}" -o pid= 2>/dev/null | grep -q .; then
    CUR_ST=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from eval_helpers import read_proc_start_ticks; print(read_proc_start_ticks(${PID}) or '')")
    if [ "${EXP_ST}" = "${CUR_ST}" ]; then
      kill -TERM -- -"${PID}" 2>/dev/null || true
    fi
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
  gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/post_remove.txt" 2>&1 || true
  sleep 0.8
  timeout 6 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/post_world_stats.txt" 2>&1 || true
}
trap cleanup EXIT

setsid ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha launch_rviz:=false > "${OUT_DIR}/01_robot.log" 2>&1 &
ROBOT_PID=$!; record_owned robot "${ROBOT_PID}"
for _ in $(seq 1 40); do
  timeout 3 ros2 topic echo /joint_states --once >/dev/null 2>&1 && timeout 3 ros2 topic echo /imu --once >/dev/null 2>&1 && timeout 3 ros2 topic echo /scan/points --once >/dev/null 2>&1 && break
  sleep 1.0
done

REPLAY_FLAG="false"
if [ "${SAVE_REPLAY}" = "yes" ]; then REPLAY_FLAG="true"; fi
setsid ros2 launch ugv_localization terramechanic_localization.launch.py \
  bot_name:=alpha use_sim_time:=true localization_profile:=task24 \
  timestamp_source:="${TS_SRC}" \
  enable_timing_diagnostics:=true \
  enable_replay_capture:="${REPLAY_FLAG}" \
  publish_diagnostics:=true enable_provenance_diagnostics:=true \
  launch_visualizer:=false \
  > "${OUT_DIR}/02_loc.log" 2>&1 &
LOC_PID=$!; record_owned loc "${LOC_PID}"
for _ in $(seq 1 40); do
  timeout 3 ros2 topic echo /odometry/filtered --once >/dev/null 2>&1 && timeout 3 ros2 topic echo /terramechanic_odom --once >/dev/null 2>&1 && break
  sleep 1.0
done
sleep 2.0

setsid ros2 launch bot_navigation nav2_trn.launch.py use_sim_time:=true > "${OUT_DIR}/03_nav2.log" 2>&1 &
NAV_PID=$!; record_owned nav "${NAV_PID}"
for _ in $(seq 1 35); do
  timeout 3 ros2 action list 2>/dev/null | grep -q "/navigate_to_pose" && break
  sleep 1.0
done
sleep 2.5

# Capture & verify active runtime parameter dumps + publisher GIDs (un-deduplicated!)
timeout 6 ros2 node list --no-daemon > "${OUT_DIR}/active_ros_nodes.txt" 2>&1 || true
if timeout 6 ros2 node list --no-daemon 2>/dev/null | grep '^/' | sort | uniq -cd | grep -q .; then
  echo "FATAL: duplicate ROS nodes after launch!" >&2
  exit 1
fi
for t in /clock /joint_states /terramechanic_odom /odometry/filtered /cmd_vel /tf /tf_static; do
  echo "=== ${t} ==="
  timeout 5 ros2 topic info -v "${t}" --no-daemon 2>&1 | grep -E "Publisher count:|Subscription count:|Node name:|GID:" || true
done > "${OUT_DIR}/active_topic_gids.txt"

for pair in \
  "terramechanic_odometry_node:runtime_params_terramechanic.yaml" \
  "local_dem_builder:runtime_params_dem.yaml" \
  "factor_graph_fuser:runtime_params_fuser.yaml" \
  "trn_slam_node:runtime_params_trn.yaml" \
  "imu_filter_madgwick_node:runtime_params_madgwick.yaml" \
  "controller_server:runtime_params_controller.yaml"; do
  N="${pair%%:*}"; F="${pair##*:}"
  timeout 6 ros2 param dump "/${N}" > "${OUT_DIR}/${F}" 2>&1 || true
  python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from eval_helpers import validate_param_dump_yaml; ok,msg=validate_param_dump_yaml(open('${OUT_DIR}/${F}').read()); assert ok, '${N} dump invalid: '+msg"
done

# Start read-only full-stack recorder
REC_ARG=""
if [ "${SAVE_REPLAY}" = "yes" ]; then REC_ARG="--save-prod-diag"; fi
# shellcheck disable=SC2086
setsid python3 tools/sim_test_supervisor/task30_fullstack_recorder.py --out-dir "${OUT_DIR}" ${REC_ARG} > "${OUT_DIR}/05_rec.log" 2>&1 &
REC_PID=$!; record_owned rec "${REC_PID}"
sleep 1.0

if [ "${MODE}" = "goals" ]; then
  EXTRA=""
  if [ -n "${ARG6}" ]; then EXTRA="--cancel-after-s ${ARG6}"; fi
  # shellcheck disable=SC2086
  python3 tools/sim_test_supervisor/nav_supervisor.py \
    --mode goals --session-id "T30_${LABEL}" --goals "${ARG4}" --goal-timeout-s "${ARG5}" ${EXTRA} \
    --out-dir "${OUT_DIR}"
elif [ "${MODE}" = "obstacle" ]; then
  python3 tools/sim_test_supervisor/task27_obstacle_with_contact.py \
    --case "${ARG4}" --timeout-s "${ARG5}" --out-dir "${OUT_DIR}"
else
  MAX_WPS="${ARG6:-0}"
  setsid ros2 run sblp_planner sblp_goal_generator --ros-args \
    --params-file install/sblp_planner/share/sblp_planner/config/sblp_params.yaml \
    -p use_sim_time:=true -p seed:="${ARG4}" -p session_id:="T30_${LABEL}" \
    -p use_terrain_gating:=true \
    -p terrain_costmap_path:=install/bot_navigation/share/bot_navigation/maps/continuous_planner_map.pgm \
    -p terrain_cost_threshold:=0.8 -p terrain_origin_x:=-450.0 -p terrain_origin_y:=-150.0 -p terrain_resolution:=1.0 \
    > "${OUT_DIR}/04_sblp.log" 2>&1 &
  SBLP_PID=$!; record_owned sblp "${SBLP_PID}"
  python3 tools/sim_test_supervisor/nav_supervisor.py \
    --mode sblp_observe --session-id "T30_${LABEL}" --duration-s "${ARG5}" --max-waypoints "${MAX_WPS}" \
    --out-dir "${OUT_DIR}"
fi

echo "=== [T30 ${LABEL}] DONE ==="
