#!/usr/bin/env bash
# Task 31 P7 fail-closed, ownership-safe continuous SBLP patrol & geofence runner.
# - ZERO global ps/grep/kill! Tracks PID/PGID/SID/start_ticks in owned_procs.jsonl.
# - Readiness loops explicitly fail closed after exhaustion.
# - Saves raw parameter dumps locally (.raw.txt) AND strictly parseable clean YAML (.yaml).
# - Runs task31_recorder.py across all 19 required topics + local raw_streams/ + resources.jsonl.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

set +u
source /opt/ros/jazzy/setup.bash
source install/setup.bash
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

LABEL="$1"
MODE="$2"           # goals | sblp_observe | obstacle | geofence_fixture
ARG3="${3:-6,6}"    # goals str | seed | obstacle case | fixture id
ARG4="${4:-65}"     # goal timeout | duration_s | obs timeout | duration_s
ARG5="${5:-}"       # cancel_after_s | max_waypoints | "" | ""
GEOFENCE_CSV="${6:-}"  # optional flat polygon e.g. "[-40.0,-40.0,40.0,-40.0,40.0,40.0,-40.0,40.0]"
SAVE_REPLAY="${7:-no}"

BASE_RUNS="docs/validation/task31_continuous_patrol_and_geofence/runs"
mkdir -p "${BASE_RUNS}"
OUT_DIR=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from pathlib import Path; from eval_helpers import allocate_unique_run_dir; print(allocate_unique_run_dir(Path('${BASE_RUNS}'), '${LABEL}'))")
echo "=== [T31 ${LABEL}] out=${OUT_DIR} mode=${MODE} arg3=${ARG3} arg4=${ARG4} arg5=${ARG5} gf=${GEOFENCE_CSV} ==="

# Strict read-only preflight (NEVER kills unrelated sessions!)
STALE=$(ps -eo pid,cmd | grep -E "rviz2|robot_state_publisher|parameter_bridge|ros2_control_node|ackermann_twist|fuser_node|trn_node|dem_builder_node|terramechanic_odometry|imu_filter_madgwick|controller_server|behavior_server|velocity_smoother|sblp_goal_generator|task30_fullstack_recorder|task31_recorder" | grep -v grep || true)
if [ -n "${STALE}" ]; then
  echo "FATAL: pre-existing processes detected:" >&2
  echo "${STALE}" >&2
  exit 1
fi
DUPS=$(timeout 6 ros2 node list --no-daemon 2>/dev/null | grep '^/' | sort | uniq -cd || true)
if [ -n "${DUPS}" ]; then
  echo "FATAL: duplicate ROS node names detected:" >&2
  echo "${DUPS}" >&2
  exit 1
fi

# Verify persistent world advancing (fail closed!)
timeout 6 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/pre_world_stats.txt"
sleep 0.5
timeout 6 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/pre_world_stats_2.txt"
python3 -c "
import re, sys
t1 = re.search(r'iterations:\s*(\d+)', open('${OUT_DIR}/pre_world_stats.txt').read())
t2 = re.search(r'iterations:\s*(\d+)', open('${OUT_DIR}/pre_world_stats_2.txt').read())
assert t1 and t2 and int(t2.group(1)) > int(t1.group(1)), 'world not advancing!'
"
# Only check no stray alpha via entity list / pre-remove check — skip remove if already absent
timeout 4 gz model --list 2>/dev/null > "${OUT_DIR}/pre_models.txt" || true
if grep -qx "alpha" "${OUT_DIR}/pre_models.txt" 2>/dev/null; then
  echo "FATAL: pre-existing unrelated alpha model present in thar_desert!" >&2
  exit 1
fi

OWNED_FILE="${OUT_DIR}/owned_procs.jsonl"
: > "${OWNED_FILE}"
record_owned() {
  local NAME="$1"; local PID="$2"
  local ST; ST=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from eval_helpers import read_proc_start_ticks; print(read_proc_start_ticks(${PID}) or '')")
  local PGID; PGID=$(ps -o pgid= -p "${PID}" 2>/dev/null | tr -d ' ' || echo "")
  local SID; SID=$(ps -o sid= -p "${PID}" 2>/dev/null | tr -d ' ' || echo "")
  printf '{"name":"%s","pid":%s,"pgid":"%s","sid":"%s","start_ticks":"%s"}\n' "${NAME}" "${PID}" "${PGID}" "${SID}" "${ST}" >> "${OWNED_FILE}"
}
stop_owned() {
  local NAME="$1"; local PID="$2"
  [ -z "${PID}" ] && return 0
  local EXP_ST; EXP_ST=$(grep "\"name\":\"${NAME}\"" "${OWNED_FILE}" | tail -n 1 | python3 -c "import json,sys; l=sys.stdin.read().strip(); print(json.loads(l)['start_ticks'] if l else '')" || true)
  local CUR_ST; CUR_ST=$(python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from eval_helpers import read_proc_start_ticks; print(read_proc_start_ticks(${PID}) or '')")
  if [ -z "${EXP_ST}" ] || [ "${EXP_ST}" != "${CUR_ST}" ]; then return 0; fi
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
[ "${READY}" -eq 1 ] || { echo "FATAL: robot sensors did not become ready!" >&2; exit 1; }

REPLAY_FLAG="false"
[ "${SAVE_REPLAY}" = "yes" ] && REPLAY_FLAG="true"
setsid ros2 launch ugv_localization terramechanic_localization.launch.py \
  bot_name:=alpha use_sim_time:=true localization_profile:=task24 \
  timestamp_source:=header_stamp \
  enable_timing_diagnostics:=true \
  enable_replay_capture:="${REPLAY_FLAG}" \
  publish_diagnostics:=true enable_provenance_diagnostics:=true \
  launch_visualizer:=false \
  > "${OUT_DIR}/02_loc.log" 2>&1 &
LOC_PID=$!; record_owned loc "${LOC_PID}"
READY=0
for _ in $(seq 1 40); do
  if timeout 3 ros2 topic echo /odometry/filtered --once >/dev/null 2>&1 && timeout 3 ros2 topic echo /terramechanic_odom --once >/dev/null 2>&1; then
    READY=1; break
  fi
  sleep 1.0
done
[ "${READY}" -eq 1 ] || { echo "FATAL: localization stack did not become ready!" >&2; exit 1; }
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
[ "${READY}" -eq 1 ] || { echo "FATAL: Nav2 /navigate_to_pose action server did not become ready!" >&2; exit 1; }
sleep 2.5

# Verify zero duplicate nodes + capture GIDs + STRICT yaml.safe_load() param dumps
timeout 6 ros2 node list --no-daemon > "${OUT_DIR}/active_ros_nodes.txt" 2>&1
if grep '^/' "${OUT_DIR}/active_ros_nodes.txt" | sort | uniq -cd | grep -q .; then
  echo "FATAL: duplicate ROS nodes after launch!" >&2; exit 1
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
  timeout 6 ros2 param dump "/${N}" > "${OUT_DIR}/${F}.raw.txt" 2>&1
  python3 - "${OUT_DIR}/${F}.raw.txt" "${OUT_DIR}/${F}" "/${N}" <<'PY'
import sys, yaml
raw_p, clean_p, node_name = sys.argv[1], sys.argv[2], sys.argv[3]
lines = [l for l in open(raw_p, encoding='utf-8').read().splitlines()
         if not l.lstrip().startswith(('[WARN]', '[INFO]', '[ERROR]', '[DEBUG]'))]
txt = '\n'.join(lines).strip() + '\n'
data = yaml.safe_load(txt)
assert isinstance(data, dict) and node_name in data, f"Missing {node_name} in {raw_p}"
assert 'ros__parameters' in data[node_name] and isinstance(data[node_name]['ros__parameters'], dict)
open(clean_p, 'w', encoding='utf-8').write(txt)
PY
done

# Start 19-topic read-only recorder BEFORE any dispatch!
REC_ARG=""
[ "${SAVE_REPLAY}" = "yes" ] && REC_ARG="--save-prod-diag"
# shellcheck disable=SC2086
setsid python3 tools/sim_test_supervisor/task31_recorder.py --out-dir "${OUT_DIR}" ${REC_ARG} > "${OUT_DIR}/05_rec.log" 2>&1 &
REC_PID=$!; record_owned rec "${REC_PID}"
sleep 1.4

if [ "${MODE}" = "goals" ]; then
  EXTRA=""
  [ -n "${ARG5}" ] && EXTRA="--cancel-after-s ${ARG5}"
  # shellcheck disable=SC2086
  python3 tools/sim_test_supervisor/nav_supervisor.py \
    --mode goals --session-id "T31_${LABEL}" --goals "${ARG3}" --goal-timeout-s "${ARG4}" ${EXTRA} \
    --out-dir "${OUT_DIR}"
elif [ "${MODE}" = "obstacle" ]; then
  python3 tools/sim_test_supervisor/task27_obstacle_with_contact.py \
    --case "${ARG3}" --timeout-s "${ARG4}" --out-dir "${OUT_DIR}"
elif [ "${MODE}" = "geofence_fixture" ]; then
  GF_ARG=""
  [ -n "${GEOFENCE_CSV}" ] && GF_ARG="-p geofence_polygon:=${GEOFENCE_CSV}"
  # shellcheck disable=SC2086
  setsid ros2 run sblp_planner sblp_goal_generator --ros-args \
    --params-file install/sblp_planner/share/sblp_planner/config/sblp_params.yaml \
    -p use_sim_time:=true -p seed:=42 -p session_id:="T31_${LABEL}" \
    -p use_terrain_gating:=true \
    -p terrain_costmap_path:=install/bot_navigation/share/bot_navigation/maps/continuous_planner_map.pgm \
    -p terrain_cost_threshold:=0.8 -p terrain_origin_x:=-450.0 -p terrain_origin_y:=-150.0 -p terrain_resolution:=1.0 \
    ${GF_ARG} > "${OUT_DIR}/04_sblp.log" 2>&1 &
  SBLP_PID=$!; record_owned sblp "${SBLP_PID}"
  python3 tools/sim_test_supervisor/task31_geofence_live_fixtures.py \
    --fixture "${ARG3}" --out-dir "${OUT_DIR}"
else
  MAX_WPS="${ARG5:-0}"
  GF_ARG=""
  [ -n "${GEOFENCE_CSV}" ] && GF_ARG="-p geofence_polygon:=${GEOFENCE_CSV}"
  # shellcheck disable=SC2086
  setsid ros2 run sblp_planner sblp_goal_generator --ros-args \
    --params-file install/sblp_planner/share/sblp_planner/config/sblp_params.yaml \
    -p use_sim_time:=true -p seed:="${ARG3}" -p session_id:="T31_${LABEL}" \
    -p use_terrain_gating:=true \
    -p terrain_costmap_path:=install/bot_navigation/share/bot_navigation/maps/continuous_planner_map.pgm \
    -p terrain_cost_threshold:=0.8 -p terrain_origin_x:=-450.0 -p terrain_origin_y:=-150.0 -p terrain_resolution:=1.0 \
    ${GF_ARG} > "${OUT_DIR}/04_sblp.log" 2>&1 &
  SBLP_PID=$!; record_owned sblp "${SBLP_PID}"
  python3 tools/sim_test_supervisor/nav_supervisor.py \
    --mode sblp_observe --session-id "T31_${LABEL}" --duration-s "${ARG4}" --max-waypoints "${MAX_WPS}" \
    --out-dir "${OUT_DIR}"
fi

echo "=== [T31 ${LABEL}] DONE ==="