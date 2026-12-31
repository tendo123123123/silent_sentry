#!/usr/bin/env bash
# Task 27 P4 frozen-baseline full-lifecycle campaign launcher.
# Writes EXCLUSIVELY to docs/validation/task27_navigation_measurement_integrity/runs/
# (NEVER touches historical Task 25 raw directories!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

set +u
source /opt/ros/jazzy/setup.bash
source install/setup.bash
set -u

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
RUN_NAME="$1"
MODE="$2"           # goals | sblp_observe
LOC_PROFILE="${3:-task24}"
ARG4="${4:-6,6}"
ARG5="${5:-70}"
ARG6="${6:-}"

OUT_DIR="docs/validation/task27_navigation_measurement_integrity/runs/${RUN_NAME}"
mkdir -p "${OUT_DIR}"

echo "=== [T27 ${RUN_NAME}] mode=${MODE} loc=${LOC_PROFILE} arg4=${ARG4} arg5=${ARG5} arg6=${ARG6} ==="

STALE=$(ps -eo pid,cmd | grep -E "rviz2|robot_state_publisher|parameter_bridge|ros2_control_node|ackermann_twist|fuser_node|trn_node|dem_builder_node|terramechanic_odometry|imu_filter_madgwick|controller_server|behavior_server|velocity_smoother|sblp_goal_generator" | grep -v grep || true)
if [ -n "${STALE}" ]; then
  echo "FATAL: stale processes detected:" >&2
  echo "${STALE}" >&2
  exit 1
fi
DUP_NODES=$(timeout 6 ros2 node list --no-daemon 2>/dev/null | grep '^/' | sort | uniq -cd || true)
if [ -n "${DUP_NODES}" ]; then
  echo "FATAL: duplicate ROS node names detected:" >&2
  echo "${DUP_NODES}" >&2
  exit 1
fi

timeout 8 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/pre_world_stats.txt"
gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
  --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/pre_remove.txt" 2>&1 || true
sleep 1.0

ROBOT_PID=""; LOC_PID=""; NAV_PID=""; SBLP_PID=""
cleanup() {
  set +e
  for P in "${SBLP_PID}" "${NAV_PID}" "${LOC_PID}" "${ROBOT_PID}"; do
    if [ -n "${P}" ]; then
      kill -INT -- -"${P}" 2>/dev/null || true
      for _ in $(seq 1 20); do ps -g "${P}" -o pid= | grep -q . || break; sleep 0.25; done
      ps -g "${P}" -o pid= | grep -q . && kill -TERM -- -"${P}" 2>/dev/null || true
    fi
  done
  gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
    --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/post_remove.txt" 2>&1 || true
  sleep 1.0
  timeout 8 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/post_world_stats.txt" 2>&1 || true
}
trap cleanup EXIT

setsid ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha launch_rviz:=false \
  > "${OUT_DIR}/01_robot.log" 2>&1 &
ROBOT_PID=$!
for i in $(seq 1 40); do
  if timeout 3 ros2 topic echo /joint_states --once >/dev/null 2>&1 && \
     timeout 3 ros2 topic echo /imu --once >/dev/null 2>&1 && \
     timeout 3 ros2 topic echo /scan/points --once >/dev/null 2>&1; then break; fi
  sleep 1.0
done

setsid ros2 launch ugv_localization terramechanic_localization.launch.py \
  bot_name:=alpha use_sim_time:=true \
  localization_profile:="${LOC_PROFILE}" \
  publish_diagnostics:=true \
  enable_provenance_diagnostics:=true \
  launch_visualizer:=false \
  > "${OUT_DIR}/02_loc.log" 2>&1 &
LOC_PID=$!
for i in $(seq 1 40); do
  if timeout 3 ros2 topic echo /odometry/filtered --once >/dev/null 2>&1 && \
     timeout 3 ros2 topic echo /terramechanic_odom --once >/dev/null 2>&1; then break; fi
  sleep 1.0
done
sleep 2.0

setsid ros2 launch bot_navigation nav2_trn.launch.py use_sim_time:=true \
  > "${OUT_DIR}/03_nav2.log" 2>&1 &
NAV_PID=$!
for i in $(seq 1 35); do
  if timeout 3 ros2 action list 2>/dev/null | grep -q "/navigate_to_pose"; then break; fi
  sleep 1.0
done
sleep 3.0

timeout 5 ros2 param dump /controller_server > "${OUT_DIR}/runtime_params_controller.yaml" 2>&1 || true

if [ "${MODE}" = "goals" ]; then
  EXTRA=""
  if [ -n "${ARG6}" ]; then EXTRA="--cancel-after-s ${ARG6}"; fi
  # shellcheck disable=SC2086
  python3 tools/sim_test_supervisor/nav_supervisor.py \
    --mode goals --session-id "T27_${RUN_NAME}" --goals "${ARG4}" --goal-timeout-s "${ARG5}" ${EXTRA} \
    --out-dir "${OUT_DIR}"
else
  MAX_WPS="${ARG6:-0}"
  setsid ros2 run sblp_planner sblp_goal_generator --ros-args \
    --params-file install/sblp_planner/share/sblp_planner/config/sblp_params.yaml \
    -p use_sim_time:=true \
    -p seed:="${ARG4}" \
    -p session_id:="T27_${RUN_NAME}" \
    -p use_terrain_gating:=true \
    -p terrain_costmap_path:=install/bot_navigation/share/bot_navigation/maps/continuous_planner_map.pgm \
    -p terrain_cost_threshold:=0.8 \
    -p terrain_origin_x:=-450.0 \
    -p terrain_origin_y:=-150.0 \
    -p terrain_resolution:=1.0 \
    > "${OUT_DIR}/04_sblp.log" 2>&1 &
  SBLP_PID=$!
  python3 tools/sim_test_supervisor/nav_supervisor.py \
    --mode sblp_observe --session-id "T27_${RUN_NAME}" --duration-s "${ARG5}" --max-waypoints "${MAX_WPS}" \
    --out-dir "${OUT_DIR}"
fi
echo "=== [T27 ${RUN_NAME}] DONE ==="
