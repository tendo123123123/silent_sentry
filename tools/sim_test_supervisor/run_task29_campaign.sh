#!/usr/bin/env bash
# Task 29 clean campaign runner: enforces launch_rviz:=false, launch_visualizer:=false,
# zero stale processes (incl. rviz2 & robot_state_publisher), zero duplicate ROS node
# names, validated parameter dumps for TRUE active node names, and guaranteed cleanup.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

set +u
source /opt/ros/jazzy/setup.bash
source install/setup.bash
set -u
export ROS_DOMAIN_ID=0

OUT_ROOT="docs/validation/task29_sensor_timestamp_validation"
mkdir -p "${OUT_ROOT}/live_runs"

preflight_clean() {
  local STALE
  STALE=$(ps -eo pid,cmd | grep -E "rviz2|robot_state_publisher|parameter_bridge|ros2_control_node|ackermann_twist|fuser_node|trn_node|dem_builder_node|terramechanic_odometry|imu_filter_madgwick|controller_server|behavior_server|velocity_smoother|sblp_goal_generator" | grep -v grep || true)
  if [ -n "${STALE}" ]; then
    echo "FATAL: stale processes present before run:" >&2
    echo "${STALE}" >&2
    exit 1
  fi
  local DUPS
  DUPS=$(timeout 6 ros2 node list --no-daemon 2>/dev/null | grep '^/' | sort | uniq -cd || true)
  if [ -n "${DUPS}" ]; then
    echo "FATAL: duplicate ROS node names present:" >&2
    echo "${DUPS}" >&2
    exit 1
  fi
  gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 2000 --req 'name: "alpha" type: MODEL' >/dev/null 2>&1 || true
  sleep 0.8
}

run_one() {
  local LABEL="$1"
  local TS_SRC="$2"
  local DIAG="$3"
  local SCALE="$4"
  local SAVE_REPLAY="$5"
  local N_RVIZ="$6"
  local OUT="${OUT_ROOT}/live_runs/${LABEL}"
  rm -rf "${OUT}"; mkdir -p "${OUT}"

  echo "=== [T29 ${LABEL}] ts_src=${TS_SRC} diag=${DIAG} scale=${SCALE} rviz=${N_RVIZ} ==="
  preflight_clean

  local RPID="" LPID="" RV1="" RV2=""
  cleanup_one() {
    set +e
    for P in "${RV2}" "${RV1}" "${LPID}" "${RPID}"; do
      if [ -n "${P}" ]; then
        kill -INT -- -"${P}" 2>/dev/null || true
        for _ in $(seq 1 20); do ps -g "${P}" -o pid= | grep -q . || break; sleep 0.25; done
        ps -g "${P}" -o pid= | grep -q . && kill -TERM -- -"${P}" 2>/dev/null || true
      fi
    done
    # Belt-and-suspenders: clean any child rviz2 / robot_state_publisher spawned inside this run
    sleep 0.5
    local LEFTOVER
    LEFTOVER=$(ps -eo pid,cmd | grep -E "rviz2|robot_state_publisher|parameter_bridge|ros2_control_node|ackermann_twist|terramechanic_odometry|imu_filter_madgwick|dem_builder_node|fuser_node|trn_node" | grep -v grep | awk '{print $1}' || true)
    for lp in ${LEFTOVER}; do kill -TERM "${lp}" 2>/dev/null || true; done
    gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT}/post_remove.txt" 2>&1 || true
    sleep 1.0
    timeout 4 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT}/post_world_stats.txt" 2>&1 || true
  }
  trap cleanup_one RETURN

  setsid ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha launch_rviz:=false > "${OUT}/01_robot.log" 2>&1 &
  RPID=$!
  for _ in $(seq 1 40); do
    timeout 3 ros2 topic echo /joint_states --once >/dev/null 2>&1 && timeout 3 ros2 topic echo /imu --once >/dev/null 2>&1 && break
    sleep 1.0
  done

  setsid ros2 launch ugv_localization terramechanic_localization.launch.py \
    bot_name:=alpha use_sim_time:=true localization_profile:=task24 \
    timestamp_source:="${TS_SRC}" \
    enable_timing_diagnostics:="${DIAG}" \
    publish_diagnostics:=true enable_provenance_diagnostics:=true \
    launch_visualizer:=false \
    > "${OUT}/02_loc.log" 2>&1 &
  LPID=$!
  for _ in $(seq 1 40); do
    timeout 3 ros2 topic echo /odometry/filtered --once >/dev/null 2>&1 && timeout 3 ros2 topic echo /terramechanic_odom --once >/dev/null 2>&1 && break
    sleep 1.0
  done
  sleep 2.0

  # Optional controlled RViz subscriber load (Addendum #11)
  if [ "${N_RVIZ}" -ge 1 ]; then
    setsid xvfb-run -a ros2 run rviz2 rviz2 -d install/bot_description/share/bot_description/config/gz.rviz --ros-args -p use_sim_time:=true > "${OUT}/rviz1.log" 2>&1 &
    RV1=$!
    sleep 3.0
  fi
  if [ "${N_RVIZ}" -ge 2 ]; then
    setsid xvfb-run -a ros2 run rviz2 rviz2 -d install/bot_description/share/bot_description/config/gz.rviz --ros-args -p use_sim_time:=true > "${OUT}/rviz2.log" 2>&1 &
    RV2=$!
    sleep 3.0
  fi

  # Capture un-deduplicated node list + publisher GIDs
  timeout 6 ros2 node list --no-daemon > "${OUT}/active_ros_nodes.txt" 2>&1 || true
  for t in /joint_states /terramechanic_odom /odometry/filtered /tf /tf_static; do
    echo "=== ${t} ==="
    timeout 5 ros2 topic info -v "${t}" --no-daemon 2>&1 | grep -E "Publisher count:|Subscription count:|Node name:|GID:" || true
  done > "${OUT}/active_topic_gids.txt"

  # Capture & validate ALL 5 real active node parameter dumps (P6!)
  if [ "${LABEL}" = "clean_0rviz_header" ]; then
    for pair in \
      "terramechanic_odometry_node:runtime_params_terramechanic.yaml" \
      "local_dem_builder:runtime_params_dem.yaml" \
      "factor_graph_fuser:runtime_params_fuser.yaml" \
      "trn_slam_node:runtime_params_trn.yaml" \
      "imu_filter_madgwick_node:runtime_params_madgwick.yaml"; do
      NODE="${pair%%:*}"
      FILE="${pair##*:}"
      timeout 6 ros2 param dump "/${NODE}" > "${OUT}/${FILE}" 2>&1 || true
      grep -v '^\[WARN\]' "${OUT}/${FILE}" | sed "s|${REPO_ROOT}|<WORKSPACE>|g" > "${OUT_ROOT}/${FILE}"
      python3 -c "import sys; sys.path.insert(0,'tools/sim_test_supervisor'); from eval_helpers import validate_param_dump_yaml; ok,msg=validate_param_dump_yaml(open('${OUT_ROOT}/${FILE}').read()); print('PARAM_CHECK ${NODE}:', ok, msg); assert ok, '${NODE} dump failed: '+msg"
    done
  fi

  EXTRA_ARG=""
  if [ "${SAVE_REPLAY}" = "yes" ]; then EXTRA_ARG="--save-replay-inputs"; fi
  # shellcheck disable=SC2086
  python3 tools/sim_test_supervisor/task29_clean_probe.py \
    --out-dir "${OUT}" --label "${LABEL}" --duration-scale "${SCALE}" ${EXTRA_ARG}
  echo "=== [T29 ${LABEL}] DONE ==="
}

run_one clean_0rviz_header header_stamp true 1.0 yes 0
run_one clean_0rviz_legacy reception_clock true 1.0 no 0
run_one clean_0rviz_nodiag header_stamp false 0.3 no 0
run_one rviz_1_sub header_stamp true 0.5 no 1
run_one rviz_2_sub header_stamp true 0.5 no 2

echo "=== TASK 29 CLEAN CAMPAIGN COMPLETE ==="
