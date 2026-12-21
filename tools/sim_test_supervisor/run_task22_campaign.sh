#!/usr/bin/env bash
# Task 22 controlled Gazebo campaign helper — single alpha at a time,
# repository-relative paths only, forwards every P1/P6 launch flag explicitly,
# preserves persistent headless thar_desert world, enforces clean despawn & health check.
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
PROFILE="$2"
ENABLE_TRN="${3:-true}"
GRAVITY_COMP="${4:-true}"
ACCUM_MAHAL="${5:-true}"
USE_LOCAL_ELEV="${6:-false}"
HGATE_POST="${7:-false}"
HMIN="${8:--0.5}"
HMAX="${9:-1.5}"
ROLL_DIST="${10:-50.0}"
EXTRA_RUNNER_ARGS="${11:-}"

OUT_DIR="docs/validation/task22_dem_geometry_and_matching/runs/${RUN_NAME}"
mkdir -p "${OUT_DIR}"

echo "=== [${RUN_NAME}] profile=${PROFILE} trn=${ENABLE_TRN} gc=${GRAVITY_COMP} am=${ACCUM_MAHAL} zloc=${USE_LOCAL_ELEV} hpost=${HGATE_POST} h=[${HMIN},${HMAX}] d=${ROLL_DIST}m ==="

# 0. Verify zero stale experiment processes (never touch thar_desert world!)
STALE=$(ps -eo pid,cmd | grep -E "parameter_bridge|ros2_control_node|ackermann_twist|fuser_node|trn_node|dem_builder_node|terramechanic_odometry|imu_filter_madgwick" | grep -v grep || true)
if [ -n "${STALE}" ]; then
  echo "FATAL: stale robot/localization processes detected before launch:" >&2
  echo "${STALE}" >&2
  exit 1
fi

timeout 8 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/pre_world_stats.txt"
gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
  --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/pre_remove.txt" 2>&1 || true
sleep 1.0

ROBOT_PID=""
LOC_PID=""
cleanup() {
  set +e
  if [ -n "${LOC_PID}" ]; then
    kill -INT -- -"${LOC_PID}" 2>/dev/null || true
    for _ in $(seq 1 20); do ps -g "${LOC_PID}" -o pid= | grep -q . || break; sleep 0.25; done
    ps -g "${LOC_PID}" -o pid= | grep -q . && kill -TERM -- -"${LOC_PID}" 2>/dev/null || true
  fi
  if [ -n "${ROBOT_PID}" ]; then
    kill -INT -- -"${ROBOT_PID}" 2>/dev/null || true
    for _ in $(seq 1 20); do ps -g "${ROBOT_PID}" -o pid= | grep -q . || break; sleep 0.25; done
    ps -g "${ROBOT_PID}" -o pid= | grep -q . && kill -TERM -- -"${ROBOT_PID}" 2>/dev/null || true
  fi
  gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
    --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/post_remove.txt" 2>&1 || true
  sleep 1.0
  timeout 8 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/post_world_stats.txt" 2>&1 || true
}
trap cleanup EXIT

setsid ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha \
  > "${OUT_DIR}/01_robot.log" 2>&1 &
ROBOT_PID=$!

for i in $(seq 1 40); do
  if timeout 3 ros2 topic echo /joint_states --once > /dev/null 2>&1 && \
     timeout 3 ros2 topic echo /imu --once > /dev/null 2>&1 && \
     timeout 3 ros2 topic echo /scan/points --once > /dev/null 2>&1; then
    echo "  alpha spawned & sensors ready (${i})"
    break
  fi
  if [ "${i}" = "40" ]; then
    echo "FATAL: alpha sensors failed to publish!" >&2
    exit 1
  fi
  sleep 1.0
done

setsid ros2 launch ugv_localization terramechanic_localization.launch.py \
  bot_name:=alpha use_sim_time:=true \
  publish_diagnostics:=true \
  enable_trn_factors:="${ENABLE_TRN}" \
  gravity_compensate_slip:="${GRAVITY_COMP}" \
  accumulate_mahal_dist_across_local_kfs:="${ACCUM_MAHAL}" \
  use_local_elevation_tracking:="${USE_LOCAL_ELEV}" \
  height_gate_after_gravity:="${HGATE_POST}" \
  ground_height_min:="${HMIN}" \
  ground_height_max:="${HMAX}" \
  rolling_submap_distance:="${ROLL_DIST}" \
  enable_provenance_diagnostics:=true \
  launch_visualizer:=false \
  > "${OUT_DIR}/02_loc.log" 2>&1 &
LOC_PID=$!

for i in $(seq 1 40); do
  if timeout 3 ros2 topic echo /odometry/filtered --once > /dev/null 2>&1 && \
     timeout 3 ros2 topic echo /terramechanic_odom --once > /dev/null 2>&1; then
    echo "  localization active & /terramechanic_odom publishing (${i})"
    break
  fi
  if [ "${i}" = "40" ]; then
    echo "FATAL: localization or /terramechanic_odom failed to publish!" >&2
    exit 1
  fi
  sleep 1.0
done
sleep 2.0

timeout 5 ros2 param dump /factor_graph_fuser > "${OUT_DIR}/runtime_params_fuser.yaml" 2>&1 || true
timeout 5 ros2 param dump /trn_slam_node > "${OUT_DIR}/runtime_params_trn.yaml" 2>&1 || true
timeout 5 ros2 param dump /local_dem_builder > "${OUT_DIR}/runtime_params_dem.yaml" 2>&1 || true

FUSER_PID=$(pgrep -n -f "ugv_estimation/fuser_node" || true)
TRN_PID=$(pgrep -n -f "ugv_trn/trn_node" || true)
DEM_PID=$(pgrep -n -f "ugv_local_dem/dem_builder_node" || true)
TERRA_PID=$(pgrep -n -f "terramechanic_odometry" || true)
MAD_PID=$(pgrep -n -f "imu_filter_madgwick_node" || true)
PID_MAP="fuser=${FUSER_PID},trn=${TRN_PID},dem=${DEM_PID},terramech=${TERRA_PID},madgwick=${MAD_PID}"
echo "  PID_MAP=${PID_MAP}"

# Record effective CLI config into run directory
cat > "${OUT_DIR}/launch_config.json" <<JSON
{
  "run_name": "${RUN_NAME}",
  "profile": "${PROFILE}",
  "enable_trn_factors": ${ENABLE_TRN},
  "gravity_compensate_slip": ${GRAVITY_COMP},
  "accumulate_mahal_dist_across_local_kfs": ${ACCUM_MAHAL},
  "use_local_elevation_tracking": ${USE_LOCAL_ELEV},
  "height_gate_after_gravity": ${HGATE_POST},
  "ground_height_min": ${HMIN},
  "ground_height_max": ${HMAX},
  "rolling_submap_distance": ${ROLL_DIST}
}
JSON

# shellcheck disable=SC2086
python3 tools/sim_test_supervisor/task17_runner.py \
  --profile "${PROFILE}" \
  --out-dir "${OUT_DIR}" \
  --pid-map "${PID_MAP}" \
  --record-fuser-stream \
  ${EXTRA_RUNNER_ARGS} \
  > "${OUT_DIR}/runner_stdout.json"

echo "=== [${RUN_NAME}] DONE ==="
python3 -c '
import json
d = json.load(open("'"${OUT_DIR}"'/run_summary.json"))
ws = d.get("wheel_stop") or {}
print("  term:", d["termination_reason"], "sim_s:", d["actual_sim_s"],
      "stop:", ws.get("status"), "wheel:", ws.get("wheel_status"), "chassis:", ws.get("chassis_status"),
      "resid:", ws.get("final_residual_wheel_vel_rad_s"), "bad:", d["integrity"]["bad_counts"])
'
