#!/usr/bin/env bash
# Task 21 controlled Gazebo experiment helper — single alpha at a time,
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
OUT_DIR="docs/validation/task21_slope_and_localization/runs/${RUN_NAME}"
mkdir -p "$OUT_DIR"

echo "=== [${RUN_NAME}] profile=${PROFILE} enable_trn=${ENABLE_TRN} gcomp=${GRAVITY_COMP} accum=${ACCUM_MAHAL} ==="

# 1. Verify world health
timeout 8 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/pre_world_stats.txt"
# 2. Ensure no stale alpha
gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
  --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/pre_remove.txt" 2>&1 || true
sleep 1.0

ROBOT_PID=""
LOC_PID=""
cleanup() {
  set +e
  if [ -n "$LOC_PID" ]; then
    kill -INT -- -"$LOC_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$LOC_PID" 2>/dev/null || break; sleep 0.25; done
  fi
  if [ -n "$ROBOT_PID" ]; then
    kill -INT -- -"$ROBOT_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$ROBOT_PID" 2>/dev/null || break; sleep 0.25; done
  fi
  gz service -s /world/thar_desert/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
    --timeout 3000 --req 'name: "alpha" type: MODEL' > "${OUT_DIR}/post_remove.txt" 2>&1 || true
  sleep 1.0
  timeout 8 gz topic -e -t /world/thar_desert/stats -n 1 > "${OUT_DIR}/post_world_stats.txt" 2>&1 || true
}
trap cleanup EXIT

# 3. Spawn alpha
setsid ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha \
  > "${OUT_DIR}/01_robot.log" 2>&1 &
ROBOT_PID=$!

# Wait for /joint_states & /imu
for i in $(seq 1 40); do
  if timeout 3 ros2 topic echo /joint_states --once > /dev/null 2>&1 && \
     timeout 3 ros2 topic echo /imu --once > /dev/null 2>&1; then
    echo "  alpha spawned & sensors ready (${i})"
    break
  fi
  sleep 1.0
done

# 4. Launch localization stack (headless: launch_visualizer:=false, provenance:=true, diag:=true)
setsid ros2 launch ugv_localization terramechanic_localization.launch.py \
  bot_name:=alpha use_sim_time:=true \
  publish_diagnostics:=true \
  enable_trn_factors:="${ENABLE_TRN}" \
  gravity_compensate_slip:="${GRAVITY_COMP}" \
  accumulate_mahal_dist_across_local_kfs:="${ACCUM_MAHAL}" \
  enable_provenance_diagnostics:=true \
  launch_visualizer:=false \
  > "${OUT_DIR}/02_loc.log" 2>&1 &
LOC_PID=$!

# Wait for /odometry/filtered AND /terramechanic_odom AND /elevation_map/local_dem_provenance
for i in $(seq 1 40); do
  if timeout 3 ros2 topic echo /odometry/filtered --once > /dev/null 2>&1 && \
     timeout 3 ros2 topic echo /terramechanic_odom --once > /dev/null 2>&1; then
    echo "  localization active & /terramechanic_odom publishing (${i})"
    break
  fi
  if [ "$i" = "40" ]; then
    echo "FATAL: localization or /terramechanic_odom failed to publish!" >&2
    exit 1
  fi
  sleep 1.0
done
sleep 2.0

# Dump effective runtime params & collect tracked PIDs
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

# 5. Execute supervised experiment
python3 tools/sim_test_supervisor/task17_runner.py \
  --profile "${PROFILE}" \
  --out-dir "${OUT_DIR}" \
  --pid-map "${PID_MAP}" \
  --record-fuser-stream \
  > "${OUT_DIR}/runner_stdout.json"

echo "=== [${RUN_NAME}] DONE ==="
python3 -c '
import json
d = json.load(open("'"${OUT_DIR}"'/run_summary.json"))
print("  term:", d["termination_reason"], "sim_s:", d["actual_sim_s"], "wheel_stop:", (d.get("wheel_stop") or {}).get("status"), "integ_bad:", d["integrity"]["bad_counts"], "tf_conflicts:", d["integrity"]["tf_conflicts"])
'
