#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <profile> <out_dir> [extra task17_runner args...]" >&2
  exit 2
fi

PROFILE="$1"
OUT_DIR="$2"
shift 2
EXTRA_ARGS=("$@")

WORKSPACE="/home/sailesh/silent_sentry"
cd "$WORKSPACE"
set +u
source /opt/ros/jazzy/setup.bash
source install/setup.bash
set -u

mkdir -p "$OUT_DIR"

ROBOT_PID=""
LOC_PID=""

cleanup() {
  local rc=$?
  set +e
  if [[ -n "$LOC_PID" ]] && kill -0 "$LOC_PID" 2>/dev/null; then
    kill -INT -- "-$LOC_PID" 2>/dev/null || kill -INT "$LOC_PID" 2>/dev/null
    for _ in $(seq 1 25); do
      kill -0 "$LOC_PID" 2>/dev/null || break
      sleep 0.2
    done
    kill -TERM -- "-$LOC_PID" 2>/dev/null || true
    wait "$LOC_PID" 2>/dev/null || true
  fi
  if [[ -n "$ROBOT_PID" ]] && kill -0 "$ROBOT_PID" 2>/dev/null; then
    kill -INT -- "-$ROBOT_PID" 2>/dev/null || kill -INT "$ROBOT_PID" 2>/dev/null
    for _ in $(seq 1 25); do
      kill -0 "$ROBOT_PID" 2>/dev/null || break
      sleep 0.2
    done
    kill -TERM -- "-$ROBOT_PID" 2>/dev/null || true
    wait "$ROBOT_PID" 2>/dev/null || true
  fi
  gz service -s /world/thar_desert/remove \
    --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 5000 \
    --req 'name: "alpha" type: MODEL' > "$OUT_DIR/post_remove.txt" 2>&1 || true
  timeout 5 gz topic -e -t /world/thar_desert/stats -n 1 > "$OUT_DIR/post_world_stats.txt" 2>&1 || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "[$(date -Is)] Checking world stats before spawning alpha..."
timeout 5 gz topic -e -t /world/thar_desert/stats -n 1 > "$OUT_DIR/pre_world_stats.txt"

# Ensure no leftover alpha
gz service -s /world/thar_desert/remove \
  --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 3000 \
  --req 'name: "alpha" type: MODEL' > "$OUT_DIR/pre_remove.txt" 2>&1 || true
sleep 1

echo "[$(date -Is)] Spawning alpha..."
setsid ros2 launch fleet_bringup robot_only.launch.xml bot_name:=alpha > "$OUT_DIR/01_robot.log" 2>&1 &
ROBOT_PID=$!

# Wait for joint_states & ground_truth
for i in $(seq 1 40); do
  if timeout 2 ros2 topic echo --once /joint_states >/dev/null 2>&1 && \
     timeout 2 ros2 topic echo --once /ground_truth/pose >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

ENABLE_TRN_FACTORS="${ENABLE_TRN_FACTORS:-true}"
echo "[$(date -Is)] Starting localization (publish_diagnostics:=true, enable_trn_factors:=$ENABLE_TRN_FACTORS)..."
setsid ros2 launch ugv_localization terramechanic_localization.launch.py \
  bot_name:=alpha use_sim_time:=true publish_diagnostics:=true enable_trn_factors:="$ENABLE_TRN_FACTORS" > "$OUT_DIR/02_loc.log" 2>&1 &
LOC_PID=$!

# Wait for filtered odom and active lifecycle nodes
for i in $(seq 1 45); do
  if timeout 2 ros2 topic echo --once /odometry/filtered >/dev/null 2>&1; then
    ST_F=$(timeout 2 ros2 lifecycle get /factor_graph_fuser 2>/dev/null || true)
    ST_T=$(timeout 2 ros2 lifecycle get /trn_slam_node 2>/dev/null || true)
    ST_D=$(timeout 2 ros2 lifecycle get /local_dem_builder 2>/dev/null || true)
    if [[ "$ST_F" == *"active"* && "$ST_T" == *"active"* && "$ST_D" == *"active"* ]]; then
      echo "[$(date -Is)] All 3 lifecycle nodes active!"
      break
    fi
  fi
  sleep 1
done

# Collect runtime parameters for reproducibility
if [[ ! -f "$OUT_DIR/runtime_params_trn.yaml" ]]; then
  timeout 5 ros2 param dump /trn_slam_node > "$OUT_DIR/runtime_params_trn.yaml" 2>&1 || true
  timeout 5 ros2 param dump /factor_graph_fuser > "$OUT_DIR/runtime_params_fuser.yaml" 2>&1 || true
  timeout 5 ros2 param dump /local_dem_builder > "$OUT_DIR/runtime_params_dem.yaml" 2>&1 || true
fi

# Collect exact PIDs from process group of LOC_PID
PID_MAP=""
for pair in \
  "fuser_node:fuser_node" \
  "trn_node:trn_node" \
  "dem_builder_node:dem_builder_node" \
  "terramechanic_odometry:terramechanic_odometry" \
  "imu_filter_madgwick:imu_filter_madgwick_node" \
  "odom_visualizer:odom_visualizer"; do
  name="${pair%%:*}"
  pat="${pair##*:}"
  pid=$(pgrep -g "$LOC_PID" -f "$pat" | head -n 1 || true)
  if [[ -n "$pid" ]]; then
    PID_MAP="${PID_MAP}${PID_MAP:+,}${name}=${pid}"
  fi
done
echo "[$(date -Is)] Tracked PIDs: $PID_MAP"

echo "[$(date -Is)] Running task17_runner.py profile=$PROFILE..."
python3 "$WORKSPACE/tools/sim_test_supervisor/task17_runner.py" \
  --profile "$PROFILE" \
  --out-dir "$OUT_DIR" \
  --pid-map "$PID_MAP" \
  "${EXTRA_ARGS[@]}" | tee "$OUT_DIR/runner_stdout.json"

echo "[$(date -Is)] Run finished: $PROFILE -> $OUT_DIR"
