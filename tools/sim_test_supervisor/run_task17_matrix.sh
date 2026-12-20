#!/usr/bin/env bash
set -euo pipefail

# Run a sequential batch of Task 17 Gazebo experiments safely.
# Each run uses a fresh alpha spawn, Watchdog v3, and leaves thar_desert running.

WORKSPACE="/home/sailesh/silent_sentry"
RUN_SCRIPT="$WORKSPACE/tools/sim_test_supervisor/run_task17_run.sh"
BASE_OUT="$WORKSPACE/docs/validation/task17_trn_performance/runs"

# Usage: run_task17_matrix.sh <name:profile[:extra_flag]> ...
if [[ $# -eq 0 ]]; then
  echo "Usage: $0 <run_name:profile[:capture_dem]> ..." >&2
  exit 2
fi

for spec in "$@"; do
  IFS=':' read -r rname profile demflag <<< "$spec"
  out="$BASE_OUT/$rname"
  if [[ -f "$out/run_summary.json" ]]; then
    echo "[$(date -Is)] SKIP existing completed run: $rname"
    continue
  fi
  echo "================================================================"
  echo "[$(date -Is)] START $rname (profile=$profile)"
  echo "================================================================"
  if [[ "${demflag:-}" == "dem" ]]; then
    bash "$RUN_SCRIPT" "$profile" "$out" --capture-local-dem || echo "[WARN] $rname exited nonzero"
  else
    bash "$RUN_SCRIPT" "$profile" "$out" || echo "[WARN] $rname exited nonzero"
  fi
  sleep 2
done
echo "[$(date -Is)] Matrix complete."
