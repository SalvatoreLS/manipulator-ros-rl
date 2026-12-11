#!/bin/bash
# Train SAC and the SB3 cross-check on seeds 0-2. Needs no ROS, Gazebo or Docker.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-python3}"
OUT="${OUT:-output/kinematic}"
export PYTHONPATH="src/distance_based_rl${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1

failed=0
for agent in sac sb3; do
    pids=()
    for seed in 0 1 2; do
        dir="$OUT/$agent/seed$seed"
        mkdir -p "$dir"
        if [[ "$agent" == sac ]]; then
            cmd=(-m distance_based_rl.agent.train_kinematic)
        else
            cmd=(scripts/sb3_kinematic.py)
        fi
        "$PYTHON" -W ignore "${cmd[@]}" --seed "$seed" --output-dir "$dir" "$@" > "$dir/console.log" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
done
exit "$failed"
