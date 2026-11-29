#!/usr/bin/env bash
# Step 5: each workload's Poisson arrival schedules from its capacity C (step 4's runs/capacity_<model>_<workload>/
# inputs.json), into runs/sched_<model>_<workload>/pois_L<load>cW.npy.
#   bash scripts/step5_generate_trace.sh            LLaDA2.0-mini (<model> llada20)
#   FLASH=1 bash scripts/step5_generate_trace.sh    LLaDA2.0-flash (<model> llada20-flash; step 4 run with FLASH=1)
# WORKLOADS="chat" for fewer workloads.
set -euo pipefail

TAG=llada20
[[ "${FLASH:-0}" == 1 ]] && TAG=llada20-flash
for w in ${WORKLOADS:-chat reasoning mixed}; do
    inputs="runs/capacity_${TAG}_${w}/inputs.json"
    [[ -f "$inputs" ]] || { echo "no $inputs: run step 4 for $w first" >&2; exit 1; }
    python experiments/llada/poisson_schedules.py --inputs "$inputs" --out "runs/sched_${TAG}_${w}"
done
