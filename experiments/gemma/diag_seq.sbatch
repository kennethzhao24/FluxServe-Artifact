#!/usr/bin/env bash
#SBATCH --job-name=gemma-diag-seq
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40gb
#SBATCH --time=01:30:00
#SBATCH --output=experiments/gemma/outputs/%x-%j.out
#
# Several arms one after another on the same B200, each through experiments/gemma/dp_arm.sbatch with one server and
# no moves, so that their differences are not the nodes' (two identical FS runs on two nodes differed by 11% in mean
# latency at 1.5 C: develop_doc/dev_note.md §62.6). Every arm serves the same schedules and writes its policy log.
#   RUNS="name|VAR=v VAR=v;name|..."   one run a name, with those variables on top of dp_arm.sbatch's (ARM=..., R=...)
#   WORKLOAD, SCHED, SCENS             as dp_arm.sbatch (default chat, inputs_b200/dp1/chat, pois_L1.5cW)
#   NOPLOG=1                           no policy logs (for throughput comparisons)
#   TIMING=1                           every run writes FLUX_PLAN_TIMING with FLUX_OVERHEAD_TIMING to
#                                      diag_seq_<job>/timing_<name>.jsonl (experiments/gemma/perf_read.py)
# Output: experiments/gemma/outputs/dp1_<workload>_<arm>_<job>x<name>/ and diag_seq_<job>/policy_<name>.jsonl.
set -uo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_ROOT" || exit 1
export WORKLOAD="${WORKLOAD:-chat}" SCHED="${SCHED:-experiments/gemma/inputs_b200/dp1/chat}" SCENS="${SCENS:-pois_L1.5cW}"
export MIGRATE=0
D="$REPO_ROOT/experiments/gemma/outputs/diag_seq_${SLURM_JOB_ID:-local}"
mkdir -p "$D"
IFS=';' read -r -a runs <<< "${RUNS:?set RUNS}"
for entry in "${runs[@]}"; do
    name="${entry%%|*}"
    read -r -a vars <<< "${entry#*|}"
    echo "=== run $name: ${vars[*]} $(date +%T)"
    ( for v in "${vars[@]}"; do export "${v?}"; done
      export FLUX_POLICY_LOG="$D/policy_$name.jsonl"
      [[ "${NOPLOG:-0}" == 1 ]] && unset FLUX_POLICY_LOG    # NOPLOG=1: no policy logs (they cost FS time)
      [[ "${TIMING:-0}" == 1 ]] && export FLUX_PLAN_TIMING="$D/timing_$name.jsonl" FLUX_OVERHEAD_TIMING=1
      SLURM_JOB_ID="${SLURM_JOB_ID:-local}x$name" bash experiments/gemma/dp_arm.sbatch ) > "$D/run_$name.log" 2>&1
    echo "=== run $name done ($?) $(date +%T)"
done
