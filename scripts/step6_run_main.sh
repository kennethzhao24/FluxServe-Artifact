#!/usr/bin/env bash
# The compared algorithms on a LLaDA2.x-mini model or LLaDA2.0-flash: the workloads and traces (schedules) step 5 wrote
# (runs/sched_<model>_<workload>/pois_L*cW.npy), each workload with its own capacity inputs from step 4.
# Inside the container, from the repository root:
#   bash scripts/step6_run_main.sh                                   # every workload, every trace
#   bash scripts/step6_run_main.sh --workload chat --trace 0.9       # chat at 0.9 C only
#   bash scripts/step6_run_main.sh -w chat,mixed -t pois_L0.9cW -t 1.5
# -w, --workload NAME   chat, reasoning or mixed; repeat it or give a list (default: all three)
# -t, --trace NAME      a trace of step 5, pois_L0.9cW or its load 0.9; repeat it or give a list (default: all)
# MODEL=llada20 (default), llada21 or llada22; ARMS="fcfs dws mlfq fs oracle" for more algorithms (default fcfs fs).
# FLASH=1: LLaDA2.0-flash on four GPUs with TP=4 and EP=4 (experiments/vllm/configs/flux_llada_flash.sh), <model>
# llada20-flash (step 4 and 5 run with FLASH=1); ARMS defaults to fcfs fs, FS with step 4b's profiles of
# LLaDA2.0-flash (scripts/step4b_flash_profiles.sh; PROFILE and MASKPROFILE to give others). dws, lo and the Oracle
# need tables of flash's requests that no run has built.
set -uo pipefail

usage() { sed -n '2,/^set /{/^#/s/^# \{0,1\}//p}' "$0"; exit "${1:-0}"; }
workloads=() traces=()
while (( $# )); do
    case "$1" in
        --*=*)         set -- "${1%%=*}" "${1#*=}" "${@:2}" ;;        # --trace=0.9 as --trace 0.9
        -w|--workload) (( $# >= 2 )) || usage 1; IFS=, read -ra v <<< "$2"; workloads+=("${v[@]}"); shift 2 ;;
        -t|--trace)    (( $# >= 2 )) || usage 1; IFS=, read -ra v <<< "$2"; traces+=("${v[@]}"); shift 2 ;;
        -h|--help)     usage ;;
        *) echo "unknown argument '$1'" >&2; usage 1 ;;
    esac
done
for i in "${!traces[@]}"; do                     # a load alone (0.9) names its trace (pois_L0.9cW)
    t="${traces[$i]%.npy}"; [[ "$t" =~ ^[0-9.]+$ ]] && t="pois_L${t}cW"; traces[$i]="$t"
done
MODEL="${MODEL:-llada20}" PORT="${PORT:-8001}"
if [[ "${FLASH:-0}" == 1 ]]; then
    [[ "$MODEL" == llada20 ]] || { echo "FLASH=1 serves LLaDA2.0-flash only, not MODEL=$MODEL" >&2; exit 1; }
    TAG=llada20-flash CONFIG=flux_llada_flash ARMS="${ARMS:-fcfs fs}"
else
    TAG="$MODEL" CONFIG=flux_llada ARMS="${ARMS:-fcfs fs}"
fi
WORKLOADS="${workloads[*]:-${WORKLOADS:-chat reasoning mixed}}" SCHEDULES="${traces[*]:-${SCHEDULES:-}}"

for w in $WORKLOADS; do                 # every input first: a missing one should not stop the run hours in
    [[ "$w" =~ ^(chat|reasoning|mixed)$ ]] || { echo "unknown workload '$w' (chat, reasoning or mixed)" >&2; exit 1; }
    [[ -f "runs/capacity_${TAG}_$w/inputs.json" ]] || { echo "no runs/capacity_${TAG}_$w/inputs.json (step 4)" >&2; exit 1; }
    [[ -d "runs/sched_${TAG}_$w" ]] || { echo "no runs/sched_${TAG}_$w (step 5)" >&2; exit 1; }
    for t in $SCHEDULES; do
        [[ -f "runs/sched_${TAG}_$w/$t.npy" ]] || { echo "no trace runs/sched_${TAG}_$w/$t.npy (step 5)" >&2; exit 1; }
    done
    for arm in $ARMS; do                # each arm's own inputs, by the config script's own checks (DRY=1)
        MODEL="$TAG" WORKLOAD="$w" INPUTS="runs/capacity_${TAG}_$w/inputs.json" ARM="$arm" DRY=1 \
            bash "experiments/vllm/configs/$CONFIG.sh" > /dev/null || { echo "ARM=$arm cannot run on $w" >&2; exit 1; }
    done
done
# run_arms.sh waits for /health: a server left on the port would be measured instead of the arm's own
if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
    echo "a server already answers on port $PORT: stop it first (pkill -f fluxserve)" >&2; exit 1
fi

status=0
for w in $WORKLOADS; do
    echo "##### $TAG $w: arms $ARMS, traces ${SCHEDULES:-all in runs/sched_${TAG}_$w} $(date +%T)"
    MODEL="$TAG" WORKLOAD="$w" SCHED="runs/sched_${TAG}_$w" INPUTS="runs/capacity_${TAG}_$w/inputs.json" \
        ARMS="$ARMS" SCHEDULES="$SCHEDULES" PORT="$PORT" CONFIG="$CONFIG" bash experiments/llada/run_arms.sh || status=1
done
echo "##### done $(date +%T)"
python experiments/llada/read_arms.py runs/
exit "$status"
