#!/usr/bin/env bash
# Diffusion-Gemma's compared algorithms on data-parallel B200s, one job an arm, a workload and a deployment
# (experiments/gemma/dp_arm.sbatch; user, 2026-11-21: "可以，开始做吧，记得算法我们是854，然后dws是block level": FS and
# the Length-Oracle read the 854's profiles, DWS is the block-synchronous one). Its inputs are b200_inputs.py's
# (experiments/gemma/inputs_b200/inputs.json and the schedules beside it). Run from the root of a frozen copy of the tree.
#   DP_LIST="2 4"  WORKLOADS="chat reasoning mixed"  ARMS="fcfs fs fsnm oracle dws mlfq sglang"
#   lo     after the FCFS arms: LOTABLE_DIR holds prior_table_length_<w>.json (build_lo_table.py --fcfs <the workload's
#          FCFS dirs> --out <LOTABLE_DIR>/prior_table_length_<w>.json); ARMS=lo LOTABLE_DIR=...
#   DRY=1  prints the sbatch lines; ONLY="dp2-chat-fs ..." submits those names only
#   EXCLUDE   nodes to keep the jobs off (default c0900a-s25, whose first server served 18-28% fewer on 2026-11-21;
#          empty: none)
#   MODEL=nemotron   Nemotron-Labs-Diffusion-14B (configs/flux_nemotron_b200.sh; user, 2026-11-21: "然后把nemotron的也跑了",
#          the 14B on one and two B200s): inputs experiments/gemma/inputs_b200_nemotron, DP_LIST "1 2", jobs n<g>-<w>-<arm>
# FS, FS without moves (fsnm) and the Oracle take each server's delta (the workload's), prefill and context costs.
set -euo pipefail
[[ -f experiments/gemma/dp_arm.sbatch ]] || { echo "run from the repository root" >&2; exit 1; }
MODEL="${MODEL:-gemma}"
case "$MODEL" in
    gemma)    IN=experiments/gemma/inputs_b200 JP=g DPS="2 4" ;;
    nemotron) IN=experiments/gemma/inputs_b200_nemotron JP=n DPS="1 2" ;;
    *) echo "MODEL must be gemma or nemotron" >&2; exit 1 ;;
esac
[[ -f "$IN/inputs.json" ]] || { echo "no $IN/inputs.json: run experiments/gemma/b200_inputs.py" >&2; exit 1; }
get() { python3 -c 'import json, sys; j = json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$IN/inputs.json" "$1"; }
PREFILL=$(get 'j["prefill_cost"]')
CTX=$(get 'j["context_cost"]')
res() {
    case $1 in
        1) echo "--gres=gpu:b200:1 --cpus-per-task=12 --mem=40gb" ;;
        2) echo "--gres=gpu:b200:2 --cpus-per-task=16 --mem=56gb" ;;
        4) echo "--gres=gpu:b200:4 --cpus-per-task=32 --mem=80gb" ;;
        *) echo "no resources for $1 servers" >&2; exit 1 ;;
    esac
}
for g in ${DP_LIST:-$DPS}; do
    for w in ${WORKLOADS:-chat reasoning mixed}; do
        sched="$IN/dp$g/$w"
        [[ -f "$sched/capacity.txt" ]] || { echo "no schedules $sched" >&2; continue; }
        delta=$(get "j['workloads']['$w']['delta_ms']")
        for arm in ${ARMS:-fcfs fs fsnm oracle dws mlfq sglang}; do
            name="dp$g-$w-$arm"
            [[ -n "${ONLY:-}" && " $ONLY " != *" $name "* ]] && continue
            vars=(MODEL="$MODEL" ARM="$arm" WORKLOAD="$w" SCHED="$sched")
            case "$arm" in
                fs|fsnm|oracle) vars+=(BOOSTMS="$delta" PREFILLCOST="$PREFILL" CTXCOST="$CTX") ;;
                lo) vars+=(PRIORTABLE="${LOTABLE_DIR:?set LOTABLE_DIR for ARMS=lo}/prior_table_length_$w.json")
                    [[ -f "${LOTABLE_DIR}/prior_table_length_$w.json" ]] || { echo "no LO table for $w" >&2; exit 1; } ;;
            esac
            limit="${LIMIT:-02:30:00}"                       # LIMIT, SGLIMIT: other time limits (Nemotron's one GPU)
            [[ "$arm" == sglang ]] && limit="${SGLIMIT:-05:00:00}"
            excl=(); [[ -n "${EXCLUDE-c0900a-s25}" ]] && excl=(--exclude="${EXCLUDE-c0900a-s25}")
            # shellcheck disable=SC2046
            cmd=(env "${vars[@]}" sbatch --parsable --job-name="$JP$g-$w-$arm" $(res "$g") --time="$limit"
                 "${excl[@]}" experiments/gemma/dp_arm.sbatch)
            if [[ "${DRY:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; echo; else echo -n "$name: "; "${cmd[@]}"; fi
        done
    done
done
