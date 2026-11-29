#!/usr/bin/env bash
#SBATCH --job-name=gemma-dp-arm
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=280gb
#SBATCH --time=08:00:00
#SBATCH --output=experiments/gemma/outputs/%x-%j.out
#
# One compared algorithm of Diffusion-Gemma on a data-parallel deployment of B200s: one server a GPU
# (configs/flux_gemma_b200.sh) behind experiments/vllm/dp_router.py, which places each request on the server with the
# fewest in flight; FS and the Oracle also move requests between the servers while they run (cross-GPU preemption,
# --migrate). The servers serve a cell's schedules in sequence (the main experiments' order: W2, W1, then the loads
# upward), every schedule with the same requests in the same order (online_client.py --seed 0), each request with its
# own seed (not for SGLang, which refuses it), a cap of 2,048 output tokens and no thinking.
#   MODEL      gemma (default: configs/flux_gemma_b200.sh) or nemotron (Nemotron-Labs-Diffusion-14B,
#              configs/flux_nemotron_b200.sh; SGLang with MODEL=nemotron, MAXRUN 128, MEMFRAC 0.8)
#   ARM        cap fcfs dws lo mlfq fs oracle (the model's config); fsnm: FS without moves (the moves'
#              ablation); sglang: G SGLang servers behind dp_proxy.py, the same least-in-flight placement
#              (SGLANG_DP, default experiments/gemma/sglang_b200/sglang_gemma_b200.sh; MAXRUN, default 96, its
#              --max-running-requests: the fastest of the B200 probes; MEMFRAC, default 0.35: at the launcher's 0.5
#              the denoiser's fp32 probabilities of a 61-request batch, 16 GiB, ran out of memory on chat)
#   MIGRATE    1 (fs, oracle on Diffusion-Gemma) / 0 (every other arm, and Nemotron, whose servers refuse moves): the
#              front's moves; MOVE_PREEMPT=1 (default) with them: the moves also preempt across GPUs by priority
#              (dp_router.py --move-preempt; 0: free rows only)
#   WORKLOAD   chat, reasoning or mixed: the pool experiments/data/<w>/<w>_eval.jsonl
#   SCHED      the cell's schedules for this deployment (experiments/gemma/schedules.py with its C and --requests)
#   SCENS, SCEN_TIMEOUT   as experiments/gemma/arm.sbatch, and two more scenarios for the deployment's own inputs
#              (ARM=cap; SCHED is then not needed):
#     burst_<w>  workload w's capacity burst: BURST prompts of its pool at t = 0 (default 1,000 a server, so that a
#              server sees as many as measure_capacity.py's one; the permutation of CAP_SEED, default 1); the
#              deployment's C = 0.9 n / t_90 (fit_scheduler_inputs.py) goes to <OUT>/capacity_<w>.json
#     light    the SLO's light run: pois_L0.2cW of schedules.py --light at the C of burst_mixed (run before it in the
#              same job), on the mixed pool
#              The servers start again after each of these, so that every one begins on an empty cache.
#     seq_<n>  n requests of the pool one at a time (tools/sched/calib_client.py --concurrency 1): the first n of
#              the schedules' permutation (online_client.py --seed 0), the requests every schedule starts with
#     <schedule>@m<0|1|2><tag>   the schedule with the front's moves off (m0), on (m1), or planned but not made
#              (m2: the snapshots read, no request moved) for this run, the servers kept (POST /internal/moves;
#              MOVE_PREEMPT as above), output <OUT>/<schedule>@m<0|1|2><tag>.jsonl: runs with and without moves alternate
#              on the same servers (develop_doc/dev_note.md §67)
#   Each schedule's start and end on the node's monotonic clock (time.perf_counter, the clock of FLUX_PLAN_TIMING's
#   "t") go to <OUT>/scen_marks.jsonl, so that a plan timing can be cut by scenario.
#   BOOSTMS, PREFILLCOST, CTXCOST, PROFILE, MASKPROFILE, PRIORTABLE, ORACLETABLE   passed to the config
#   ROUTER_ARGS  more options of the front (e.g. --poll-ms 50 --cooldown-ms 2000)
# The GPUs are the allocation's (CUDA_VISIBLE_DEVICES); --gres sets their number.
# Output: experiments/gemma/outputs/dp<g>_<WORKLOAD>_<ARM>_<job>/<schedule>.jsonl, the servers' and the front's logs, the
# front's counts after each schedule (dp_stats.jsonl).
#   ARM=fs WORKLOAD=chat SCHED=experiments/gemma/inputs_b200/dp4/chat BOOSTMS=... sbatch --gres=gpu:b200:4 \
#       --job-name=g4-chat-fs experiments/gemma/dp_arm.sbatch
set -uo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_ROOT" || exit 1
ARM="${ARM:?set ARM}"; WORKLOAD="${WORKLOAD:?set WORKLOAD}"; SCHED="${SCHED:-}"
SCENS="${SCENS:-bgpt_w2_L0.5cW,bgpt_w1_L1.5cW,pois_L0.9cW,pois_L1.0cW,pois_L1.1cW,pois_L1.25cW,pois_L1.5cW,pois_L1.75cW,pois_L2.0cW}"
SCEN_TIMEOUT="${SCEN_TIMEOUT:-2700}"
MODEL="${MODEL:-gemma}"
# The front's moves need Diffusion-Gemma's runner: a Nemotron server refuses each one (HTTP 409) and the request stays
# where it is, so on Nemotron FS and the Oracle run without them.
case "$ARM:$MODEL" in fs:gemma|oracle:gemma) MIGRATE="${MIGRATE:-1}" ;; *) MIGRATE="${MIGRATE:-0}" ;; esac
CONFIG_ARM="$ARM"; [[ "$ARM" == fsnm ]] && CONFIG_ARM=fs
case "$MODEL" in                                 # the servers' config and the requests' model field
    gemma)    CONFIG=experiments/vllm/configs/flux_gemma_b200.sh CLIENT_MODEL=google/diffusiongemma-26B-A4B-it
              SG_MAXRUN=96 SG_MEMFRAC=0.35 ;;
    nemotron) CONFIG=experiments/vllm/configs/flux_nemotron_b200.sh
              CLIENT_MODEL="${NEMOHF:-nvidia/Nemotron-Labs-Diffusion-14B}" SG_MAXRUN=128 SG_MEMFRAC=0.8 ;;
    *) echo "MODEL must be gemma or nemotron, got '$MODEL'" >&2; exit 1 ;;
esac
# shellcheck source=experiments/vllm/flux_env.sh
source "$REPO_ROOT/experiments/vllm/flux_env.sh" || exit 1
PY="$FLUX_VENV/bin/python"
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:?no GPUs}"
G=${#GPUS[@]}
OUT="$REPO_ROOT/experiments/gemma/outputs/dp${G}_${WORKLOAD}_${ARM}_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
DATA="experiments/data/$WORKLOAD/${WORKLOAD}_eval.jsonl"
own_inputs=1                                     # every scenario is burst_<w> or light: no schedules needed
IFS=, read -ra scens <<< "$SCENS"
for s in "${scens[@]}"; do [[ "$s" == burst_* || "$s" == light ]] || own_inputs=0; done
if [[ "$own_inputs" == 1 ]]; then
    [[ "$ARM" == cap ]] || { echo "burst_<w> and light run with ARM=cap" >&2; exit 1; }
    SCHED="${SCHED:-$OUT/sched}"; mkdir -p "$SCHED"; [[ -f "$SCHED/capacity.txt" ]] || echo "-" > "$SCHED/capacity.txt"
fi
[[ -n "$SCHED" ]] || { echo "set SCHED" >&2; exit 1; }
[[ -f "$DATA" && -d "$SCHED" ]] || { echo "no $DATA or $SCHED" >&2; exit 1; }
SEEDARG=(--request-seeds)
CLIENTARGS=(--model "$CLIENT_MODEL")
hostname; date; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "=== $MODEL: $ARM on $WORKLOAD, $G servers, moves $MIGRATE (preempting ${MOVE_PREEMPT:-1}), schedules $SCHED (C $(cat "$SCHED/capacity.txt")): $SCENS"
export ARM="$CONFIG_ARM" WORKLOAD
[[ "$ARM" != sglang ]] && DRY=1 bash "$CONFIG" | tee "$OUT/command.txt"

free_port() { "$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'; }
TACTICS="${MOE_TACTICS_SHARED:-/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json}"
PIDS=() BACKENDS=() RPID="" PORT=""
stop_all() {
    [[ -n "$RPID" ]] && { kill "$RPID" 2>/dev/null; wait "$RPID" 2>/dev/null; }
    for p in "${PIDS[@]}"; do kill -TERM -"$p" 2>/dev/null; done
    for p in "${PIDS[@]}"; do
        for _ in $(seq 60); do kill -0 "$p" 2>/dev/null || break; sleep 2; done
        kill -KILL -"$p" 2>/dev/null
    done
    PIDS=() BACKENDS=() RPID=""
}
trap stop_all EXIT
n_start=0
up() {   # the servers, the front, and a warm-up through it
    n_start=$((n_start + 1))
    local t0=$SECONDS
    if [[ "$ARM" == sglang ]]; then
        PORT=$(free_port)
        SEEDARG=(); CLIENTARGS+=(--usage)
        setsid env -u PYTHONPATH MODEL="$MODEL" DP="$G" TP=1 PORT="$PORT" LOG_BASE="$OUT/sglang_${n_start}" MAXRUN="${MAXRUN:-$SG_MAXRUN}" MEMFRAC="${MEMFRAC:-$SG_MEMFRAC}" bash "${SGLANG_DP:-experiments/gemma/sglang_b200/sglang_gemma_b200.sh}" \
            > "$OUT/sglang_$n_start.log" 2>&1 &
        PIDS+=($!)
    else
        for (( i = 0; i < G; i++ )); do
            local port; port=$(free_port)
            cp "$TACTICS" "$OUT/tactics_$i.json" 2>/dev/null
            CUDA_VISIBLE_DEVICES="${GPUS[$i]}" PORT="$port" MOE_TACTICS="$OUT/tactics_$i.json" \
                setsid bash "$CONFIG" > "$OUT/server_${n_start}_$i.log" 2>&1 &
            PIDS+=($!) BACKENDS+=("127.0.0.1:$port")
        done
        for b in "${BACKENDS[@]}"; do
            until curl -sf -o /dev/null "http://$b/health"; do
                for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null || { echo "a server died" >&2; tail -20 "$OUT"/server_"${n_start}"_*.log >&2; return 1; }; done
                (( SECONDS - t0 > 1800 )) && { echo "the servers did not answer in 30 minutes" >&2; return 1; }
                sleep 5
            done
        done
        PORT=$(free_port)
        local moves=(); [[ "$MIGRATE" == 1 ]] && moves=(--migrate)
        [[ "$MIGRATE" == 1 && "${MOVE_PREEMPT:-1}" == 1 ]] && moves+=(--move-preempt)
        # shellcheck disable=SC2086
        "$PY" experiments/vllm/dp_router.py --port "$PORT" --backends "$(IFS=,; echo "${BACKENDS[*]}")" "${moves[@]}" \
            ${ROUTER_ARGS:-} > "$OUT/router_$n_start.log" 2>&1 &
        RPID=$!
    fi
    until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
        (( SECONDS - t0 > 2400 )) && { echo "the front did not answer" >&2; return 1; }
        sleep 3
    done
    echo "=== $G servers and the front up on port $PORT after $((SECONDS - t0)) s ($(date +%T))"
    "$PY" tools/sched/online_client.py --port "$PORT" --data experiments/data/warmup.jsonl --rate inf \
        "${SEEDARG[@]}" "${CLIENTARGS[@]}" --max-tokens 2048 --out "$OUT/warmup_$n_start.jsonl" | grep "ONLINE SUMMARY" || true
}
mark() {   # <start|end>: the scenario $s on the node's monotonic clock (the header)
    "$PY" -c 'import json, sys, time; print(json.dumps({"scen": sys.argv[1], sys.argv[2]: time.perf_counter()}))' \
        "$s" "$1" >> "$OUT/scen_marks.jsonl"
}
up || exit 1
status=0
for s in "${scens[@]}"; do
    fresh=0
    if [[ "$s" == burst_* ]]; then                # the deployment's capacity on one workload
        w="${s#burst_}" fresh=1
        pool="experiments/data/$w/${w}_eval.jsonl"
        [[ -f "$pool" ]] || { echo "no $pool" >&2; status=1; continue; }
        n="${BURST:-$(( 1000 * G ))}"
        echo "=== $s: $n prompts of $pool at t = 0 $(date +%T)"
        "$PY" tools/sched/online_client.py --port "$PORT" --data "$pool" --rate inf --limit "$n" --seed "${CAP_SEED:-1}" \
            "${SEEDARG[@]}" "${CLIENTARGS[@]}" --max-tokens 2048 --out "$OUT/$s.jsonl" > "$OUT/$s.client.log" 2>&1
        rc=$?
        "$PY" - "$OUT/$s.jsonl" "$OUT/capacity_$w.json" <<'EOF' || status=1
import json, sys
sys.path.insert(0, "experiments/vllm")
from fit_scheduler_inputs import capacity, read_jsonl
c = capacity(read_jsonl(sys.argv[1]))
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(c, f)
print("=== C", json.dumps(c))
EOF
    elif [[ "$s" == light ]]; then                # the SLO's light run at the C of burst_mixed
        fresh=1
        [[ -f "$OUT/capacity_mixed.json" ]] || { echo "light needs burst_mixed before it" >&2; status=1; continue; }
        c=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['capacity_rps'])" "$OUT/capacity_mixed.json")
        "$PY" experiments/gemma/schedules.py --capacity "$c" --light --out "$OUT/sched_light" > /dev/null
        echo "=== light: pois_L0.2cW at C $c on the mixed pool $(date +%T)"
        timeout -s TERM -k 120 "$SCEN_TIMEOUT" "$PY" tools/sched/online_client.py --port "$PORT" \
            --data experiments/data/mixed/mixed_eval.jsonl --arrivals "$OUT/sched_light/pois_L0.2cW.npy" --seed 0 \
            "${SEEDARG[@]}" "${CLIENTARGS[@]}" --max-tokens 2048 --out "$OUT/light.jsonl" > "$OUT/light.client.log" 2>&1
        rc=$?
    elif [[ "$s" == seq_* ]]; then                 # one request at a time (the header)
        n="${s#seq_}"
        "$PY" - "$DATA" "$n" "$OUT/$s.data.jsonl" <<'EOF' || { status=1; continue; }
import sys
import numpy as np
rows = [line for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
order = np.random.default_rng(0).permutation(len(rows))[: int(sys.argv[2])]   # online_client.py --seed 0
with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.writelines(rows[i] for i in order)
EOF
        echo "=== $s: $n requests of $DATA one at a time $(date +%T)"
        mark start
        timeout -s TERM -k 120 "$SCEN_TIMEOUT" "$PY" tools/sched/calib_client.py --port "$PORT" --data "$OUT/$s.data.jsonl" \
            --concurrency 1 "${SEEDARG[@]}" --max-tokens 2048 --out "$OUT/$s.jsonl" > "$OUT/$s.client.log" 2>&1
        rc=$?
        mark end
    else
        base="${s%%@*}"                            # <schedule>@m<0|1><tag>: the moves off or on for this run
        if [[ "$s" == *@* ]]; then
            suffix="${s#*@}"
            [[ "$suffix" =~ ^m([012]) ]] || { echo "scenario $s: its suffix must start with m0, m1 or m2" >&2; status=1; continue; }
            mv=$(( BASH_REMATCH[1] > 0 )) dry=$(( BASH_REMATCH[1] == 2 ))
            [[ "$ARM" == sglang ]] && { echo "scenario $s: SGLang's front has no moves" >&2; status=1; continue; }
            curl -sf -X POST "http://127.0.0.1:$PORT/internal/moves" -H "content-type: application/json" \
                -d "{\"migrate\": $mv, \"move_preempt\": ${MOVE_PREEMPT:-1}, \"dry\": $dry}" \
                || { echo "scenario $s: the front did not take the switch" >&2; status=1; continue; }
            echo
        fi
        [[ -f "$SCHED/$base.npy" ]] || { echo "no schedule $SCHED/$base.npy" >&2; status=1; continue; }
        echo "=== $s $(date +%T)"
        mark start
        timeout -s TERM -k 120 "$SCEN_TIMEOUT" "$PY" tools/sched/online_client.py --port "$PORT" --data "$DATA" \
            --arrivals "$SCHED/$base.npy" --seed 0 "${SEEDARG[@]}" "${CLIENTARGS[@]}" --max-tokens 2048 --out "$OUT/$s.jsonl" \
            > "$OUT/$s.client.log" 2>&1
        rc=$?
        mark end
    fi
    grep "ONLINE SUMMARY" "$OUT/$s.client.log" || tail -3 "$OUT/$s.client.log"
    [[ "$ARM" != sglang ]] && { echo "{\"scen\": \"$s\", \"stats\": $(curl -s "http://127.0.0.1:$PORT/dp_stats")}" >> "$OUT/dp_stats.jsonl"; tail -1 "$OUT/dp_stats.jsonl"; }
    if [[ "$rc" != 0 || "$ARM" == sglang || "$fresh" == 1 ]]; then
        [[ "$rc" != 0 ]] && echo "=== $s ended with $rc (124: the $SCEN_TIMEOUT s limit): everything starts again"
        stop_all
        [[ "$s" != "${scens[-1]}" ]] && { up || exit 1; }
    fi
done
stop_all
echo "=== done $(date +%T)"
exit "$status"
