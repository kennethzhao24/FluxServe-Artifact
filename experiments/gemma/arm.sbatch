#!/usr/bin/env bash
#SBATCH --job-name=gemma-arm
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32gb
#SBATCH --time=08:00:00
#SBATCH --output=experiments/gemma/outputs/%x-%j.out
#
# One compared algorithm of Diffusion-Gemma's main experiments on one RTX PRO 6000: one server that serves a cell's
# schedules in sequence (the main experiments' order: W2, W1, then the loads upward), every schedule with the same
# requests in the same order (online_client.py --seed 0), each request with its own seed (--request-seeds; not for
# SGLang, which refuses it), a cap of 2,048 output tokens and no thinking.
#   ARM        cap fcfs dws lo mlfq fs oracle (configs/flux_gemma.sh), or sglang (experiments/gemma/sglang/sglang_gemma.sh;
#              its server starts again before every schedule, so that no request of an earlier one is still queued)
#   WORKLOAD   chat, reasoning or mixed: the pool experiments/data/<w>/<w>_eval.jsonl
#   SCHED      the cell's schedules (experiments/gemma/schedules.py), relative to the repository root
#   SCENS      the schedules to run, comma-separated (default: W2, W1, then the seven loads)
#   SCEN_TIMEOUT  seconds a schedule's client may run (default 2,700, the main experiments'); the client then writes
#              each open request as censored, and the server starts again before the next schedule
#   BOOSTMS, PREFILLCOST, CTXCOST, PROFILE, MASKPROFILE, PRIORTABLE, ORACLETABLE   passed to the config (fs, oracle, lo)
# Output: experiments/gemma/outputs/<WORKLOAD>_<ARM>_<job>/<schedule>.jsonl, server logs, the client's summaries.
#   ARM=fs WORKLOAD=chat SCHED=experiments/gemma/inputs/chat BOOSTMS=... sbatch --job-name=g-chat-fs experiments/gemma/arm.sbatch
set -uo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_ROOT" || exit 1
ARM="${ARM:?set ARM}"; WORKLOAD="${WORKLOAD:?set WORKLOAD}"; SCHED="${SCHED:?set SCHED}"
SCENS="${SCENS:-bgpt_w2_L0.5cW,bgpt_w1_L1.5cW,pois_L0.9cW,pois_L1.0cW,pois_L1.1cW,pois_L1.25cW,pois_L1.5cW,pois_L1.75cW,pois_L2.0cW}"
SCEN_TIMEOUT="${SCEN_TIMEOUT:-2700}"
OUT="$REPO_ROOT/experiments/gemma/outputs/${WORKLOAD}_${ARM}_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
# shellcheck source=experiments/gemma/common.sh
source "$REPO_ROOT/experiments/gemma/common.sh" || exit 1
export ARM WORKLOAD
DATA="experiments/data/$WORKLOAD/${WORKLOAD}_eval.jsonl"
[[ -f "$DATA" && -d "$SCHED" ]] || { echo "no $DATA or $SCHED" >&2; exit 1; }
SEEDARG=(--request-seeds)
CLIENTARGS=(--model google/diffusiongemma-26B-A4B-it)
hostname; date; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "=== $ARM on $WORKLOAD, schedules $SCHED (C $(cat "$SCHED/capacity.txt")): $SCENS"
[[ "$ARM" != sglang ]] && DRY=1 bash experiments/vllm/configs/flux_gemma.sh | tee "$OUT/command.txt"

n_start=0
up() {   # start (again) and warm up
    n_start=$((n_start + 1))
    if [[ "$ARM" == sglang ]]; then
        SEEDARG=(); CLIENTARGS+=(--usage)       # SGLang refuses a request seed and reports tokens only with usage
        local log="$OUT/server_$n_start.log" t0=$SECONDS
        # its own venv, without FluxServe's PYTHONPATH (flux-kernel's vendored flash_attn would shadow SGLang's)
        setsid env -u PYTHONPATH SGLANG_PY="${SGLANG_PY:-/blue/juwang.ucf/yo493393.ucf/venv/sglang_gemma/bin/python}" \
            bash experiments/gemma/sglang/sglang_gemma.sh > "$log" 2>&1 &
        SERVER_PID=$!
        until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
            kill -0 "$SERVER_PID" 2>/dev/null || { echo "SGLang died: $log" >&2; tail -20 "$log" >&2; return 1; }
            (( SECONDS - t0 > 1800 )) && { echo "SGLang did not answer in 30 minutes" >&2; return 1; }
            sleep 5
        done
    else
        start_server "$OUT/server_$n_start.log" || return 1
    fi
    "$PY" tools/sched/online_client.py --port "$PORT" --data experiments/data/warmup.jsonl --rate inf \
        "${SEEDARG[@]}" "${CLIENTARGS[@]}" --max-tokens 2048 --out "$OUT/warmup_$n_start.jsonl" | grep "ONLINE SUMMARY" || true
}
up || exit 1
status=0
IFS=, read -ra scens <<< "$SCENS"
for s in "${scens[@]}"; do
    [[ -f "$SCHED/$s.npy" ]] || { echo "no schedule $SCHED/$s.npy" >&2; status=1; continue; }
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "=== the server is gone before $s: starting again"; up || exit 1; fi
    echo "=== $s $(date +%T)"
    timeout -s TERM -k 120 "$SCEN_TIMEOUT" "$PY" tools/sched/online_client.py --port "$PORT" --data "$DATA" \
        --arrivals "$SCHED/$s.npy" --seed 0 "${SEEDARG[@]}" "${CLIENTARGS[@]}" --max-tokens 2048 --out "$OUT/$s.jsonl" \
        > "$OUT/$s.client.log" 2>&1
    rc=$?
    grep "ONLINE SUMMARY" "$OUT/$s.client.log" || tail -3 "$OUT/$s.client.log"
    if [[ "$rc" != 0 || "$ARM" == sglang ]]; then
        [[ "$rc" != 0 ]] && echo "=== $s ended with $rc (124: the $SCEN_TIMEOUT s limit): the server starts again"
        stop_server
        [[ "$s" != "${scens[-1]}" ]] && { up || exit 1; }
    fi
done
stop_server
echo "=== done $(date +%T)"
exit "$status"
