#!/usr/bin/env bash
# The compared algorithms on one cell (a LLaDA model on a workload): for each arm and each schedule, a server of
# experiments/vllm/configs/$CONFIG.sh (default flux_llada; flux_llada_flash for LLaDA2.0-flash), the warm-up, the
# schedule's requests from the load client, and the server stopped. Every arm gets the same schedules and --seed 0, so
# every arm serves the same requests in the same order.
#   MODEL=llada20 WORKLOAD=chat SCHED=<directory of pois_L<load>cW.npy> [INPUTS=<capacity run>/inputs.json] \
#       [ARMS="fcfs dws mlfq fs oracle"] [SCHEDULES="pois_L1.5cW pois_L0.9cW"] [OUT=runs] [PORT=8001] \
#       [CONFIG=flux_llada_flash] \
#       bash experiments/llada/run_arms.sh
# SCHED is the directory experiments/llada/poisson_schedules.py wrote (every schedule in it unless SCHEDULES names
# some). INPUTS gives FS and the Oracle the delta and costs of this GPU (required on a GPU other than an RTX PRO 6000);
# any other variable the config script reads (PLANFW, KVFP8, ...) reaches every server too. MODEL names the files;
# flux_llada.sh also serves it (llada20, llada21 or llada22), flux_llada_flash.sh ignores it (llada20-flash: a tag
# without an underscore, which read_arms.py splits the names at). Writes, for each arm and schedule,
# <OUT>/<model>_<workload>_<arm>_<schedule>.jsonl (a line per request; experiments/llada/read_arms.py reads them) with
# its server's log beside it, and prints the client's ONLINE SUMMARY line. A schedule's client stops after
# SCHED_TIMEOUT seconds (default 1800, as in the main experiments); the requests still open then count as not served.
# The agent workload replays sessions instead (experiments/llada/README.md, Section 8).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${MODEL:?set MODEL (llada20, llada21, llada22, or llada20-flash with CONFIG=flux_llada_flash)}"
: "${WORKLOAD:?set WORKLOAD (chat, reasoning or mixed)}"
: "${SCHED:?set SCHED, the directory of the schedules (experiments/llada/poisson_schedules.py --out)}"
ARMS="${ARMS:-fcfs dws mlfq fs oracle}"
CONFIG="${CONFIG:-flux_llada}"
OUT="${OUT:-runs}"
PORT="${PORT:-8001}"
DATA="$ROOT/experiments/data"
if [[ -z "${SCHEDULES:-}" ]]; then
    SCHEDULES=$(cd "$SCHED" && ls pois_L*cW.npy 2>/dev/null | sed 's/\.npy$//' | tr '\n' ' ')
    [[ -n "$SCHEDULES" ]] || { echo "SCHED=$SCHED holds no pois_L*cW.npy" >&2; exit 1; }
fi
mkdir -p "$OUT"
export MODEL WORKLOAD PORT
failed=0
for arm in $ARMS; do
    for sched in $SCHEDULES; do
        [[ -f "$SCHED/$sched.npy" ]] || { echo "no schedule $SCHED/$sched.npy" >&2; exit 1; }
        tag="${MODEL}_${WORKLOAD}_${arm}_${sched}"
        echo "=== $tag $(date +%T)"
        ARM="$arm" setsid bash "$ROOT/experiments/vllm/configs/$CONFIG.sh" > "$OUT/${tag}_server.log" 2>&1 &
        server=$!
        started=$SECONDS
        until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
            if ! kill -0 "$server" 2>/dev/null || (( SECONDS - started > 1800 )); then
                echo "the server of $tag did not come up: $OUT/${tag}_server.log" >&2
                kill -TERM -"$server" 2>/dev/null; wait "$server" 2>/dev/null
                failed=1
                continue 2
            fi
            sleep 5
        done
        python "$ROOT/tools/sched/online_client.py" --port "$PORT" --data "$DATA/warmup.jsonl" --rate inf \
            --out "$OUT/${tag}_warmup.jsonl" > /dev/null
        timeout "${SCHED_TIMEOUT:-1800}" python "$ROOT/tools/sched/online_client.py" --port "$PORT" \
            --data "$DATA/$WORKLOAD/${WORKLOAD}_eval.jsonl" --arrivals "$SCHED/$sched.npy" --seed 0 --max-tokens 2048 \
            --out "$OUT/$tag.jsonl" | tail -n 1
        kill -TERM -"$server" 2>/dev/null
        wait "$server" 2>/dev/null
    done
done
exit "$failed"
