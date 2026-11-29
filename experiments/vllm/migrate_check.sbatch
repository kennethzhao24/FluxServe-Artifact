#!/usr/bin/env bash
#SBATCH --job-name=migrate-check
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=140gb
#SBATCH --time=01:30:00
#SBATCH --output=experiments/vllm/outputs/%x-%j.out
#
# Cross-GPU preemption, checked on two B200s: two FS servers (configs/flux_fcfs_gemma_b200.sh POLICY=fs, one GPU each)
# behind experiments/vllm/dp_router.py, and migrate_check.py's prompts with their own seeds:
#   a, a2   no moves (twice: what one request at a time gives without any move, and whether it repeats)
#   b       every request moved once, MOVE1 ms after it was placed (default 400: inside its first canvas)
#   b2      b again (whether the moves themselves repeat)
#   c       every request moved once, MOVE2 ms after it was placed (default 250; 1500 moved none in jobs 52134781-2)
#   h       as b, back into the server it left (a recompute preemption on one GPU through the same path)
#   d       as b with non-streaming answers
#   e, f    CONC requests at a time (default 16) without and with moves (their batches differ, so their texts may)
#   AT_POINTS="C,F ..."  instead of b-g: per point, every request moved at a repeatable point to the other server (x)
#           and back into its own (s); x is compared with s, s with a
#   g       the move planner (--migrate) under a burst of BURST requests (default 192): moves made, no request lost
# a2, b, c and d are compared with a, f with e. N (default 24) prompts of DATA (default the chat pool).
set -uo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_ROOT" || exit 1
source experiments/vllm/flux_env.sh || exit 1
PY="$FLUX_VENV/bin/python"
OUT="$REPO_ROOT/experiments/vllm/outputs/migrate_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
N="${N:-24}" DATA="${DATA:-experiments/data/chat/chat_eval.jsonl}" CONC="${CONC:-16}" BURST="${BURST:-192}"
MOVE1="${MOVE1:-400}" MOVE2="${MOVE2:-250}"
hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv

free_port() { "$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'; }
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
PIDS=() BACKENDS=()
TACTICS="/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json"
for i in 0 1; do
    port=$(free_port)
    copy="$OUT/tactics_$i.json"
    [[ -f "$TACTICS" ]] && cp "$TACTICS" "$copy"
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" PORT="$port" POLICY=fs MOE_TACTICS="$copy" \
        setsid bash experiments/vllm/configs/flux_fcfs_gemma_b200.sh > "$OUT/server_$i.log" 2>&1 &
    PIDS+=($!) BACKENDS+=("127.0.0.1:$port")
done
cleanup() {
    [[ -n "${RPID:-}" ]] && kill "$RPID" 2>/dev/null
    for p in "${PIDS[@]}"; do kill -TERM -"$p" 2>/dev/null; done
    sleep 5
    for p in "${PIDS[@]}"; do kill -KILL -"$p" 2>/dev/null; done
}
trap cleanup EXIT
for b in "${BACKENDS[@]}"; do
    t0=$SECONDS
    until curl -sf -o /dev/null "http://$b/health"; do
        (( SECONDS - t0 > 1500 )) && { echo "server $b did not start"; tail -30 "$OUT"/server_*.log; exit 1; }
        sleep 5
    done
    echo "=== server $b up after $((SECONDS - t0)) s"
done

router() {   # <log> [router options]: the front on RPORT, until it answers
    local log=$1; shift
    [[ -n "${RPID:-}" ]] && { kill "$RPID" 2>/dev/null; wait "$RPID" 2>/dev/null; }
    RPORT=$(free_port)
    "$PY" experiments/vllm/dp_router.py --port "$RPORT" --backends "$(IFS=,; echo "${BACKENDS[*]}")" "$@" \
        > "$OUT/$log" 2>&1 &
    RPID=$!
    until curl -sf -o /dev/null "http://127.0.0.1:$RPORT/health"; do sleep 1; done
}
check() {   # <name> <client options>
    local name=$1; shift
    echo "=== $name $(date +%T)"
    "$PY" experiments/vllm/migrate_check.py run --port "$RPORT" --data "$DATA" --n "$N" --out "$OUT/$name.jsonl" "$@" \
        | tail -1
    curl -s "http://127.0.0.1:$RPORT/dp_stats"; echo
}

# warm-up: the first requests of a fresh server pay one-time costs
router router_w.log
"$PY" experiments/vllm/migrate_check.py run --port "$RPORT" --data "$DATA" --n 8 --offset 200 --concurrency 8 \
    --out "$OUT/warmup.jsonl" | tail -1

router router_a.log
check a --concurrency 1
check a2 --concurrency 1
if [[ -n "${AT_POINTS:-}" ]]; then
    # every request moved once at a repeatable point (the plan boundary where it has reached FORWARDS forwards into
    # canvas CANVAS), to the other server (x) and back into its own (s): x equal to s means the move between GPUs
    # changes nothing beyond what a recompute preemption on one GPU changes
    for p in $AT_POINTS; do
        t=${p//,/_}
        router "router_x$t.log" --test-migrate-ms 0 --test-migrate-at "$p"
        check "x$t" --concurrency 1
        router "router_s$t.log" --test-migrate-ms 0 --test-migrate-at "$p" --test-migrate-self
        check "s$t" --concurrency 1
    done
    echo "=== compare"
    echo "-- a vs a2"; "$PY" experiments/vllm/migrate_check.py compare "$OUT/a.jsonl" "$OUT/a2.jsonl"
    for p in $AT_POINTS; do
        t=${p//,/_}
        echo "-- at $p: s vs x"; "$PY" experiments/vllm/migrate_check.py compare "$OUT/s$t.jsonl" "$OUT/x$t.jsonl"
        echo "-- at $p: a vs s"; "$PY" experiments/vllm/migrate_check.py compare "$OUT/a.jsonl" "$OUT/s$t.jsonl"
        echo "-- moved at $p: $(grep -c "moved " "$OUT/router_x$t.log") across, $(grep -c "moved " "$OUT/router_s$t.log") back"
    done
    grep -h "Traceback\|could not be taken" "$OUT"/server_*.log "$OUT"/router_*.log | head -20
    echo "=== done $(date +%T)"
    exit 0
fi
router router_b.log --test-migrate-ms "$MOVE1"
check b --concurrency 1
router router_b2.log --test-migrate-ms "$MOVE1"
check b2 --concurrency 1
router router_h.log --test-migrate-ms "$MOVE1" --test-migrate-self
check h --concurrency 1
router router_c.log --test-migrate-ms "$MOVE2"
check c --concurrency 1
router router_d.log --test-migrate-ms "$MOVE1"
check d --concurrency 1 --stream 0
router router_e.log
check e --concurrency "$CONC"
router router_f.log --test-migrate-ms "$MOVE1"
check f --concurrency "$CONC"
router router_g.log --migrate
check g --concurrency "$BURST" --n "$BURST" --offset 100

echo "=== compare"
for x in a2 b b2 c d h; do echo "-- a vs $x"; "$PY" experiments/vllm/migrate_check.py compare "$OUT/a.jsonl" "$OUT/$x.jsonl"; done
echo "-- e vs f"; "$PY" experiments/vllm/migrate_check.py compare "$OUT/e.jsonl" "$OUT/f.jsonl"
grep -h "moving\|migrate_out\|Traceback\|Error" "$OUT"/router_*.log | head -20
for x in b b2 c d h; do echo "-- moved in $x"; grep -ho "moved [^ ]*" "$OUT/router_$x.log" | sort | tr '\n' ' '; echo; done
grep -h "could not be taken\|Traceback" "$OUT"/server_*.log | head -20
echo "-- migrate_out (server side)"; grep -h "migrate_out " "$OUT"/server_*.log | sed 's/.*migrate_out/migrate_out/' | head -80
echo "=== done $(date +%T)"
