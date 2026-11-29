#!/usr/bin/env bash
# The SGLang baseline (SGLang 0.5.22, BF16, FCFS, at most 256 running requests) on LLaDA2.0-mini or LLaDA2.0-flash:
# the workloads and traces (schedules) step 5 wrote, each trace on a fresh server
# (experiments/llada/sglang/sglang_llada.sh), with step 6's client, pools, warm-up, --seed 0 and 1,800 s limit, so its
# rows sit beside FCFS and FS in read_arms.py's tables.
#   On the host (pulls the image, creates the container, runs inside):
#     sudo bash scripts/step7_sglang_run.sh                          # every workload, every trace
#     sudo bash scripts/step7_sglang_run.sh --workload chat --trace 0.9
#   Inside the container:   bash scripts/step7_sglang_run.sh -w chat,mixed -t pois_L0.9cW -t 1.5
#   LLaDA2.0-flash:          sudo FLASH=1 bash scripts/step7_sglang_run.sh --workload chat --trace 0.9
# -w, --workload NAME   chat, reasoning or mixed; repeat it or give a list (default: all three)
# -t, --trace NAME      a trace of step 5, pois_L0.9cW or its load 0.9; repeat it or give a list (default: all)
# MODEL=llada21 or llada22 for another model, PORT (default 8001), SCHED_TIMEOUT (default 1800); with sudo, put them
# after it (sudo MODEL=llada21 bash ...). One GPU (GPU 0): not while a FluxServe server runs.
# FLASH=1: LLaDA2.0-flash with TP=4 and EP=4 (TP, EP to change them) on GPUS (default 4,5,6,7) and port 8002, beside
# a FluxServe flash run on GPUs 0-3 and port 8001; it reads step 5's runs/sched_llada20-flash_<workload> and writes
# runs/llada20-flash_<workload>_sglang_<trace>.jsonl. GPUS=<list> picks the GPUs for the minis too.
# The weights come into HF_DIR (default hf_home, mounted in the container) if they are not there yet.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE=lmsysorg/sglang:v0.5.22-cu130 NAME=sglang
ARGS=("$@")                                         # handed to the run inside the container as given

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
MODEL="${MODEL:-llada20}"
if [[ "${FLASH:-0}" == 1 ]]; then
    [[ "$MODEL" == llada20 ]] || { echo "FLASH=1 serves LLaDA2.0-flash only, not MODEL=$MODEL" >&2; exit 1; }
    TAG=llada20-flash HF=inclusionAI/LLaDA2.0-flash PORT="${PORT:-8002}" GPUS="${GPUS:-4,5,6,7}"
else
    TAG="$MODEL" HF="inclusionAI/LLaDA2.${MODEL#llada2}-mini" PORT="${PORT:-8001}" GPUS="${GPUS:-}"
fi
WORKLOADS="${workloads[*]:-${WORKLOADS:-chat reasoning mixed}}" SCHEDULES="${traces[*]:-${SCHEDULES:-}}"
for w in $WORKLOADS; do                 # every input first: a missing one should not stop the run hours in
    [[ "$w" =~ ^(chat|reasoning|mixed)$ ]] || { echo "unknown workload '$w' (chat, reasoning or mixed)" >&2; exit 1; }
    [[ -d "$ROOT/runs/sched_${TAG}_$w" ]] || { echo "no runs/sched_${TAG}_$w (step 5)" >&2; exit 1; }
    for t in $SCHEDULES; do
        [[ -f "$ROOT/runs/sched_${TAG}_$w/$t.npy" ]] || { echo "no trace runs/sched_${TAG}_$w/$t.npy (step 5)" >&2; exit 1; }
    done
done

# ---- on the host: the image and the container, then this script inside it ----
if [[ ! -f /.dockerenv ]]; then
    HF_DIR="${HF_DIR:-$ROOT/hf_home}"
    docker image inspect "$IMAGE" > /dev/null 2>&1 || docker pull "$IMAGE" || exit 1
    if ! docker container inspect "$NAME" > /dev/null 2>&1; then
        docker run -d --init --name "$NAME" --gpus all --ipc=host --network host \
            --ulimit memlock=-1 --ulimit stack=67108864 \
            -v "$ROOT:$ROOT" -v "$HF_DIR:$HF_DIR" -w "$ROOT" -e HF_HOME="$HF_DIR" \
            "$IMAGE" sleep infinity || exit 1
    elif [[ "$(docker container inspect -f '{{.State.Running}}' "$NAME")" != true ]]; then
        docker start "$NAME" > /dev/null || exit 1
    fi
    tty=(); [[ -t 0 ]] && tty=(-it)                 # a terminal: Ctrl-C reaches the run inside
    exec docker exec "${tty[@]}" -w "$ROOT" -e MODEL="$MODEL" -e FLASH="${FLASH:-0}" -e PORT="$PORT" -e GPUS="$GPUS" \
        -e TP -e EP -e SCHED_TIMEOUT \
        -e WORKLOADS="$WORKLOADS" -e SCHEDULES="$SCHEDULES" \
        "$NAME" bash scripts/step7_sglang_run.sh "${ARGS[@]}"
fi

# ---- inside the container: a server, the warm-up and the trace's client, per workload and trace ----
cd "$ROOT" || exit 1
# SGLang 0.5.22 on a B200 (SM100): a dLLM's ragged prefill on FlashInfer's FA2, not its CUTLASS kernel, whose
# host-precomputed schedule breaks in the decode CUDA graph from the second concurrent request on (the patch's header)
PATCH="$ROOT/experiments/llada/sglang/patches/sm100_dllm_ragged_fa2.patch"
if ! git -C /sgl-workspace/sglang apply --check --reverse "$PATCH" 2> /dev/null; then
    git -C /sgl-workspace/sglang apply "$PATCH" || { echo "cannot apply $PATCH to /sgl-workspace/sglang" >&2; exit 1; }
    echo "applied $PATCH"
fi
[[ -n "$GPUS" ]] && export CUDA_VISIBLE_DEVICES="$GPUS"
# the weights into HF_HOME (the mounted HF_DIR) unless they are there already, then the cache only
python -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$HF" \
    || { echo "cannot fetch $HF into HF_HOME=${HF_HOME:-}" >&2; exit 1; }
export HF_HUB_OFFLINE=1
if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
    echo "a server already answers on port $PORT: stop it first" >&2; exit 1
fi

stop() {    # the server's process group: TERM, then KILL after a minute
    kill -TERM -"$1" 2>/dev/null
    for _ in $(seq 60); do kill -0 -"$1" 2>/dev/null || break; sleep 1; done
    kill -KILL -"$1" 2>/dev/null
    wait "$1" 2>/dev/null
}

mkdir -p runs
failed=0
for w in $WORKLOADS; do
    for sched in ${SCHEDULES:-$(cd "runs/sched_${TAG}_$w" && ls pois_L*cW.npy | sed 's/\.npy$//')}; do
        tag="${TAG}_${w}_sglang_${sched}"
        echo "=== $tag $(date +%T)"
        MODEL="$TAG" PORT="$PORT" setsid bash experiments/llada/sglang/sglang_llada.sh > "runs/${tag}_server.log" 2>&1 &
        server=$!
        started=$SECONDS
        until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
            if ! kill -0 "$server" 2>/dev/null || (( SECONDS - started > 1800 )); then
                echo "the server of $tag did not come up: runs/${tag}_server.log" >&2
                stop "$server"; failed=1
                continue 2
            fi
            sleep 5
        done
        python tools/sched/online_client.py --port "$PORT" --usage --model "$HF" \
            --data experiments/data/warmup.jsonl --rate inf --out "runs/${tag}_warmup.jsonl" > /dev/null
        timeout "${SCHED_TIMEOUT:-1800}" python tools/sched/online_client.py --port "$PORT" --usage --model "$HF" \
            --data "experiments/data/$w/${w}_eval.jsonl" --arrivals "runs/sched_${TAG}_$w/$sched.npy" --seed 0 \
            --max-tokens 2048 --out "runs/$tag.jsonl" | tail -n 1
        stop "$server"
    done
done
python experiments/llada/read_arms.py runs/
exit "$failed"
