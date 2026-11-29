#!/usr/bin/bash
# Sweep vLLM's --max-num-seqs for Diffusion-Gemma on one GPU (configs/tp1_gemma_vllm.sh with only
# --max-num-seqs changed). Each value gets its own server and one closed-loop evalscope run at
# concurrency = max-num-seqs on GSM8K, so the batch is kept full.  MNS_LIST overrides the values.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ ${1:-} != --inside ]]; then
    IMAGE="${APPTAINER_IMAGE:-/blue/juwang.ucf/yo493393.ucf/vllm-cu129.sif}"
    HF_BIND="${HF_BIND:-/blue/juwang.ucf/yo493393.ucf/huggingface:/mnt/huggingface}"
    CACHE_ROOT="/tmp/$(id -un)-cache"
    mkdir -p "${CACHE_ROOT}/tmp" "${CACHE_ROOT}/triton" "${CACHE_ROOT}/torchinductor" "${CACHE_ROOT}/xdg"
    exec apptainer exec --nv --no-mount tmp \
        --bind "$HF_BIND" --bind "$REPO_ROOT:$REPO_ROOT" --bind "$CACHE_ROOT:$CACHE_ROOT" \
        "$IMAGE" env \
        "TMPDIR=$CACHE_ROOT/tmp" "XDG_CACHE_HOME=$CACHE_ROOT/xdg" \
        "TRITON_CACHE_DIR=$CACHE_ROOT/triton" "TORCHINDUCTOR_CACHE_DIR=$CACHE_ROOT/torchinductor" \
        "EVALSCOPE_VENV=${EVALSCOPE_VENV:-$CACHE_ROOT/evalscope-venv}" \
        "MNS_LIST=${MNS_LIST:-8 16 32 64 128 256}" "OUT_TAG=${OUT_TAG:-}" "GPU_MEM_UTIL=${GPU_MEM_UTIL:-}" "EXTRA_ARGS=${EXTRA_ARGS:-}" \
        HF_HOME=/mnt/huggingface HF_HUB_CACHE=/mnt/huggingface/hub HF_HUB_OFFLINE=1 \
        TOKENIZERS_PARALLELISM=false \
        /bin/bash --noprofile --norc "$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")" --inside
fi

export PYTHONNOUSERSITE=1
EVALSCOPE_COMMIT=acd09b44384d53174768bb1063f675420f76fae9
VENV_PYTHON="${EVALSCOPE_VENV}/bin/python"
if [[ ! -x "$VENV_PYTHON" ]] || ! "$VENV_PYTHON" -c 'import evalscope' >/dev/null 2>&1; then
    python3 -m venv --clear --copies "$EVALSCOPE_VENV"
    "$VENV_PYTHON" -m pip install -q "evalscope[perf] @ https://github.com/modelscope/evalscope/archive/${EVALSCOPE_COMMIT}.tar.gz"
fi

MODEL=google/diffusiongemma-26B-A4B-it
MODEL_CACHE="$HF_HUB_CACHE/models--google--diffusiongemma-26B-A4B-it"
TOKENIZER_PATH="$MODEL_CACHE/snapshots/$(cat "$MODEL_CACHE/refs/main")"
DATASET="${REPO_ROOT}/data/gsm8k.jsonl"
OUT="${SCRIPT_DIR}/outputs/$(date +%Y%m%d_%H%M%S)_mns_sweep${OUT_TAG}"
mkdir -p "$OUT"
SERVER_PID=

stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM -"$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=
}
trap stop_server EXIT

port_free() { python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 8001)); s.close()" 2>/dev/null; }

for MNS in $MNS_LIST; do
    for _ in {1..90}; do port_free && break; sleep 1; done
    CFG="$OUT/server_mns${MNS}.sh"
    sed -E "s/--max-num-seqs [0-9]+/--max-num-seqs ${MNS}/" "${SCRIPT_DIR}/configs/tp1_gemma_vllm.sh" >"$CFG"
    grep -q -- "--max-num-seqs ${MNS} " "$CFG" || { echo "sed failed for $MNS" >&2; exit 1; }
    # Diffusion-Gemma's full-canvas fp32 logits (seqs x 256 x 262k x 4 B) are not covered by vLLM's memory
    # profile, so at 32+ seqs the default 0.9 OOMs; GPU_MEM_UTIL shrinks the (barely used) KV pool instead.
    if [[ -n "$GPU_MEM_UTIL" ]]; then
        sed -i -E "s/--max-num-seqs ${MNS} /--max-num-seqs ${MNS} --gpu-memory-utilization ${GPU_MEM_UTIL} /" "$CFG"
        grep -q -- "--gpu-memory-utilization ${GPU_MEM_UTIL} " "$CFG" || { echo "sed failed for mem util" >&2; exit 1; }
    fi
    if [[ -n "$EXTRA_ARGS" ]]; then
        sed -i -E "s/--max-num-seqs ${MNS} /--max-num-seqs ${MNS} ${EXTRA_ARGS} /" "$CFG"
        grep -qF -- "${EXTRA_ARGS}" "$CFG" || { echo "sed failed for extra args" >&2; exit 1; }
    fi
    LOG="$OUT/server_mns${MNS}.log"
    echo "=== $(date +%T) start server mns=$MNS"
    setsid bash "$CFG" >"$LOG" 2>&1 &
    SERVER_PID=$!
    start=$SECONDS
    until curl -sf -o /dev/null http://127.0.0.1:8001/health; do
        kill -0 "$SERVER_PID" 2>/dev/null || { echo "server died (mns=$MNS)"; tail -40 "$LOG"; SERVER_PID=; continue 2; }
        (( SECONDS - start > 1500 )) && { echo "server timeout (mns=$MNS)"; stop_server; continue 2; }
        sleep 3
    done
    echo "=== $(date +%T) ready after $((SECONDS - start)) s"
    NUM=$(( 8 * MNS )); (( NUM < 256 )) && NUM=256; (( NUM > 1280 )) && NUM=1280
    echo "=== $(date +%T) bench mns=$MNS parallel=$MNS num=$NUM"
    "$VENV_PYTHON" -m evalscope.cli.cli perf --parallel "$MNS" --num "$NUM" \
        --model "$MODEL" --url http://127.0.0.1:8001/v1/chat/completions --api openai \
        --tokenizer-path "$TOKENIZER_PATH" --dataset line_by_line --dataset-path "$DATASET" \
        --max-tokens 2048 \
        --extra-args '{"temperature":null,"chat_template_kwargs":{"enable_thinking":true}}' \
        --no-stream --name "mns${MNS}" --outputs-dir "$OUT/mns${MNS}" --no-timestamp \
        >"$OUT/bench_mns${MNS}.log" 2>&1 || echo "bench failed (mns=$MNS)"
    echo "=== $(date +%T) done mns=$MNS"
    stop_server
done
echo "=== $(date +%T) sweep finished: $OUT"
