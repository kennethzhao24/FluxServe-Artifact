#!/usr/bin/env bash
# Step 3: start a server, ask it one question, score it on GSM8K (the accuracy should be above 0.9) and stop it.
#   bash scripts/step3_server_check.sh            LLaDA2.0-mini on one GPU (experiments/vllm/configs/flux_llada.sh)
#   FLASH=1 bash scripts/step3_server_check.sh    LLaDA2.0-flash on four GPUs with TP=4 and EP=4
#                                                 (experiments/vllm/configs/flux_llada_flash.sh; 206 GB to download)
# TP and EP (FLASH=1, default 4) and PORT (default 8001). The server takes the first GPUs of CUDA_VISIBLE_DEVICES; its
# log is runs/server.log (FLASH=1: runs/server_flash.log), the accuracy runs/gsm8k_llada20.json
# (FLASH=1: runs/gsm8k_llada20_flash.json).
# The weights go into HF_DIR (default the repository's hf_home, which step 1 mounts at the same path; step 7's SGLang
# container reads the same directory), not into the container's own ~/.cache, and the server reads them from there.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_DIR:-$ROOT/hf_home}"
echo "HF_HOME=$HF_HOME"

PORT="${PORT:-8001}"
if [[ "${FLASH:-0}" == 1 ]]; then
    REPO=inclusionAI/LLaDA2.0-flash TAG=llada20_flash LOG=runs/server_flash.log
    LAUNCH=(env ARM=cap PORT="$PORT" TP="${TP:-4}" EP="${EP:-4}" bash experiments/vllm/configs/flux_llada_flash.sh)
else
    REPO=inclusionAI/LLaDA2.0-mini TAG=llada20 LOG=runs/server.log
    LAUNCH=(env MODEL=llada20 ARM=cap PORT="$PORT" bash experiments/vllm/configs/flux_llada.sh)
fi
if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
    echo "a server already answers on port $PORT: stop it first" >&2; exit 1
fi

mkdir -p runs
# the weights, as `hf download` fetches them; that CLI ends a complete download with an uncaught click Exit(0) and a
# nonzero status in the image, so the library call, whose status is the download's
python -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$REPO"
"${LAUNCH[@]}" > "$LOG" 2>&1 &
server=$!
# on any exit: stop the server (on SIGTERM it stops its tensor-parallel workers too)
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
# about a minute for the mini on a B200; flash first loads its BF16 experts (52 GB a rank) and converts them
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    if ! kill -0 "$server" 2>/dev/null; then
        echo "the server exited before it was ready; the end of $LOG:" >&2
        tail -n 30 "$LOG" >&2
        exit 1
    fi
    sleep 5
done
curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "model": "'"$REPO"'", "max_tokens": 128, "temperature": 0,
    "messages": [{"role": "user", "content": "What is 17 times 23?"}]}'
echo
python experiments/vllm/gsm8k_acc.py --url "http://127.0.0.1:$PORT" --model "$REPO" \
    --concurrency 256 --out "runs/gsm8k_$TAG.json"
