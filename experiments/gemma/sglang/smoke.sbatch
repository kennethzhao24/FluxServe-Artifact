#!/usr/bin/env bash
#SBATCH --job-name=sg_gemma_smoke
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=00:45:00
#SBATCH --output=experiments/gemma/outputs/sg_gemma_smoke.%j.log
# Smoke test of SGLang's Diffusion-Gemma server (sglang_gemma.sh, SG1b's settings) on one RTX PRO 6000: start the
# server, wait for /health, send experiments/data/warmup.jsonl, then the first 64 prompts of the chat pool's seeded
# order at once (--rate inf), without --request-seeds, then stop the server. A server that dies or does not answer
# in 25 minutes cancels the job (no idle GPU). Submit from the repository root:
#   sbatch experiments/gemma/sglang/smoke.sbatch
#   SGLANG_PY   default /blue/juwang.ucf/yo493393.ucf/venv/sglang_gemma/bin/python
#   CLIENT_PY   default /blue/juwang.ucf/yo493393.ucf/venv/fluxserve/bin/python (aiohttp, numpy)
#   LIMIT=64    prompts of the chat pool
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO"
B=/blue/juwang.ucf/yo493393.ucf
OUT="$REPO/experiments/gemma/outputs"
mkdir -p "$OUT"
TAG="sg_gemma_smoke.${SLURM_JOB_ID:-local}"
export SGLANG_PY="${SGLANG_PY:-$B/venv/sglang_gemma/bin/python}"
CLIENT_PY="${CLIENT_PY:-$B/venv/fluxserve/bin/python}"
export HF_HOME=$B/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME=$B/.cache TRITON_CACHE_DIR=$B/.cache/triton TORCHINDUCTOR_CACHE_DIR=$B/.cache/inductor
export FLASHINFER_WORKSPACE_BASE=$B/.cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
source /etc/profile.d/modules.sh 2>/dev/null || true
module load cuda/13.0.2 2>/dev/null && export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
while (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do PORT=$((PORT + 1)); done
export PORT

echo "=== $(date +%T) node $(hostname), port $PORT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"$SGLANG_PY" - <<'EOF'
import importlib.metadata as md, torch
print({p: md.version(p) for p in ["sglang", "sglang-kernel", "flashinfer-python", "torch", "triton", "transformers"]},
      "cuda", torch.version.cuda, "cap", torch.cuda.get_device_capability())
EOF
DRY=1 bash experiments/gemma/sglang/sglang_gemma.sh

setsid bash experiments/gemma/sglang/sglang_gemma.sh > "$OUT/$TAG.server.log" 2>&1 &
SERVER_PID=$!
stop_server() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM -"$SERVER_PID" 2>/dev/null
        for _ in $(seq 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 2; done
        kill -KILL -"$SERVER_PID" 2>/dev/null
    fi
    wait "$SERVER_PID" 2>/dev/null
}
trap stop_server EXIT
fail() {
    echo "FAIL: $*" >&2
    tail -60 "$OUT/$TAG.server.log" >&2
    stop_server
    [[ -n "${SLURM_JOB_ID:-}" ]] && scancel "$SLURM_JOB_ID"
    exit 1
}
t0=$SECONDS
until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
    kill -0 "$SERVER_PID" 2>/dev/null || fail "the server died"
    (( SECONDS - t0 > 1500 )) && fail "the server did not answer /health in 25 minutes"
    sleep 5
done
echo "=== $(date +%T) server up after $((SECONDS - t0)) s"
curl -s "http://127.0.0.1:$PORT/v1/models"; echo

CLIENT=("$CLIENT_PY" tools/sched/online_client.py --port "$PORT" --model google/diffusiongemma-26B-A4B-it --usage
        --seed 0 --max-tokens 2048)
"${CLIENT[@]}" --data experiments/data/warmup.jsonl --rate inf --out "$OUT/$TAG.warmup.jsonl" \
    || fail "the warmup client failed"
echo "=== $(date +%T) warmup done"
"${CLIENT[@]}" --data experiments/data/chat/chat_eval.jsonl --rate inf --limit "${LIMIT:-64}" \
    --out "$OUT/$TAG.chat64.jsonl" || fail "the chat client failed"
echo "=== $(date +%T) chat done"
"$CLIENT_PY" - "$OUT/$TAG.chat64.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rows = [r for r in rows if "ok" in r]
ok = [r for r in rows if r["ok"]]
toks = [r.get("out_tokens") or 0 for r in ok]
span = max(r["send_s"] + r["latency_s"] for r in rows) - min(r["arrival_s"] for r in rows)
print(f"lines {len(rows)} ok {len(ok)} mean out_tokens {sum(toks) / max(len(ok), 1):.1f} "
      f"none {sum(r.get('out_tokens') is None for r in ok)} makespan {span:.1f} s "
      f"{len(ok) / span:.3f} req/s {sum(toks) / span:.1f} out tok/s "
      f"finish {sorted({r['finish_reason'] for r in ok})} errors {[r.get('error') for r in rows if not r['ok']][:3]}")
EOF
grep -i "warn" "$OUT/$TAG.server.log" | sort | uniq -c | sort -rn | head -30
stop_server
trap - EXIT
echo "=== $(date +%T) done"
