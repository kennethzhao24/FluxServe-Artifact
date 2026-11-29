# shellcheck shell=bash
# Sourced by experiments/gemma/*.sbatch: the environment of a Diffusion-Gemma server of this checkout on an RTX PRO 6000,
# and starting / stopping one server of configs/flux_gemma.sh. The caller sets REPO_ROOT and OUT.
#   FLUX_KERNEL_PATH   a checkout whose flux-kernel/python holds ops built for SM120 and the vendored SM120 FA4 (the
#                      venv's flash_attn.cute is the B200 fork); default ~/osdi_sys/FluxServe-research/flux-kernel/python
# shellcheck source=experiments/vllm/flux_env.sh
source "$REPO_ROOT/experiments/vllm/flux_env.sh" || exit 1
FLUX_KERNEL_PATH="${FLUX_KERNEL_PATH:-$HOME/osdi_sys/FluxServe-research/flux-kernel/python}"
export PYTHONPATH="$FLUX_KERNEL_PATH:$PYTHONPATH"
export PY="$FLUX_VENV/bin/python"
export FLUX_GPU=rtx6000
PORT=$(( 30000 + (${SLURM_JOB_ID:-0} + RANDOM) % 30000 ))   # random: a port free at start can be taken during start-up
while (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do PORT=$((PORT + 1)); done
export PORT
SERVER_PID=""

start_server() {   # <log>: configs/flux_gemma.sh with the caller's environment (ARM, WORKLOAD, ...), until /health
    local log=$1 t0=$SECONDS
    setsid bash "$REPO_ROOT/experiments/vllm/configs/flux_gemma.sh" > "$log" 2>&1 &
    SERVER_PID=$!
    until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "the server died: $log" >&2; tail -20 "$log" >&2; return 1; fi
        if (( SECONDS - t0 > 1800 )); then echo "the server did not answer in 30 minutes" >&2; return 1; fi
        sleep 5
    done
    echo "=== server up on port $PORT after $((SECONDS - t0)) s ($(date +%T))"
}

stop_server() {
    [[ -n "$SERVER_PID" ]] || return 0
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM -"$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 2; done
        kill -KILL -"$SERVER_PID" 2>/dev/null || true
    fi
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
}
trap stop_server EXIT
