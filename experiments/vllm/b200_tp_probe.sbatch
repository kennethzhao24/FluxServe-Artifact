#!/usr/bin/env bash
#SBATCH --job-name=b200-tp-probe
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256gb
#SBATCH --time=01:00:00
#SBATCH --output=experiments/vllm/outputs/%x-%j.out
#
# Which multi-GPU configurations of configs/flux_fcfs_gemma_b200.sh start, and what they answer: for each entry of
# PROBES ("name|VAR=value VAR=value;name|..."), one server is started with those variables (TP=4 unless named), and
# if it comes up, GSM8K on PROBE_LIMIT prompts (no thinking, 32 clients) and PROBE_C1 requests one at a time with
# thinking; then it is stopped. A server that does not start leaves its last log lines in the job's output.
#   PROBES="tuned|MOE=tuned;w4a4|" sbatch experiments/vllm/b200_tp_probe.sbatch
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO" || exit 1
export FLUX_VENV="${FLUX_VENV:-/blue/juwang.ucf/yo493393.ucf/venv/fluxserve}"
export REPO_ROOT="$REPO"
# shellcheck source=experiments/vllm/flux_env.sh
source "$REPO/experiments/vllm/flux_env.sh"
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
export PORT
out="$REPO/experiments/vllm/outputs/probe_${SLURM_JOB_ID:-local}"
mkdir -p "$out"
shared="${MOE_TACTICS_SHARED:-/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json}"
hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv; nvidia-smi topo -m | head -8
# GPU_TESTS: pytest files run first (one process each); BENCH_AR=1: bench_allreduce_b200.py on the four GPUs;
# BENCH_MIG=1: bench_kv_migrate_b200.py (GPU 0 to GPU 1)
for t in ${GPU_TESTS:-}; do
    echo "=== pytest $t $(date +%T)"
    PYTHONPATH="$REPO/python:$REPO/test${PYTHONPATH:+:$PYTHONPATH}" timeout 1200 "$FLUX_VENV/bin/python" -m pytest -q -p no:cacheprovider \
        -o cache_dir="$out/.pytest" "$t" 2>&1 | tail -25
done
if [[ "${BENCH_AR:-0}" == 1 ]]; then
    echo "=== all-reduce bench $(date +%T)"
    timeout 900 "$FLUX_VENV/bin/python" experiments/vllm/bench_allreduce_b200.py --mnnvl --out "$out/allreduce.json" 2>&1 | grep -v Warning | tail -40
fi
if [[ "${BENCH_MIG:-0}" == 1 ]]; then
    echo "=== KV migration bench $(date +%T)"
    timeout 600 "$FLUX_VENV/bin/python" experiments/vllm/bench_kv_migrate_b200.py --out "$out/kv_migrate.json" 2>&1 | grep -v Warning | tail -20
fi
IFS=';' read -r -a entries <<< "${PROBES:-}"
for entry in "${entries[@]}"; do
    name="${entry%%|*}"
    vars="${entry#*|}"
    log="$out/${name}_server.log"
    tactics="${TMPDIR:-/tmp}/cutlass_tactics_${name}.json"
    [[ -f "$shared" ]] && cp "$shared" "$tactics"
    echo "=== probe $name: TP=${TP:-4} $vars $(date +%T)"
    # shellcheck disable=SC2086
    setsid env TP="${TP:-4}" MOE_TACTICS="$tactics" $vars bash experiments/vllm/configs/flux_fcfs_gemma_b200.sh >"$log" 2>&1 &
    pid=$!
    start=$SECONDS ok=0
    while kill -0 "$pid" 2>/dev/null; do
        if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; then ok=1; break; fi
        (( SECONDS - start > ${PROBE_READY:-1500} )) && break
        sleep 5
    done
    if (( ok )); then
        echo "--- $name up after $(( SECONDS - start )) s"
        grep -iE "refus|disabl|fall ?back|graph|allreduce|all-reduce|cutlass|expert|tp_size|warn" "$log" | grep -v "^\s*$" | head -40
        "$FLUX_VENV/bin/python" experiments/vllm/gsm8k_acc.py --url "http://127.0.0.1:$PORT" --concurrency 32 \
            --limit "${PROBE_LIMIT:-256}" --out "$out/${name}_gsm8k.json" 2>&1 | tail -3
        "$FLUX_VENV/bin/python" experiments/vllm/gsm8k_acc.py --url "http://127.0.0.1:$PORT" --concurrency 1 \
            --limit "${PROBE_C1:-8}" --extra '{"chat_template_kwargs":{"enable_thinking":true}}' \
            --out "$out/${name}_c1.json" 2>&1 | tail -3
    else
        echo "--- $name did not start ($(( SECONDS - start )) s); last lines:"
        tail -40 "$log"
    fi
    kill -TERM -"$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    for _ in {1..60}; do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" || break; sleep 1; done
    sleep 5
done
echo "=== done $(date +%T)"
