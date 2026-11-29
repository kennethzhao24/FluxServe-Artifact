#!/usr/bin/env bash
#SBATCH --job-name=gemma-calib854
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=02:00:00
#SBATCH --output=experiments/gemma/outputs/%x-%j.out
#
# The calibration traces of FS's profiles of the 854 (experiments/data/{chat,reasoning}/*_calib.jsonl) on one RTX PRO
# 6000: FS's engine (configs/flux_gemma.sh, ARM=cap) as the 614's were traced (R 16, B_f 8, a window of 16,384, block
# by block without plans: FLUX_DECODE_TRACE refuses plans; the runner decodes eagerly while FLUX_TRACE_LAYERS is set, whose
# hooks do not fire in a graph), every one of the 854 sent once at concurrency 32, each with its own seed and a cap of 2,048 tokens. The 614
# are traced again too, to check that this engine's traces and vectors match theirs before the 240 are joined to them
# (experiments/gemma/build_c854.py). Output: experiments/gemma/outputs/calib854_<job>/ (<tag>_results.jsonl,
# trace_<tag>/).
#   cd <repository root> && sbatch experiments/gemma/calib_trace.sbatch
set -uo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_ROOT" || exit 1
OUT="$REPO_ROOT/experiments/gemma/outputs/calib854_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
# shellcheck source=experiments/gemma/common.sh
source "$REPO_ROOT/experiments/gemma/common.sh" || exit 1
TAG=gemma_c854
mkdir -p "$OUT/trace_$TAG"
cat experiments/data/chat/chat_calib.jsonl experiments/data/reasoning/reasoning_calib.jsonl > "$OUT/calib854.jsonl"
hostname; date; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

export ARM=cap R=16 BF=8 MAXLEN=16384 NOPLAN=1   # the runner decodes eagerly while FLUX_TRACE_LAYERS is set
FLUX_DECODE_TRACE="$OUT/trace_$TAG/trace" FLUX_TRACE_LAYERS=1 start_server "$OUT/server.log" || exit 1
"$PY" tools/sched/calib_client.py --request-seeds --data experiments/data/warmup.jsonl --port "$PORT" \
    --concurrency 32 --out "$OUT/warmup.jsonl" | tail -n 1
"$PY" tools/sched/calib_client.py --request-seeds --max-tokens 2048 --data "$OUT/calib854.jsonl" --port "$PORT" \
    --concurrency 32 --out "$OUT/${TAG}_results.jsonl" | tail -n 1
stop_server
echo "=== results $(wc -l < "$OUT/${TAG}_results.jsonl"), trace lines $(cat "$OUT/trace_$TAG"/*.jsonl 2>/dev/null | wc -l)"
echo "=== done $(date +%T)"
