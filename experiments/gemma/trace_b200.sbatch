#!/usr/bin/env bash
#SBATCH --job-name=gemma-trace-b200
#SBATCH --account=juwang.ucf
#SBATCH --qos=juwang.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40gb
#SBATCH --time=01:30:00
#SBATCH --output=experiments/gemma/outputs/%x-%j.out
#
# Diffusion-Gemma's traces on one B200 with the B200 engine (configs/flux_gemma_b200.sh, ARM=cap, block by block
# without plans: FLUX_DECODE_TRACE refuses plans), so that FS's profiles and the Oracle's table are this engine's and
# not the RTX PRO 6000's (user, 2026-11-21: "DWS表不用重建，但是我们的应该要重建吧？"). Every request is sent once
# with its own seed (the arms' clients send the same seeds) and a cap of 2,048 output tokens.
#   MODE=calib   the 854 calibration prompts (experiments/data/{chat,reasoning}/*_calib.jsonl) as the RTX PRO 6000's
#                were traced (experiments/gemma/calib_trace.sbatch: R 16, B_f 8, concurrency 32, the per-layer means
#                for the mask vectors with FLUX_TRACE_LAYERS, which makes the runner decode eagerly); then
#                build_c854.py --fresh writes profile_gemma_b200_c854[_mask].npz
#   MODE=eval WORKLOAD=<chat|reasoning>   that pool's 4,000 evaluation prompts at R = B_f = 32 and 32 clients with the
#                decode graphs, for the Oracle's true forwards a block (flux-scheduler/tools/build_oracle.py); the mixed
#                pool's prompts are the other two pools'
#   MODEL=nemotron   Nemotron-Labs-Diffusion-14B (configs/flux_nemotron_b200.sh, ARM=cap without plans, so without the
#                masked head): calib at R 64, B_f 32 and 32 clients without decode graphs (as the RTX PRO 6000's 8B
#                was traced, eagerly: Nemotron's runner replays a captured graph, where no layer hook fires), eval at
#                R = B_f = 64 and 64 clients; tags nemotron14_c854 and nemotron14_b200_<w>, directories
#                trace_b200_nemotron_<mode>[_<w>]_<job>
# Output: experiments/gemma/outputs/trace_b200_<mode>[_<w>]_<job>/ (<tag>_results.jsonl, trace_<tag>/, server.log).
#   cd <frozen copy> && MODE=calib sbatch experiments/gemma/trace_b200.sbatch
#   cd <frozen copy> && MODE=eval WORKLOAD=chat sbatch experiments/gemma/trace_b200.sbatch
set -uo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_ROOT" || exit 1
MODE="${MODE:?set MODE (calib or eval)}"
# shellcheck source=experiments/vllm/flux_env.sh
source "$REPO_ROOT/experiments/vllm/flux_env.sh" || exit 1
PY="$FLUX_VENV/bin/python"
MODEL="${MODEL:-gemma}"
case "$MODEL" in      # the config, the tags' prefix, the calibration run's R and B_f, the evaluation run's B_f (= R)
    gemma)    CONFIG=experiments/vllm/configs/flux_gemma_b200.sh PFX=gemma DIRPFX=trace_b200_ CAL_R=16 CAL_BF=8 EVAL_BF=32 ;;
    nemotron) CONFIG=experiments/vllm/configs/flux_nemotron_b200.sh PFX=nemotron14 DIRPFX=trace_b200_nemotron_
              CAL_R=64 CAL_BF=32 EVAL_BF=64 CAL_GRAPHS=0 ;;
    *) echo "MODEL must be gemma or nemotron" >&2; exit 1 ;;
esac
case "$MODE" in
    calib) TAG=${PFX}_c854; OUT="$REPO_ROOT/experiments/gemma/outputs/${DIRPFX}calib_${SLURM_JOB_ID:-local}"
           mkdir -p "$OUT"
           cat experiments/data/chat/chat_calib.jsonl experiments/data/reasoning/reasoning_calib.jsonl > "$OUT/calib854.jsonl"
           DATA="$OUT/calib854.jsonl" CONC=32
           export R=$CAL_R BF=$CAL_BF FLUX_TRACE_LAYERS=1
           [[ -n "${CAL_GRAPHS:-}" ]] && export GRAPHS=$CAL_GRAPHS ;;   # Nemotron: eager, or no layer means
    eval)  WORKLOAD="${WORKLOAD:?set WORKLOAD (chat or reasoning)}"; TAG="${PFX}_b200_$WORKLOAD"
           OUT="$REPO_ROOT/experiments/gemma/outputs/${DIRPFX}eval_${WORKLOAD}_${SLURM_JOB_ID:-local}"
           mkdir -p "$OUT"
           DATA="experiments/data/$WORKLOAD/${WORKLOAD}_eval.jsonl" CONC=$EVAL_BF
           export R=$EVAL_BF BF=$EVAL_BF ;;
    *) echo "MODE must be calib or eval" >&2; exit 1 ;;
esac
[[ -f "$DATA" ]] || { echo "no $DATA" >&2; exit 1; }
mkdir -p "$OUT/trace_$TAG"
hostname; date; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "=== $MODE trace of $DATA ($(wc -l < "$DATA") prompts), R $R, B_f $BF, tag $TAG"

PORT=$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
TACTICS="${MOE_TACTICS_SHARED:-/blue/juwang.ucf/$(id -un)/moe_tune/cutlass_tactics_b200.json}"
cp "$TACTICS" "$OUT/tactics.json" 2>/dev/null
export ARM=cap NOPLAN=1 PORT MOE_TACTICS="$OUT/tactics.json"
DRY=1 bash "$CONFIG" | tee "$OUT/command.txt"
FLUX_DECODE_TRACE="$OUT/trace_$TAG/trace" setsid bash "$CONFIG" > "$OUT/server.log" 2>&1 &
SPID=$!
stop_server() {
    kill -TERM -"$SPID" 2>/dev/null
    for _ in $(seq 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done
    kill -KILL -"$SPID" 2>/dev/null
}
trap stop_server EXIT
t0=$SECONDS
until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
    kill -0 "$SPID" 2>/dev/null || { echo "the server died" >&2; tail -30 "$OUT/server.log" >&2; exit 1; }
    (( SECONDS - t0 > 1800 )) && { echo "the server did not answer in 30 minutes" >&2; exit 1; }
    sleep 5
done
echo "=== server up on port $PORT after $((SECONDS - t0)) s ($(date +%T))"
"$PY" tools/sched/calib_client.py --request-seeds --data experiments/data/warmup.jsonl --port "$PORT" \
    --concurrency 32 --out "$OUT/warmup.jsonl" | tail -n 1
"$PY" tools/sched/calib_client.py --request-seeds --max-tokens 2048 --data "$DATA" --port "$PORT" \
    --concurrency "$CONC" --out "$OUT/${TAG}_results.jsonl" | tail -n 1
stop_server
trap - EXIT
echo "=== results $(wc -l < "$OUT/${TAG}_results.jsonl"), trace lines $(cat "$OUT/trace_$TAG"/*.jsonl 2>/dev/null | wc -l)"
echo "=== done $(date +%T)"
